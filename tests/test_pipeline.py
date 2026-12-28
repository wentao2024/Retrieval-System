"""Tests for the whole pipeline. They need no Java, index, GPU or model download."""
import json
from types import SimpleNamespace

import pytest

import analysis
from bm25_retrieval import build_dataset, run_bm25
from evaluation import evaluate_retrieval, exact_match, f1_score, has_answer, wilson_interval
from index_corpus import convert
from llm_answer_generation import AnswerGenerator, build_prompt, evaluate, extract_answer, load_examples

# Taken from the KILT validation set: annotators who gave only a provenance leave an empty answer
KILT_ANSWERS = ["September 28 , 2017", "", "", "", ""]


class FakeSearcher:
    """Stands in for LuceneSearcher, which returns the stored JSON line from raw()."""

    def __init__(self, texts):
        self.texts = texts

    def batch_search(self, queries, qids, k, threads):
        hits = [SimpleNamespace(docid=i, score=float(-n)) for n, i in enumerate(self.texts)][:k]
        return {qid: hits for qid in qids}

    def doc(self, doc_id):
        return SimpleNamespace(raw=lambda: json.dumps({"id": doc_id, "contents": self.texts[doc_id]}))


class Reader:
    """A model that answers only when a gold answer is in the passages it is given."""

    def __init__(self, examples, max_passages=100):
        self.answers = {ex["input"]: ex["answers"] for ex in examples}
        self.max_passages = max_passages
        self.seen = []

    def fit(self, question, passages, with_scores=False):
        return list(passages)[:self.max_passages]

    def answer(self, question, passages, with_scores=False):
        self.seen.append((question, [p["id"] for p in passages]))
        gold = self.answers[question]
        return gold[0] if any(has_answer(p["text"], gold) for p in passages) else ""


def make_examples(count=4, passages=20, relevant_at=5):
    return [
        {
            "id": str(q),
            "input": f"question {q}",
            "answers": [f"gold{q}"],
            "ctxs": [
                {"id": f"{q}-{i}", "score": 20.0 - i, "text": f"about gold{q}" if i == relevant_at else f"noise {i}"}
                for i in range(passages)
            ],
        }
        for q in range(count)
    ]


# ── Metrics ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("prediction", ["", ".", "the", "  \n"])
def test_empty_prediction_is_never_correct(prediction):
    assert not exact_match(prediction, KILT_ANSWERS)
    assert f1_score(prediction, KILT_ANSWERS) == 0


def test_correct_prediction():
    assert exact_match("September 28, 2017", KILT_ANSWERS)
    assert f1_score("September 28, 2017", KILT_ANSWERS) == 1
    assert f1_score("September 2017", KILT_ANSWERS) == pytest.approx(0.8)


def test_has_answer_matches_whole_words_only():
    assert has_answer("It opened on September 28, 2017.", KILT_ANSWERS)
    assert not has_answer("Unrelated text", KILT_ANSWERS)
    assert not has_answer("Georgetown", ["George"])


def test_wilson_interval_shows_that_50_questions_are_too_few():
    """1 and 3 correct out of 50 were once read as an improvement from 2% to 6%."""
    assert wilson_interval(1, 50)[1] > wilson_interval(3, 50)[0]
    assert wilson_interval(0, 50)[0] == 0


def test_evaluate_retrieval():
    pytest.importorskip("pytrec_eval")
    result = evaluate_retrieval({"q": {"d1": 3.0, "d2": 2.0, "d3": 1.0}}, {"q": {"d1": 1, "d3": 1}})
    assert result["P_3"] == pytest.approx(2 / 3)
    assert result["map"] == pytest.approx((1 + 2 / 3) / 2)


# ── Corpus and retrieval ─────────────────────────────────────────────────────

def test_convert_keeps_titles_and_splits_files(tmp_path):
    tsv = tmp_path / "corpus.tsv"
    tsv.write_text(
        "id\ttext\twikipedia_title\twikipedia_id\n"
        "1\tSodium in chemistry\tNA\t11\n2\t\"Quoted\"\" text\"\tBeyoncé\t12\n3\tThird\tNull\t13\n"
    )
    assert convert(tsv, tmp_path / "out", passages_per_file=2) == 3
    files = sorted((tmp_path / "out").iterdir())
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    assert len(files) == 2
    assert rows[0] == {"id": "1", "contents": "NA\nSodium in chemistry", "wikipedia_id": "11"}
    assert [r["contents"] for r in rows[1:]] == ['Beyoncé\nQuoted" text', "Null\nThird"]


def test_retrieved_text_reaches_the_prompt():
    questions = [{"id": "q", "input": "who?", "output": [{"answer": a} for a in ["Ringo Starr", ""]]}]
    searcher = FakeSearcher({"d1": "Ringo Starr sang it", "d2": "Other text"})
    example = build_dataset(questions, run_bm25(questions, searcher), searcher)[0]
    assert example["answers"] == ["Ringo Starr"]
    prompt = build_prompt(example["input"], example["ctxs"])
    assert prompt.index("Ringo Starr sang it") < prompt.index("Other text") < prompt.index("Q: who?")
    assert "{" not in prompt


def test_data_from_the_old_notebook_is_rejected(tmp_path):
    path = tmp_path / "nq.json"
    path.write_text(json.dumps([{"input": "q", "answers": ["a"], "ctxs": [{"id": "1", "contents": "{}"}]}]))
    with pytest.raises(ValueError, match="without text"):
        load_examples(path)


# ── Answer generation ────────────────────────────────────────────────────────

@pytest.mark.parametrize("generated, answer", [
    (" Ringo Starr. He was born in 1940.", "Ringo Starr"),
    (" in 1989. Then", "in 1989"),
    (" 3.2 million\n\nQ: next question", "3.2 million"),
    (" J. K. Rowling, who", "J. K. Rowling, who"),
    (" T.S. Eliot.", "T.S. Eliot"),
    ("", ""),
])
def test_extract_answer(generated, answer):
    assert extract_answer(generated) == answer


@pytest.fixture
def tiny_gpt2():
    """A randomly initialised GPT-2 that accepts at most 64 tokens."""
    pytest.importorskip("torch")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    words = ["[UNK]", "<eos>", "Q", "A", ":", "The", "answer", "is", "Document", "word", "question", "?"]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="<eos>")
    config = GPT2Config(vocab_size=len(words), n_positions=64, n_embd=8, n_layer=1, n_head=1,
                        bos_token_id=1, eos_token_id=1)
    return AnswerGenerator(GPT2LMHeadModel(config).eval(), tokenizer, max_new_tokens=8)


def test_long_prompt_keeps_the_question_and_fits_the_model(tiny_gpt2):
    passages = [{"id": str(i), "score": 1.0, "text": "word " * 10} for i in range(10)]
    kept = tiny_gpt2.fit("question ?", passages)
    assert [p["id"] for p in kept] == ["0", "1", "2"]
    prompt = build_prompt("question ?", kept)
    assert prompt.endswith("Q: question ?\nA: The answer is")
    assert len(tiny_gpt2.tokenizer(prompt)["input_ids"]) + tiny_gpt2.max_new_tokens <= 64
    assert isinstance(tiny_gpt2.answer("question ?", kept), str)


def test_answer_excludes_the_prompt(tiny_gpt2):
    seen = []
    tiny_gpt2.tokenizer = type("Spy", (), {
        "__call__": lambda _, *a, _t=tiny_gpt2.tokenizer, **k: _t(*a, **k),
        "decode": lambda _, ids, **k: seen.append(len(ids)) or "",
        "eos_token_id": 1,
    })()
    tiny_gpt2.answer("question ?", [])
    assert seen[0] <= tiny_gpt2.max_new_tokens


# ── Experiments ──────────────────────────────────────────────────────────────

def test_more_passages_help_only_once_the_answer_is_among_them():
    examples = make_examples(relevant_at=5)
    em = {k: evaluate(Reader(examples), examples, lambda ex: ex["ctxs"][:k])["em"] for k in (0, 3, 5, 10)}
    assert em == {0: 0, 3: 0, 5: 0, 10: 100}


def test_sample_is_reproducible(tmp_path):
    path = tmp_path / "nq.json"
    path.write_text(json.dumps(make_examples(count=30)))
    first, second = (load_examples(path, max_samples=10, seed=1) for _ in range(2))
    assert first == second and len(first) == 10


def test_rank_impact_uses_one_passage():
    examples = make_examples(relevant_at=5)
    em = {rank: r["em"] for rank, r in analysis.rank_impact(Reader(examples), examples).items()}
    assert [rank for rank, value in em.items() if value] == [6]


def test_noise_impact_always_includes_the_relevant_passage():
    examples = make_examples(relevant_at=5) + make_examples(count=1, relevant_at=99)
    examples[-1]["id"], examples[-1]["input"] = "no-relevant", "unanswerable"
    reader = Reader(examples, max_passages=4)
    results = analysis.noise_impact(reader, examples, noise_levels=(0, 1, 9))
    assert [r["em"] for r in results.values()] == [100, 100, 100]
    assert [r["avg_passages"] for r in results.values()] == [1, 2, 4]
    assert {r["num_examples"] for r in results.values()} == {4}
    assert all(any(i.endswith("-5") for i in ids) for _, ids in reader.seen)


def test_diversity_is_measured_on_real_text():
    examples = make_examples()
    results = analysis.diversity_impact(Reader(examples), examples)
    assert all(0 < r["diversity"] <= 1 for r in results.values())
