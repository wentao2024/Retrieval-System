"""Answer questions with a language model, using the top-k BM25 passages as context."""
import argparse
import json
import random
import re
from pathlib import Path

from evaluation import exact_match, f1_score, wilson_interval


def build_prompt(question, passages, with_scores=False):
    context = ""
    for i, passage in enumerate(passages, start=1):
        score = f" (Score: {passage['score']:.2f})" if with_scores else ""
        context += f"Document {i}{score}:\n{passage['text']}\n\n"
    return f"{context}Q: {question}\nA: The answer is"


def extract_answer(generated):
    """First sentence of the generated text."""
    line = generated.strip().split("\n")[0]
    # A period ends the sentence only after a longer word or a digit, so "J. K. Rowling" stays whole
    return re.split(r"(?:(?<=\w{3})|(?<=\d))\.(?:\s|$)", line)[0].strip()


class AnswerGenerator:
    def __init__(self, model, tokenizer, max_new_tokens=50):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.max_prompt_tokens = model.config.max_position_embeddings - max_new_tokens

    @classmethod
    def from_pretrained(cls, name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Gated models such as Llama need a token: set HF_TOKEN or run `hf auth login`
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto").to(device).eval()
        return cls(model, AutoTokenizer.from_pretrained(name))

    def fit(self, question, passages, with_scores=False):
        """
        Drop the last passages until the prompt fits the model.
        Cutting the prompt itself would remove the question, which comes last.
        """
        passages = list(passages)
        while passages and self._prompt_tokens(question, passages, with_scores) > self.max_prompt_tokens:
            passages.pop()
        return passages

    def _prompt_tokens(self, question, passages, with_scores):
        return len(self.tokenizer(build_prompt(question, passages, with_scores))["input_ids"])

    def answer(self, question, passages, with_scores=False):
        prompt = build_prompt(question, passages, with_scores)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        output = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated = output[0][inputs["input_ids"].shape[1]:]
        return extract_answer(self.tokenizer.decode(generated, skip_special_tokens=True))


def load_examples(path, max_samples=None, seed=0):
    """Load nq.json. Every setting is compared on this one sample of questions."""
    examples = json.loads(Path(path).read_text())
    if any("text" not in passage for ex in examples for passage in ex["ctxs"]):
        raise ValueError(f"{path} has passages without text. Create it again with bm25_retrieval.py.")
    if max_samples and max_samples < len(examples):
        examples = random.Random(seed).sample(examples, max_samples)
    return examples


def evaluate(generator, examples, select, with_scores=False):
    """Answer every example with the passages chosen by select(example), and score the answers."""
    correct, f1, used = 0, 0.0, 0
    for ex in examples:
        passages = generator.fit(ex["input"], select(ex), with_scores)
        prediction = generator.answer(ex["input"], passages, with_scores)
        correct += exact_match(prediction, ex["answers"])
        f1 += f1_score(prediction, ex["answers"])
        used += len(passages)
    total = len(examples)
    low, high = wilson_interval(correct, total)
    return {
        "em": 100 * correct / total,
        "em_ci95": [100 * low, 100 * high],
        "f1": 100 * f1 / total,
        "avg_passages": used / total,
        "num_examples": total,
    }


def format_result(result):
    low, high = result["em_ci95"]
    return (
        f"EM {result['em']:5.2f}% (95% CI {low:.2f}-{high:.2f})  F1 {result['f1']:5.2f}%  "
        f"passages in prompt {result['avg_passages']:.1f}  n={result['num_examples']}"
    )


def add_common_arguments(parser):
    parser.add_argument("--data", default="data/nq.json", help="output of bm25_retrieval.py")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--top-n", type=int, nargs="+", default=[0, 3, 5, 10])
    args = parser.parse_args()

    examples = load_examples(args.data, args.max_samples, args.seed)
    generator = AnswerGenerator.from_pretrained(args.model)
    results = {}
    for k in args.top_n:
        results[k] = evaluate(generator, examples, lambda ex: ex["ctxs"][:k])
        print(f"top-{k:<3} {format_result(results[k])}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "answers.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
