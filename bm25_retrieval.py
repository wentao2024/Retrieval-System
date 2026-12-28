"""Retrieve passages with BM25 for the KILT Natural Questions validation set."""
import argparse
import json
from pathlib import Path

from evaluation import evaluate_retrieval
from index_corpus import CORPUS_SIZE


def run_bm25(questions, searcher, top_n=20, threads=4):
    """Returns {question id: {passage id: BM25 score}}, best passage first."""
    hits = searcher.batch_search(
        [q["input"] for q in questions], qids=[q["id"] for q in questions], k=top_n, threads=threads
    )
    return {qid: {hit.docid: hit.score for hit in question_hits} for qid, question_hits in hits.items()}


def get_passages(scores, searcher):
    """Look up the text of the retrieved passages in the index."""
    return [
        {"id": doc_id, "score": score, "text": json.loads(searcher.doc(doc_id).raw())["contents"]}
        for doc_id, score in scores.items()
    ]


def build_dataset(questions, run, searcher):
    return [
        {
            "id": q["id"],
            "input": q["input"],
            "answers": [o["answer"] for o in q["output"] if o["answer"].strip()],
            "ctxs": get_passages(run[q["id"]], searcher),
        }
        for q in questions
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--qrels", help="qrels_nq.json; prints MAP and precision when given")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--k1", type=float, default=1.1)
    parser.add_argument("--b", type=float, default=0.3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    from datasets import load_dataset
    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher(args.index)
    searcher.set_bm25(args.k1, args.b)
    print(f"Index holds {searcher.num_docs:,} of {CORPUS_SIZE:,} passages")

    questions = list(load_dataset("facebook/kilt_tasks", "nq", split="validation"))
    run = run_bm25(questions, searcher, args.top_n, args.threads)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "nq_run.json").write_text(json.dumps(run))
    (output_dir / "nq.json").write_text(json.dumps(build_dataset(questions, run, searcher)))
    print(f"Saved passages for {len(run):,} questions to {output_dir / 'nq.json'}")

    if args.qrels:
        for metric, value in evaluate_retrieval(run, json.loads(Path(args.qrels).read_text())).items():
            print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
