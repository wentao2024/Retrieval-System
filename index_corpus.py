"""Convert the KILT Wikipedia passages from TSV to JSONL and index them with Pyserini."""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

CORPUS_SIZE = 35_678_076  # passages in psgs_w100.tsv


def convert(tsv_file, output_dir, passages_per_file=1_000_000):
    """Write one JSONL file per million passages. Returns the number of passages."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Read everything as text: pandas would otherwise turn titles such as "NA" or "Null" into NaN
    chunks = pd.read_csv(
        tsv_file, sep="\t", dtype=str, keep_default_na=False, chunksize=passages_per_file,
        usecols=["id", "text", "wikipedia_title", "wikipedia_id"],
    )
    total = 0
    for i, chunk in enumerate(chunks):
        chunk["contents"] = chunk["wikipedia_title"] + "\n" + chunk["text"]
        chunk[["id", "contents", "wikipedia_id"]].to_json(
            output_dir / f"passages_{i:03d}.jsonl", orient="records", lines=True, force_ascii=False
        )
        total += len(chunk)
        print(f"Converted {total:,} passages")
    return total


def build_index(jsonl_dir, index_dir, threads):
    subprocess.run(
        [
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection",
            "--input", str(jsonl_dir),
            "--index", str(index_dir),
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", str(threads),
            "--storePositions", "--storeDocvectors", "--storeRaw",
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", required=True, help="path to psgs_w100.tsv")
    parser.add_argument("--jsonl-dir", default="data/jsonl")
    parser.add_argument("--index", default="data/index")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    converted = convert(args.tsv, args.jsonl_dir)
    build_index(args.jsonl_dir, args.index, args.threads)

    from pyserini.search.lucene import LuceneSearcher

    indexed = LuceneSearcher(str(args.index)).num_docs
    print(f"Indexed {indexed:,} of {converted:,} converted passages (full corpus: {CORPUS_SIZE:,})")
    if indexed != converted:
        sys.exit("The index is incomplete, or the JSONL folder holds files from an earlier run.")


if __name__ == "__main__":
    main()
