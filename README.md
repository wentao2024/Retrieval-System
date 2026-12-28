# BM25-Enhanced Language Model for Wikipedia Question Answering

A retrieval-augmented generation (RAG) pipeline for open-domain question answering. BM25 retrieves Wikipedia passages, a language model answers with them in the prompt, and the scripts measure how the passages affect answer quality.

- **Questions:** the Natural Questions validation set from [KILT](https://huggingface.co/datasets/facebook/kilt_tasks) (2,837 questions)
- **Corpus:** 35.7 million 100-word Wikipedia passages
- **Retrieval:** BM25 with [Pyserini](https://github.com/castorini/pyserini)
- **Model:** GPT-2 by default; any Hugging Face causal language model works
- **Metrics:** MAP and precision for retrieval, Exact Match (EM) and F1 for answers

## Files

| File | Purpose |
|---|---|
| `index_corpus.py` | Convert the passages to JSONL, index them, and check that the index is complete |
| `bm25_retrieval.py` | Retrieve passages for every question and save them with their text |
| `llm_answer_generation.py` | Generate and score answers with the top-k passages |
| `evaluation.py` | EM, F1, confidence intervals, MAP and precision |
| `analysis.py` | Effect of BM25 scores, passage rank, noise and diversity |
| `cs646_fall24_hw1.py` | The original coursework notebook, kept as a record |

## Setup

Pyserini needs Java 21. The index and the passages take many gigabytes, so Colab with Google Drive or a server is a better place for them than a laptop.

```
pip install pyserini faiss-cpu transformers datasets torch pandas matplotlib pytrec_eval
```

GPT-2 and the dataset need no access token. For gated models such as Llama, set `HF_TOKEN` or run `hf auth login`. Never put a token in the code.

## Usage

```
wget https://dl.fbaipublicfiles.com/ur/wikipedia_split/psgs_w100.tsv.gz && gzip -d psgs_w100.tsv.gz

python index_corpus.py --tsv psgs_w100.tsv
python bm25_retrieval.py --qrels qrels_nq.json
python llm_answer_generation.py --top-n 0 3 5 10
python analysis.py
```

`--qrels` is optional. The relevance file is linked in section 3 of `cs646_fall24_hw1.py`.

Passages go to `data/` and scores and plots to `results/`. Every setting is evaluated on the same questions, and EM is reported with a 95% confidence interval.

The model's context limits how many passages fit. GPT-2 reads 1,024 tokens, which is usually less than 10 passages, so the lowest-ranked ones are left out. `passages in prompt` shows how many were used.

## Results

There are no valid answer-quality results yet; the scripts need to be run on the full index. Earlier numbers, such as EM rising from 2% to 6% with 10 passages, are withdrawn:

- The prompts contained no passage text, because it was saved under one field name and read under another.
- An empty prediction counted as correct, because every KILT question lists an empty answer next to the real ones.
- Each setting used a different random sample of 50 questions.
- The index held 5.7 million of the 35.7 million passages.

## Tests

```
pip install pytest
pytest
```

The tests need no Java, index, GPU or model download.
