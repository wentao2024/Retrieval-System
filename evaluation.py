"""Metrics for retrieved passages and generated answers."""
import math
import re
import string
from collections import Counter


# normalize_answer and has_answer are adapted from https://github.com/AI21Labs/in-context-ralm/
def normalize_answer(text):
    """Lowercase, then remove punctuation, articles and extra whitespace."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _gold(answers):
    # KILT stores an empty answer for outputs that only give a provenance, and every NQ validation
    # question has one. Without this filter an empty prediction counts as an exact match.
    return [a for a in map(normalize_answer, answers) if a]


def exact_match(prediction, answers):
    return normalize_answer(prediction) in _gold(answers)


def f1_score(prediction, answers):
    """Token F1 against the best matching gold answer."""
    return max((_token_f1(normalize_answer(prediction), a) for a in _gold(answers)), default=0.0)


def _token_f1(prediction, answer):
    prediction, answer = prediction.split(), answer.split()
    same = sum((Counter(prediction) & Counter(answer)).values())
    return 2 * same / (len(prediction) + len(answer))


def has_answer(text, answers):
    """True if the text contains a gold answer as whole words."""
    text = f" {normalize_answer(text)} "
    return any(f" {a} " in text for a in _gold(answers))


def wilson_interval(correct, total, z=1.96):
    """95% confidence interval for a proportion."""
    p = correct / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def evaluate_retrieval(run, qrels):
    """Average MAP and precision at 3, 5 and 10 over the queries in both run and qrels."""
    import pytrec_eval

    results = pytrec_eval.RelevanceEvaluator(qrels, {"map", "P_3", "P_5", "P_10"}).evaluate(run)
    return {m: sum(r[m] for r in results.values()) / len(results) for m in ("map", "P_3", "P_5", "P_10")}
