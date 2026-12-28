"""Study how the passages in the prompt affect answer quality."""
import argparse
import json
import random
from pathlib import Path

from evaluation import has_answer
from llm_answer_generation import (
    AnswerGenerator, add_common_arguments, evaluate, format_result, load_examples,
)


def score_impact(generator, examples, top_n=10):
    """Show or hide the BM25 scores in the prompt."""
    return {
        name: evaluate(generator, examples, lambda ex: ex["ctxs"][:top_n], with_scores)
        for name, with_scores in (("without scores", False), ("with scores", True))
    }


def rank_impact(generator, examples, max_rank=10):
    """Give the model only the passage at one rank."""
    return {
        rank: evaluate(generator, examples, lambda ex: ex["ctxs"][rank - 1:rank])
        for rank in range(1, max_rank + 1)
    }


def noise_impact(generator, examples, noise_levels=(0, 1, 3, 5, 9), seed=0):
    """
    Give the model one passage that contains a gold answer, plus passages that do not.
    Only questions with enough of both are used, so every noise level has the same questions.
    """
    rng = random.Random(seed)
    usable, relevant, noise = [], {}, {}
    for ex in examples:
        hits = [has_answer(p["text"], ex["answers"]) for p in ex["ctxs"]]
        misses = [p for p, hit in zip(ex["ctxs"], hits) if not hit]
        if any(hits) and len(misses) >= max(noise_levels):
            usable.append(ex)
            relevant[ex["id"]] = ex["ctxs"][hits.index(True)]
            noise[ex["id"]] = rng.sample(misses, max(noise_levels))
    if not usable:
        return {}

    def select(level):
        def passages(ex):
            # Fit before shuffling: fit() drops from the end, which must not be the relevant passage
            chosen = generator.fit(ex["input"], [relevant[ex["id"]], *noise[ex["id"]][:level]])
            rng.shuffle(chosen)
            return chosen
        return passages

    return {level: evaluate(generator, usable, select(level)) for level in noise_levels}


def diversity_impact(generator, examples, top_ns=(3, 5, 10)):
    """Compare answer quality with the share of distinct words in the passages."""
    results = {}
    for k in top_ns:
        ratios = []
        for ex in examples:
            words = " ".join(p["text"] for p in generator.fit(ex["input"], ex["ctxs"][:k])).split()
            ratios.append(len(set(words)) / len(words) if words else 0.0)
        results[k] = evaluate(generator, examples, lambda ex: ex["ctxs"][:k])
        results[k]["diversity"] = sum(ratios) / len(ratios)
    return results


def plot(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {
        "scores": "BM25 scores in the prompt",
        "rank": "Rank of the single passage",
        "noise": "Noise passages added to one relevant passage",
        "diversity": "Passages in the prompt",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (name, title) in zip(axes.flat, titles.items()):
        labels, rows = [str(k) for k in results[name]], list(results[name].values())
        em = [r["em"] for r in rows]
        errors = [[r["em"] - r["em_ci95"][0] for r in rows], [r["em_ci95"][1] - r["em"] for r in rows]]
        ax.errorbar(labels, em, yerr=errors, marker="o", capsize=3, label="EM (95% CI)")
        ax.plot(labels, [r["f1"] for r in rows], marker="s", label="F1")
        ax.set(title=title, ylabel="%")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()

    examples = load_examples(args.data, args.max_samples, args.seed)
    generator = AnswerGenerator.from_pretrained(args.model)
    results = {
        "scores": score_impact(generator, examples),
        "rank": rank_impact(generator, examples),
        "noise": noise_impact(generator, examples, seed=args.seed),
        "diversity": diversity_impact(generator, examples),
    }
    for name, rows in results.items():
        print(f"\n{name}")
        for setting, result in rows.items():
            extra = f"  diversity {result['diversity']:.2f}" if "diversity" in result else ""
            print(f"  {str(setting):<15} {format_result(result)}{extra}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(json.dumps(results, indent=2))
    plot(results, output_dir / "analysis.png")


if __name__ == "__main__":
    main()
