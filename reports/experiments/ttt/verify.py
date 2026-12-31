"""Recompute the IronCore TTT report from the saved per-file scores. No model required."""

import json
import math
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def check(actual, expected, label):
    if actual != expected and not (
        isinstance(actual, float) and math.isclose(actual, expected, rel_tol=1e-10)
    ):
        raise ValueError(f"{label} differs from the record ({actual} vs {expected})")


def verify(corpus, design, summary):
    rows, shared = read(corpus), read(f"{corpus}-shared")
    names = [r["file"] for r in rows]
    check(len(rows), design["files_per_corpus"], "file count")
    check(len(set(names)), len(rows), "unique files")
    check(set(shared["scores"]), set(names), "shared targets")
    check(len(shared["support"]), max(design["steps"]), "shared support size")
    check(set(shared["support"]).intersection(names), set(), "support overlap")
    check([r["control_file"] for r in rows], names[-1:] + names[:-1], "control assignment")
    for n in design["steps"]:
        key = f"median_adapt_{n}_ms"
        check(median(r[f"adapt_{n}_ms"] for r in rows), summary[key], key)

    for context in map(str, design["contexts"]):
        table = summary[context]
        scores = [
            r["scores"][context] | {"shared": shared["scores"][r["file"]][context]} for r in rows
        ]
        check(median(s["frozen_ms"] for s in scores), table["median_frozen_ms"], "scoring time")
        for arm in ("frozen", "shared", "same_1", "other_1", "same_4", "other_4"):
            stats = table[arm]
            ppl = math.exp(fmean(s[arm]["nll"] for s in scores))
            accuracy = fmean(s[arm]["correct"] for s in scores) / design["targets"]
            check(ppl, stats["ppl"], f"{arm} perplexity")
            check(accuracy, stats["top1"], f"{arm} top-1")
            controls = {"frozen": "frozen"}
            if arm.startswith("same_"):
                controls.update(other=arm.replace("same_", "other_"), shared="shared")
            for key, control in controls.items():
                wins = sum(s[arm]["nll"] < s[control]["nll"] for s in scores)
                check(wins, stats[f"wins_vs_{key}"], f"{arm} wins vs {key}")
            print(f"{corpus:4} {context:>3} {arm:7}  PPL {ppl:5.2f}  top-1 {accuracy:6.2%}")
        for ref in ("frozen", "shared"):
            gain = 1 - table["same_4"]["ppl"] / table[ref]["ppl"]
            count = sum(s["same_4"]["correct"] > s[ref]["correct"] for s in scores)
            print(
                f"  vs {ref}: PPL reduction {gain:.2%}, higher top-1 on {count}/{len(rows)} files"
            )


if __name__ == "__main__":
    design, summary = read("design"), read("summary")
    for corpus in design["corpora"]:
        verify(corpus, design, summary[corpus])
