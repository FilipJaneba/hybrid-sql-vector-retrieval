"""Exploratory: how much does one sampled query move the corrected P@10? (leave one query out)

Not pre-registered. Written on 8. 11. 2026 after the judging, when one query ("comfortable accent chair",
id 254) turned out to give 24 of the 48 holes the author judged Exact. The corrected P@10 of the fallback sample
(D-028 v2, `unjudged.corrected`) is descriptive anyway; this script only shows how stable it is.

For "none" (all 30 sampled queries) and for each sampled query left out in turn, the corrected P@10 is
recomputed with exactly the same function, then the differences between approaches:
- per condition (semantic, mixed_mild, mixed_selective, structured), and
- "mixed" = mean of mixed_mild and mixed_selective (as in significance.py: the same 131 queries).

Usage:  python -m src.evaluation.corrected_sensitivity results/<run_id>
Output: results/<run_id>/corrected_loo.csv (every left-out query × condition × pair) and a summary on stdout.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.embeddings.embed import git_commit
from src.evaluation.unjudged import corrected

PAIRS = [("keyword", "prefilter"), ("keyword", "rrf"), ("prefilter", "rrf")]


def differences(table: pd.DataFrame) -> list[dict]:
    """Corrected P@10 differences a − b per condition, plus the mixed mean."""
    value = table.set_index(["condition", "approach"])["p10_corrected"]
    conditions = list(table["condition"].unique()) + ["mixed"]
    rows = []
    for condition in conditions:
        for a, b in PAIRS:
            if condition == "mixed":
                da = (value[("mixed_mild", a)] + value[("mixed_selective", a)]) / 2
                db = (value[("mixed_mild", b)] + value[("mixed_selective", b)]) / 2
            else:
                da, db = value[(condition, a)], value[(condition, b)]
            rows.append({"condition": condition, "pair": f"{a} − {b}", "diff": float(da - db)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    metrics = pd.read_csv(run / "metrics.csv")
    results = pd.read_csv(run / "results.csv")
    judgments = pd.read_csv(run / "judgments.csv")
    sample = json.loads((run / "unjudged.json").read_text())["sample_query_ids"]
    rows = []
    for left_out in [None] + sample:
        kept = [q for q in sample if q != left_out]
        table = corrected(metrics, results, judgments[judgments["query_id"].isin(kept)], kept)
        rows += [{"left_out": "none" if left_out is None else left_out, **r} for r in differences(table)]
    frame = pd.DataFrame(rows)
    frame.to_csv(run / "corrected_loo.csv", index=False)
    base = frame[frame["left_out"] == "none"].set_index(["condition", "pair"])["diff"]
    loo = frame[frame["left_out"] != "none"]
    summary = loo.groupby(["condition", "pair"])["diff"].agg(["min", "max"])
    summary["all_30"] = base
    summary["min_when_left_out"] = loo.loc[loo.groupby(["condition", "pair"])["diff"].idxmin()].set_index(
        ["condition", "pair"])["left_out"]
    summary["max_when_left_out"] = loo.loc[loo.groupby(["condition", "pair"])["diff"].idxmax()].set_index(
        ["condition", "pair"])["left_out"]
    with pd.option_context("display.width", 200):
        print(summary[["all_30", "min", "min_when_left_out", "max", "max_when_left_out"]].to_string(
            float_format="{:.3f}".format))
    print(f"git {git_commit()}; output → {run / 'corrected_loo.csv'}")


if __name__ == "__main__":
    main()
