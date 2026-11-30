"""Exploratory analysis (D-032, after the freeze): how much the RRF result depends on k and on the fusion depth.

Not a tuning step: k = 60 and depth = 100 stay the frozen settings (D-025, Cormack et al., 2009); nothing is
chosen from this table. It answers the likely question "why k = 60, and would another k change the picture?".

How: RRF fuses the keyword list and the pre-filter (vector) list, both with the predicate applied (D-023).
Both lists are stored in results/<run>/results.csv (top 100 each, deterministic order: score, then product_id),
so RRF can be recomputed offline for any k and any depth ≤ 100, exactly as approaches.RRF does it: score =
Σ 1/(k + rank), products found by one list only get one term, ties broken by product_id. Each term is computed
as PostgreSQL computes `1.0 / (k + rank)` in numeric arithmetic: rounded half up to 20 decimal places (for
divisors below 10 000 PostgreSQL's division keeps 20 decimals), and the terms are then added exactly. This
matters for exact ties such as 1/67 (rank 7 in one list) against 1/134 + 1/134 (rank 74 in both): rounded
separately, they differ in the last digit, so PostgreSQL orders them by score, not by product_id. Check first: k = 60, depth = 100 must give the stored RRF
lists of the main run for every query × condition (the script stops otherwise).

Metrics as in the main run: P@K divides by K; R@K uses the number of relevant products from metrics.csv
(WANDS Exact; mixed conditions: Exact ∩ predicate, D-016); unjudged products count as not relevant.

Usage:  python -m src.evaluation.rrf_sensitivity results/<run_id>
Output: results/<run_id>/rrf_sensitivity.csv (per query × condition × k × depth), rrf_sensitivity_summary.csv,
        rrf_sensitivity.md, rrf_sensitivity.json
"""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from src.embeddings.embed import git_commit
from src.evaluation.metrics import precision_at_k, recall_at_k

KS = (5, 10, 20)
RRF_KS = (1, 10, 30, 60, 100, 200)       # 60 = frozen setting
DEPTHS = (20, 50, 100)                   # 100 = frozen setting (the stored lists hold 100)
FROZEN = (60, 100)
STEP = Decimal("1e-20")                  # PostgreSQL: 1.0 / n has 20 decimal places for n < 10 000


def fuse(keyword: list[int], vector: list[int], k: int, depth: int, limit: int = 100) -> list[int]:
    """RRF of the first `depth` products of two rankings, as approaches.RRF (ties → lower product_id)."""
    score = {}
    for ranking in (keyword[:depth], vector[:depth]):
        for rank, pid in enumerate(ranking, 1):
            term = (Decimal(1) / Decimal(k + rank)).quantize(STEP, rounding=ROUND_HALF_UP)   # as PostgreSQL numeric
            score[pid] = score.get(pid, Decimal(0)) + term
    return [pid for pid, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))][:limit]


def lists(results: pd.DataFrame) -> dict:
    """(query_id, condition, approach) → product ids in rank order."""
    out = {}
    for key, group in results.groupby(["query_id", "condition", "approach"], sort=False):
        out[key] = group.sort_values("rank")["product_id"].tolist()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    commit = git_commit()                 # before the outputs (tracked files) are rewritten
    results = pd.read_csv(run / "results.csv")
    metrics = pd.read_csv(run / "metrics.csv")
    ranked = lists(results)
    exact = {(r.query_id, r.condition, r.product_id) for r in results.itertuples() if r.label == "Exact"}
    relevant_n = metrics[(metrics["approach"] == "rrf") & (metrics["relevance"] == "exact")].set_index(
        ["query_id", "condition"])["relevant"]

    pairs = sorted({(q, c) for q, c, _ in ranked})
    mismatches = [(q, c) for q, c in pairs
                  if fuse(ranked[(q, c, "keyword")] if (q, c, "keyword") in ranked else [],
                          ranked.get((q, c, "prefilter"), []), *FROZEN) != ranked.get((q, c, "rrf"), [])]
    if mismatches:
        raise SystemExit(f"k = 60, depth = 100 does not reproduce the stored RRF lists for {len(mismatches)} of "
                         f"{len(pairs)} query × condition pairs, e.g. {mismatches[:3]}; stop")

    rows = []
    for q, c in pairs:
        keyword, vector = ranked.get((q, c, "keyword"), []), ranked.get((q, c, "prefilter"), [])
        rel = {pid for (qq, cc, pid) in exact if qq == q and cc == c}
        n_rel = int(relevant_n.loc[(q, c)])
        for k in RRF_KS:
            for depth in DEPTHS:
                fused = fuse(keyword, vector, k, depth)
                row = {"query_id": q, "condition": c, "rrf_k": k, "depth": depth}
                for kk in KS:
                    row[f"p{kk}"] = precision_at_k(fused, rel, kk)
                    # R@K: numerator from the list, denominator = all relevant products (as in the main run)
                    row[f"r{kk}"] = len(set(fused[:kk]) & rel) / n_rel
                rows.append(row)
    table = pd.DataFrame(rows)
    summary = (table.groupby(["condition", "rrf_k", "depth"])[[f"{m}{k}" for m in "pr" for k in KS]]
               .mean().reset_index())
    base = summary[(summary["rrf_k"] == FROZEN[0]) & (summary["depth"] == FROZEN[1])].set_index("condition")
    summary["delta_p10_vs_frozen"] = summary.apply(lambda r: r["p10"] - base.loc[r["condition"], "p10"], axis=1)
    table.to_csv(run / "rrf_sensitivity.csv", index=False)
    summary.to_csv(run / "rrf_sensitivity_summary.csv", index=False)

    lines = ["# RRF sensitivity to k and depth (exploratory, D-032; nothing is chosen from it)", "",
             "Generated by `python -m src.evaluation.rrf_sensitivity`; mean P@10, WANDS Exact, unjudged = not "
             f"relevant; frozen setting k = 60, depth = 100. Reproduction check passed for {len(pairs)} query × "
             "condition pairs.", ""]
    for condition, group in summary.groupby("condition", sort=False):
        pivot = group.pivot(index="rrf_k", columns="depth", values="p10")
        lines += [f"## {condition}", "", "| k \\ depth | " + " | ".join(str(d) for d in pivot.columns) + " |",
                  "|---:|" + "---:|" * len(pivot.columns)]
        lines += [f"| {k} | " + " | ".join(f"{v:.3f}" for v in pivot.loc[k]) + " |" for k in pivot.index]
        lines.append("")
    (run / "rrf_sensitivity.md").write_text("\n".join(lines))
    (run / "rrf_sensitivity.json").write_text(json.dumps({
        "decision": "D-032 (exploratory, after the freeze)", "script": "src/evaluation/rrf_sensitivity.py",
        "rrf_k": RRF_KS, "depth": DEPTHS, "frozen": {"rrf_k": FROZEN[0], "depth": FROZEN[1]},
        "reproduction_check": f"k = 60, depth = 100 equals the stored RRF lists for all {len(pairs)} pairs (passed)",
        "main_run": run.name, "git_commit": commit}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
