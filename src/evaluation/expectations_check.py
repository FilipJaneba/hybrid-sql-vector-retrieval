"""Verdicts on the expectations written before the main run (queries/expectations.md, E1–E5).

Each verdict follows the rule stated under the expectation in queries/expectations.md (frozen with the
tag `queries-frozen`); this script only applies those rules to the main result (P@10, WANDS Exact,
D-016). It is written after the run, so it adds no rule of its own; where the frozen text leaves a
detail open, the reading used is stated in `reading` in the output.

Usage (after src.evaluation.run and src.evaluation.significance):
    python -m src.evaluation.expectations_check results/<run_id>
Output: results/<run_id>/expectations.json and a table on stdout.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.embeddings.embed import git_commit
from src.evaluation.significance import describe, per_query

VECTORS = "prefilter"   # "vektory" in expectations.md (pre-filtering; equals post-filtering without a predicate)
MATERIAL = 0.10         # E4: an interval lying entirely outside ±0.10


def brand_means(metrics: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Per-query P@10 in the semantic condition (no predicate) of the queries with a brand or product name."""
    table = per_query(metrics, ["semantic"], "p10")
    brand = metrics.loc[metrics["named_entity"] == "yes", "query_id"].unique().tolist()
    return table.loc[table.index.isin(brand)], sorted(brand)


def e1(brands: pd.DataFrame) -> dict:
    stats = describe((brands["keyword"] - brands[VECTORS]).to_numpy())
    if stats["mean_diff"] > 0 and stats["ci_high"] >= 0:
        verdict = "potvrzeno"
    elif stats["mean_diff"] < 0 and stats["ci_low"] <= 0:
        verdict = "vyvráceno"
    else:
        verdict = "nerozhodnuto"
    return {"pair": f"keyword − {VECTORS}", **stats, "verdict": verdict}


def tested(significance: pd.DataFrame, query_type: str, a: str, b: str) -> pd.Series:
    rows = significance[(significance["query_type"] == query_type) & (significance["approach_a"] == a)
                        & (significance["approach_b"] == b)]
    return rows.iloc[0]


def e2(significance: pd.DataFrame) -> dict:
    row = tested(significance, "semantic", "keyword", VECTORS)
    indicated = row["label"].startswith("indicated")
    if indicated and row["mean_diff"] < 0:
        verdict = "potvrzeno"       # keyword − vectors < 0: vectors better
    elif indicated and row["mean_diff"] > 0:
        verdict = "vyvráceno"
    else:
        verdict = "nerozhodnuto"
    return {"pair": f"keyword − {VECTORS}", "mean_diff": row["mean_diff"], "ci_low": row["ci_low"],
            "ci_high": row["ci_high"], "p_holm": row["p_holm"], "label": row["label"], "verdict": verdict}


def e3a(significance: pd.DataFrame) -> dict:
    pairs = []
    for a in ("keyword", VECTORS):
        row = tested(significance, "semantic", a, "rrf")
        rrf_loses = row["label"].startswith("indicated") and row["mean_diff"] > 0   # a − rrf > 0
        pairs.append({"pair": f"{a} − rrf", "mean_diff": row["mean_diff"], "p_holm": row["p_holm"],
                      "label": row["label"], "rrf_loses": bool(rrf_loses)})
    return {"pairs": pairs, "verdict": "vyvráceno" if any(p["rrf_loses"] for p in pairs) else "potvrzeno"}


def e3b(brands: pd.DataFrame) -> dict:
    means = brands[["keyword", VECTORS, "rrf"]].mean()
    holds = means[VECTORS] < means["rrf"] < means["keyword"]
    return {"means": means.to_dict(), "verdict": "potvrzeno" if holds else "vyvráceno"}


def e4(significance: pd.DataFrame) -> dict:
    rows = significance[significance["query_type"] == "structured"]
    outside = rows[(rows["ci_low"] >= MATERIAL) | (rows["ci_high"] <= -MATERIAL)]
    pairs = [{"pair": f"{r.approach_a} − {r.approach_b}", "mean_diff": r.mean_diff, "ci_low": r.ci_low,
              "ci_high": r.ci_high} for r in rows.itertuples()]
    return {"pairs": pairs, "pairs_entirely_outside": len(outside),
            "verdict": "vyvráceno" if len(outside) else "potvrzeno"}


def e5(metrics: pd.DataFrame, significance: pd.DataFrame) -> dict:
    mixed = per_query(metrics, ["mixed_mild", "mixed_selective"], "p10")
    semantic = per_query(metrics, ["semantic"], "p10").loc[mixed.index]   # the same 131 queries
    pairs, flipped_indicated = [], False
    for row in significance[significance["query_type"] == "mixed"].itertuples():
        a, b = row.approach_a, row.approach_b
        d_sem = float((semantic[a] - semantic[b]).mean())
        d_mix = float((mixed[a] - mixed[b]).mean())
        flipped = d_sem * d_mix < 0
        flipped_indicated |= flipped and row.label.startswith("indicated")
        pairs.append({"pair": f"{a} − {b}", "mean_diff_semantic_same_queries": d_sem,
                      "mean_diff_mixed": d_mix, "direction_flipped": bool(flipped), "label_mixed": row.label})
    mean_abs_sem = sum(abs(p["mean_diff_semantic_same_queries"]) for p in pairs) / len(pairs)
    mean_abs_mix = sum(abs(p["mean_diff_mixed"]) for p in pairs) / len(pairs)
    any_flip = any(p["direction_flipped"] for p in pairs)
    if flipped_indicated:
        verdict = "vyvráceno"
    elif not any_flip and mean_abs_mix < mean_abs_sem:
        verdict = "potvrzeno"
    else:
        verdict = "nerozhodnuto"
    return {"queries": len(mixed), "pairs": pairs, "mean_abs_diff_semantic_same_queries": mean_abs_sem,
            "mean_abs_diff_mixed": mean_abs_mix, "verdict": verdict}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    metrics = pd.read_csv(run / "metrics.csv")
    significance = pd.read_csv(run / "significance.csv")
    brands, brand_ids = brand_means(metrics)
    semantic = per_query(metrics, ["semantic"], "p10")
    others = semantic.loc[~semantic.index.isin(brand_ids)]
    context = {"queries": len(others), "pair": f"keyword − {VECTORS}",
               **describe((others["keyword"] - others[VECTORS]).to_numpy()),
               "note": "context for E1, not a rule of expectations.md: the same difference on the other semantic queries"}
    out = {
        "source": "queries/expectations.md (frozen)", "metric": "p10, WANDS Exact (main result, D-016)",
        "brand_queries": len(brand_ids),
        "reading": {
            "E1": "per-query differences in the semantic condition, 95 % t-interval as in significance.py",
            "E2_E3a": "labels and directions from significance.csv (Holm, D-026 v2)",
            "E5": ("all 5 tested mixed pairs; semantic values of the same 131 queries (post-filter = pre-filter "
                   "without a predicate); mean |ΔP@10| = mean over the pairs of |mean difference|; a flip "
                   "counts against E5 when the pair is labelled 'indicated' in the mixed test"),
        },
        "E1": e1(brands), "E1_context_other_semantic": context, "E2": e2(significance), "E3a": e3a(significance), "E3b": e3b(brands),
        "E4": e4(significance), "E5": e5(metrics, significance), "git_commit": git_commit(),
    }
    (run / "expectations.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float) + "\n")
    for key in ("E1", "E2", "E3a", "E3b", "E4", "E5"):
        print(f"{key:4} {out[key]['verdict']}")
    print(json.dumps({k: out[k] for k in ("E1", "E3b", "E5")}, indent=2, ensure_ascii=False, default=float))
    print(f"output → {run / 'expectations.json'}")


if __name__ == "__main__":
    main()
