"""Comparison of the approaches on P@10 by query type: paired randomization tests with Holm (D-026 v2).

Unit = one test query, primary metric = P@10 with relevance = exact (D-016, D-025).

Tested query types, together ONE Holm family of 8 tests (alpha = 0.05):
- semantic (226 queries, condition `semantic`, no predicate): 3 pairs. Without a predicate the pre-filter
  and the post-filter return exactly the same list, so `prefilter` stands for both (checked below).
- mixed (131 queries): 5 pairs. A query's value is its P@10 averaged over `mixed_mild` and
  `mixed_selective`, so every query counts once. The pair prefilter–postfilter is NOT tested: under exact
  search the post-filter list is always the beginning of the pre-filter list (checked below), so the
  post-filter can never be better and the direction of the difference is known in advance.
Described only (no test): structured (47 queries), and the prefilter–postfilter shortfall (shortfall.csv).

For each pair (A, B):
- mean difference P@10(A) − P@10(B) with a 95 % t-interval (not adjusted for multiplicity), the
  standardized effect (mean / standard deviation of the per-query differences), wins / ties / losses;
- tested pairs only: two-sided paired sign-flip randomization test. If A and B were equally good, every
  per-query difference could just as well have the opposite sign (Smucker et al., 2007). The signs are
  flipped at random PERMUTATIONS times; p = (1 + count) / (1 + PERMUTATIONS), where count is the number of
  permutations whose mean difference is at least as far from zero as the observed one (Phipson & Smyth,
  2010). The 8 p-values are adjusted with Holm (1979).
- a label fixed before the results (D-026 v2): only Holm decides whether a difference is "indicated";
  the interval describes its size against the bands 0.05 / 0.10 (own convention).

The same comparison is repeated, outside the Holm family, on
- P@10 upper: every unjudged product counted as relevant (D-028), and
- P@10 completed: WANDS labels plus Filip's blind labels of the unjudged products (D-028 v2), if
  judgments.csv exists in the run folder and all holes were judged;
- P@10 tie-aware: products with exactly the same score are ordered by product_id in the SQL, which has
  nothing to do with relevance. The tie-aware P@10 is the expected P@10 if the products of a tied group
  that crosses rank 10 were in random order (a group at ranks 9–12 with 2 relevant: 2 · 2/4 = 1 hit).
and, on P@10, without the second members of the near-duplicate queries in queries/duplicates.csv
(same English lexeme set, so keyword search returns the same list; the query with the higher id is the
second member). A decision counts as unchanged only if it is the same AND, when indicated, in the same
direction.

Usage (after an evaluation run):
    python -m src.evaluation.significance results/<run_id>
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.db import ROOT
from src.embeddings.embed import git_commit

METRIC = "p10"            # primary metric (D-025)
RELEVANCE = "exact"       # primary relevance level (D-016)
PERMUTATIONS = 100_000
SEED = 20261102
ALPHA = 0.05              # family-wise error rate over the 8 tests (Holm)
CONFIDENCE = 0.95         # t-intervals, not adjusted for multiplicity
NEGLIGIBLE = 0.05         # |ΔP@10| bands: own convention (D-026 v2)
MATERIAL = 0.10
KS = (5, 10, 20)
TOP = 10                  # P@10

# all pairs except prefilter–postfilter, whose direction is known in advance (D-026 v2)
PAIRS_WITH_PREDICATE = [("keyword", "prefilter"), ("keyword", "postfilter"), ("keyword", "rrf"),
                        ("prefilter", "rrf"), ("postfilter", "rrf")]
# query type: (conditions averaged per query, pairs). Without a predicate postfilter = prefilter.
TESTED = {
    "semantic": (["semantic"], [("keyword", "prefilter"), ("keyword", "rrf"), ("prefilter", "rrf")]),
    "mixed": (["mixed_mild", "mixed_selective"], PAIRS_WITH_PREDICATE),
}
DESCRIBED = {"structured": (["structured"], PAIRS_WITH_PREDICATE)}


def check_vector_lists(results: pd.DataFrame) -> None:
    """Stop unless post-filter = pre-filter without a predicate, and post-filter = start of pre-filter with one."""
    rows = results[results["approach"].isin(["prefilter", "postfilter"])].sort_values("rank")
    lists = rows.groupby(["query_id", "condition", "approach"])["product_id"].apply(list).to_dict()
    for (qid, condition) in {(q, c) for q, c, _ in lists}:
        pre, post = lists.get((qid, condition, "prefilter"), []), lists.get((qid, condition, "postfilter"), [])
        expected = pre if condition == "semantic" else pre[:len(post)]
        if post != expected:
            raise SystemExit(f"query {qid} {condition}: post-filter list is not the "
                             f"{'same as' if condition == 'semantic' else 'beginning of'} the pre-filter list")


def per_query(metrics: pd.DataFrame, conditions: list[str], column: str) -> pd.DataFrame:
    """One row per query, one column per approach: `column` averaged over the query's `conditions`.

    Stops if a query lacks a row for an approach or a condition, or a value is missing: a missing value
    would otherwise give the smallest possible p-value without any warning. Values are rounded to 10
    decimals so that equal averages are equal floats (0.1 + 0.2 is not exactly 0.3).
    """
    rows = metrics[(metrics["relevance"] == RELEVANCE) & metrics["condition"].isin(conditions)]
    counts = rows.groupby(["query_id", "approach"]).size().unstack("approach")
    if counts.isna().any().any() or (counts != len(conditions)).any().any() or rows[column].isna().any():
        raise SystemExit(f"{column} {conditions}: some query lacks a row for an approach or a condition")
    return rows.groupby(["query_id", "approach"])[column].mean().unstack("approach").round(10)


def randomization_test(diff: np.ndarray, signs: np.ndarray) -> float:
    """Two-sided p-value of the mean of `diff`; `signs` holds one row of random ±1 per permutation."""
    observed = abs(diff.mean())
    permuted = np.abs(signs @ diff) / len(diff)    # row i: mean of the differences with the signs of permutation i
    count = np.sum(permuted >= observed - 1e-12)   # the same mean computed two ways can differ in the last digit
    return (1 + count) / (1 + len(signs))


def holm(p_values: list[float]) -> list[float]:
    """Holm (1979) adjusted p-values: the i-th smallest p (i = 1 … m) times (m − i + 1), kept monotone, at most 1."""
    m = len(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for i, index in enumerate(np.argsort(p_values), start=1):
        running = max(running, (m - i + 1) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def describe(diff: np.ndarray) -> dict:
    """Mean difference, t-interval, standardized effect and wins / ties / losses of per-query differences."""
    n, mean = len(diff), diff.mean()
    sd = diff.std(ddof=1) if n > 1 else 0.0
    half = stats.t.ppf(0.5 + CONFIDENCE / 2, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return {"queries": n, "mean_diff": mean, "ci_low": mean - half, "ci_high": mean + half,
            "effect": mean / sd if sd > 0 else float("nan"),
            "wins": int(np.sum(diff > 0)), "ties": int(np.sum(diff == 0)), "losses": int(np.sum(diff < 0))}


def label(low: float, high: float, indicated: bool | None) -> str:
    """Wording rule fixed before the results (D-026 v2); `indicated` is None for described-only pairs."""
    if indicated is None:
        return "described only"
    inside = -NEGLIGIBLE < low and high < NEGLIGIBLE
    if not indicated:
        return "comparable (negligible)" if inside else "undecided"
    if low >= MATERIAL or high <= -MATERIAL:
        return "indicated, material"
    if low >= NEGLIGIBLE or high <= -NEGLIGIBLE:
        return "indicated, at least noticeable"
    return "indicated, negligible" if inside else "indicated, size uncertain"


def draw_signs(metrics: pd.DataFrame) -> dict[str, np.ndarray]:
    """One sign matrix per tested query type, shared by its pairs. Drawn in the order semantic, mixed:
    changing the order (or the seed) changes the p-values in the last digits."""
    rng = np.random.default_rng(SEED)
    signs = {}
    for query_type, (conditions, _) in TESTED.items():
        queries = len(per_query(metrics, conditions, METRIC))
        signs[query_type] = rng.choice([-1.0, 1.0], size=(PERMUTATIONS, queries))
    return signs


def compare(metrics: pd.DataFrame, column: str, signs: dict[str, np.ndarray]) -> pd.DataFrame:
    """All tested and described pairs for one metric column (`p10`, `p10_upper` or `p10_completed`)."""
    rows = []
    for query_type, (conditions, pairs) in {**TESTED, **DESCRIBED}.items():
        values = per_query(metrics, conditions, column)
        for a, b in pairs:
            diff = (values[a] - values[b]).to_numpy()
            row = {"query_type": query_type, "approach_a": a, "approach_b": b,
                   "mean_a": values[a].mean(), "mean_b": values[b].mean(), **describe(diff)}
            row["p"] = randomization_test(diff, signs[query_type]) if query_type in TESTED else float("nan")
            rows.append(row)
    table = pd.DataFrame(rows)
    tested = table["query_type"].isin(list(TESTED))
    table["p_holm"] = float("nan")
    table.loc[tested, "p_holm"] = holm(table.loc[tested, "p"].tolist())
    table["indicated"] = [bool(p < ALPHA) if t else None for p, t in zip(table["p_holm"], tested)]
    table["label"] = [label(lo, hi, ind) for lo, hi, ind in zip(table["ci_low"], table["ci_high"], table["indicated"])]
    return table


def same_decision(main: pd.DataFrame, other: pd.DataFrame) -> pd.Series:
    """Tested rows: same Holm decision and, if indicated, the same direction of the difference."""
    tested = main["indicated"].notna()
    same = main.loc[tested, "indicated"] == other.loc[tested, "indicated"]
    direction = np.sign(main.loc[tested, "mean_diff"]) == np.sign(other.loc[tested, "mean_diff"])
    return same & (~main.loc[tested, "indicated"].astype(bool) | direction)


def completed_p10(metrics: pd.DataFrame, results: pd.DataFrame, judgments: pd.DataFrame) -> pd.Series:
    """P@10 with WANDS Exact plus the unjudged products Filip judged Exact (relevance = exact rows only)."""
    exact = {(int(q), int(p)) for q, p, l in zip(judgments["query_id"], judgments["product_id"],
                                                 judgments["label"]) if l == "Exact"}
    top = results[results["rank"] <= TOP]
    holes = {(int(q), int(p)) for q, p in zip(top.loc[top["label"] == "unjudged", "query_id"],
                                              top.loc[top["label"] == "unjudged", "product_id"])}
    judged = set(zip(judgments["query_id"].astype(int), judgments["product_id"].astype(int)))
    if holes - judged:
        raise SystemExit(f"{len(holes - judged)} unjudged products in a top 10 have no judgment in judgments.csv")
    hits = top.assign(hit=[l == "Exact" or (l == "unjudged" and (int(q), int(p)) in exact)
                           for q, p, l in zip(top["query_id"], top["product_id"], top["label"])])
    hits = hits.groupby(["query_id", "condition", "approach"])["hit"].sum() / TOP
    keys = list(zip(metrics["query_id"], metrics["condition"], metrics["approach"]))
    values = pd.Series([hits.get(k, 0.0) for k in keys], index=metrics.index)
    return values.where(metrics["relevance"] == RELEVANCE)


def tie_aware_hits(scores: list[float], relevant: list[bool], top: int = TOP) -> float:
    """Expected number of relevant products in the top `top` if tied scores were in random order."""
    hits, position = 0.0, 0
    for _, group in itertools.groupby(zip(scores, relevant), key=lambda x: round(x[0], 12)):
        group = list(group)
        start, size, rel = position + 1, len(group), sum(r for _, r in group)
        if start > top:
            break
        hits += rel if position + size <= top else (top - start + 1) * rel / size
        position += size
    return hits


def tie_aware_p10(metrics: pd.DataFrame, results: pd.DataFrame, depth: int) -> tuple[pd.Series, dict]:
    """Tie-aware P@10 (WANDS Exact) for every relevance = exact row, and how often it differs from P@10.
    A tied group that reaches the last stored position (`depth`) may continue beyond it: counted as
    incomplete (the estimate then uses the stored part only)."""
    values, incomplete = {}, 0
    for key, rows in results.sort_values("rank").groupby(["query_id", "condition", "approach"]):
        scores, relevant = rows["score"].tolist(), (rows["label"] == "Exact").tolist()
        values[key] = tie_aware_hits(scores, relevant) / TOP
        if len(scores) >= depth and len(scores) > TOP:
            last = round(scores[-1], 12)
            tied_tail = [i for i, x in enumerate(scores) if round(x, 12) == last]
            incomplete += tied_tail[0] < TOP
    keys = list(zip(metrics["query_id"], metrics["condition"], metrics["approach"]))
    series = pd.Series([values.get(k, 0.0) for k in keys], index=metrics.index).where(metrics["relevance"] == RELEVANCE)
    exact = metrics["relevance"] == RELEVANCE
    delta = (series[exact] - metrics.loc[exact, METRIC]).abs()
    summary = {"lists": int(exact.sum()), "lists_changed": int((delta > 1e-9).sum()),
               "mean_abs_change": float(delta.mean()), "max_abs_change": float(delta.max()),
               "groups_beyond_stored_depth": int(incomplete)}
    return series, summary


def shortfall(metrics: pd.DataFrame) -> pd.DataFrame:
    """Prefilter − postfilter, described per condition and K: how often and by how much the post-filter
    returns fewer products than the pre-filter (fewer than K of its N candidates pass the predicate)."""
    rows = []
    exact = metrics[metrics["relevance"] == RELEVANCE]
    for condition in ["mixed_mild", "mixed_selective", "structured"]:
        pre = exact[(exact["condition"] == condition) & (exact["approach"] == "prefilter")].set_index("query_id")
        post = exact[(exact["condition"] == condition) & (exact["approach"] == "postfilter")].set_index("query_id")
        post = post.loc[pre.index]
        for k in KS:
            short = post["returned"] < np.minimum(k, pre["returned"])   # returned at most 20 (= max K)
            rows.append({"condition": condition, "k": k, "queries": len(pre), "share_short": short.mean(),
                         "mean_dp": (pre[f"p{k}"] - post[f"p{k}"]).mean(),
                         "mean_dr": (pre[f"r{k}"] - post[f"r{k}"]).mean()})
    return pd.DataFrame(rows)


def main() -> None:
    run = Path(sys.argv[1])
    results = pd.read_csv(run / "results.csv")
    check_vector_lists(results)
    metrics = pd.read_csv(run / "metrics.csv")
    metrics["p10_upper"] = metrics["p10"] + metrics["unjudged10"]   # as in unjudged.py (D-028)

    views = {"upper": "p10_upper"}
    facts = json.loads((run / "unjudged.json").read_text()) if (run / "unjudged.json").exists() else {}
    if (run / "judgments.csv").exists() and facts.get("mode") == "all":
        metrics["p10_completed"] = completed_p10(metrics, results, pd.read_csv(run / "judgments.csv"))
        views["completed"] = "p10_completed"
        completed_view = "WANDS + Filip's judgments of all holes"
    elif facts.get("mode") == "all" and facts.get("holes_total") == 0:
        metrics["p10_completed"] = metrics["p10"]          # no holes: the completed view equals the main one
        views["completed"] = "p10_completed"
        completed_view = "equals the main view (no holes)"
    elif facts.get("mode") == "sample":
        completed_view = "none: fallback sample (D-028 v2); C5 uses the main result, corrected.csv is descriptive"
    elif facts:
        # judgments.csv exists only after --apply accepted a complete sheet, so here holes were left unjudged
        completed_view = (f"missing: {facts.get('holes_total')} holes not judged; by D-028 v2 an unfinished "
                          f"sheet means C5 uses the main result only")
    else:
        completed_view = "unknown: unjudged.json missing (run python -m src.evaluation.unjudged first)"
    if "completed" not in views:
        print(f"warning: completed view {completed_view}")

    depth = json.loads((run / "manifest.json").read_text()).get("stored_depth", 20) if (run / "manifest.json").exists() else 20
    metrics["p10_tieaware"], tie_summary = tie_aware_p10(metrics, results, depth)
    views["tieaware"] = "p10_tieaware"

    signs = draw_signs(metrics)
    table = compare(metrics, METRIC, signs)
    unchanged = {}
    others = {view: compare(metrics, column, signs) for view, column in views.items()}
    duplicates = pd.read_csv(ROOT / "queries" / "duplicates.csv")["query_id"]
    if metrics["query_id"].isin(duplicates).any():
        reduced = metrics[~metrics["query_id"].isin(duplicates)]
        others["nodup"] = compare(reduced, METRIC, draw_signs(reduced))
    for view, other in others.items():
        for col in ["mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "p_holm", "indicated", "label"]:
            table[f"{col}_{view}"] = other[col]
        same = same_decision(table, other)
        table.loc[same.index, f"same_{view}"] = same
        unchanged[view] = {"same": int(same.sum()), "different": int((~same).sum())}

    table.to_csv(run / "significance.csv", index=False)
    shortfall(metrics).to_csv(run / "shortfall.csv", index=False)
    (run / "significance.json").write_text(json.dumps({
        "decision": "D-026 v2", "metric": METRIC, "relevance": RELEVANCE, "unit": "query",
        "tested_types": {t: {"conditions": c, "pairs": p, "queries": len(per_query(metrics, c, METRIC))}
                         for t, (c, p) in TESTED.items()},
        "described_types": {t: {"conditions": c, "pairs": p} for t, (c, p) in DESCRIBED.items()},
        "holm_family": int(table["indicated"].notna().sum()), "correction": "Holm", "alpha_fwer": ALPHA,
        "permutations": PERMUTATIONS, "seed": SEED, "confidence": CONFIDENCE,
        "bands": {"negligible": NEGLIGIBLE, "material": MATERIAL},
        "completed_view": completed_view,
        "decisions_unchanged": unchanged, "tie_aware": tie_summary, "git_commit": git_commit(),
    }, indent=2) + "\n")

    shown = ["query_type", "approach_a", "approach_b", "queries", "mean_diff", "ci_low", "ci_high", "effect",
             "wins", "ties", "losses", "p", "p_holm", "label"] + [f"label_{v}" for v in views]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table[shown].to_string(index=False, float_format="{:.4f}".format))
    print(f"tie-aware: P@10 changes in {tie_summary['lists_changed']} of {tie_summary['lists']} lists, "
          f"mean |Δ| {tie_summary['mean_abs_change']:.4f}, "
          f"tied groups beyond the stored depth {tie_summary['groups_beyond_stored_depth']}")
    for view, counts in unchanged.items():
        print(f"{view}: {counts['same']} of {counts['same'] + counts['different']} test decisions unchanged")
    print(f"output → {run / 'significance.csv'}, {run / 'shortfall.csv'}")


if __name__ == "__main__":
    main()
