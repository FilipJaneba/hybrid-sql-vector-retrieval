"""Additional descriptive analysis D-030: post-filtering with a candidate budget of N = 40.

Announced before the tag `queries-frozen` (D-030), computed after it, whatever the outcome. Outside the
Holm family and outside the C5 decisions; in the thesis "doplňková analýza ohlášená před během".

Why N = 40: with an HNSW index pgvector applies the filter after the index scan, and the default
`hnsw.ef_search` is 40 (pgvector README, filtering section; Filip reads it before citing). Approach 3 in
the main run keeps N = 100 exact candidates (D-025). This script runs the SAME SQL of approach 3
(`approaches.POSTFILTER`, exact distances) with its own `n_candidates`, for every test query under every
condition with a predicate (structured, mixed_mild, mixed_selective), with the same predicates and WANDS
labels as the main run. Unjudged products count as not relevant (main convention), no extra judging.
The frozen files are not changed: `approaches.search()` keeps N = 100.

Check first: with n_candidates = 100 the script must reproduce the post-filter metrics of the main run
exactly; it stops otherwise (so the numbers for N = 40 come from the same code path).

Reported per condition (D-030): share of conditions with fewer than K results; mean P@K and R@K;
mean ΔP@K and ΔR@K = pre-filter − post-filter, for N = 40 and N = 100, K ∈ {5, 10, 20}.

Usage (database running):  python -m src.evaluation.postfilter_budget results/<run_id>
Output: results/<run_id>/postfilter_n40.csv (per query × condition × relevance),
        postfilter_n40_summary.csv, postfilter_n40.md, postfilter_n40.json (settings, commit).
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from psycopg import sql

from src.db import connect
from src.embeddings.embed import git_commit
from src.evaluation.metrics import precision_at_k, recall_at_k, unjudged_at_k
from src.evaluation.run import DEPTH, KS, QUERY_FILES, RELEVANT_LABELS, conditions, relevant_ids
from src.retrieval import approaches
from src.selection.check_test_queries import load_queries

BUDGETS = (40, 100)          # 40 = D-030; 100 = the main run, used as the reproduction check
DECISION = "D-030"


def postfilter(cur, embedding: str, predicate: str, n_candidates: int) -> list[int]:
    """Approach 3 with its own candidate budget: the frozen SQL, only `n_candidates` differs."""
    query = sql.SQL(approaches.POSTFILTER).format(predicate=sql.SQL(predicate))
    rows = cur.execute(query, {"embedding": embedding, "n_candidates": n_candidates, "k": DEPTH}).fetchall()
    return [r[0] for r in rows]


def measure(ranking: list[int], relevant: set[int], judged: set[int]) -> dict:
    row = {"returned": len(ranking)}
    row |= {f"p{k}": precision_at_k(ranking, relevant, k) for k in KS}
    row |= {f"r{k}": recall_at_k(ranking, relevant, k) for k in KS}
    row |= {f"unjudged{k}": unjudged_at_k(ranking, judged, k) for k in KS}
    return row


def run_budgets(queries: list[dict]) -> pd.DataFrame:
    rows = []
    with connect() as conn, conn.cursor() as cur:
        for query in queries:
            qid = int(query["query_id"])
            embedding = cur.execute("SELECT embedding::text FROM wands_query WHERE query_id = %s",
                                    (qid,)).fetchone()[0]
            labels = dict(cur.execute("SELECT product_id, label::text FROM relevance_label WHERE query_id = %s",
                                      (qid,)).fetchall())
            for condition, predicate in conditions(query):
                if predicate == "TRUE":
                    continue                     # without a predicate N does not matter for the top K
                passing = {r[0] for r in cur.execute(
                    f"SELECT p.product_id FROM product p WHERE p.product_id = ANY(%s) AND ({predicate})",
                    (list(labels),)).fetchall()}
                for n in BUDGETS:
                    ranking = postfilter(cur, embedding, predicate, n)
                    for relevance in RELEVANT_LABELS:
                        ids = relevant_ids(labels, passing, condition, relevance)
                        rows.append({"query_id": qid, "query_type": query["type"], "condition": condition,
                                     "relevance": relevance, "n_candidates": n,
                                     **measure(ranking, ids, set(labels))})
    return pd.DataFrame(rows)


def check_reproduction(table: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """With N = 100 the script must give exactly the post-filter metrics of the main run."""
    columns = [f"{m}{k}" for m in ("p", "r") for k in KS] + ["returned"]
    keys = ["query_id", "condition", "relevance"]
    ours = table[table["n_candidates"] == 100].set_index(keys)[columns].sort_index()
    main = metrics[metrics["approach"] == "postfilter"].set_index(keys).loc[ours.index, columns].sort_index()
    if not ours.round(10).equals(main.round(10)):
        raise SystemExit("N = 100 does not reproduce the post-filter metrics of the main run; stop")


def summarise(table: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Per condition × relevance × N: share below K, mean P@K / R@K, mean pre-filter − post-filter."""
    keys = ["query_id", "condition", "relevance"]
    pre = metrics[metrics["approach"] == "prefilter"].set_index(keys)
    out = []
    for (condition, relevance, n), group in table.groupby(["condition", "relevance", "n_candidates"], sort=False):
        g = group.set_index(keys)
        p = pre.loc[g.index]
        row = {"condition": condition, "relevance": relevance, "n_candidates": n, "conditions": len(g),
               "mean_returned": g["returned"].mean()}
        for k in KS:
            row[f"share_below_{k}"] = (g["returned"] < k).mean()
        for k in KS:
            row[f"p{k}"] = g[f"p{k}"].mean()
            row[f"r{k}"] = g[f"r{k}"].mean()
            row[f"delta_p{k}"] = (p[f"p{k}"] - g[f"p{k}"]).mean()   # pre-filter − post-filter
            row[f"delta_r{k}"] = (p[f"r{k}"] - g[f"r{k}"]).mean()
        row["prefilter_p10"] = p["p10"].mean()
        row["prefilter_share_below_10"] = (p["returned"] < 10).mean()
        out.append(row)
    return pd.DataFrame(out)


def markdown(summary: pd.DataFrame) -> str:
    frame = summary[summary["relevance"] == "exact"]
    shown = ["condition", "n_candidates", "conditions", "mean_returned", "share_below_5", "share_below_10",
             "share_below_20", "prefilter_p10", "p10", "delta_p10", "r10", "delta_r10", "delta_p20", "delta_r20"]
    lines = ["# D-030: post-filtering with N = 40 candidates (descriptive, announced before the run)", "",
             "Generated by `python -m src.evaluation.postfilter_budget`; relevance = WANDS Exact, unjudged = not "
             "relevant; Δ = pre-filter − post-filter (mean over queries). N = 100 is the main run.", "",
             "| " + " | ".join(shown) + " |", "|" + "---|" * len(shown)]
    for _, row in frame[shown].iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the main run, results/test-…")
    run = parser.parse_args().run
    manifest = json.loads((run / "manifest.json").read_text())
    if not manifest.get("freeze_tag"):
        raise SystemExit("D-030 is computed on the frozen main run only (manifest has no freeze tag)")
    queries = load_queries(QUERY_FILES["test"])
    metrics = pd.read_csv(run / "metrics.csv")
    table = run_budgets(queries)
    check_reproduction(table, metrics)
    summary = summarise(table, metrics)
    table.to_csv(run / "postfilter_n40.csv", index=False)
    summary.to_csv(run / "postfilter_n40_summary.csv", index=False)
    (run / "postfilter_n40.md").write_text(markdown(summary))
    (run / "postfilter_n40.json").write_text(json.dumps({
        "decision": DECISION, "script": "src/evaluation/postfilter_budget.py", "budgets": BUDGETS,
        "reproduction_check": "N = 100 equals the main run's post-filter metrics (passed)",
        "main_run": run.name, "main_run_commit": manifest["git_commit"], "git_commit": git_commit(),
        "conditions_with_predicate": int((table["n_candidates"] == 40).sum() / len(RELEVANT_LABELS))},
        indent=2) + "\n")
    print(markdown(summary))
    print(f"output → {run}/postfilter_n40.*")


if __name__ == "__main__":
    main()
