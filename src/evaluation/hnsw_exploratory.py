"""Exploratory analysis (D-032, after the freeze): what a pgvector user gets with an HNSW index and default settings.

The main run searches exactly (no ANN index, D-017), so post-filtering can only be worse than pre-filtering and
the gap depends only on the candidate budget (D-030). In practice a pgvector user creates an HNSW index and writes
the plain query `WHERE predicate ORDER BY embedding <=> q LIMIT K`; with the index the filter is applied after the
index scan (pgvector README v0.8.7, Filtering). This script measures that query on the frozen test queries with the
same predicates and WANDS labels as the main run, reported next to the exact pre-filter of the main run.

Setup (the frozen table `product` is not touched): a copy `product_ann` of `product` with the same B-tree indexes on
the predicate columns (sql/02_indexes.sql: average_rating, review_count; the class predicate goes through
product_product_class) and an HNSW index on the embedding with pgvector's defaults (m = 16, ef_construction = 64,
vector_cosine_ops), built without parallel workers. The planner is free to choose the index or not, as it would be
for a user; the chosen plan is recorded per query (EXPLAIN, no ANALYZE). The index is built five times (`--builds`) and
the results of the builds are compared, because an HNSW graph is not guaranteed to be identical between builds
(pgvector assigns graph levels at random): the thesis reports the mean over the builds and the range.

Variants (session settings, pgvector 0.8.7): ef_search 40 with iterative scans off (the defaults), relaxed_order
and strict_order, and ef_search 100 with iterative scans off. LIMIT 20, metrics at K ∈ {5, 10, 20}: P@K (divides
by K), R@K (relevant = WANDS Exact; mixed: Exact ∩ predicate, D-016), share of queries with fewer than K results,
and agreement with exact search (share of the exact pre-filter top K that the index query returned).
Not a performance benchmark (out of scope); no timings.

Under relaxed_order pgvector may return the rows slightly out of distance order; the plain query is measured on
purpose, without re-sorting, because that is what the user gets. The rankings are stored for audit. The plan flag
comes from EXPLAIN of the same statement on a connection without server-side prepared statements, so it describes
the plan that was executed.

Usage (database running):  python -m src.evaluation.hnsw_exploratory results/<run_id> [--builds 5] [--keep]
Output: results/<run_id>/hnsw.csv (per build × variant × query × condition), hnsw_results.csv (the rankings),
        hnsw_summary.csv, hnsw.md, hnsw.json
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import pandas as pd
from psycopg import sql

from src.db import connect
from src.embeddings.embed import git_commit
from src.evaluation.metrics import precision_at_k, recall_at_k
from src.evaluation.run import KS, QUERY_FILES, conditions, relevant_ids
from src.selection.check_test_queries import load_queries

LIMIT = 20
VARIANTS = {                                  # name → (hnsw.ef_search, hnsw.iterative_scan)
    "ef40_off": (40, "off"),                  # pgvector defaults
    "ef40_relaxed": (40, "relaxed_order"),
    "ef40_strict": (40, "strict_order"),
    "ef100_off": (100, "off"),
}
SETUP = [
    "DROP TABLE IF EXISTS product_ann",
    "CREATE TABLE product_ann AS SELECT * FROM product",
    "ALTER TABLE product_ann ADD PRIMARY KEY (product_id)",
    "CREATE INDEX ON product_ann (average_rating)",
    "CREATE INDEX ON product_ann (review_count)",
]
BUILD = "CREATE INDEX product_ann_hnsw ON product_ann USING hnsw (embedding vector_cosine_ops)"
QUERY = ("SELECT p.product_id FROM product_ann p WHERE ({predicate}) "
         "ORDER BY p.embedding <=> %(embedding)s::vector LIMIT %(limit)s")


def uses_hnsw(plan: list) -> bool:
    """True when the plan contains a scan of the HNSW index."""
    def walk(node):
        if node.get("Index Name") == "product_ann_hnsw":
            return True
        return any(walk(child) for child in node.get("Plans", []))
    return walk(plan[0]["Plan"])


def build(cur) -> float:
    cur.execute("DROP INDEX IF EXISTS product_ann_hnsw")
    cur.execute("SET max_parallel_maintenance_workers = 0")
    cur.execute("SET maintenance_work_mem = '512MB'")
    start = time.perf_counter()
    cur.execute(BUILD)
    seconds = time.perf_counter() - start          # index build only; not reported in the thesis (no timings)
    cur.execute("ANALYZE product_ann")
    return seconds


def measure(cur, queries, stored: dict, build_no: int, rankings: list) -> list[dict]:
    rows = []
    for query in queries:
        qid = int(query["query_id"])
        embedding = cur.execute("SELECT embedding::text FROM wands_query WHERE query_id = %s", (qid,)).fetchone()[0]
        labels = dict(cur.execute("SELECT product_id, label::text FROM relevance_label WHERE query_id = %s",
                                  (qid,)).fetchall())
        for condition, predicate in conditions(query):
            passing = {r[0] for r in cur.execute(
                f"SELECT p.product_id FROM product p WHERE p.product_id = ANY(%s) AND ({predicate})",
                (list(labels),)).fetchall()}
            relevant = relevant_ids(labels, passing, condition, "exact")
            exact_list = [r[0] for r in cur.execute(           # the frozen pre-filter order, on the frozen table
                f"SELECT p.product_id FROM product p WHERE ({predicate}) "
                "ORDER BY p.embedding <=> %(embedding)s::vector, p.product_id LIMIT %(limit)s",
                {"embedding": embedding, "limit": LIMIT}).fetchall()]
            if exact_list != stored.get((qid, condition), [])[:LIMIT]:   # the frozen pre-filter of the main run
                raise SystemExit(f"exact pre-filter differs from results.csv for query {qid} {condition}")
            q = sql.SQL(QUERY).format(predicate=sql.SQL(predicate))
            for name, (ef, scan) in VARIANTS.items():
                cur.execute(f"SET hnsw.ef_search = {ef}")
                cur.execute(f"SET hnsw.iterative_scan = {scan}")
                params = {"embedding": embedding, "limit": LIMIT}
                plan = cur.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + q, params).fetchone()[0]
                ranking = [r[0] for r in cur.execute(q, params).fetchall()]
                rankings += [{"build": build_no, "variant": name, "query_id": qid, "condition": condition,
                              "rank": i, "product_id": pid} for i, pid in enumerate(ranking, 1)]
                row = {"build": build_no, "variant": name, "query_id": qid, "query_type": query["type"],
                       "condition": condition, "returned": len(ranking), "uses_hnsw": uses_hnsw(plan)}
                for k in KS:
                    row[f"p{k}"] = precision_at_k(ranking, relevant, k)
                    row[f"r{k}"] = recall_at_k(ranking, relevant, k)
                    top = exact_list[:k]
                    row[f"agree{k}"] = len(set(ranking[:k]) & set(top)) / len(top) if top else float("nan")
                rows.append(row)
    return rows


def summarise(table: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    pre = metrics[(metrics["approach"] == "prefilter") & (metrics["relevance"] == "exact")].set_index(
        ["query_id", "condition"])
    out = []
    for (build_no, variant, condition), g in table.groupby(["build", "variant", "condition"], sort=False):
        p = pre.loc[list(zip(g["query_id"], g["condition"]))]
        row = {"build": build_no, "variant": variant, "condition": condition, "queries": len(g),
               "uses_hnsw": g["uses_hnsw"].mean(), "mean_returned": g["returned"].mean()}
        for k in KS:
            row[f"share_below_{k}"] = (g["returned"] < k).mean()
            row[f"p{k}"] = g[f"p{k}"].mean()
            row[f"r{k}"] = g[f"r{k}"].mean()
            row[f"agree{k}"] = g[f"agree{k}"].mean()
            row[f"exact_p{k}"] = p[f"p{k}"].mean()
            row[f"delta_p{k}"] = (p[f"p{k}"].values - g[f"p{k}"].values).mean()   # exact pre-filter − index query
        out.append(row)
    return pd.DataFrame(out)


def markdown(summary: pd.DataFrame, builds: dict) -> str:
    first = summary.groupby(["variant", "condition"], sort=False).mean(numeric_only=True).reset_index()
    shown = ["variant", "condition", "queries", "uses_hnsw", "mean_returned", "share_below_10", "agree10",
             "exact_p10", "p10", "delta_p10", "r10"]
    lines = ["# HNSW index with pgvector defaults (exploratory, D-032)", "",
             "Generated by `python -m src.evaluation.hnsw_exploratory`; WANDS Exact, unjudged = not relevant; "
             "Δ = exact pre-filter (main run) − plain index query; agree10 = share of the exact top 10 returned. "
             f"Mean over {len(builds)} index builds.", "",
             "| " + " | ".join(shown) + " |", "|" + "---|" * len(shown)]
    for _, row in first[shown].iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    if summary["build"].nunique() > 1:
        piv = summary.pivot_table(index=["variant", "condition"], columns="build", values="p10")
        spread = (piv.max(axis=1) - piv.min(axis=1)).max()
        below = summary.pivot_table(index=["variant", "condition"], columns="build", values="share_below_10")
        lines += ["", f"Largest difference of mean P@10 between index builds: {spread:.4f}; of the share of queries "
                  f"with fewer than 10 results: {(below.max(axis=1) - below.min(axis=1)).max():.4f}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--builds", type=int, default=5)
    parser.add_argument("--keep", action="store_true", help="keep product_ann after the run")
    args = parser.parse_args()
    commit = git_commit()                 # before the outputs (tracked files) are rewritten
    metrics = pd.read_csv(args.run / "metrics.csv")
    results = pd.read_csv(args.run / "results.csv")
    pre = results[results["approach"] == "prefilter"].sort_values("rank")
    stored = {key: g["product_id"].tolist() for key, g in pre.groupby(["query_id", "condition"])}
    queries = load_queries(QUERY_FILES["test"])
    rows, builds, rankings = [], {}, []
    with connect() as conn, conn.cursor() as cur:
        conn.prepare_threshold = None            # no server-side prepared statements: EXPLAIN = executed plan
        for statement in SETUP:
            cur.execute(statement)
        conn.commit()
        for b in range(1, args.builds + 1):
            builds[b] = round(build(cur), 1)
            conn.commit()
            rows += measure(cur, queries, stored, b, rankings)
        version = cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        server = cur.execute("SHOW server_version").fetchone()[0]
        if not args.keep:
            cur.execute("DROP TABLE product_ann")
        conn.commit()
    table = pd.DataFrame(rows)
    summary = summarise(table, metrics)
    table.to_csv(args.run / "hnsw.csv", index=False)
    pd.DataFrame(rankings).to_csv(args.run / "hnsw_results.csv", index=False)
    summary.to_csv(args.run / "hnsw_summary.csv", index=False)
    (args.run / "hnsw.md").write_text(markdown(summary, builds))
    (args.run / "hnsw.json").write_text(json.dumps({
        "decision": "D-032 (exploratory, after the freeze)", "script": "src/evaluation/hnsw_exploratory.py",
        "index": "HNSW, vector_cosine_ops, m = 16, ef_construction = 64 (pgvector defaults), no parallel build",
        "variants": VARIANTS, "limit": LIMIT, "build_seconds": builds,
        "median_build_seconds": statistics.median(builds.values()), "pgvector": version, "postgresql": server,
        "check": "the exact pre-filter computed here equals the stored pre-filter top 20 of the main run for every "
                 "query × condition",
        "main_run": args.run.name, "git_commit": commit}, indent=2) + "\n")
    print(markdown(summary, builds))


if __name__ == "__main__":
    main()
