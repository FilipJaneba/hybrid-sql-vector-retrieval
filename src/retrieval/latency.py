"""Query latency of the four approaches and the plan of the pre-filter query (stored, for chapter 3).

Not a performance benchmark (out of scope, CLAUDE.md §4). It only backs the statement in chapter 3 that
exact vector search (no ANN index, D-017) is fast enough for the experiment, which until 8. 11. 2026 rested
on a one-off measurement of 24. 10. that was not stored.

Measured: the 30 test queries with the lowest query_id (a fixed, result-independent choice; timing does not
touch the relevance labels), condition without a predicate and with the selective predicate
`review_count >= 100`; per approach and query one warm-up run and 5 timed runs (time of execute + fetch of
the top 10 on the client), median over the runs, then median and maximum over the queries.
Plan: EXPLAIN (ANALYZE) of the pre-filter for development query 435 "shoe closet" with the same predicate.

Usage (database running):  python -m src.retrieval.latency
Output: results/latency/latency.json, latency.md, explain_prefilter.txt
"""

import json
import platform
import re
import statistics
import time

from psycopg import sql

from src.db import ROOT, connect
from src.embeddings.embed import git_commit
from src.evaluation.run import QUERY_FILES, SELECTIVE
from src.retrieval import approaches
from src.selection.check_test_queries import load_queries

OUT = ROOT / "results" / "latency"
QUERIES, REPEATS, K = 30, 5, 10
DEV_QUERY = 435


def timed(cur, approach: str, text: str, embedding: str, predicate: str) -> float:
    start = time.perf_counter()
    approaches.search(cur, approach, text, embedding, predicate, K)
    return (time.perf_counter() - start) * 1000


def main() -> None:
    queries = sorted(load_queries(QUERY_FILES["test"]), key=lambda q: int(q["query_id"]))[:QUERIES]
    conditions = {"no predicate": "TRUE", "review_count >= 100": SELECTIVE}
    per_query = {c: {a: [] for a in approaches.APPROACHES} for c in conditions}
    with connect() as conn, conn.cursor() as cur:
        for q in queries:
            qid, text = int(q["query_id"]), q["query_text"]
            emb = cur.execute("SELECT embedding::text FROM wands_query WHERE query_id = %s", (qid,)).fetchone()[0]
            for cname, predicate in conditions.items():
                for a in approaches.APPROACHES:
                    timed(cur, a, text, emb, predicate)                       # warm-up
                    per_query[cname][a].append(statistics.median(
                        timed(cur, a, text, emb, predicate) for _ in range(REPEATS)))
        emb = cur.execute("SELECT embedding::text FROM wands_query WHERE query_id = %s", (DEV_QUERY,)).fetchone()[0]
        plan_sql = sql.SQL("EXPLAIN (ANALYZE, COSTS OFF, TIMING ON) " + approaches.PREFILTER).format(
            predicate=sql.SQL(SELECTIVE))
        plan = "\n".join(r[0] for r in cur.execute(plan_sql, {"embedding": emb, "k": K}).fetchall())
        plan = re.sub(r"'\[[^\]]*\]'::vector", "'<query vector>'::vector", plan)
        server = cur.execute("SHOW server_version").fetchone()[0]
        vector = cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        rows = cur.execute("SELECT count(*) FROM product").fetchone()[0]
    summary = {c: {a: {"median_ms": round(statistics.median(v), 1), "max_ms": round(max(v), 1)}
                   for a, v in per_query[c].items()} for c in conditions}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "explain_prefilter.txt").write_text(f"-- pre-filter, query {DEV_QUERY}, predicate {SELECTIVE}\n{plan}\n")
    (OUT / "latency.json").write_text(json.dumps({
        "purpose": "back the 'exact search is fast enough' statement in chapter 3 (D-017); not a benchmark",
        "queries": [int(q["query_id"]) for q in queries], "repeats": REPEATS, "k": K, "products": rows,
        "summary": summary, "postgresql": server, "pgvector": vector, "host": platform.platform(),
        "python": platform.python_version(), "git_commit": git_commit()}, indent=2) + "\n")
    lines = ["# Query latency (ms, median over 30 queries of the per-query median of 5 runs; max in brackets)", "",
             "| approach | " + " | ".join(conditions) + " |", "|---|" + "---:|" * len(conditions)]
    for a in approaches.APPROACHES:
        lines.append(f"| {a} | " + " | ".join(f"{summary[c][a]['median_ms']} ({summary[c][a]['max_ms']})"
                                              for c in conditions) + " |")
    (OUT / "latency.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(plan)


if __name__ == "__main__":
    main()
