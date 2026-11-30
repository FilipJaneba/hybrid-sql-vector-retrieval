"""Evaluation run: the four approaches on a query set, with P@K, R@K and the unjudged share (D-016, D-025).

Every query runs under the conditions of its type, and every approach gets the same (text, predicate):
- structured       predicate = the reviewed product classes (D-021), relevant = Exact
- semantic         no predicate,                                    relevant = Exact
and a semantic query marked mixed = yes runs twice more, with the same text (D-022, D-027):
- mixed_mild       predicate = average_rating >= 4.5,               relevant = Exact ∩ predicate
- mixed_selective  predicate = review_count >= 100,                 relevant = Exact ∩ predicate
Exact + Partial is computed alongside as a sensitivity check (relevance = exact_partial).

The test queries may only be run after the freeze (D-008): the tag FREEZE_TAG must exist, the frozen
files must be unchanged since the tag, and the review must pass src/selection/check_test_queries.py.
The development queries (D-018) can be run at any time to test the pipeline; they are never reported.

Usage (database running, embeddings computed):
    python -m src.evaluation.run --dev     # queries/dev_test_queries.csv
    python -m src.evaluation.run           # queries/test_queries.csv (after the freeze)
"""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version

import pandas as pd

from src.db import ROOT, connect
from src.embeddings.embed import git_commit
from src.evaluation.metrics import precision_at_k, recall_at_k, unjudged_at_k
from src.retrieval import approaches
from src.retrieval.approaches import APPROACHES, search
from src.selection.check_test_queries import expected_test_set, load_queries, problems, split_classes
from src.selection.select_test_queries import MILD, SELECTIVE, class_predicate

KS = (5, 10, 20)   # D-025, K = 10 is the primary cut-off
DEPTH = 100        # products stored per list; the top 20 are the same as with LIMIT 20 (deterministic order),
                   # the rest shows whole groups of tied scores at the cut-off (D-025, tie check in significance.py)
FREEZE_TAG = "queries-frozen"
FROZEN_FILES = ["queries/test_queries.csv", "queries/selection.json", "src/retrieval/approaches.py",
                "src/selection/select_test_queries.py", "src/selection/check_test_queries.py",
                "src/evaluation/run.py", "src/evaluation/metrics.py", "src/evaluation/significance.py",
                "src/evaluation/unjudged.py", "sql/01_schema.sql", "queries/duplicates.csv",
                "queries/expectations.md"]
QUERY_FILES = {"test": ROOT / "queries" / "test_queries.csv", "dev": ROOT / "queries" / "dev_test_queries.csv"}
RELEVANT_LABELS = {"exact": ("Exact",), "exact_partial": ("Exact", "Partial")}


def conditions(query: dict) -> list[tuple[str, str]]:
    """(condition, SQL predicate over p) for one query, by its type."""
    if query["type"] == "structured":
        return [("structured", class_predicate(split_classes(query["classes_final"])))]
    mixed = [("mixed_mild", MILD), ("mixed_selective", SELECTIVE)] if query["mixed"] == "yes" else []
    return [("semantic", "TRUE")] + mixed


def relevant_ids(labels: dict[int, str], passing: set[int], condition: str, relevance: str) -> set[int]:
    """Reference judgments (D-016): products with a relevant label; for mixed queries only those
    that also pass the business predicate. For structured queries the class predicate is NOT part
    of the ground truth, so a relevant product outside the classes still counts as missed."""
    ids = {pid for pid, label in labels.items() if label in RELEVANT_LABELS[relevance]}
    return ids & passing if condition.startswith("mixed") else ids


def check_freeze() -> str:
    """Stop unless the freeze tag exists and the frozen files are unchanged; return the tag's commit."""
    tag = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{FREEZE_TAG}^{{commit}}"],
                         cwd=ROOT, capture_output=True, text=True)
    if tag.returncode != 0:
        raise SystemExit(f"tag {FREEZE_TAG} not found: freeze the test queries before the first run (D-008)")
    changed = subprocess.run(["git", "diff", "--quiet", FREEZE_TAG, "--", *FROZEN_FILES], cwd=ROOT)
    if changed.returncode != 0:
        raise SystemExit(f"frozen files changed since {FREEZE_TAG}: {', '.join(FROZEN_FILES)}")
    return tag.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dev", action="store_true", help="run the development queries (D-018)")
    args = parser.parse_args()
    query_set = "dev" if args.dev else "test"
    path = QUERY_FILES[query_set]
    freeze_commit = None if args.dev else check_freeze()
    queries = load_queries(path)

    run_id = f"{query_set}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / run_id
    result_rows, metric_rows = [], []

    with connect() as conn, conn.cursor() as cur:
        found = problems(cur, queries, None if args.dev else expected_test_set())
        if found:
            raise SystemExit("query file not ready:\n" + "\n".join(found))

        for query in queries:
            qid, text = int(query["query_id"]), query["query_text"]
            embedding = cur.execute("SELECT embedding::text FROM wands_query WHERE query_id = %s", (qid,)).fetchone()[0]
            labels = dict(cur.execute("SELECT product_id, label::text FROM relevance_label WHERE query_id = %s",
                                      (qid,)).fetchall())
            for condition, predicate in conditions(query):
                passing = {r[0] for r in cur.execute(
                    f"SELECT p.product_id FROM product p WHERE p.product_id = ANY(%s) AND ({predicate})",
                    (list(labels),)).fetchall()}
                relevant = {rel: relevant_ids(labels, passing, condition, rel) for rel in RELEVANT_LABELS}
                for approach in APPROACHES:
                    rows = search(cur, approach, text, embedding, predicate, DEPTH)
                    ranking = [r[0] for r in rows]
                    for rank, r in enumerate(rows, start=1):
                        result_rows.append({
                            "query_id": qid, "condition": condition, "approach": approach, "rank": rank,
                            "product_id": r[0], "score": float(r[1]), "label": labels.get(r[0], "unjudged"),
                            # RRF only: rank of the product in the keyword and the vector list (VO3)
                            "keyword_rank": r[2] if approach == "rrf" else None,
                            "vector_rank": r[3] if approach == "rrf" else None,
                        })
                    for rel, ids in relevant.items():
                        if not ids:
                            raise SystemExit(f"{qid} {condition}: no relevant products, Recall@K undefined")
                        row = {"query_id": qid, "query_type": query["type"], "condition": condition,
                               "named_entity": query["named_entity"], "approach": approach, "relevance": rel,
                               "relevant": len(ids), "returned": len(ranking)}
                        row |= {f"p{k}": precision_at_k(ranking, ids, k) for k in KS}
                        row |= {f"r{k}": recall_at_k(ranking, ids, k) for k in KS}
                        row |= {f"unjudged{k}": unjudged_at_k(ranking, set(labels), k) for k in KS}
                        metric_rows.append(row)
            print(f"{qid:>4} {query['type']:<10} {text}")

        server = {"postgresql": cur.execute("SHOW server_version").fetchone()[0],
                  "pgvector": cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]}

    # Mean over queries per condition × relevance × approach; the per-query rows stay in metrics.csv.
    metrics = pd.DataFrame(metric_rows)
    columns = [f"{m}{k}" for m in ("p", "r", "unjudged") for k in KS]
    summary = metrics.groupby(["condition", "relevance", "approach"], sort=False)[columns].mean().reset_index()
    summary.insert(2, "queries", metrics.groupby(["condition", "relevance", "approach"], sort=False).size().values)

    out.mkdir(parents=True)
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "run_id": run_id,
        "purpose": "development queries, pipeline test; not reported (D-018)" if args.dev
                   else "evaluation of the four approaches on the frozen test queries",
        "started_utc": run_id.split("-", 1)[1],
        "git_commit": git_commit(),
        "freeze_tag": None if args.dev else {"name": FREEZE_TAG, "commit": freeze_commit, "files": FROZEN_FILES},
        "query_file": {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "queries": len(queries)},
        "ks": KS, "stored_depth": DEPTH,
        "primary": "P@10 and R@10, relevance = exact (D-025)",
        "predicates": {"structured": "product class IN classes_final (D-021)", "mixed_mild": MILD,
                       "mixed_selective": SELECTIVE},
        "parameters": {"n_candidates": approaches.N_CANDIDATES, "rrf_k": approaches.RRF_K,
                       "rrf_depth": approaches.RRF_DEPTH, "ts_rank_normalization": approaches.TS_RANK_NORMALIZATION},
        "versions": {"python": platform.python_version(), "psycopg": version("psycopg"), "pandas": version("pandas"),
                     **server},
        "embeddings_manifest": json.loads((ROOT / "results" / "embeddings" / "manifest.json").read_text()),
    }, indent=2, ensure_ascii=False) + "\n")

    primary = summary[summary["relevance"] == "exact"][["condition", "approach", "queries", "p10", "r10", "unjudged10"]]
    print("\n" + primary.to_string(index=False, float_format="{:.2f}".format))
    print(f"\noutput → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
