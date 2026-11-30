"""Demo of the four approaches on development queries (not test queries).

The development queries are drawn at random with a fixed seed from the WANDS queries with at least
10 Exact labels; they are written to `queries/dev_queries.json` and excluded from the test set (D-018).
Each query runs twice: as written (relevant = Exact) and as a mixed query with the business predicate
`average_rating >= 4.5` (relevant = Exact ∩ predicate, D-016).

Usage (database running, embeddings computed):
    python -m src.retrieval.demo
"""

import csv
import json
import random
from datetime import datetime, timezone

from src.db import ROOT, connect
from src.embeddings.embed import git_commit
from src.evaluation.metrics import precision_at_k, recall_at_k, unjudged_at_k
from src.retrieval import approaches
from src.retrieval.approaches import APPROACHES, search

SEED = 2026
N_DEV = 3
MIN_EXACT = 10
K = 10
VARIANTS = {"as written": "TRUE", "mixed: rating >= 4.5": "p.average_rating >= 4.5"}


def draw_dev_queries(cur) -> list[tuple[int, str]]:
    """Seeded random draw from the queries with at least MIN_EXACT Exact labels."""
    candidates = cur.execute("""
        SELECT query_id FROM relevance_label WHERE label = 'Exact'
        GROUP BY query_id HAVING count(*) >= %s ORDER BY query_id
    """, (MIN_EXACT,)).fetchall()
    ids = [c[0] for c in candidates]
    random.Random(SEED).shuffle(ids)
    chosen = ids[:N_DEV]
    rows = cur.execute("SELECT query_id, query_text FROM wands_query WHERE query_id = ANY(%s)", (chosen,)).fetchall()
    text = dict(rows)
    return [(qid, text[qid]) for qid in chosen]


def relevant_set(cur, query_id: int, predicate: str) -> set[int]:
    rows = cur.execute(f"""
        SELECT l.product_id FROM relevance_label l JOIN product p USING (product_id)
        WHERE l.query_id = %s AND l.label = 'Exact' AND ({predicate})
    """, (query_id,)).fetchall()
    return {r[0] for r in rows}


def main() -> None:
    run_id = "dev-demo-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / run_id
    out.mkdir(parents=True)

    with connect() as conn, conn.cursor() as cur:
        dev = draw_dev_queries(cur)
        (ROOT / "queries").mkdir(exist_ok=True)
        (ROOT / "queries" / "dev_queries.json").write_text(json.dumps({
            "purpose": "development queries for the demo and any tuning; excluded from the test set (D-018)",
            "rule": f"queries with >= {MIN_EXACT} Exact labels (relevance_label), sorted by query_id, "
                    f"shuffled with random.Random({SEED}), first {N_DEV}",
            "queries": [{"query_id": q, "query_text": t} for q, t in dev],
        }, indent=2, ensure_ascii=False) + "\n")

        result_rows, metric_rows = [], []
        for query_id, text in dev:
            embedding = cur.execute("SELECT embedding::text FROM wands_query WHERE query_id = %s",
                                    (query_id,)).fetchone()[0]
            labels = dict(cur.execute("SELECT product_id, label::text FROM relevance_label WHERE query_id = %s",
                                      (query_id,)).fetchall())
            for variant, predicate in VARIANTS.items():
                relevant = relevant_set(cur, query_id, predicate)
                print(f"\n=== [{query_id}] \"{text}\" · {variant} · relevant: {len(relevant)}")
                print(f"{'approach':<11} {'P@5':>5} {'P@10':>5} {'R@10':>5} {'unj@10':>6} {'n':>3}  top 3")
                for approach in APPROACHES:
                    rows = search(cur, approach, text, embedding, predicate, K)
                    ranking = [r[0] for r in rows]
                    names = dict(cur.execute("SELECT product_id, name FROM product WHERE product_id = ANY(%s)",
                                             (ranking,)).fetchall())
                    m = {"p5": precision_at_k(ranking, relevant, 5), "p10": precision_at_k(ranking, relevant, 10),
                         "r10": recall_at_k(ranking, relevant, 10), "unjudged10": unjudged_at_k(ranking, set(labels), 10)}
                    top3 = " | ".join(f"{names[pid][:28]} ({labels.get(pid, '—')[0]})" for pid in ranking[:3])
                    print(f"{approach:<11} {m['p5']:>5.2f} {m['p10']:>5.2f} {m['r10']:>5.2f} {m['unjudged10']:>6.2f} "
                          f"{len(ranking):>3}  {top3}")
                    metric_rows.append({"query_id": query_id, "variant": variant, "approach": approach,
                                        "returned": len(ranking), "relevant": len(relevant), **m})
                    for rank, r in enumerate(rows, start=1):
                        result_rows.append({"query_id": query_id, "variant": variant, "approach": approach,
                                            "rank": rank, "product_id": r[0], "score": float(r[1]),
                                            "label": labels.get(r[0], "unjudged"), "name": names[r[0]]})

    for name, rows in (("results.csv", result_rows), ("metrics.csv", metric_rows)):
        with open(out / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "manifest.json").write_text(json.dumps({
        "run_id": run_id,
        "purpose": "demo on development queries; not part of the evaluation",
        "git_commit": git_commit(),
        "k": K,
        "variants": VARIANTS,
        "parameters": {"n_candidates": approaches.N_CANDIDATES, "rrf_k": approaches.RRF_K,
                       "rrf_depth": approaches.RRF_DEPTH},
        "dev_queries": [q for q, _ in dev],
        "embeddings_manifest": json.loads((ROOT / "results" / "embeddings" / "manifest.json").read_text()),
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"\nlabels: E = Exact, P = Partial, I = Irrelevant, — = unjudged · output → {out}")


if __name__ == "__main__":
    main()
