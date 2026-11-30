"""A small made-up evaluation run in the format of src/evaluation/run.py, for the tests (no database).

Labels are fixed per (query, product), so all approaches see the same label for the same product.
Without a predicate (semantic) the post-filter list equals the pre-filter list; with one it is a prefix.
"""

import random
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import precision_at_k, recall_at_k, unjudged_at_k

KS = (5, 10, 20)
APPROACHES = ("keyword", "prefilter", "postfilter", "rrf")


def make_run(folder: Path, structured: int = 4, semantic_only: int = 3, mixed: int = 3, seed: int = 0,
             unjudged_share: float = 0.1) -> Path:
    rng = random.Random(seed)
    queries = ([(q, "structured", False) for q in range(1, structured + 1)]
               + [(100 + q, "semantic", False) for q in range(semantic_only)]
               + [(200 + q, "semantic", True) for q in range(mixed)])
    result_rows, metric_rows = [], []
    for qid, qtype, is_mixed in queries:
        pool = list(range(qid * 1000, qid * 1000 + 60))
        labels = {p: rng.choices(["Exact", "Partial", "Irrelevant", "unjudged"],
                                 [0.35, 0.3, 0.35 - unjudged_share, unjudged_share])[0] for p in pool}
        conditions = ["structured"] if qtype == "structured" else ["semantic"] + (
            ["mixed_mild", "mixed_selective"] if is_mixed else [])
        for condition in conditions:
            pre = rng.sample(pool, 20)
            lists = {"keyword": rng.sample(pool, 20), "prefilter": pre, "rrf": rng.sample(pool, 20),
                     "postfilter": pre if condition == "semantic" else pre[:rng.choice([4, 8, 12, 20])]}
            relevant = {p for p in pool if labels[p] == "Exact"}
            judged = {p for p in pool if labels[p] != "unjudged"}
            for approach in APPROACHES:
                ranking = lists[approach]
                for rank, pid in enumerate(ranking, start=1):
                    result_rows.append({"query_id": qid, "condition": condition, "approach": approach, "rank": rank,
                                        "product_id": pid, "score": 1.0 / rank, "label": labels[pid],
                                        "keyword_rank": None, "vector_rank": None})
                for relevance, ids in (("exact", relevant),
                                       ("exact_partial", {p for p in pool if labels[p] in ("Exact", "Partial")})):
                    row = {"query_id": qid, "query_type": qtype, "condition": condition, "named_entity": "no",
                           "approach": approach, "relevance": relevance, "relevant": len(ids),
                           "returned": len(ranking)}
                    row |= {f"p{k}": precision_at_k(ranking, ids, k) for k in KS}
                    row |= {f"r{k}": recall_at_k(ranking, ids, k) for k in KS}
                    row |= {f"unjudged{k}": unjudged_at_k(ranking, judged, k) for k in KS}
                    metric_rows.append(row)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(folder / "results.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(folder / "metrics.csv", index=False)
    return folder
