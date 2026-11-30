"""Retrieval metrics for one query (Manning et al., 2008, ch. 8).

`ranking` is the list of returned product ids, best first; `relevant` is the set of relevant ids
(the reference judgments, D-016).
"""


def precision_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    """Share of the top-K positions holding a relevant product. Divides by K even when fewer
    than K products were returned (post-filtering can return fewer): empty positions count as misses."""
    return len(set(ranking[:k]) & relevant) / k


def recall_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    """Share of all relevant products found in the top-K. Undefined without relevant products."""
    if not relevant:
        raise ValueError("Recall@K needs at least one relevant product")
    return len(set(ranking[:k]) & relevant) / len(relevant)


def unjudged_at_k(ranking: list[int], judged: set[int], k: int) -> float:
    """Share of the top-K products that have no WANDS label for this query (holes in the judgments)."""
    top = ranking[:k]
    return sum(pid not in judged for pid in top) / k
