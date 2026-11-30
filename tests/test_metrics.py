"""Checks of the retrieval metrics in src/evaluation/metrics.py; no database needed.

Why: the thesis reports Precision@K and Recall@K (Metodika, rovnice P@K a R@K). These tests show on
small hand-made lists that the real functions compute exactly those formulas, including the edge
cases the thesis states: P@K divides by K even when an approach returns fewer than K products,
unjudged products count as not relevant, and the reachable maximum of both metrics is min(K, |R|)/K
and min(K, |R|)/|R|. Every expected value is computed by hand in a comment next to the assertion.
The last test recomputes the stored means of the main run from its stored ranked lists.

Run from the repository root:
    python -m tests.test_metrics
"""

import random
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import precision_at_k, recall_at_k, unjudged_at_k
from src.evaluation.run import KS, RELEVANT_LABELS, relevant_ids

RUN = Path(__file__).resolve().parents[1] / "results" / "test-20261108T144042Z"
COLUMNS = [f"{m}{k}" for m in ("p", "r", "unjudged") for k in KS]


def close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-12


def test_normal_list() -> None:
    ranking = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    relevant = {2, 5, 9, 15, 42}            # 42 is relevant but was not returned
    # top 5 = 1..5 holds 2 and 5               → P@5 = 2/5 = 0.4,   R@5 = 2/5 = 0.4
    # top 10 = 1..10 holds 2, 5, 9             → P@10 = 3/10 = 0.3, R@10 = 3/5 = 0.6
    # top 20 = 1..20 holds 2, 5, 9, 15         → P@20 = 4/20 = 0.2, R@20 = 4/5 = 0.8
    expected = {5: (0.4, 0.4), 10: (0.3, 0.6), 20: (0.2, 0.8)}
    for k in KS:
        assert close(precision_at_k(ranking, relevant, k), expected[k][0])
        assert close(recall_at_k(ranking, relevant, k), expected[k][1])


def test_order_inside_the_top_k_does_not_matter() -> None:
    # P@K and R@K are set measures: moving a relevant product from rank 10 to rank 1 changes nothing at K = 10
    relevant = {1, 10}
    assert precision_at_k([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], relevant, 10) == \
        precision_at_k([10, 2, 3, 4, 5, 6, 7, 8, 9, 1], relevant, 10)
    # at K = 5 each order has exactly one of the two in its top 5: 1/5 = 0.2
    assert close(precision_at_k([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], relevant, 5), 0.2)
    assert close(precision_at_k([10, 2, 3, 4, 5, 6, 7, 8, 9, 1], relevant, 5), 0.2)


def test_list_shorter_than_k_divides_by_k() -> None:
    # The thesis (Metodika, oddíl Metriky) and metrics.py: P@K divides by K even when fewer than K products
    # were returned, so a short list (post-filter) is penalised; recall is not affected.
    ranking = [1, 2, 3]                     # e.g. the post-filter found only 3 products passing the predicate
    relevant = {1, 2, 3}
    # P@5 = 3/5 = 0.6 (not 3/3 = 1), P@10 = 3/10 = 0.3, P@20 = 3/20 = 0.15
    # R@K = 3/3 = 1 for every K
    for k, p in ((5, 0.6), (10, 0.3), (20, 0.15)):
        assert close(precision_at_k(ranking, relevant, k), p)
        assert close(recall_at_k(ranking, relevant, k), 1.0)
    # an empty list scores 0 on both
    assert precision_at_k([], relevant, 10) == 0.0 and recall_at_k([], relevant, 10) == 0.0


def test_no_relevant_product_found() -> None:
    ranking = list(range(1, 21))
    relevant = {50, 51}                     # relevant products exist but none was returned
    for k in KS:                            # 0/K and 0/2
        assert precision_at_k(ranking, relevant, k) == 0.0
        assert recall_at_k(ranking, relevant, k) == 0.0


def test_recall_undefined_without_relevant_products() -> None:
    # Without any relevant product R@K is 0/0; the code refuses (run.py stops the run in that case)
    # instead of returning a number. P@K is still defined: 0/K.
    assert precision_at_k([1, 2, 3], set(), 10) == 0.0
    try:
        recall_at_k([1, 2, 3], set(), 10)
    except ValueError:
        return
    raise AssertionError("recall_at_k should refuse an empty relevant set")


def test_all_returned_products_relevant() -> None:
    ranking = list(range(1, 11))            # 10 products, all relevant, nothing else relevant
    relevant = set(ranking)
    # K = 5:  P = 5/5 = 1,    R = 5/10 = 0.5
    # K = 10: P = 10/10 = 1,  R = 10/10 = 1
    # K = 20: P = 10/20 = 0.5 (only 10 returned, divides by K), R = 10/10 = 1
    expected = {5: (1.0, 0.5), 10: (1.0, 1.0), 20: (0.5, 1.0)}
    for k in KS:
        assert close(precision_at_k(ranking, relevant, k), expected[k][0])
        assert close(recall_at_k(ranking, relevant, k), expected[k][1])


def test_ceiling_of_precision_when_few_relevant() -> None:
    # |R| = 3 < K = 10: even a perfect ranking reaches only P@10 = min(10, 3)/10 = 0.3 (thesis: strop P@K)
    relevant = {1, 2, 3}
    perfect = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert close(precision_at_k(perfect, relevant, 10), 0.3)
    assert close(recall_at_k(perfect, relevant, 10), 1.0)


def test_ceiling_of_recall_when_many_relevant() -> None:
    # |R| = 25 > K: a perfect ranking reaches only R@K = min(K, 25)/25 (thesis: strop R@K)
    relevant = set(range(1, 26))
    perfect = list(range(1, 26))
    # R@5 = 5/25 = 0.2, R@10 = 10/25 = 0.4, R@20 = 20/25 = 0.8; P@K = 1 for every K
    for k, r in ((5, 0.2), (10, 0.4), (20, 0.8)):
        assert close(recall_at_k(perfect, relevant, k), r)
        assert close(precision_at_k(perfect, relevant, k), 1.0)


def test_ceilings_hold_for_random_lists() -> None:
    # 500 random cases (fixed seed): no list, however short, exceeds min(K, |R|)/K or min(K, |R|)/|R|
    rng = random.Random(0)
    for _ in range(500):
        pool = list(range(1, 61))
        ranking = rng.sample(pool, rng.randint(0, 30))
        relevant = set(rng.sample(pool, rng.randint(1, 40)))
        for k in KS:
            ceiling = min(k, len(relevant))
            assert precision_at_k(ranking, relevant, k) <= ceiling / k + 1e-12
            assert recall_at_k(ranking, relevant, k) <= ceiling / len(relevant) + 1e-12


def test_exact_versus_exact_partial_and_mixed_condition() -> None:
    # The metric functions take the relevant set; the set is built by run.relevant_ids from the WANDS labels.
    labels = {1: "Exact", 2: "Partial", 3: "Irrelevant", 4: "Exact", 6: "Partial"}
    ranking = [1, 2, 3, 5, 4]               # product 5 has no label (unjudged)
    passing = {1, 2, 3}                     # products that pass the business predicate of a mixed query

    # structured / semantic: the predicate is not part of the ground truth
    exact = relevant_ids(labels, passing, "semantic", "exact")                   # {1, 4}
    both = relevant_ids(labels, passing, "structured", "exact_partial")          # {1, 2, 4, 6}
    assert exact == {1, 4} and both == {1, 2, 4, 6}
    # Exact:           P@5 = |{1, 4}|/5 = 0.4,     R@5 = 2/2 = 1
    # Exact + Partial: P@5 = |{1, 2, 4}|/5 = 0.6,  R@5 = 3/4 = 0.75 (product 6 was not returned)
    assert close(precision_at_k(ranking, exact, 5), 0.4) and close(recall_at_k(ranking, exact, 5), 1.0)
    assert close(precision_at_k(ranking, both, 5), 0.6) and close(recall_at_k(ranking, both, 5), 0.75)

    # mixed: relevant = Exact ∩ predicate (D-016), so product 4 (Exact, fails the predicate) drops out
    mixed = relevant_ids(labels, passing, "mixed_mild", "exact")                 # {1}
    assert mixed == {1}
    assert close(precision_at_k(ranking, mixed, 5), 0.2) and close(recall_at_k(ranking, mixed, 5), 1.0)
    assert set(RELEVANT_LABELS) == {"exact", "exact_partial"}


def test_unjudged_products_count_as_not_relevant() -> None:
    labels = {1: "Exact", 2: "Irrelevant", 3: "Partial", 4: "Exact"}
    judged = set(labels)                    # run.py passes set(labels): every product with a WANDS label
    relevant = relevant_ids(labels, judged, "semantic", "exact")                 # {1, 4}
    ranking = [1, 2, 3, 5, 4, 6, 7, 8, 9, 10]   # 5..10 have no label
    # P@10 = |{1, 4}|/10 = 0.2: the six unjudged products count as misses, whatever they really are
    assert close(precision_at_k(ranking, relevant, 10), 0.2)
    # unjudged share: top 5 = 1, 2, 3, 5, 4 → one hole → 1/5 = 0.2; top 10 → six holes → 6/10 = 0.6
    assert close(unjudged_at_k(ranking, judged, 5), 0.2)
    assert close(unjudged_at_k(ranking, judged, 10), 0.6)
    # upper bound of D-028 v2: if every hole were relevant, P@10 would be 0.2 + 0.6 = 0.8 = 8/10 (1, 4 and six holes)
    assert close(precision_at_k(ranking, relevant | {5, 6, 7, 8, 9, 10}, 10), 0.8)
    # a short list: the share is also divided by K, empty positions are not holes: [1, 9] at K = 5 → 1/5 = 0.2
    assert close(unjudged_at_k([1, 9], judged, 5), 0.2)
    assert unjudged_at_k([1, 2, 3, 4], judged, 20) == 0.0


def test_stored_run_means_recomputed() -> None:
    """Recompute the means in summary.csv of the main run from the ranked lists in results.csv.

    results.csv holds every returned list (top 100, with the WANDS label of each product or 'unjudged').
    A returned product is relevant when its label is in RELEVANT_LABELS: every approach applies the
    predicate, so a returned product of a mixed condition always passes it (relevant = Exact ∩ predicate).
    Relevant products that a list did not return are not in results.csv; only their number matters for
    R@K, so it is taken from the 'relevant' column of metrics.csv and filled with placeholder ids
    (negative, so they can never be in a top-K). Prints counts only.
    """
    if not (RUN / "results.csv").exists() or not (RUN / "summary.csv").exists():
        raise unittest.SkipTest(f"stored run {RUN.name} not found")
    results = pd.read_csv(RUN / "results.csv").sort_values(["query_id", "condition", "approach", "rank"])
    metrics = pd.read_csv(RUN / "metrics.csv")
    summary = pd.read_csv(RUN / "summary.csv")

    # |R| is a property of the query and condition, so it must be the same for all four approaches
    assert metrics.groupby(["query_id", "condition", "relevance"])["relevant"].nunique().max() == 1

    lists = {}
    for (qid, condition, approach), group in results.groupby(["query_id", "condition", "approach"]):
        assert group["rank"].tolist() == list(range(1, len(group) + 1))       # ranks 1, 2, ... without gaps
        lists[(int(qid), condition, approach)] = (group["product_id"].tolist(), group["label"].tolist())

    rows = []
    for m in metrics.itertuples(index=False):
        ranking, labels = lists.get((int(m.query_id), m.condition, m.approach), ([], []))
        assert len(ranking) == m.returned
        found = {pid for pid, label in zip(ranking, labels, strict=True) if label in RELEVANT_LABELS[m.relevance]}
        missing = m.relevant - len(found)
        assert missing >= 0
        relevant = found | {-i for i in range(1, missing + 1)}
        judged = {pid for pid, label in zip(ranking, labels, strict=True) if label != "unjudged"}
        row = {"condition": m.condition, "relevance": m.relevance, "approach": m.approach}
        row |= {f"p{k}": precision_at_k(ranking, relevant, k) for k in KS}
        row |= {f"r{k}": recall_at_k(ranking, relevant, k) for k in KS}
        row |= {f"unjudged{k}": unjudged_at_k(ranking, judged, k) for k in KS}
        rows.append(row)

    keys = ["condition", "relevance", "approach"]
    recomputed = pd.DataFrame(rows).groupby(keys)[COLUMNS].agg(["mean", "size"])
    compared = 0
    for s in summary.itertuples(index=False):
        key = (s.condition, s.relevance, s.approach)
        assert recomputed.loc[key, ("p10", "size")] == s.queries
        for column in COLUMNS:
            assert abs(recomputed.loc[key, (column, "mean")] - getattr(s, column)) < 1e-9, (key, column)
            compared += 1
    assert len(summary) == len(recomputed) == 32    # 4 conditions × 2 relevance levels × 4 approaches
    print(f"stored run: {len(lists)} lists, {len(metrics)} metric rows, {len(summary)} groups, "
          f"{compared} means equal to 1e-9")


if __name__ == "__main__":
    passed = skipped = 0
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            try:
                function()
            except unittest.SkipTest as reason:
                print(f"skip {name}: {reason}")
                skipped += 1
                continue
            print(f"ok  {name}")
            passed += 1
    print(f"{passed} ok, {skipped} skipped")
