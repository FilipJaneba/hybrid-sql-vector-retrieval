"""Checks of src/evaluation/significance.py (D-026 v2) on made-up numbers; no database needed.

Run from the repository root:
    python -m tests.test_significance
"""

import itertools
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation import significance
from src.evaluation.significance import (check_vector_lists, completed_p10, describe, holm, label, per_query,
                                         randomization_test, same_decision, tie_aware_hits)
from tests.synthetic_run import make_run


def test_holm_example() -> None:
    # p sorted 0.01 < 0.02 < 0.03 < 0.04, m = 4: 4·0.01, 3·0.02, 2·0.03, 1·0.04 = 0.04, 0.06, 0.06, 0.04,
    # and the last is raised to 0.06 because adjusted p-values may not decrease.
    assert np.allclose(holm([0.01, 0.02, 0.03, 0.04]), [0.04, 0.06, 0.06, 0.06])
    # the order of the input does not matter
    assert np.allclose(holm([0.04, 0.01, 0.9, 0.02]), [0.08, 0.04, 0.9, 0.06])
    # results are capped at 1: 3 · 0.4 = 1.2 → 1
    assert np.allclose(holm([0.4, 0.5, 0.6]), [1.0, 1.0, 1.0])


def test_randomization_matches_exact_enumeration() -> None:
    diff = np.array([0.1, 0.2, 0.3])
    exact = np.mean([abs((np.array(s) * diff).mean()) >= diff.mean() - 1e-12
                     for s in itertools.product([-1, 1], repeat=3)])          # 2 of 8 sign patterns
    signs = np.random.default_rng(20261102).choice([-1.0, 1.0], size=(100_000, 3))
    assert abs(randomization_test(diff, signs) - exact) < 0.005


def test_planted_difference_is_found_and_no_difference_is_not() -> None:
    rng = np.random.default_rng(1)
    signs = rng.choice([-1.0, 1.0], size=(100_000, 226))
    assert randomization_test(0.10 + rng.normal(0, 0.2, 226), signs) < 0.001
    assert randomization_test(rng.normal(0, 0.2, 226), signs) > 0.01


def test_identical_lists_give_p_one_not_zero() -> None:
    signs = np.random.default_rng(2).choice([-1.0, 1.0], size=(1000, 50))
    assert randomization_test(np.zeros(50), signs) == 1.0
    # all differences with the same sign: p is small but never 0, because of the +1 (Phipson & Smyth, 2010)
    assert 0 < randomization_test(np.full(50, 0.1), signs) < 0.01


def test_interval_matches_scipy() -> None:
    diff = np.random.default_rng(3).normal(0.03, 0.2, 131)
    d = describe(diff)
    ci = stats.ttest_1samp(diff, 0).confidence_interval(0.95)
    assert np.isclose(d["ci_low"], ci.low) and np.isclose(d["ci_high"], ci.high)
    assert np.isclose(d["effect"], diff.mean() / diff.std(ddof=1))
    assert d["wins"] + d["ties"] + d["losses"] == 131


def test_labels() -> None:
    assert label(0.12, 0.20, True) == "indicated, material"
    assert label(-0.20, -0.11, True) == "indicated, material"
    assert label(0.06, 0.15, True) == "indicated, at least noticeable"
    assert label(0.01, 0.04, True) == "indicated, negligible"
    assert label(0.01, 0.09, True) == "indicated, size uncertain"
    assert label(-0.03, 0.04, False) == "comparable (negligible)"
    assert label(-0.02, 0.08, False) == "undecided"
    assert label(0.06, 0.15, None) == "described only"


def lists_frame(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["query_id", "condition", "approach", "rank", "product_id"])


def test_vector_list_checks() -> None:
    ok = lists_frame([(1, "semantic", a, r, p) for a in ("prefilter", "postfilter") for r, p in [(1, 7), (2, 8)]]
                     + [(1, "mixed_selective", "prefilter", r, p) for r, p in [(1, 7), (2, 9), (3, 4)]]
                     + [(1, "mixed_selective", "postfilter", 1, 7)])
    check_vector_lists(ok)
    not_prefix = lists_frame([(1, "mixed_selective", "prefilter", 1, 7), (1, "mixed_selective", "prefilter", 2, 9),
                              (1, "mixed_selective", "postfilter", 1, 9)])
    not_equal = lists_frame([(1, "semantic", "prefilter", 1, 7), (1, "semantic", "prefilter", 2, 9),
                             (1, "semantic", "postfilter", 1, 7)])
    for bad in (not_prefix, not_equal):
        try:
            check_vector_lists(bad)
        except SystemExit:
            continue
        raise AssertionError("a wrong post-filter list must stop the analysis")


def metrics_frame(values: dict[tuple[int, str, str], float]) -> pd.DataFrame:
    return pd.DataFrame([{"query_id": q, "condition": c, "approach": a, "relevance": "exact", "p10": v}
                         for (q, c, a), v in values.items()])


def test_equal_sums_over_the_mixed_conditions_are_ties() -> None:
    # (0.1 + 0.7) / 2 and (0.2 + 0.6) / 2 differ by 1e-17 in floating point; they must count as a tie
    metrics = metrics_frame({(1, "mixed_mild", "keyword"): 0.1, (1, "mixed_selective", "keyword"): 0.7,
                             (1, "mixed_mild", "prefilter"): 0.2, (1, "mixed_selective", "prefilter"): 0.6})
    values = per_query(metrics, ["mixed_mild", "mixed_selective"], "p10")
    assert describe((values["keyword"] - values["prefilter"]).to_numpy())["ties"] == 1


def test_missing_row_stops_the_analysis() -> None:
    metrics = metrics_frame({(1, "mixed_mild", "keyword"): 0.1, (1, "mixed_selective", "keyword"): 0.7,
                             (1, "mixed_mild", "prefilter"): 0.2})          # prefilter lacks mixed_selective
    try:
        per_query(metrics, ["mixed_mild", "mixed_selective"], "p10")
    except SystemExit:
        return
    raise AssertionError("a missing row must stop the analysis")


def test_reversed_direction_is_not_an_unchanged_decision() -> None:
    main = pd.DataFrame({"indicated": [True, False, None], "mean_diff": [0.2, 0.01, 0.0]})
    upper = pd.DataFrame({"indicated": [True, False, None], "mean_diff": [-0.2, -0.01, 0.0]})
    assert same_decision(main, upper).tolist() == [False, True]


def test_completed_p10_without_new_exact_equals_p10() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run")
        metrics, results = pd.read_csv(run / "metrics.csv"), pd.read_csv(run / "results.csv")
        holes = results[(results["rank"] <= 10) & (results["label"] == "unjudged")][["query_id", "product_id"]]
        none_exact = holes.drop_duplicates().assign(label="Partial")
        completed = completed_p10(metrics, results, none_exact)
        exact_rows = metrics["relevance"] == "exact"
        assert np.allclose(completed[exact_rows], metrics.loc[exact_rows, "p10"])
        all_exact = none_exact.assign(label="Exact")
        assert np.allclose(completed_p10(metrics, results, all_exact)[exact_rows],
                           (metrics["p10"] + metrics["unjudged10"])[exact_rows])


def test_tie_aware_hits() -> None:
    distinct = [10 - i for i in range(15)]
    relevant = [i % 3 == 0 for i in range(15)]                  # relevant at ranks 1, 4, 7, 10, 13
    assert tie_aware_hits(distinct, relevant) == 4
    # ranks 1–8 distinct (relevant at 1 and 4), ranks 9–12 share one score with 2 relevant:
    # 2 of the 4 tied products fit into the top 10, so 2 · 2/4 = 1 expected hit from the group
    scores = [20, 19, 18, 17, 16, 15, 14, 13, 5, 5, 5, 5, 1]
    relevant = [True, False, False, True, False, False, False, False, True, False, True, False, True]
    assert tie_aware_hits(scores, relevant) == 2 + 1


def test_main_on_a_synthetic_run() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run")
        argv, sys.argv = sys.argv, ["significance", str(run)]
        try:
            significance.main()
        finally:
            sys.argv = argv
        table = pd.read_csv(run / "significance.csv")
        facts = json.loads((run / "significance.json").read_text())
        assert facts["holm_family"] == 8 and len(table) == 13
        assert facts["tested_types"]["semantic"]["queries"] == 6 and facts["tested_types"]["mixed"]["queries"] == 3
        assert table.loc[table["query_type"] == "structured", "p"].isna().all()
        short = pd.read_csv(run / "shortfall.csv")
        metrics = pd.read_csv(run / "metrics.csv")
        m = metrics[(metrics["relevance"] == "exact") & (metrics["condition"] == "structured")]
        pre = m[m["approach"] == "prefilter"].set_index("query_id")["returned"]
        post = m[m["approach"] == "postfilter"].set_index("query_id")["returned"]
        expected = (post < np.minimum(10, pre)).mean()
        got = short[(short["condition"] == "structured") & (short["k"] == 10)]["share_short"].iloc[0]
        assert np.isclose(got, expected)


def test_sensitivity_without_near_duplicates() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run")
        for name in ("metrics.csv", "results.csv"):              # give two queries the ids of second members
            frame = pd.read_csv(run / name)
            frame["query_id"] = frame["query_id"].replace({1: 151, 100: 314})
            frame.to_csv(run / name, index=False)
        argv, sys.argv = sys.argv, ["significance", str(run)]
        try:
            significance.main()
        finally:
            sys.argv = argv
        facts = json.loads((run / "significance.json").read_text())
        table = pd.read_csv(run / "significance.csv")
    assert "nodup" in facts["decisions_unchanged"] and "same_nodup" in table.columns


def test_unjudged_holes_are_reported_not_silently_skipped() -> None:
    """D-028 v2: holes exist but the sheet was not applied → no completed view, and the output says why."""
    cases = ({"mode": "all", "holes_total": 7}, "missing: 7 holes"), (None, "unknown"), \
            ({"mode": "all", "holes_total": 0}, "equals the main view")
    for facts_in, expected in cases:
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run(Path(tmp) / "run")
            if facts_in is not None:
                (run / "unjudged.json").write_text(json.dumps(facts_in))
            argv, sys.argv = sys.argv, ["significance", str(run)]
            try:
                significance.main()
            finally:
                sys.argv = argv
            facts = json.loads((run / "significance.json").read_text())
            columns = pd.read_csv(run / "significance.csv").columns
        assert facts["completed_view"].startswith(expected), facts["completed_view"]
        assert ("mean_diff_completed" in columns) == (expected == "equals the main view")


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print(f"ok  {name}")
