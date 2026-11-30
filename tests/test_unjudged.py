"""Checks of src/evaluation/unjudged.py (D-028 v2) on made-up data; no database needed.

Run from the repository root:
    python -m tests.test_unjudged
"""

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

from src.evaluation import significance, unjudged
from src.evaluation.unjudged import (CALIBRATION, KEY, REPEATS, SHEET, calibration_pairs, corrected, fingerprint,
                                     holes_in_top, kappa, query_groups, sample_queries, sheet_rows, write_sheet)
from tests.synthetic_run import make_run


def expect_stop(function, *args) -> None:
    try:
        function(*args)
    except SystemExit:
        return
    raise AssertionError(f"{function.__name__} should have stopped")


def test_query_groups_and_fallback_sample() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run", structured=12, semantic_only=12, mixed=12)
        groups = query_groups(pd.read_csv(run / "metrics.csv"))
    assert sorted(set(groups.values())) == ["mixed", "semantic_only", "structured"]
    sample = sample_queries(groups)
    assert len(sample) == 30 and sample == sample_queries(groups)               # same draw every time
    assert all(sum(groups[q] == g for q in sample) == 10 for g in ("structured", "semantic_only", "mixed"))


def test_calibration_quotas_spread_and_only_in_hole_queries() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run", structured=20, semantic_only=20, mixed=20)
        results = pd.read_csv(run / "results.csv")
    queries = sorted(results["query_id"].unique())
    chosen, facts = calibration_pairs(results, queries, queries)
    assert facts["calibration"] == CALIBRATION and facts["calibration_topped_up"] == 0
    assert len({c[0] for c in chosen}) == len(chosen)                          # one per query (60 queries)
    few, facts = calibration_pairs(results, queries[:10], queries)              # 10 hole queries: at most 4 each,
    assert facts["calibration"] == CALIBRATION                                  # all from them if possible
    assert facts["calibration_from_hole_queries"] == 40 and {c[0] for c in few} <= set(queries[:10])


def test_scarce_label_is_filled_first() -> None:
    # 2 queries, each with 1 Irrelevant and many Exact / Partial: Irrelevant must not be crowded out
    rows = [(q, "semantic", "keyword", r, q * 100 + r, 1.0, "Irrelevant" if r == 1 else ("Exact" if r % 2 else "Partial"))
            for q in (1, 2) for r in range(1, 11)]
    results = pd.DataFrame(rows, columns=["query_id", "condition", "approach", "rank", "product_id", "score", "label"])
    _, facts = calibration_pairs(results, [1, 2], [1, 2])
    assert facts["calibration"]["Irrelevant"] == 2


def test_no_query_group_holds_calibration_only() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run", structured=47, semantic_only=95, mixed=131, unjudged_share=0.01)
        results = pd.read_csv(run / "results.csv")
    holes = holes_in_top(results)
    hole_queries = sorted({q for q, _ in holes})
    calibration, _ = calibration_pairs(results, hole_queries, sorted(results["query_id"].unique()))
    groups = {}
    for r in sheet_rows(holes, calibration):
        if r["kind"] != "repeat":
            groups.setdefault(r["query_id"], set()).add(r["kind"])
    assert all("hole" in kinds for kinds in groups.values())


def test_sheet_order_groups_and_repeats() -> None:
    holes = {(q, p) for q in range(1, 41) for p in (q * 10, q * 10 + 1, q * 10 + 2)}   # 120 holes, 40 queries
    calibration = [(q, q * 10 + 5, "Exact") for q in range(1, 11)]
    rows = sheet_rows(holes, calibration)
    main = [r for r in rows if r["kind"] != "repeat"]
    repeats = [r for r in rows if r["kind"] == "repeat"]
    assert len(main) == 130 and len(repeats) == REPEATS
    seen, previous = set(), None                     # every query appears as one block in the main part
    for r in main:
        if r["query_id"] != previous:
            assert r["query_id"] not in seen
            seen.add(r["query_id"])
            previous = r["query_id"]
    for r in repeats:                                # repeats point to holes in the first half of the main part
        first = rows[r["first_row"] - 1]
        assert first["kind"] == "hole" and (first["query_id"], first["product_id"]) == (r["query_id"], r["product_id"])
        assert r["first_row"] <= len(main) / 2 + 1
    assert [r["row"] for r in rows] == list(range(1, len(rows) + 1))
    assert sheet_rows(holes, calibration) == rows    # same order every time (seed)


def test_kappa() -> None:
    assert kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # 8 items, observed agreement 6/8 = 0.75, both say yes half the time: expected 0.5 → kappa 0.5
    a = [True, True, True, True, False, False, False, False]
    b = [True, True, True, False, True, False, False, False]
    assert abs(kappa(a, b) - 0.5) < 1e-12


def filled_run(tmp: str, judge) -> Path:
    """A synthetic run with a key and an Excel sheet filled by `judge(row) -> label` (no database)."""
    run = make_run(Path(tmp) / "run")
    results = pd.read_csv(run / "results.csv")
    holes = holes_in_top(results)
    calibration, _ = calibration_pairs(results, sorted({q for q, _ in holes}), sorted(results["query_id"].unique()))
    rows = sheet_rows(holes, calibration)
    sheet = pd.DataFrame({"row": [r["row"] for r in rows], "query": [f"q{r['query_id']}" for r in rows],
                          "product_name": [f"p{r['product_id']}" for r in rows],
                          "judgment": [judge(r) for r in rows], "note": ""})
    sheet.to_excel(run / SHEET, index=False)
    key = pd.DataFrame(rows)[["row", "query_id", "product_id", "kind", "wands_label"]]
    key["first_row"] = [r.get("first_row", "") for r in rows]
    key["fingerprint"] = [fingerprint(q, p) for q, p in zip(sheet["query"], sheet["product_name"])]
    key.to_csv(run / KEY, index=False)
    (run / "unjudged.json").write_text(json.dumps({"mode": "all", "holes_total": len(holes)}))
    return run


def test_apply_judgments() -> None:
    def judge(r):   # agrees with WANDS, calls holes Exact (in lower case), a repeat gets a different label
        return r["wands_label"] if r["kind"] == "calibration" else ("Partial" if r["kind"] == "repeat" else "exact ")
    with tempfile.TemporaryDirectory() as tmp:
        run = filled_run(tmp, judge)
        unjudged.apply_judgments(run)
        judgments = pd.read_csv(run / "judgments.csv")
        report = json.loads((run / "judging_report.json").read_text())
        table = pd.read_csv(run / "completed.csv")
        key = pd.read_csv(run / KEY)
    assert len(judgments) == (key["kind"] == "hole").sum() and set(judgments["label"]) == {"Exact"}   # first label
    assert report["agreement_three_labels"] == 1.0 and report["agreement_exact_vs_not"] == 1.0
    assert report["repeat_same_label"] == 0.0
    assert (table["p10_completed"] >= table["p10"]).all() and (table["p10_ep_completed"] >= table["p10_ep"]).all()


def test_apply_stops_on_a_broken_sheet() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run = filled_run(tmp, lambda r: "Exakt")                       # a typo
        expect_stop(unjudged.apply_judgments, run)
    with tempfile.TemporaryDirectory() as tmp:
        run = filled_run(tmp, lambda r: "Exact")
        sheet = pd.read_excel(run / SHEET)
        sheet.drop(index=3).to_excel(run / SHEET, index=False)          # a deleted row
        expect_stop(unjudged.apply_judgments, run)
    with tempfile.TemporaryDirectory() as tmp:
        run = filled_run(tmp, lambda r: "Exact")
        sheet = pd.read_excel(run / SHEET)
        sheet.loc[[0, 1], "product_name"] = sheet.loc[[1, 0], "product_name"].values   # cells moved
        sheet.to_excel(run / SHEET, index=False)
        expect_stop(unjudged.apply_judgments, run)


def test_existing_sheet_is_not_overwritten() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run = filled_run(tmp, lambda r: "Exact")
        expect_stop(write_sheet, run, pd.read_csv(run / "metrics.csv"), pd.read_csv(run / "results.csv"))


def test_corrected_estimate() -> None:
    metrics = pd.DataFrame({"query_id": [1, 2], "condition": "semantic", "approach": "keyword", "relevance": "exact",
                            "p10": [0.4, 0.2], "unjudged10": [0.2, 0.4]})
    results = pd.DataFrame({"query_id": [1, 1], "condition": "semantic", "approach": "keyword", "rank": [3, 7],
                            "product_id": [11, 12], "label": "unjudged"})
    judgments = pd.DataFrame({"query_id": [1, 1], "product_id": [11, 12], "label": ["Exact", "Irrelevant"]})
    table = corrected(metrics, results, judgments, sample=[1])
    # mean P@10 0.3 over both queries + mean unjudged 0.3 × Exact rate 1/2 among the sampled holes = 0.45
    assert abs(table["p10_corrected"].iloc[0] - 0.45) < 1e-12


def test_completed_view_only_when_all_holes_were_judged() -> None:
    for mode, expected in (("all", True), ("sample", False)):
        with tempfile.TemporaryDirectory() as tmp:
            run = filled_run(tmp, lambda r: "Exact")
            unjudged.apply_judgments(run)
            (run / "unjudged.json").write_text(json.dumps({"mode": mode, "holes_total": 1}))
            argv, sys.argv = sys.argv, ["significance", str(run)]
            try:
                significance.main()
            finally:
                sys.argv = argv
            assert ("mean_diff_completed" in pd.read_csv(run / "significance.csv").columns) == expected


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print(f"ok  {name}")
