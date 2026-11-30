"""Exploratory break-even analysis (D-038, after the results): how many unjudged products would have to be
relevant before a test decision of D-026 v2 changes?

Why: the main result counts every unjudged product in a top 10 (a "hole") as not relevant, the stored upper
bound counts every hole as relevant. Both are extremes. Here every hole counts as p of a hit, and p is scanned
from 0 to 1. At p = 0 the script reproduces the main result, at p = 1 (scenario A) the stored upper bound.
It is a sensitivity scan, not a corrected result, not a new test, and nothing in the thesis is decided from it.

Assumption (a simplification the judged sample itself contradicts): in scenario S the expected share of Exact
products among the holes of an approach that receives the rate is p, and 0 for an approach that does not.
    A  common rate          all four approaches
    B  only vector holes    prefilter, postfilter, rrf (keyword holes stay not relevant)
    C  only keyword holes   keyword (vector holes stay not relevant)

For one list:  E[P@10](p) = P@10 + p · w_approach · U@10,  where U@10 = unjudged10 (holes in the top 10 / 10).
For a pair (A, B) the mean difference is linear in p:  mean_diff(p) = mean_diff_main + p · mean_unjudged_diff,
so the break-even rate (mean difference = 0) is  p* = − mean_diff_main / mean_unjudged_diff.

The decision: for every scenario and every grid value p = 0.00, 0.01, …, 1.00 the column
p10_be = p10 + p · w · unjudged10 is compared with significance.compare (the same function, the same pairs, the
same Holm family of 8 tests and the same sign matrices as the main run, drawn once with its seed). The first
grid value at which significance.same_decision is false is the "first change". The p-values belong to no real
labelling of the holes: the only reading is "if every hole counted as p of a hit, would the D-026 v2 rule give
the same answer?".

Comparison value r = share of Exact among the holes Filip judged in the fallback sample (judging_report.json),
also without the sampled query with the most Exact, and per approach pooled from corrected.csv.
Reading per scenario and tested pair (rule of the design written before the run; to be recorded as D-038):
    stable                 no decision change on the grid
    changes above r        first change at a grid p > r
    depends on the holes   first change at a grid p <= r

Checks (the script stops before writing anything if one fails; tolerance 1e-9):
    1. p = 0, every scenario: equal to significance.csv (mean_diff, ci_low, ci_high, p, p_holm, indicated, label);
    2. p = 1, scenario A: equal to the *_upper columns of significance.csv, and the mean of p10 + unjudged10 per
       condition × approach equals p10_upper in bounds.csv;
    3. linearity: mean_diff(p) = mean_diff_main + p · mean_unjudged_diff for every scenario × pair × p;
    4. construction: in B the pairs without keyword equal A, in C they equal the main result (mean_diff and raw p).

Reads only aggregates of results/<run_id>/ (metrics.csv, significance.csv, bounds.csv, corrected.csv,
judgments.csv as counts per query, judging_report.json, unjudged.json); prints counts and aggregates only.
Deterministic: fixed seed of significance.py, exact grid steps i / 100. Runs about 10 s, needs no database.

Usage:  python -m src.evaluation.breakeven results/<run_id> [--force]
Output: results/<run_id>/breakeven.csv (scenario × pair × grid p), breakeven_summary.csv (scenario × pair),
        breakeven.json (parameters, checks, comparison values), breakeven.md (Czech appendix table).
        In the CSVs "none" means: no p* in [0, 1], or no decision change on the grid.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.embeddings.embed import git_commit
from src.evaluation.significance import (
    DESCRIBED,
    METRIC,
    PERMUTATIONS,
    RELEVANCE,
    SEED,
    TESTED,
    compare,
    draw_signs,
    per_query,
    same_decision,
)
from src.evaluation.tables_cs import APPROACHES, NBSP, SHORT, TYPE, num, table

# weight w of each approach per scenario: 1 = its holes get the rate p, 0 = its holes stay not relevant
SCENARIOS = {
    "A": {"keyword": 1, "prefilter": 1, "postfilter": 1, "rrf": 1},
    "B": {"keyword": 0, "prefilter": 1, "postfilter": 1, "rrf": 1},
    "C": {"keyword": 1, "prefilter": 0, "postfilter": 0, "rrf": 0},
}
SCENARIO_NAMES = {"A": "common rate for all approaches", "B": "only the holes of the vector approaches",
                  "C": "only the holes of keyword search"}
STEPS = 100                      # grid p = i / STEPS, i = 0 … STEPS (exact decimal steps)
TOLERANCE = 1e-9                 # values of the stored results went through CSV
KEY = ["query_type", "approach_a", "approach_b"]
GRID_COLUMNS = ["scenario", "query_type", "approach_a", "approach_b", "p_grid", "mean_diff", "ci_low", "ci_high",
                "p", "p_holm", "indicated", "label", "same_as_main"]
OUTPUTS = ("breakeven.csv", "breakeven_summary.csv", "breakeven.json", "breakeven.md")
NONE = "none"


def expected_p10(metrics: pd.DataFrame, weights: dict[str, int], p: float) -> pd.Series:
    """Formula (1): P@10 + p · w_approach · U@10 for every row of metrics.csv."""
    return metrics["p10"] + p * metrics["approach"].map(weights) * metrics["unjudged10"]


def unjudged_shift(metrics: pd.DataFrame, weights: dict[str, int]) -> dict[tuple, float]:
    """Formula (2): mean over queries of w_A · U_A − w_B · U_B for every pair (query values as in significance)."""
    shift = {}
    for query_type, (conditions, pairs) in {**TESTED, **DESCRIBED}.items():
        values = per_query(metrics, conditions, "unjudged10")
        for a, b in pairs:
            shift[(query_type, a, b)] = float((weights[a] * values[a] - weights[b] * values[b]).mean())
    return shift


def flag(value) -> str:
    """True / False / "" (described only) for a decision read from a CSV or computed here."""
    return "" if value is None or pd.isna(value) else str(value)


def max_diff(a, b) -> float:
    """Largest absolute difference of two float arrays; inf if they have NaN in different places."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    both = ~np.isnan(a)
    return float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0


def numbers_check(name: str, ours: pd.DataFrame, theirs: pd.DataFrame, pairs: dict[str, str]) -> dict:
    """Compare numeric columns (ours → theirs) of two frames whose rows are already matched."""
    worst = max(max_diff(ours[a], theirs[b]) for a, b in pairs.items())
    return {"check": name, "values": len(ours) * len(pairs), "max_abs_diff": worst, "passed": worst <= TOLERANCE}


def flags_check(name: str, ours: pd.Series, theirs: pd.Series) -> dict:
    """Compare decisions or labels (as text) of two matched columns."""
    mismatches = int(sum(flag(x) != flag(y) for x, y in zip(ours, theirs, strict=True)))
    return {"check": name, "values": len(ours), "mismatches": mismatches, "passed": mismatches == 0}


def matched(ours: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """Our 13 rows next to the stored ones, matched on query type and pair (not on order)."""
    both = ours.merge(stored, on=KEY, suffixes=("", "_stored"), validate="one_to_one")
    if len(both) != len(ours) or len(both) != len(stored):
        raise SystemExit(f"pairs do not match significance.csv ({len(ours)} computed, {len(stored)} stored)")
    return both


def run_checks(grid: pd.DataFrame, main_table: pd.DataFrame, stored: pd.DataFrame, bounds: pd.DataFrame,
               metrics: pd.DataFrame, shifts: dict) -> list[dict]:
    """Checks 1–4 of the design; returns one record per check (the caller stops if one failed)."""
    checks = []
    numeric = ["mean_diff", "ci_low", "ci_high", "p", "p_holm"]
    for scenario in SCENARIOS:                                          # 1. p = 0 reproduces the main result
        zero = matched(grid[(grid["scenario"] == scenario) & (grid["p_grid"] == 0.0)], stored)
        tested = zero["query_type"].isin(list(TESTED))
        checks.append(numbers_check(f"1 p=0 {scenario}: numbers = significance.csv", zero,
                                    zero, {c: f"{c}_stored" for c in numeric}))
        checks.append(flags_check(f"1 p=0 {scenario}: indicated = significance.csv",
                                  zero.loc[tested, "indicated"], zero.loc[tested, "indicated_stored"]))
        checks.append(flags_check(f"1 p=0 {scenario}: label = significance.csv", zero["label"], zero["label_stored"]))

    one = matched(grid[(grid["scenario"] == "A") & (grid["p_grid"] == 1.0)], stored)   # 2. p = 1 = upper bound
    tested = one["query_type"].isin(list(TESTED))
    upper = {c: f"{c}_upper" for c in ["mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "p_holm"]}
    checks.append(numbers_check("2 p=1 A: numbers = *_upper of significance.csv", one, one, upper))
    checks.append(flags_check("2 p=1 A: indicated = indicated_upper",
                              one.loc[tested, "indicated"], one.loc[tested, "indicated_upper"]))
    checks.append(flags_check("2 p=1 A: label = label_upper", one["label"], one["label_upper"]))
    exact = metrics[metrics["relevance"] == RELEVANCE]
    ours = (exact["p10"] + exact["unjudged10"]).groupby([exact["condition"], exact["approach"]]).mean()
    ours = ours.rename("p10_upper_here").reset_index()
    theirs = bounds[(bounds["relevance"] == RELEVANCE) & (bounds["condition"] != "all (query mean)")]
    both = ours.merge(theirs, on=["condition", "approach"], validate="one_to_one")
    if len(both) != len(ours) or len(both) != len(theirs):
        raise SystemExit("conditions × approaches do not match bounds.csv")
    checks.append(numbers_check("2 p=1 A: mean p10 + unjudged10 = bounds.csv p10_upper", both, both,
                                {"p10_upper_here": "p10_upper"}))

    base = main_table.set_index(KEY)["mean_diff"]                      # 3. linearity in p
    expected = [base[tuple(r[KEY])] + r["p_grid"] * shifts[r["scenario"]][tuple(r[KEY])] for _, r in grid.iterrows()]
    worst = max_diff(grid["mean_diff"], expected)
    checks.append({"check": "3 linearity: mean_diff(p) = mean_diff_main + p · mean_unjudged_diff",
                   "values": len(grid), "max_abs_diff": worst, "passed": worst <= TOLERANCE})

    no_keyword = grid[grid["approach_a"] != "keyword"]                 # 4. construction of B and C
    a = no_keyword[no_keyword["scenario"] == "A"].set_index(KEY + ["p_grid"]).sort_index()
    b = no_keyword[no_keyword["scenario"] == "B"].set_index(KEY + ["p_grid"]).sort_index()
    c = no_keyword[no_keyword["scenario"] == "C"].set_index(KEY + ["p_grid"]).sort_index()
    checks.append(numbers_check("4 B = A for pairs without keyword (mean_diff, raw p)", b, a,
                                {"mean_diff": "mean_diff", "p": "p"}))
    main_rows = main_table.set_index(KEY)
    main_c = main_rows.loc[[k[:3] for k in c.index]]
    checks.append(numbers_check("4 C = main for pairs without keyword (mean_diff, raw p)", c.reset_index(),
                                main_c.reset_index(), {"mean_diff": "mean_diff", "p": "p"}))
    return checks


def sample_rate(run: Path, corrected: pd.DataFrame) -> dict:
    """Comparison values: share of Exact among the judged holes, overall, without the query with the most
    Exact (counts only, the query is not named), and per approach pooled over the conditions of corrected.csv."""
    report = json.loads((run / "judging_report.json").read_text())
    judgments = pd.read_csv(run / "judgments.csv")
    exact, judged = report["holes_by_label"]["Exact"], report["holes_judged"]
    counts = judgments.assign(exact=judgments["label"] == "Exact").groupby("query_id")["exact"].agg(["sum", "size"])
    if len(judgments) != judged or int(counts["sum"].sum()) != exact:
        raise SystemExit("judgments.csv does not match the counts in judging_report.json")
    top = counts["sum"].idxmax()                                       # first of equal maxima (sorted ids)
    top_exact, top_judged = int(counts.loc[top, "sum"]), int(counts.loc[top, "size"])
    cells = corrected[corrected["judged_holes"] > 0]                   # a cell with 0 judged holes has no rate
    per_approach = {}
    for approach, rows in cells.groupby("approach"):
        occurrences = int(rows["judged_holes"].sum())
        per_approach[approach] = {"rate": float((rows["exact_rate_holes"] * rows["judged_holes"]).sum() / occurrences),
                                  "judged_hole_occurrences": occurrences}
    return {"exact": exact, "judged": judged, "r": exact / judged,
            "exact_in_query_with_most_exact": top_exact, "judged_in_query_with_most_exact": top_judged,
            "r_without_query_with_most_exact": (exact - top_exact) / (judged - top_judged),
            "queries_with_judged_holes": len(counts),
            "per_approach_pooled": per_approach, "kappa_exact_vs_not": report["kappa_exact_vs_not"],
            "note": "r counts distinct query–product pairs; the per-approach rates count hole occurrences in lists"}


def summarise(grid: pd.DataFrame, main_table: pd.DataFrame, shifts: dict, r: float) -> pd.DataFrame:
    """One row per scenario × pair: p*, first decision change on the grid and the reading of D-038."""
    rows = []
    for scenario in SCENARIOS:
        for _, m in main_table.iterrows():
            key = tuple(m[KEY])
            shift = shifts[scenario][key]
            p_star_raw = -m["mean_diff"] / shift if shift != 0 else float("nan")
            row = {"scenario": scenario, **dict(zip(KEY, key, strict=True)), "tested": m["query_type"] in TESTED,
                   "mean_diff_main": m["mean_diff"], "mean_unjudged_diff": shift, "p_star_raw": p_star_raw,
                   "p_star": p_star_raw if 0 <= p_star_raw <= 1 else NONE, "label_main": m["label"]}
            if row["tested"]:
                path = grid[(grid["scenario"] == scenario) & (grid[KEY] == list(key)).all(axis=1)]
                path = path.sort_values("p_grid")
                same = path["same_as_main"].astype(bool)               # tested rows always hold True / False
                changed = path[~same]
                relabelled = path[path["label"] != m["label"]]
                at_1 = path[path["p_grid"] == 1.0].iloc[0]
                if changed.empty:
                    first, back, raw, adjusted, reading = NONE, False, float("nan"), float("nan"), "stable"
                else:
                    first = changed.iloc[0]["p_grid"]
                    back = bool(same[path["p_grid"] > first].any())
                    raw, adjusted = changed.iloc[0]["p"], changed.iloc[0]["p_holm"]
                    reading = "changes above r" if first > r else "depends on the holes"
                row.update({"p_first_change": first, "changes_back": back, "p_raw_at_change": raw,
                            "p_holm_at_change": adjusted, "decision_at_1": at_1["label"],
                            "p_first_label_change": NONE if relabelled.empty else relabelled.iloc[0]["p_grid"],
                            "reading": reading})
            else:
                row.update({"p_first_change": "", "changes_back": "", "p_raw_at_change": float("nan"),
                            "p_holm_at_change": float("nan"), "decision_at_1": "", "p_first_label_change": "",
                            "reading": "described only"})
            rows.append(row)
    return pd.DataFrame(rows)


def cell(row: pd.Series) -> str:
    """Appendix cell "p* / first change" with a decimal comma; "nenastane" = none in [0; 1] or no change."""
    p_star = "nenastane" if row["p_star"] == NONE else num(row["p_star"], 2)
    if not row["tested"]:
        return f"{p_star} / —"
    if row["p_first_change"] == NONE:
        return f"{p_star} / nenastane"
    return f"{p_star} / {num(row['p_first_change'], 2)}" + ("*" if row["changes_back"] else "")


def signed(x: float) -> str:
    """ΔP@10 with two decimals and a sign; a difference that rounds to zero is shown as 0,00 (no misleading +)."""
    text = num(x, 2, sign=True)
    return "0,00" if text == "+0,00" else text


def appendix(summary: pd.DataFrame, rate: dict) -> str:
    """Czech appendix table: 13 pairs × scenarios A, B, C."""
    by = summary.set_index(["scenario"] + KEY)
    rows = []
    for _, m in summary[summary["scenario"] == "A"].iterrows():
        key = tuple(m[KEY])
        rows.append([TYPE[m["query_type"]], f"{SHORT[m['approach_a']]} − {SHORT[m['approach_b']]}",
                     signed(m["mean_diff_main"])] + [cell(by.loc[(s, *key)]) for s in SCENARIOS])
    pooled = rate["per_approach_pooled"]
    per = ", ".join(f"{SHORT[a]} {num(pooled[a]['rate'], 2)} ({pooled[a]['judged_hole_occurrences']} výskytů)"
                    for a in APPROACHES if a in pooled)        # thesis order: keyword, prefilter, postfilter, rrf
    # Czech wording follows the thesis glossary: neohodnocené produkty (holes), základní přístup (keyword),
    # explorační analýza; the internal decision number is not printed.
    # the legend of the asterisk is printed only when a decision really returns to the main one at a higher p
    star = (f"* = rozhodnutí se při vyšším p opět vrátí k{NBSP}hlavnímu; "
            if any(bool(x) for x in summary["changes_back"]) else "")
    note = ("p = předpokládaný podíl relevantních (Exact) mezi neohodnocenými produkty v prvních deseti "
            "výsledcích. A = stejný podíl u všech přístupů, B = jen u přístupů s vektorovým vyhledáváním "
            "(předběžná a dodatečná filtrace, RRF), C = jen u základního přístupu; p* = podíl, při kterém je "
            "průměrný rozdíl nulový; první změna = nejmenší p na mřížce po 0,01, při kterém Holmův test osmi "
            f"dvojic rozhodne jinak než v hlavním výsledku; {star}"
            f"u{NBSP}strukturovaných dotazů se netestuje (jen popis). Podíl Exact mezi dodatečně "
            f"ohodnocenými produkty ve vzorku r = {num(rate['r'], 2)} ({rate['exact']} z{NBSP}{rate['judged']}; "
            f"bez dotazu s{NBSP}nejvíce Exact {num(rate['r_without_query_with_most_exact'], 2)}); podle přístupu "
            f"{per}. Explorační analýza citlivosti na předpokládaný podíl p, provedená po zmrazení, mimo Holmovu "
            f"korekci hlavního výsledku; nejde o{NBSP}opravený výsledek ani o{NBSP}nový test. Vlastní zpracování.")
    header = ["Typ dotazu", "Dvojice", "ΔP@10 (hlavní)", "A: p* / první změna", "B: p* / první změna",
              "C: p* / první změna"]
    return table("Podíl relevantních neohodnocených produktů, při kterém se změní rozhodnutí testu "
                 "(explorační analýza)", "breakeven", header, rows, note, "|---|---|---:|---:|---:|---:|")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--force", action="store_true", help="overwrite existing breakeven outputs")
    args = parser.parse_args()
    run = args.run
    existing = [name for name in OUTPUTS if (run / name).exists()]
    if existing and not args.force:
        raise SystemExit(f"{', '.join(existing)} already exist in {run}; use --force to overwrite them")
    commit = git_commit()
    facts = json.loads((run / "unjudged.json").read_text())
    if facts.get("mode") != "sample":
        raise SystemExit(f"unjudged.json mode is {facts.get('mode')!r}, not 'sample': a completed view exists, "
                         "so this analysis is not the right check")
    metrics = pd.read_csv(run / "metrics.csv")
    stored = pd.read_csv(run / "significance.csv")
    bounds = pd.read_csv(run / "bounds.csv")
    corrected = pd.read_csv(run / "corrected.csv")

    signs = draw_signs(metrics)                    # once, as in the main run: the same signs at every p
    main_table = compare(metrics, METRIC, signs)
    shifts = {s: unjudged_shift(metrics, w) for s, w in SCENARIOS.items()}
    tables = []
    for scenario, weights in SCENARIOS.items():
        for i in range(STEPS + 1):
            p = i / STEPS
            result = compare(metrics.assign(p10_be=expected_p10(metrics, weights, p)), "p10_be", signs)
            result["same_as_main"] = same_decision(main_table, result)
            tables.append(result.assign(scenario=scenario, p_grid=p))
        print(f"scenario {scenario}: {STEPS + 1} grid values done")
    grid = pd.concat(tables, ignore_index=True)

    checks = run_checks(grid, main_table, stored, bounds, metrics, shifts)
    for c in checks:
        detail = f"max |diff| {c['max_abs_diff']:.2e}" if "max_abs_diff" in c else f"mismatches {c['mismatches']}"
        print(f"{'passed' if c['passed'] else 'FAILED'}  {c['check']}  ({c['values']} values, {detail})")
    if not all(c["passed"] for c in checks):
        raise SystemExit("a check failed: the stored results and the current code disagree; nothing written")

    rate = sample_rate(run, corrected)
    summary = summarise(grid, main_table, shifts, rate["r"])
    sampled = len(facts["sample_query_ids"])
    caveats = [
        "one assessor (Filip)",
        f"kappa Exact vs not against WANDS {rate['kappa_exact_vs_not']:.2f} on the calibration pairs",
        "text-only judging, 'neověřitelné → Partial' (stricter than WANDS, whose annotators saw images)",
        f"{sampled} sampled queries, holes judged in {rate['queries_with_judged_holes']} of them, not 273",
        "few judged holes per approach",
        "holes clustered in queries, so no simple interval for r",
    ]
    grid[GRID_COLUMNS].to_csv(run / "breakeven.csv", index=False)
    summary.to_csv(run / "breakeven_summary.csv", index=False)
    (run / "breakeven.md").write_text(appendix(summary, rate))
    (run / "breakeven.json").write_text(json.dumps({
        "decision": "D-038", "script": "src/evaluation/breakeven.py", "exploratory": True,
        "assumption": "in scenario S the expected share of Exact among the holes of an approach with weight 1 is p, "
                      "0 for an approach with weight 0; a simplification, not an estimate",
        "scenarios": {s: {"name": SCENARIO_NAMES[s], "weights": w} for s, w in SCENARIOS.items()},
        "grid": {"from": 0.0, "to": 1.0, "step": 1 / STEPS, "values": STEPS + 1},
        "metric": METRIC, "relevance": RELEVANCE, "seed": SEED, "permutations": PERMUTATIONS,
        "holm_family": int(main_table["indicated"].notna().sum()), "tolerance": TOLERANCE,
        "checks": checks, "sample_rate": rate, "reading_threshold": rate["r"],
        "caveats": caveats,
        "main_run": run.name, "sha256": {"metrics.csv": sha256(run / "metrics.csv"),
                                         "significance.csv": sha256(run / "significance.csv")},
        "git_commit": commit}, indent=2) + "\n")

    shown = summary[summary["tested"]][["scenario", "query_type", "approach_a", "approach_b", "mean_diff_main",
                                        "p_star", "p_first_change", "changes_back", "p_raw_at_change",
                                        "p_holm_at_change", "decision_at_1", "reading"]]
    with pd.option_context("display.width", 240, "display.max_columns", 20):
        print(shown.to_string(index=False, float_format="{:.4f}".format))
        described = summary[~summary["tested"]][["scenario", "query_type", "approach_a", "approach_b",
                                                 "mean_diff_main", "p_star"]]
        print(described.to_string(index=False, float_format="{:.4f}".format))
    print(f"r = {rate['r']:.4f} ({rate['exact']} of {rate['judged']}); without the query with the most Exact "
          f"{rate['r_without_query_with_most_exact']:.4f}; per approach "
          + ", ".join(f"{a} {v['rate']:.4f} (n = {v['judged_hole_occurrences']})"
                      for a, v in rate["per_approach_pooled"].items()))
    print(f"git {commit}; output → {', '.join(str(run / name) for name in OUTPUTS)}")


if __name__ == "__main__":
    main()
