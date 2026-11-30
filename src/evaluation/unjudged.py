"""Unjudged products: P@K bounds, Filip's blind judging sheet and its evaluation (D-028 v2).

WANDS labels are not exhaustive: an approach can return a product that nobody judged for the query
(a "hole"). The main result counts holes as not relevant, so it uses WANDS labels only (D-016).

1. Bounds for every query (bounds.csv):  P@K upper = P@K + unjudged share@K
   (the unjudged share is also divided by K). Reported in every case.

2. Judging sheet (judging_sheet.xlsx + judging_key.csv + judging_examples.xlsx). The holes are all
   distinct (query, product) pairs that are unjudged and appear in the top 10 of any approach under any
   condition (a product returned under several conditions of one query is judged once).
   - At most BUDGET holes: Filip judges all of them ("all"), so P@10 with his labels is exact.
   - More than BUDGET: fallback, fixed before the run ("sample"): the holes of SAMPLE_PER_TYPE queries of
     each query group (drawn in the order structured, semantic only, semantic with mixed conditions,
     with SEED from the sorted ids); calibration and repeats then come from those queries too.
   The sheet is grouped by query (one query read once, its products together); the order of the queries
   and of the products within a query is shuffled with SEED; approach, rank and product id are never
   shown. Filip sees the query, the product name, classes, attributes and description.
   Hidden checks, also fixed before the run:
   - CALIBRATION pairs with a WANDS label (16 Exact, 16 Partial, 8 Irrelevant) from the top 10 of the
     queries that have holes, placed inside their query's group, so no group consists of calibration
     only. The scarcest label is filled first; only if a quota cannot be met there, other test queries
     are used (counted in unjudged.json). Measures: agreement with WANDS, direction (stricter or more
     lenient), drift from the first to the second half of the main part of the sheet;
   - REPEATS holes from the first half of the main part shown again after it: Filip's own consistency.
     Only the first judgment of a repeated hole is used.
   judging_key.csv says what each row is; Filip does not open it before he has finished.
   judging_examples.xlsx: labelled WANDS pairs of the 3 development queries (D-018) to read before
   judging; they are never test queries, so they cannot coincide with the sheet or the calibration.

3. After the judging (--apply): judgments.csv (Filip's label for every hole), judging_report.json
   (calibration and repeats) and
   - "all": completed.csv, P@10 per condition and approach with WANDS labels and with Filip's labels of
     the holes added (Exact, and Exact + Partial); significance.py tests the completed P@10 (Exact);
   - "sample": corrected.csv, per condition and approach over ALL queries:
       corrected P@10 = mean P@10 + mean unjudged share@10 × share of Exact among the judged holes of
       that approach and condition in the sampled queries.

Usage:
    python -m src.evaluation.unjudged results/<run_id>            # bounds + judging sheet
    python -m src.evaluation.unjudged results/<run_id> --apply    # after Filip filled column `judgment`
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

from src.db import ROOT, connect
from src.embeddings.embed import git_commit

KS = (5, 10, 20)
K_SHEET = 10             # holes are judged in the top 10 (primary cut-off, D-025)
BUDGET = 1000            # judge all holes up to this many pairs, else the fallback sample (a cost convention)
SAMPLE_PER_TYPE = 10     # fallback: queries per query group
CALIBRATION = {"Exact": 16, "Partial": 16, "Irrelevant": 8}
REPEATS = 20
EXAMPLES_PER_LABEL = 2   # per development query and label
SEED = 20261102
LABELS = ("Exact", "Partial", "Irrelevant")
SHEET, KEY, EXAMPLES = "judging_sheet.xlsx", "judging_key.csv", "judging_examples.xlsx"


def with_bounds(metrics: pd.DataFrame) -> pd.DataFrame:
    """metrics.csv plus p{K}_upper = P@K if every unjudged product in the top K were relevant."""
    table = metrics.copy()
    for k in KS:
        table[f"p{k}_upper"] = table[f"p{k}"] + table[f"unjudged{k}"]
    return table


def per_query(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One row per query and approach, averaged over all the query's conditions (the "all (query mean)"
    rows of bounds.csv; not the unit of D-026 v2, which is per query type, see significance.py)."""
    return table.groupby(["relevance", "approach", "query_id"])[columns].mean().reset_index()


def query_groups(metrics: pd.DataFrame) -> dict[int, str]:
    """structured / semantic_only / mixed (= semantic query that also runs with the two predicates)."""
    groups = {}
    for qid, rows in metrics.groupby("query_id"):
        if (rows["query_type"] == "structured").all():
            groups[int(qid)] = "structured"
        else:
            groups[int(qid)] = "mixed" if rows["condition"].str.startswith("mixed").any() else "semantic_only"
    return groups


def holes_in_top(results: pd.DataFrame) -> set[tuple[int, int]]:
    """All distinct unjudged (query, product) pairs in the top K_SHEET of any approach and condition."""
    top = results[(results["rank"] <= K_SHEET) & (results["label"] == "unjudged")]
    return {(int(q), int(p)) for q, p in zip(top["query_id"], top["product_id"])}


def sample_queries(groups: dict[int, str]) -> list[int]:
    """Fallback: SAMPLE_PER_TYPE query ids of each group, drawn from the sorted ids with SEED."""
    rng, chosen = random.Random(SEED), []
    for group in ("structured", "semantic_only", "mixed"):
        ids = sorted(q for q, g in groups.items() if g == group)
        chosen += rng.sample(ids, min(SAMPLE_PER_TYPE, len(ids)))
    return sorted(chosen)


def calibration_pairs(results: pd.DataFrame, primary: list[int], extra: list[int]) -> tuple[list, dict]:
    """WANDS-labelled pairs from the top K_SHEET: first from the `primary` queries (those with holes),
    spread with a cap per query; only if a quota is not met, one per query from the `extra` queries.
    The scarcest label is filled first. Returns the pairs and where they came from."""
    top = results[(results["rank"] <= K_SHEET) & results["label"].isin(LABELS)]
    candidates = sorted({(int(q), int(p), l) for q, p, l in zip(top["query_id"], top["product_id"], top["label"])})
    random.Random(SEED).shuffle(candidates)
    primary, extra = set(primary), set(extra) - set(primary)
    order = sorted(CALIBRATION, key=lambda l: (sum(c[2] == l and c[0] in primary for c in candidates), l))
    cap = max(1, math.ceil(sum(CALIBRATION.values()) / max(1, len(primary))))
    chosen, used, taken = [], {}, set()
    for queries, limit in ((primary, cap), (primary, len(candidates)), (extra, 1)):   # spread, fill, top up
        for label in order:
            for qid, pid, lab in candidates:
                if sum(c[2] == label for c in chosen) == CALIBRATION[label]:
                    break
                if lab == label and qid in queries and used.get(qid, 0) < limit and (qid, pid) not in taken:
                    chosen.append((qid, pid, lab))
                    used[qid] = used.get(qid, 0) + 1
                    taken.add((qid, pid))
    facts = {"calibration_target": CALIBRATION,
             "calibration": {l: sum(c[2] == l for c in chosen) for l in LABELS},
             "calibration_from_hole_queries": sum(c[0] in primary for c in chosen),
             "calibration_topped_up": sum(c[0] not in primary for c in chosen)}
    return chosen, facts


def sheet_rows(holes: set[tuple[int, int]], calibration: list[tuple[int, int, str]]) -> list[dict]:
    """The order of the sheet: shuffled query groups (holes + calibration), then the repeats."""
    rng = random.Random(SEED)
    items = {}
    for qid, pid in sorted(holes):
        items.setdefault(qid, []).append({"query_id": qid, "product_id": pid, "kind": "hole", "wands_label": ""})
    for qid, pid, label in calibration:
        items.setdefault(qid, []).append({"query_id": qid, "product_id": pid, "kind": "calibration",
                                          "wands_label": label})
    order = sorted(items)
    rng.shuffle(order)
    rows = []
    for qid in order:
        group = items[qid]
        rng.shuffle(group)
        rows += group
    first_half = [i for i, r in enumerate(rows) if r["kind"] == "hole" and i < len(rows) / 2]
    repeated = sorted(rng.sample(first_half, min(REPEATS, len(first_half))))
    repeats = [{**rows[i], "kind": "repeat", "first_row": i + 1} for i in repeated]
    rng.shuffle(repeats)
    rows += repeats
    for number, row in enumerate(rows, start=1):
        row["row"] = number
    return rows


def product_text(cur, qid: int, pid: int) -> dict:
    """What Filip sees for one row: query, product name, classes, attributes and description."""
    query, name, classes, attributes, description = cur.execute("""
        SELECT q.query_text, p.name,
               coalesce((SELECT string_agg(c.name, '; ' ORDER BY c.name)
                         FROM product_product_class pc JOIN product_class c USING (class_id)
                         WHERE pc.product_id = p.product_id), ''),
               coalesce((SELECT string_agg(key || ': ' || value, '; ' ORDER BY key)
                         FROM jsonb_each_text(p.attributes)), ''),
               coalesce(p.description, '')
        FROM wands_query q, product p
        WHERE q.query_id = %s AND p.product_id = %s
    """, (qid, pid)).fetchone()
    return {"query": query, "product_name": name, "product_classes": classes, "attributes": attributes,
            "description": description}


def fingerprint(query: str, product_name: str) -> str:
    """A short check that a sheet row still holds the pair the key says (rows can be moved in Excel)."""
    return hashlib.sha1(f"{query}\n{product_name}".encode()).hexdigest()[:12]


def write_xlsx(frame: pd.DataFrame, path: Path, widths: dict[str, int], validate: str | None = None) -> None:
    """An Excel sheet that is easy to read: wrapped text, fixed widths, frozen header, a list of labels."""
    frame.to_excel(path, index=False)
    book = load_workbook(path)
    sheet = book.active
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for index, column in enumerate(frame.columns, start=1):
        letter = sheet.cell(row=1, column=index).column_letter
        sheet.column_dimensions[letter].width = widths.get(column, 12)
        for cell in sheet[letter][1:]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        if column == validate:
            rule = DataValidation(type="list", formula1='"Exact,Partial,Irrelevant"', allow_blank=True)
            sheet.add_data_validation(rule)
            rule.add(f"{letter}2:{letter}{len(frame) + 1}")
    sheet.freeze_panes = "A2"
    book.save(path)


WIDTHS = {"row": 6, "query": 22, "product_name": 30, "product_classes": 18, "attributes": 40, "description": 70,
          "judgment": 12, "note": 20, "wands_label": 12}


def write_examples(run: Path) -> None:
    """Labelled WANDS pairs of the development queries (D-018), to read before judging."""
    dev = [q["query_id"] for q in json.loads((ROOT / "queries" / "dev_queries.json").read_text())["queries"]]
    rng, rows = random.Random(SEED), []
    with connect() as conn, conn.cursor() as cur:
        for qid in dev:
            labels = cur.execute("SELECT product_id, label::text FROM relevance_label WHERE query_id = %s ORDER BY product_id",
                                 (qid,)).fetchall()
            for label in LABELS:
                pids = [p for p, l in labels if l == label]
                for pid in sorted(rng.sample(pids, min(EXAMPLES_PER_LABEL, len(pids)))):
                    rows.append({**product_text(cur, qid, pid), "wands_label": label})
    write_xlsx(pd.DataFrame(rows), run / EXAMPLES, WIDTHS)


def write_sheet(run: Path, metrics: pd.DataFrame, results: pd.DataFrame, force: bool = False) -> dict:
    """Judging sheet and key for all holes (or the fallback sample); returns the facts for unjudged.json."""
    if not force and ((run / SHEET).exists() or (run / KEY).exists()):
        raise SystemExit(f"{run / SHEET} or {KEY} exists already: a filled sheet would be lost. "
                         "Use --apply to evaluate it, or --force to write a new, empty sheet.")
    groups = query_groups(metrics)
    all_holes = holes_in_top(results)
    mode = "all" if len(all_holes) <= BUDGET else "sample"
    scope = sorted(groups) if mode == "all" else sample_queries(groups)
    holes = {(q, p) for q, p in all_holes if q in scope}
    facts = {"mode": mode, "holes_total": len(all_holes), "holes_on_sheet": len(holes),
             "sample_query_ids": scope if mode == "sample" else None}
    if not holes:
        return {**facts, "sheet_rows": 0}
    hole_queries = sorted({q for q, _ in holes})
    calibration, calibration_facts = calibration_pairs(results, hole_queries, scope)
    if calibration_facts["calibration"] != CALIBRATION:
        print(f"warning: calibration {calibration_facts['calibration']} instead of {CALIBRATION}")
    rows = sheet_rows(holes, calibration)
    sheet = []
    with connect() as conn, conn.cursor() as cur:
        texts = {(r["query_id"], r["product_id"]): product_text(cur, r["query_id"], r["product_id"]) for r in rows}
    for r in rows:
        sheet.append({"row": r["row"], **texts[(r["query_id"], r["product_id"])], "judgment": "", "note": ""})
    write_xlsx(pd.DataFrame(sheet), run / SHEET, WIDTHS, validate="judgment")
    key = pd.DataFrame(rows)[["row", "query_id", "product_id", "kind", "wands_label"]]
    key["first_row"] = [r.get("first_row", "") for r in rows]
    key["fingerprint"] = [fingerprint(s["query"], s["product_name"]) for s in sheet]
    key.to_csv(run / KEY, index=False)
    write_examples(run)
    return {**facts, "hole_queries": len(hole_queries),
            "query_groups_on_sheet": len({r["query_id"] for r in rows if r["kind"] != "repeat"}),
            **calibration_facts, "repeats": sum(r["kind"] == "repeat" for r in rows), "sheet_rows": len(rows)}


def kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two yes/no ratings of the same items."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = (sum(a) / n) * (sum(b) / n) + (1 - sum(a) / n) * (1 - sum(b) / n)
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def read_sheet(run: Path) -> pd.DataFrame:
    """The filled sheet joined to the key, checked: every row once, the same pair as written, a valid label."""
    sheet = pd.read_excel(run / SHEET, dtype=str).fillna("")
    key = pd.read_csv(run / KEY, dtype={"first_row": "Int64", "wands_label": str})
    key["wands_label"] = key["wands_label"].fillna("")
    sheet["row"] = pd.to_numeric(sheet["row"], errors="coerce")
    if sheet["row"].duplicated().any() or set(sheet["row"]) != set(key["row"]):
        raise SystemExit("the sheet does not hold every row of the key exactly once (rows deleted or copied?)")
    rows = key.merge(sheet, on="row", validate="one_to_one")
    moved = rows[[fingerprint(q, p) != f for q, p, f in zip(rows["query"], rows["product_name"], rows["fingerprint"])]]
    if len(moved):
        raise SystemExit(f"row {moved['row'].iloc[0]} no longer holds the pair of the key (cells moved?)")
    rows["judgment"] = rows["judgment"].str.strip().str.capitalize()
    bad = rows[~rows["judgment"].isin(LABELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows without Exact / Partial / Irrelevant, e.g. row {bad['row'].iloc[0]}")
    return rows


def calibration_report(rows: pd.DataFrame) -> dict:
    """Agreement with WANDS (Exact vs not, three labels), drift between the halves, own consistency."""
    calibration = rows[rows["kind"] == "calibration"]
    filip = (calibration["judgment"] == "Exact").tolist()
    wands = (calibration["wands_label"] == "Exact").tolist()
    agree = calibration["judgment"] == calibration["wands_label"]
    half = (rows["kind"] != "repeat").sum() / 2                  # half of the main part, as for the repeats
    first = calibration["row"] <= half
    by_label = {label: {"first_half": float(agree[first & (calibration["wands_label"] == label)].mean()),
                        "second_half": float(agree[~first & (calibration["wands_label"] == label)].mean())}
                for label in LABELS}
    weights = calibration["wands_label"].value_counts(normalize=True)
    standardized = {h: sum(weights.get(l, 0) * by_label[l][h] for l in LABELS if by_label[l][h] == by_label[l][h])
                    for h in ("first_half", "second_half")}
    repeats = rows[rows["kind"] == "repeat"].merge(rows[["row", "judgment"]], left_on="first_row", right_on="row",
                                                   suffixes=("", "_first"))
    holes = rows[rows["kind"] == "hole"]
    return {
        "calibration_items": len(calibration),
        "exact_vs_not": {"both_exact": sum(f and w for f, w in zip(filip, wands)),
                         "filip_exact_wands_not": sum(f and not w for f, w in zip(filip, wands)),
                         "wands_exact_filip_not": sum(w and not f for f, w in zip(filip, wands)),
                         "neither": sum(not f and not w for f, w in zip(filip, wands))},
        "agreement_exact_vs_not": sum(f == w for f, w in zip(filip, wands)) / len(calibration) if filip else None,
        "kappa_exact_vs_not": kappa(filip, wands) if filip else None,
        "agreement_three_labels": float(agree.mean()) if len(agree) else None,
        "agreement_by_wands_label_and_half": by_label,
        "drift_standardized": standardized,      # per-label agreement weighted by the overall label mix
        "repeats": len(repeats),
        "repeat_same_label": float((repeats["judgment"] == repeats["judgment_first"]).mean()) if len(repeats) else None,
        "repeat_same_exact_vs_not": float(((repeats["judgment"] == "Exact") == (repeats["judgment_first"] == "Exact"))
                                          .mean()) if len(repeats) else None,
        "holes_judged": len(holes), "holes_by_label": holes["judgment"].value_counts().to_dict(),
    }


def top_hits(results: pd.DataFrame, relevant: set[tuple[int, int]], labels: tuple[str, ...]) -> pd.Series:
    """P@10 per (query, condition, approach): WANDS label in `labels`, or a hole in `relevant`."""
    top = results[results["rank"] <= K_SHEET]
    hit = [l in labels or (l == "unjudged" and (int(q), int(p)) in relevant)
           for q, p, l in zip(top["query_id"], top["product_id"], top["label"])]
    return top.assign(hit=hit).groupby(["query_id", "condition", "approach"])["hit"].sum() / K_SHEET


def completed(results: pd.DataFrame, judgments: pd.DataFrame) -> pd.DataFrame:
    """'all': P@10 per condition and approach, WANDS only and with Filip's labels of the holes added."""
    exact = {(q, p) for q, p, l in zip(judgments["query_id"], judgments["product_id"], judgments["label"]) if l == "Exact"}
    partial = {(q, p) for q, p, l in zip(judgments["query_id"], judgments["product_id"], judgments["label"])
               if l in ("Exact", "Partial")}
    columns = {"p10": top_hits(results, set(), ("Exact",)), "p10_completed": top_hits(results, exact, ("Exact",)),
               "p10_ep": top_hits(results, set(), ("Exact", "Partial")),
               "p10_ep_completed": top_hits(results, partial, ("Exact", "Partial"))}
    table = pd.DataFrame(columns).reset_index()
    return table.groupby(["condition", "approach"])[list(columns)].mean().reset_index()


def corrected(metrics: pd.DataFrame, results: pd.DataFrame, judgments: pd.DataFrame, sample: list[int]) -> pd.DataFrame:
    """'sample': mean P@10 over all queries + mean unjudged share@10 × share of Exact among the judged
    holes of that approach and condition in the sampled queries."""
    exact = {(q, p) for q, p, l in zip(judgments["query_id"], judgments["product_id"], judgments["label"]) if l == "Exact"}
    top = results[(results["rank"] <= K_SHEET) & (results["label"] == "unjudged") & results["query_id"].isin(sample)]
    top = top.assign(exact=[(int(q), int(p)) in exact for q, p in zip(top["query_id"], top["product_id"])])
    rate = top.groupby(["condition", "approach"])["exact"].agg(["mean", "size"])
    rows = metrics[metrics["relevance"] == "exact"]
    table = rows.groupby(["condition", "approach"])[["p10", "unjudged10"]].mean()
    table["exact_rate_holes"] = rate["mean"].reindex(table.index)
    table["judged_holes"] = rate["size"].reindex(table.index).fillna(0).astype(int)
    table["p10_corrected"] = table["p10"] + table["unjudged10"] * table["exact_rate_holes"].fillna(0.0)
    return table.reset_index()


def apply_judgments(run: Path) -> None:
    """Read the filled sheet: judgments.csv, judging_report.json and completed.csv or corrected.csv."""
    rows = read_sheet(run)
    holes = rows[rows["kind"] == "hole"][["query_id", "product_id", "judgment"]].rename(columns={"judgment": "label"})
    holes.to_csv(run / "judgments.csv", index=False)
    report = {"decision": "D-028 v2", **calibration_report(rows), "git_commit": git_commit()}
    (run / "judging_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "git_commit"}, indent=2))

    facts = json.loads((run / "unjudged.json").read_text())
    results = pd.read_csv(run / "results.csv")
    if facts["mode"] == "all":
        completed(results, holes).to_csv(run / "completed.csv", index=False)
        print(f"completed P@10 → {run / 'completed.csv'}")
    else:
        corrected(pd.read_csv(run / "metrics.csv"), results, holes, facts["sample_query_ids"]).to_csv(
            run / "corrected.csv", index=False)
        print(f"fallback sample: corrected P@10 → {run / 'corrected.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--apply", action="store_true", help="evaluate the filled judging sheet")
    parser.add_argument("--force", action="store_true", help="overwrite an existing judging sheet")
    args = parser.parse_args()
    if args.apply:
        apply_judgments(args.run)
        return

    metrics = pd.read_csv(args.run / "metrics.csv")
    table = with_bounds(metrics)
    columns = [c for k in KS for c in (f"p{k}", f"p{k}_upper", f"unjudged{k}")]
    by_condition = table.groupby(["relevance", "condition", "approach"])[columns].mean()
    overall = per_query(table, columns).groupby(["relevance", "approach"])[columns].mean()
    overall.index = pd.MultiIndex.from_tuples([(rel, "all (query mean)", app) for rel, app in overall.index],
                                              names=["relevance", "condition", "approach"])
    bounds = pd.concat([by_condition, overall]).reset_index()
    bounds.to_csv(args.run / "bounds.csv", index=False)

    facts = write_sheet(args.run, metrics, pd.read_csv(args.run / "results.csv"), args.force)
    share = overall.loc["exact", "unjudged10"].droplevel("condition")
    (args.run / "unjudged.json").write_text(json.dumps({
        "decision": "D-028 v2", "k_sheet": K_SHEET, "budget": BUDGET, "seed": SEED,
        "mean_unjudged10_by_approach": {a: round(float(v), 4) for a, v in share.items()},
        **facts, "git_commit": git_commit(),
    }, indent=2) + "\n")

    primary = bounds[(bounds["relevance"] == "exact")][["condition", "approach", "p10", "p10_upper", "unjudged10"]]
    print(primary.to_string(index=False, float_format="{:.3f}".format))
    print("\nmean unjudged share at K = 10: " + ", ".join(f"{a} {v:.3f}" for a, v in share.items()))
    print(f"judging: {facts['mode']}, {facts['holes_on_sheet']} holes, {facts['sheet_rows']} rows on the sheet")
    if facts["sheet_rows"]:
        print(f"read first: {args.run / EXAMPLES}; then judge {args.run / SHEET} "
              f"(do not open {KEY} before you have finished)")


if __name__ == "__main__":
    main()
