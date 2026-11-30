"""Timed judging trial on the development queries: how many seconds Filip needs per sheet row (D-028 v2).

Why: unjudged.py judges all holes up to BUDGET pairs, and BUDGET is frozen with the tag queries-frozen.
Nobody has measured the judging rate (the repo holds three different guesses), so a short timed trial
on pairs that are never test queries (the 3 development queries, D-018) sets BUDGET from Filip's own
time limit:   BUDGET = time limit in hours × 3,600 / seconds per row − 60   (40 calibration + 20 repeats).

The sheet looks like the real one: the products in the top 10 of any approach in a development run,
grouped by query, shuffled, approach and rank hidden. Pairs shown with their label in
judging_examples.xlsx are left out, so no row gives its label away. The WANDS label of each row is in
timing_key.csv (do not open it before the end); after the trial the agreement with WANDS is printed
as a by-product (development queries only, never reported as calibration).

Usage:
    python -m src.evaluation.timing_trial results/<dev_run_id>                # writes results/judging-trial/
    (judge rows in order for 15 minutes with a timer, save the sheet, note the minutes)
    python -m src.evaluation.timing_trial results/<dev_run_id> --minutes 15   # rate and BUDGET options
"""

import argparse
import json
import math
import random
from pathlib import Path

import pandas as pd

from src.db import ROOT, connect
from src.embeddings.embed import git_commit
from src.evaluation.unjudged import (EXAMPLES_PER_LABEL, LABELS, SEED, WIDTHS, K_SHEET, product_text,
                                     write_examples, write_xlsx)

OUT = ROOT / "results" / "judging-trial"
SHEET, KEY = "timing_sheet.xlsx", "timing_key.csv"
HIDDEN_ROWS = 60                 # 40 calibration + 20 repeats on the real sheet (unjudged.py)
TIME_LIMITS_H = (4, 6, 8, 10)    # options shown to Filip; he picks one before the tag


def example_pairs(cur) -> set[tuple[int, int]]:
    """The pairs unjudged.write_examples shows with their label (same seed and order, so the same draw)."""
    dev = [q["query_id"] for q in json.loads((ROOT / "queries" / "dev_queries.json").read_text())["queries"]]
    rng, pairs = random.Random(SEED), set()
    for qid in dev:
        labels = cur.execute("SELECT product_id, label::text FROM relevance_label WHERE query_id = %s ORDER BY product_id",
                             (qid,)).fetchall()
        for label in LABELS:
            pids = [p for p, l in labels if l == label]
            pairs |= {(qid, pid) for pid in rng.sample(pids, min(EXAMPLES_PER_LABEL, len(pids)))}
    return pairs


def write(run: Path) -> None:
    if (OUT / SHEET).exists():
        raise SystemExit(f"{OUT / SHEET} exists already; delete it by hand to start a new trial")
    results = pd.read_csv(run / "results.csv")
    top = results[results["rank"] <= K_SHEET].drop_duplicates(["query_id", "product_id"])
    with connect() as conn, conn.cursor() as cur:
        shown = example_pairs(cur)
        top = top[[(q, p) not in shown for q, p in zip(top["query_id"], top["product_id"])]]
        rng = random.Random(SEED)
        order = sorted(top["query_id"].unique())
        rng.shuffle(order)
        rows = []
        for qid in order:
            group = top[top["query_id"] == qid][["query_id", "product_id", "label"]].to_dict("records")
            rng.shuffle(group)
            rows += group
        sheet = [{"row": i, **product_text(cur, r["query_id"], r["product_id"]), "judgment": "", "note": ""}
                 for i, r in enumerate(rows, start=1)]
    OUT.mkdir(parents=True, exist_ok=True)
    write_xlsx(pd.DataFrame(sheet), OUT / SHEET, WIDTHS, validate="judgment")
    key = pd.DataFrame(rows).rename(columns={"label": "wands_label"})
    key.insert(0, "row", range(1, len(key) + 1))
    key.to_csv(OUT / KEY, index=False)
    write_examples(OUT)              # the same judging_examples.xlsx the real sheet comes with
    (OUT / "trial.json").write_text(json.dumps({
        "decision": "D-028 v2 (setting BUDGET)", "source_run": run.name, "rows": len(rows),
        "left_out_as_examples": len(shown), "seed": SEED, "git_commit": git_commit()}, indent=2) + "\n")
    print(f"{len(rows)} rows → {OUT / SHEET}\n"
          "Read judging_examples.xlsx and the WANDS guidelines first, then set a 15-minute timer and judge "
          "from row 1 in order (Exact / Partial / Irrelevant, no AI, no images). Stop when the timer rings, "
          "save, and run this script again with --minutes 15 (or the minutes you used, if you finished early).")


def evaluate(minutes: float) -> None:
    sheet = pd.read_excel(OUT / SHEET)
    key = pd.read_csv(OUT / KEY)
    done = sheet[sheet["judgment"].astype(str).str.strip().str.capitalize().isin(LABELS)]
    if done.empty:
        raise SystemExit("no judged rows in the sheet (column judgment)")
    seconds = minutes * 60 / len(done)
    rows = key.merge(done[["row", "judgment"]], on="row")
    rows["judgment"] = rows["judgment"].str.strip().str.capitalize()
    agree = ((rows["judgment"] == "Exact") == (rows["wands_label"] == "Exact")).mean()
    options = {h: max(0, math.floor(h * 3600 / seconds) - HIDDEN_ROWS) for h in TIME_LIMITS_H}
    facts = {"minutes": minutes, "rows_judged": len(done), "seconds_per_row": round(seconds, 1),
             "budget_by_time_limit_h": options, "agreement_exact_vs_not_dev_only": round(agree, 3)}
    (OUT / "trial_result.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(f"{len(done)} rows in {minutes:g} min → {seconds:.1f} s per row")
    for hours, budget in options.items():
        print(f"  time limit {hours:>2} h → BUDGET ≈ {budget} pairs")
    print(f"agreement with WANDS (Exact vs not), development queries only: {agree:.0%} of {len(rows)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a development run folder, e.g. results/dev-20261108T011512Z")
    parser.add_argument("--minutes", type=float, help="after the trial: the minutes you judged for")
    args = parser.parse_args()
    if json.loads((args.run / "manifest.json").read_text()).get("freeze_tag") is not None:
        raise SystemExit("use a development run (dev-…), never a run on the test queries")
    evaluate(args.minutes) if args.minutes else write(args.run)


if __name__ == "__main__":
    main()
