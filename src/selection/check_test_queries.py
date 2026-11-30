"""Check a query file before the freeze: the review is complete and consistent (D-021, D-024, D-027).

Lists every problem it finds and changes nothing. Checks:
- query ids unique, query text equal to WANDS, type structured or semantic, mixed yes or no
- named_entity is yes or no in every row (D-024)
- structured: classes_final not empty, every class exists in product_class (D-021); never mixed
- semantic: classes_final empty
- a class set that differs from the rule has a reason in note
- the Exact counts still match the database (the labels have not changed since the selection)
- test set only: exactly the queries listed in queries/selection.json, with the same type and mixed flag

Usage (database running):
    python -m src.selection.check_test_queries                              # queries/test_queries.csv
    python -m src.selection.check_test_queries queries/dev_test_queries.csv
"""

import csv
import json
import sys
from pathlib import Path

from src.db import ROOT, connect
from src.selection.select_test_queries import MILD, SELECTIVE

TEST_QUERIES = ROOT / "queries" / "test_queries.csv"
SELECTION = ROOT / "queries" / "selection.json"


def load_queries(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def split_classes(value: str) -> list[str]:
    return [c.strip() for c in value.split(";") if c.strip()]


def expected_test_set() -> dict[int, tuple[str, str]]:
    """query_id → (type, mixed) as decided by the selection rule."""
    lists = json.loads(SELECTION.read_text())["test_queries"]
    mixed = set(lists["mixed"])
    return {qid: (type_, "yes" if qid in mixed else "no") for type_ in ("structured", "semantic") for qid in lists[type_]}


def problems(cur, rows: list[dict], expected: dict[int, tuple[str, str]] | None = None) -> list[str]:
    """Every problem in the rows as a readable line; empty list = the file is ready."""
    found = []
    classes = {name for (name,) in cur.execute("SELECT name FROM product_class").fetchall()}
    texts = dict(cur.execute("SELECT query_id, query_text FROM wands_query").fetchall())
    counts = {r[0]: r[1:] for r in cur.execute(f"""
        SELECT l.query_id,
               count(*) FILTER (WHERE l.label = 'Exact'),
               count(*) FILTER (WHERE l.label = 'Exact' AND {MILD}),
               count(*) FILTER (WHERE l.label = 'Exact' AND {SELECTIVE})
        FROM relevance_label l JOIN product p USING (product_id)
        GROUP BY l.query_id
    """).fetchall()}

    ids = [int(r["query_id"]) for r in rows]
    for qid in sorted({q for q in ids if ids.count(q) > 1}):
        found.append(f"{qid}: listed more than once")

    for r in rows:
        qid, type_ = int(r["query_id"]), r["type"]
        where = f"{qid} \"{r['query_text']}\""
        if texts.get(qid) != r["query_text"]:
            found.append(f"{where}: text differs from WANDS ({texts.get(qid)!r})")
        if type_ not in ("structured", "semantic"):
            found.append(f"{where}: unknown type {type_!r}")
        if r["mixed"] not in ("yes", "no") or (type_ == "structured" and r["mixed"] == "yes"):
            found.append(f"{where}: mixed must be yes or no, and no for a structured query")
        if r["named_entity"] not in ("yes", "no"):
            found.append(f"{where}: named_entity must be yes or no (D-024)")

        final = split_classes(r["classes_final"])
        if type_ == "structured":
            if not final:
                found.append(f"{where}: classes_final is empty")
            found += [f"{where}: unknown class {c!r}" for c in final if c not in classes]
            if set(final) != set(split_classes(r["classes_rule"])) and not r["note"].strip():
                found.append(f"{where}: classes_final differs from the rule, reason missing in note")
        elif final:
            found.append(f"{where}: classes_final must be empty for a semantic query")

        exact, mild, selective = counts.get(qid, (0, 0, 0))
        if int(r["exact"]) != exact:
            found.append(f"{where}: exact = {r['exact']} in the file, {exact} in the database")
        if r["mixed"] == "yes" and (int(r["exact_mild"]), int(r["exact_selective"])) != (mild, selective):
            found.append(f"{where}: exact_mild / exact_selective differ from the database ({mild} / {selective})")

    if expected is not None:
        given = {int(r["query_id"]): (r["type"], r["mixed"]) for r in rows}
        for qid in sorted(set(expected) - set(given)):
            found.append(f"{qid}: missing (selected by the rule)")
        for qid in sorted(set(given) - set(expected)):
            found.append(f"{qid}: not selected by the rule")
        for qid in sorted(set(given) & set(expected)):
            if given[qid] != expected[qid]:
                found.append(f"{qid}: type / mixed {given[qid]} differ from the rule {expected[qid]}")
    return found


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else TEST_QUERIES
    rows = load_queries(path)
    expected = expected_test_set() if path.resolve() == TEST_QUERIES.resolve() else None
    with connect() as conn, conn.cursor() as cur:
        found = problems(cur, rows, expected)
    for line in found:
        print(line)
    print(f"{path.name}: {len(rows)} queries, {len(found)} problems" + ("" if found else " → ready to freeze"))
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
