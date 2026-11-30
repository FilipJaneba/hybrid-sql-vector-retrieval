"""Select the test queries from WANDS by rules fixed in advance (D-016, D-021, D-022, D-024, D-027).

Uses only the query texts, the catalogue vocabulary (product class names and attribute values) and the
label counts. No retrieval approach is run (D-008), so the selection cannot depend on approach results.
Every eligible query is used; there is no random draw (D-027, amended 2026-11-02).

Rules, in order:
1. Eligible: at least MIN_EXACT Exact labels; development queries excluded (D-018).
2. Query words → English lexemes with the same stemmer as the keyword baseline (to_tsvector('english')),
   synonyms mapped (grey → gray, wooden → wood, outdoor → patio, couch → sofa), filler words dropped (room).
   The same mapping is applied to the class names, so "Outdoor Wall Decor" and "Patio Sofas" use one word.
3. Attribute words: the hand-made colour, material and style lists (src/data/profile_predicates.py) plus
   catalogue words: lexemes of the values of attribute keys about colour, finish, pattern, shape, style,
   material or size (not the free-text *details keys), and the names of yes/no attributes ("upholstered", "swivel"), occurring at least
   MIN_ATTRIBUTE_USES times, alphabetic only. A catalogue word that also occurs in a class name is a
   product word, not an attribute word ("cabinets" is a yes/no attribute but also names classes).
4. Class rule (D-021): product lexemes = query lexemes that are not attribute words.
   Classes = every class whose name contains all product lexemes.
5. Type rule (D-016): structured if the class rule finds at least one class, i.e. the whole query is
   a class name plus attribute words ("twin bed frame" → Bed Frames + size); otherwise semantic.
   A first version also accepted category names and fell back to the last word when no class matched;
   it turned descriptive queries into structured ones ("kitchen islands with seating" → Toilet Seat
   Decals), so it was dropped before any run (journal 2026-11-01).
6. Mixed (D-022): a semantic query with at least MIN_EXACT Exact products under both the mild and the
   selective predicate also runs as a mixed query with each predicate (same text, extra conditions).

Writes queries/test_queries.csv, queries/selection.json and queries/selection_report.md. A review already
in queries/test_queries.csv (classes_final, named_entity, note) is carried over for every query whose
type and rule classes are unchanged; the report lists the queries that need a (new) review.

Usage (database running):
    python -m src.selection.select_test_queries
"""

import csv
import json
from datetime import datetime, timezone

from src.data.profile_predicates import ATTRIBUTE_WORDS, SYNONYMS
from src.db import ROOT, connect
from src.embeddings.embed import git_commit

MIN_EXACT = 5
MILD = "p.average_rating >= 4.5"       # D-022
SELECTIVE = "p.review_count >= 100"    # D-022
EXTRA_SYNONYMS = {"outdoor": "patio", "couch": "sofa"}   # class names use both words for the same thing
FILLER = {"room"}                      # "dining room tables" → dining tables
ATTRIBUTE_KEYS = "color|colour|finish|pattern|shape|style|material|size|woodtone"   # parts of WANDS key names
FREE_TEXT_KEYS = "details$"            # e.g. materialdetails: free-text descriptions, not attribute values
MIN_ATTRIBUTE_USES = 20
OUT = ROOT / "queries"
FIELDS = ["query_id", "query_text", "type", "mixed", "exact", "exact_mild", "exact_selective",
          "classes_rule", "classes_final", "named_entity", "note"]


def class_predicate(classes: list[str]) -> str:
    """SQL predicate over `p` for a structured query: the product belongs to one of the classes."""
    names = ", ".join("'" + c.replace("'", "''") + "'" for c in classes)
    return ("EXISTS (SELECT 1 FROM product_product_class ppc JOIN product_class pc USING (class_id) "
            f"WHERE ppc.product_id = p.product_id AND pc.name IN ({names}))")


def lexemes(cur, text: str) -> list[str]:
    """English lexemes of a text in word order, synonyms mapped, filler words dropped."""
    rows = cur.execute("SELECT lexeme, positions[1] FROM unnest(to_tsvector('english', %s)) ORDER BY 2",
                       (text,)).fetchall()
    mapped = [SYNONYM_LEXEMES.get(lex, lex) for lex, _ in rows]
    return [lex for lex in mapped if lex not in FILLER_LEXEMES]


def stem(cur, word: str) -> str:
    rows = cur.execute("SELECT lexeme FROM unnest(to_tsvector('english', %s))", (word,)).fetchall()
    return rows[0][0] if rows else word


SYNONYM_LEXEMES: dict[str, str] = {}   # filled by prepare(), after stemming both sides
FILLER_LEXEMES: set[str] = set()


def prepare(cur) -> None:
    SYNONYM_LEXEMES.update({stem(cur, a): stem(cur, b) for a, b in {**SYNONYMS, **EXTRA_SYNONYMS}.items()})
    FILLER_LEXEMES.update(stem(cur, w) for w in FILLER)


def catalogue_attribute_lexemes(cur) -> dict[str, int]:
    """Lexemes of the selected attribute values and of the yes/no attribute names, with their number of uses."""
    rows = cur.execute("""
        WITH kv AS (
            SELECT a.key, lower(a.value) AS value, count(*) AS uses
            FROM product p, jsonb_each_text(p.attributes) a
            GROUP BY 1, 2
        ),
        yes_no AS (SELECT key FROM kv GROUP BY key HAVING bool_and(value IN ('yes', 'no'))),
        texts AS (
            SELECT value AS text, uses FROM kv
            WHERE key ~ %(keys)s AND key !~ %(free_text)s AND key NOT IN (SELECT key FROM yes_no)
            UNION ALL
            SELECT key, uses FROM kv WHERE key IN (SELECT key FROM yes_no) AND value = 'yes'
        )
        SELECT lex.lexeme, sum(uses)::int
        FROM texts, unnest(to_tsvector('english', text)) lex
        WHERE lex.lexeme ~ '^[a-z]+$'
        GROUP BY 1 HAVING sum(uses) >= %(min)s
        ORDER BY 1
    """, {"keys": ATTRIBUTE_KEYS, "free_text": FREE_TEXT_KEYS, "min": MIN_ATTRIBUTE_USES}).fetchall()
    return {SYNONYM_LEXEMES.get(lex, lex): uses for lex, uses in rows}


def class_rule(product_lex: list[str], class_lex: dict[str, set[str]]) -> list[str]:
    """Classes whose name contains every product lexeme of the query."""
    if not product_lex:
        return []
    return sorted(c for c, lex in class_lex.items() if set(product_lex) <= lex)


def main() -> None:
    with connect() as conn, conn.cursor() as cur:
        prepare(cur)
        class_lex = {name: set(lexemes(cur, name))
                     for (name,) in cur.execute("SELECT name FROM product_class ORDER BY name").fetchall()}
        class_words = set().union(*class_lex.values())
        hand_lex = {stem(cur, w) for group in ATTRIBUTE_WORDS.values() for w in group}
        catalogue = catalogue_attribute_lexemes(cur)
        catalogue_lex = {lex for lex in catalogue if lex not in class_words}
        attribute_lex = hand_lex | catalogue_lex

        dev = [q["query_id"] for q in json.loads((OUT / "dev_queries.json").read_text())["queries"]]
        rows = cur.execute(f"""
            SELECT q.query_id, q.query_text,
                   count(*) FILTER (WHERE l.label = 'Exact') AS exact,
                   count(*) FILTER (WHERE l.label = 'Exact' AND {MILD}) AS exact_mild,
                   count(*) FILTER (WHERE l.label = 'Exact' AND {SELECTIVE}) AS exact_selective
            FROM wands_query q
            LEFT JOIN relevance_label l USING (query_id)
            LEFT JOIN product p USING (product_id)
            GROUP BY q.query_id ORDER BY q.query_id
        """).fetchall()

        funnel = {"wands_queries": len(rows)}
        rows = [r for r in rows if r[0] not in dev]
        funnel["without_dev_queries"] = len(rows)
        rows = [r for r in rows if r[2] >= MIN_EXACT]
        funnel[f"with_at_least_{MIN_EXACT}_exact"] = len(rows)

        queries = []
        for query_id, text, exact, exact_mild, exact_selective in rows:
            lex = lexemes(cur, text)
            product_lex = [x for x in lex if x not in attribute_lex]
            classes = class_rule(product_lex, class_lex)
            type_ = "structured" if classes else "semantic"
            mixed = type_ == "semantic" and exact_mild >= MIN_EXACT and exact_selective >= MIN_EXACT
            queries.append({"query_id": query_id, "query_text": text, "type": type_, "mixed": mixed,
                            "lexemes": lex, "product_lexemes": product_lex, "classes": classes,
                            "exact": exact, "exact_mild": exact_mild, "exact_selective": exact_selective})

    funnel.update({"structured": sum(q["type"] == "structured" for q in queries),
                   "semantic": sum(q["type"] == "semantic" for q in queries),
                   "semantic_also_mixed": sum(q["mixed"] for q in queries)})

    old = {}
    if (OUT / "test_queries.csv").exists():
        with open(OUT / "test_queries.csv", newline="") as f:
            old = {int(r["query_id"]): r for r in csv.DictReader(f)}

    test, to_review = [], []
    for q in queries:
        rule = "; ".join(q["classes"])
        row = {"query_id": q["query_id"], "query_text": q["query_text"], "type": q["type"],
               "mixed": "yes" if q["mixed"] else "no", "exact": q["exact"],
               "exact_mild": q["exact_mild"] if q["mixed"] else "",
               "exact_selective": q["exact_selective"] if q["mixed"] else "",
               "classes_rule": rule, "classes_final": rule, "named_entity": "", "note": ""}
        prev = old.get(q["query_id"])
        if prev:
            row["named_entity"] = prev["named_entity"]
            same_classes = prev["type"] == q["type"] == "structured" and prev["classes_rule"] == rule
            if same_classes or q["type"] == "semantic":
                row["classes_final"] = prev["classes_final"] if same_classes else ""
                row["note"] = prev["note"]
        if q["type"] == "structured" and not (prev and prev["type"] == "structured" and prev["classes_rule"] == rule):
            to_review.append(q["query_id"])
        test.append(row)

    OUT.mkdir(exist_ok=True)
    with open(OUT / "test_queries.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(test)

    selection = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "status": "proposal: review of classes_final (structured) and named_entity (all), then frozen (git tag)",
        "rules": {"min_exact": MIN_EXACT, "mild_predicate": MILD, "selective_predicate": SELECTIVE,
                  "stemmer": "PostgreSQL to_tsvector('english')",
                  "synonyms": {**SYNONYMS, **EXTRA_SYNONYMS}, "filler": sorted(FILLER),
                  "attribute_words": "hand lists in src/data/profile_predicates.py + catalogue words",
                  "catalogue_attribute_keys": ATTRIBUTE_KEYS + ", without keys matching " + FREE_TEXT_KEYS + " (+ names of yes/no attributes)",
                  "min_attribute_uses": MIN_ATTRIBUTE_USES,
                  "type_rule": "structured iff some class name contains every non-attribute lexeme of the query",
                  "mixed_rule": f"semantic and >= {MIN_EXACT} Exact under both predicates; runs in addition",
                  "decisions": ["D-016", "D-018", "D-021", "D-022", "D-024", "D-027"]},
        "funnel": funnel,
        "class_names": len(class_lex),
        "attribute_words": {"hand": sorted(hand_lex), "catalogue": sorted(catalogue_lex),
                            "catalogue_dropped_as_class_words": sorted(set(catalogue) - catalogue_lex)},
        "test_queries": {"structured": [q["query_id"] for q in queries if q["type"] == "structured"],
                         "semantic": [q["query_id"] for q in queries if q["type"] == "semantic"],
                         "mixed": [q["query_id"] for q in queries if q["mixed"]]},
        "to_review": to_review,
        "all_eligible": [{k: q[k] for k in ("query_id", "query_text", "type", "mixed", "lexemes",
                                            "product_lexemes", "classes")} for q in queries],
    }
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n")
    (OUT / "selection_report.md").write_text(report(selection, test))

    for key, value in funnel.items():
        print(f"{key:<24} {value}")
    print(f"catalogue attribute words: {len(catalogue_lex)} (+ {len(hand_lex)} hand-made)")
    print(f"structured queries needing a class review: {len(to_review)}")
    print(f"test queries: {len(test)} → {OUT / 'test_queries.csv'}")


def report(selection: dict, test: list[dict]) -> str:
    f = selection["funnel"]
    review = set(selection["to_review"])
    lines = [
        "# Test-query selection",
        "",
        f"Generated by `src/selection/select_test_queries.py` at {selection['created_utc']} "
        f"(commit `{selection['git_commit']}`). No retrieval approach was run (D-008). Every eligible query is used.",
        "",
        "## Funnel",
        "",
        "| Step | Queries |",
        "|---|---|",
        f"| WANDS queries | {f['wands_queries']} |",
        f"| without the development queries (D-018) | {f['without_dev_queries']} |",
        f"| with ≥ {MIN_EXACT} Exact labels = test queries | {f[f'with_at_least_{MIN_EXACT}_exact']} |",
        f"| of these structured (type rule) | {f['structured']} |",
        f"| of these semantic | {f['semantic']} |",
        f"| semantic queries also run as mixed (≥ {MIN_EXACT} Exact under both predicates) | {f['semantic_also_mixed']} |",
        "",
        "## Review before the freeze (without any approach result)",
        "",
        "In `queries/test_queries.csv`:",
        "",
        "1. `classes_final` (structured queries): keep or correct the classes the rule found. Judge only by the "
        "meaning of the class names against the query text (`queries/product_classes.txt`). Do not look at which "
        "classes the Exact products belong to (D-021). Every change gets a reason in `note`.",
        "2. `named_entity` (all queries): `yes` if the query contains a brand or product name, otherwise `no` (D-024).",
        "",
        f"Catalogue attribute words ({len(selection['attribute_words']['catalogue'])}): "
        + ", ".join(selection["attribute_words"]["catalogue"]),
        "",
        "## Structured queries and their classes",
        "",
        "| query_id | query | classes (rule) | review |",
        "|---|---|---|---|",
    ]
    lines += [f"| {q['query_id']} | {q['query_text']} | {q['classes_rule']} | "
              f"{'needed' if q['query_id'] in review else 'done'} |" for q in test if q["type"] == "structured"]
    lines += ["", "## Semantic queries", "", "| query_id | query | Exact | also mixed: Exact (mild / selective) |",
              "|---|---|---|---|"]
    lines += [f"| {q['query_id']} | {q['query_text']} | {q['exact']} | "
              + (f"{q['exact_mild']} / {q['exact_selective']}" if q["mixed"] == "yes" else "–") + " |"
              for q in test if q["type"] == "semantic"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
