"""Checks of the SQL of the four approaches (src/retrieval/approaches.py) on a tiny made-up catalogue.

Why: the thesis describes what each approach returns (kapitola 3). These tests run the REAL SQL through
`approaches.search`, as src/evaluation/run.py does, and compare the output with lists worked out by hand
from 12 hand-made products, so every claim below can be checked with pencil and paper.

How it stays away from the real data: each test opens its own connection (src/db.py), creates the schema
SCHEMA inside one transaction, puts it first on the search_path, so the unqualified table names in the SQL
(`product`, `product_class`, `product_product_class`) resolve to the made-up tables, checks that they do,
and rolls the whole transaction back at the end. Nothing is committed, the real tables are never read.
When the database or pgvector cannot be reached every test is skipped with the reason.

The catalogue (query text "oak table", query vector = first axis e1, predicate MILD = average_rating >= 4.5)
Vectors use only the first two of the 384 dimensions; the cosine with e1 is x / sqrt(x² + y²), so the
cosine distance 1 - cos is known by hand (Pythagorean triples give exact values). Scaling a vector
(product 2 = 2 · e1) does not change its cosine.

  id  name          description              rating  vector    cos     distance  keyword match
   1  Glass table   Round top on steel legs   4.8    (3, 4)    0.6     0.4       'tabl' in name
   2  Leather sofa  Three seats               4.4    (2, 0)    1       0         -
   3  Oak table     Seats six                 4.6    (5, 12)   5/13    0.6154    both in name
   4  Floor lamp    Warm light                4.5    (24, 7)   0.96    0.04      -
   5  Bookshelf     Made of solid oak         4.9    (4, 3)    0.8     0.2       'oak' in description
   6  Rug           (none)                    3.0    (0, 3)    0       1         -
   7  Armchair      Soft cushions             NULL   (12, 5)   12/13   0.0769    -
   8  Oak table     Extendable top            4.0    (7, 24)   0.28    0.72      both in name
   9  Mirror        Wall mounted              5.0    (-3, 4)   -0.6    1.6       -
  10  Oak bench     For the hallway           4.7    (15, 8)   15/17   0.1176    'oak' in name
  11  Wardrobe      Two doors                 4.2    (6, -8)   0.6     0.4       -
  12  Writing desk  Fits next to a table      4.5    (8, 15)   8/17    0.5294    'tabl' in description

Passing MILD: 1, 3, 4, 5, 9, 10, 12 (4.5 passes, NULL fails). Product classes: Dining Tables = 1, 3, 8, 12;
Desks = 12 (product 12 is in two classes); Benches = 10; Sofas = 2.

Run from the repository root (database running):
    python -m tests.test_approaches_sql
"""

import math
import unittest
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import psycopg
from psycopg import sql

from src.db import connect
from src.retrieval import approaches
from src.retrieval.approaches import APPROACHES, search
from src.selection.select_test_queries import MILD, class_predicate

SCHEMA = "test_approaches_sql_tmp"
DIMENSIONS = 384                  # as embedding vector(384) in sql/01_schema.sql
TEXT = "oak table"
K = 10

# (id, name, description, average_rating, review_count, vector (x, y)) — the table in the docstring
PRODUCTS = [
    (1, "Glass table", "Round top on steel legs.", 4.8, 120, (3, 4)),
    (2, "Leather sofa", "Three seats.", 4.4, 80, (2, 0)),
    (3, "Oak table", "Seats six.", 4.6, 15, (5, 12)),
    (4, "Floor lamp", "Warm light.", 4.5, 300, (24, 7)),
    (5, "Bookshelf", "Made of solid oak.", 4.9, 40, (4, 3)),
    (6, "Rug", None, 3.0, 5, (0, 3)),
    (7, "Armchair", "Soft cushions.", None, None, (12, 5)),
    (8, "Oak table", "Extendable top.", 4.0, 210, (7, 24)),
    (9, "Mirror", "Wall mounted.", 5.0, 2, (-3, 4)),
    (10, "Oak bench", "For the hallway.", 4.7, 60, (15, 8)),
    (11, "Wardrobe", "Two doors.", 4.2, 90, (6, -8)),
    (12, "Writing desk", "Fits next to a table.", 4.5, 110, (8, 15)),
]
CLASSES = {1: "Dining Tables", 2: "Desks", 3: "Benches", 4: "Sofas"}
PRODUCT_CLASSES = [(1, 1), (3, 1), (8, 1), (12, 1), (12, 2), (10, 3), (2, 4)]
PASSING_MILD = {1, 3, 4, 5, 9, 10, 12}

# Columns of `product`, copied from sql/01_schema.sql (each one is checked against the file below);
# category_id loses its REFERENCES because the category table is not needed here.
PRODUCT_COLUMNS = [
    "product_id integer PRIMARY KEY",
    "name text NOT NULL",
    "description text",
    "category_id integer",
    "average_rating numeric(3, 2)",
    "rating_count integer",
    "review_count integer",
    "attributes jsonb NOT NULL DEFAULT '{}'",
    "doc_text text GENERATED ALWAYS AS (name || coalesce(E'\\n' || description, '')) STORED",
    """search_tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', name), 'A') ||
        setweight(to_tsvector('english', coalesce(description, '')), 'B')
    ) STORED""",
    f"embedding vector({DIMENSIONS})",
]
# The two class tables exactly as in sql/01_schema.sql (also checked below).
CLASS_TABLES = [
    "CREATE TABLE product_class (class_id integer PRIMARY KEY, name text NOT NULL UNIQUE)",
    """CREATE TABLE product_product_class (
        product_id integer NOT NULL REFERENCES product ON DELETE CASCADE,
        class_id integer NOT NULL REFERENCES product_class,
        PRIMARY KEY (product_id, class_id))""",
]
CREATE = ["CREATE TABLE product (" + ", ".join(PRODUCT_COLUMNS) + ")"] + CLASS_TABLES


def vector(x: float, y: float) -> str:
    """pgvector text format with x and y in the first two dimensions and zeros elsewhere."""
    return "[" + ",".join(str(v) for v in [x, y] + [0] * (DIMENSIONS - 2)) + "]"


QUERY_VECTOR = vector(1, 0)


def cosine(product_id: int) -> float:
    x, y = next(p[5] for p in PRODUCTS if p[0] == product_id)
    return x / math.sqrt(x * x + y * y)


@contextmanager
def catalogue():
    """Cursor on the made-up catalogue in SCHEMA; everything is rolled back afterwards."""
    try:
        conn = connect(connect_timeout=5)
    except (psycopg.Error, KeyError, OSError) as error:
        raise unittest.SkipTest(f"database not reachable: {type(error).__name__}") from None
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace "
                          "WHERE e.extname = 'vector'").fetchone()
        if row is None:
            raise unittest.SkipTest("pgvector extension is not installed in the database")
        try:
            cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(SCHEMA)))
        except psycopg.errors.InsufficientPrivilege:
            raise unittest.SkipTest("database user may not create a schema") from None
        # made-up tables first; the pgvector schema second, so that the type vector and <=> are found
        cur.execute(sql.SQL("SET LOCAL search_path TO {}, {}").format(sql.Identifier(SCHEMA), sql.Identifier(row[0])))
        for statement in CREATE:
            cur.execute(statement)
        # inserted in reverse id order, so that the physical order is the opposite of the tie-break by product_id
        # (a missing tie-break is then likely, though not certain, to show up as a wrong order)
        for pid, name, description, rating, reviews, (x, y) in reversed(PRODUCTS):
            cur.execute("INSERT INTO product (product_id, name, description, average_rating, review_count, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s::vector)", (pid, name, description, rating, reviews,
                                                                    vector(x, y)))
        cur.executemany("INSERT INTO product_class VALUES (%s, %s)", list(CLASSES.items()))
        cur.executemany("INSERT INTO product_product_class VALUES (%s, %s)", PRODUCT_CLASSES)
        # guard: the unqualified names used by approaches.py must point to the made-up tables
        for table in ("product", "product_class", "product_product_class"):
            schema = cur.execute("SELECT relnamespace::regnamespace::text FROM pg_class WHERE oid = %s::regclass",
                                 (table,)).fetchone()[0]
            assert schema == SCHEMA, f"{table} resolves to schema {schema}, not {SCHEMA}"
        yield cur
    finally:
        conn.rollback()             # drops the schema and everything in it: nothing was committed
        conn.close()


def ids(rows: list[tuple]) -> list[int]:
    return [r[0] for r in rows]


def squeeze(text: str) -> str:
    """Text without any whitespace, so that line breaks and alignment do not matter in a comparison."""
    return "".join(text.split())


def test_schema_copy_matches_sql_file() -> None:
    # no database needed: every column and class table used above is written the same way in sql/01_schema.sql
    schema = (Path(__file__).resolve().parents[1] / "sql" / "01_schema.sql").read_text()
    product = schema.split("CREATE TABLE product (")[1].split("CREATE TABLE product_class")[0]
    for column in PRODUCT_COLUMNS:
        assert squeeze(column) in squeeze(product), column
    for statement in CLASS_TABLES:
        assert squeeze(statement) in squeeze(schema), statement


def test_keyword_returns_only_matches_ordered_by_ts_rank() -> None:
    with catalogue() as cur:
        rows = search(cur, "keyword", TEXT, QUERY_VECTOR, "TRUE", K)
        # Query words → lexemes 'oak' | 'tabl' (OR). ts_rank with the default weights A = 1, B = 0.4:
        #   both words in the name (3, 8)           ≈ 0.61  → tie, broken by product_id: 3, 8
        #   one word in the name (1 'tabl', 10 'oak') ≈ 0.30  → tie: 1, 10
        #   one word in the description (5, 12)    ≈ 0.12  → tie: 5, 12
        # The other six products contain neither word and are not returned, although K = 10.
        assert ids(rows) == [3, 8, 1, 10, 5, 12]
        scores = [r[1] for r in rows]
        assert scores[0] == scores[1] > scores[2] == scores[3] > scores[4] == scores[5] > 0
        # the score is ts_rank of the same document against the hand-written tsquery 'oak | table'
        hand = dict(cur.execute("SELECT product_id, ts_rank(search_tsv, to_tsquery('english', 'oak | table'), 0) "
                                "FROM product").fetchall())
        assert all(abs(score - hand[pid]) < 1e-6 for pid, score in rows)
        # with the predicate: product 8 (rating 4.0) is removed, the order of the rest is unchanged
        assert ids(search(cur, "keyword", TEXT, QUERY_VECTOR, MILD, K)) == [3, 1, 10, 5, 12]


def test_prefilter_returns_passing_products_by_cosine_distance() -> None:
    with catalogue() as cur:
        # no predicate: all products by distance (table in the docstring); 1 and 11 tie at 0.4 → 1 first
        rows = search(cur, "prefilter", TEXT, QUERY_VECTOR, "TRUE", K)
        assert ids(rows) == [2, 4, 7, 10, 5, 1, 11, 12, 3, 8]
        assert all(abs(score - cosine(pid)) < 1e-6 for pid, score in rows)   # score = 1 - distance = cos
        # MILD: 2 (4.4), 7 (NULL), 11 (4.2), 8 (4.0) and 6 (3.0) drop out; only 7 products pass, so 7 rows
        rows = search(cur, "prefilter", TEXT, QUERY_VECTOR, MILD, K)
        assert ids(rows) == [4, 10, 5, 1, 12, 3, 9]
        assert set(ids(rows)) <= PASSING_MILD
        # structured predicate of run.py: Dining Tables = 1, 3, 8, 12 and Desks = 12; product 12 is in both
        # classes and must still come back once (a JOIN instead of EXISTS would return it twice)
        both_classes = class_predicate(["Dining Tables", "Desks"])
        assert ids(search(cur, "prefilter", TEXT, QUERY_VECTOR, both_classes, K)) == [1, 12, 3, 8]
        assert ids(search(cur, "keyword", TEXT, QUERY_VECTOR, both_classes, K)) == [3, 8, 1, 12]


def test_prefilter_and_postfilter_equal_without_predicate() -> None:
    with catalogue() as cur:
        for k in (5, 10, 20):
            pre = search(cur, "prefilter", TEXT, QUERY_VECTOR, "TRUE", k)
            post = search(cur, "postfilter", TEXT, QUERY_VECTOR, "TRUE", k)
            assert pre == post                                  # same ids, same scores, same order


def test_postfilter_is_candidates_then_predicate_and_can_be_short() -> None:
    with catalogue() as cur:
        # 100 more products in the direction of product 7 (distance 0.0769), all failing MILD (rating 3.0)
        # except 197 and 198 (rating 4.9). Candidates = the N_CANDIDATES = 100 nearest by (distance, product_id):
        #   2 (0), 4 (0.04), then the tie at 0.0769: 7 and fillers 101..197 → 3 + 97 = 100.
        # So 197 is candidate no. 100 and 198 is no. 101: the post-filter keeps 4 and 197 and loses 198,
        # which pins N at exactly 100 (N = 99 would lose 197, N = 101 would keep 198). It returns two rows
        # although K = 10, while the pre-filter finds all 9 passing products.
        assert approaches.N_CANDIDATES == 100
        cur.executemany("INSERT INTO product (product_id, name, average_rating, embedding) "
                        "VALUES (%s, 'Filler item', %s, %s::vector)",
                        [(pid, 4.9 if pid in (197, 198) else 3.0, vector(12, 5)) for pid in range(200, 100, -1)])
        post = search(cur, "postfilter", TEXT, QUERY_VECTOR, MILD, K)
        pre = search(cur, "prefilter", TEXT, QUERY_VECTOR, MILD, K)
        assert ids(post) == [4, 197]
        assert ids(pre) == [4, 197, 198, 10, 5, 1, 12, 3, 9]
        assert post == pre[:len(post)] and len(post) < K   # the post-filter list is the start of the pre-filter list
        # by definition: the 100 nearest without a predicate (the pre-filter SQL with TRUE, k = 100),
        # then the predicate, then the first K — same ids and scores as the post-filter
        candidates = search(cur, "prefilter", TEXT, QUERY_VECTOR, "TRUE", approaches.N_CANDIDATES)
        assert ids(candidates) == [2, 4, 7] + list(range(101, 198))
        assert post == [r for r in candidates if r[0] in PASSING_MILD | {197, 198}][:K]


def test_postfilter_follows_definition_on_small_catalogue() -> None:
    with catalogue() as cur:
        # 12 products < N = 100: every product is a candidate, so with MILD the post-filter equals the pre-filter
        candidates = search(cur, "prefilter", TEXT, QUERY_VECTOR, "TRUE", approaches.N_CANDIDATES)
        post = search(cur, "postfilter", TEXT, QUERY_VECTOR, MILD, K)
        assert post == [r for r in candidates if r[0] in PASSING_MILD][:K]
        assert post == search(cur, "prefilter", TEXT, QUERY_VECTOR, MILD, K)


def rrf_by_hand(keyword: list[int], vector_list: list[int]) -> list[tuple[int, Fraction]]:
    """Reciprocal Rank Fusion: score = 1/(k + keyword rank) + 1/(k + vector rank), a missing rank adds 0;
    best score first, ties by product_id; only the first RRF_DEPTH of each list take part."""
    k = approaches.RRF_K
    scores = {}
    for ranking in (keyword[:approaches.RRF_DEPTH], vector_list[:approaches.RRF_DEPTH]):
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0) + Fraction(1, k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def test_rrf_equals_the_formula() -> None:
    assert approaches.RRF_K == 60 and approaches.RRF_DEPTH == 100
    # Input lists of the hand-made catalogue (both with the predicate, D-023):
    #   no predicate: keyword 3, 8, 1, 10, 5, 12          vector 2, 4, 7, 10, 5, 1, 11, 12, 3, 8, 6, 9
    #   MILD:         keyword 3, 1, 10, 5, 12             vector 4, 10, 5, 1, 12, 3, 9
    # Worked example, no predicate: product 10 = 1/(60+4) + 1/(60+4) = 0.03125 (best),
    # product 1 = 1/63 + 1/66 ≈ 0.03102, product 3 = 1/61 + 1/69 ≈ 0.03089, product 2 = 1/61 ≈ 0.01639 (vector only).
    # MILD: product 8 is in neither list (fails the predicate), product 10 = 1/63 + 1/62 ≈ 0.03200 (best).
    cases = [
        ("TRUE", [3, 8, 1, 10, 5, 12], [2, 4, 7, 10, 5, 1, 11, 12, 3, 8, 6, 9], [10, 1, 3, 5, 8, 12, 2, 4, 7, 11]),
        (MILD, [3, 1, 10, 5, 12], [4, 10, 5, 1, 12, 3, 9], [10, 1, 3, 5, 12, 4, 9]),
    ]
    with catalogue() as cur:
        for predicate, keyword, vector_list, expected in cases:
            # the two input lists are the keyword and pre-filter approaches with the same predicate
            assert ids(search(cur, "keyword", TEXT, QUERY_VECTOR, predicate, 100)) == keyword
            assert ids(search(cur, "prefilter", TEXT, QUERY_VECTOR, predicate, 100)) == vector_list
            hand = rrf_by_hand(keyword, vector_list)[:K]
            rows = search(cur, "rrf", TEXT, QUERY_VECTOR, predicate, K)
            assert ids(rows) == [pid for pid, _ in hand] == expected
            for (pid, score, keyword_rank, vector_rank), (_, hand_score) in zip(rows, hand, strict=True):
                assert abs(float(score) - float(hand_score)) < 1e-12
                # the stored ranks (VO3) are the positions in the two input lists, None when absent
                assert keyword_rank == (keyword.index(pid) + 1 if pid in keyword else None)
                assert vector_rank == vector_list.index(pid) + 1


def test_rrf_depth_cuts_each_list_at_100() -> None:
    # 100 fillers 101..200 named "Oak table" (same ts_rank as 3 and 8) with vector (0, 1) = distance 1 (as product 6).
    # Full keyword list: 3, 8, 101..200, 1, 10, 5, 12;
    # full vector list:  2, 4, 7, 10, 5, 1, 11, 12, 3, 8, 6, 101..200, 9.
    # Only the first RRF_DEPTH = 100 of each list take part (thesis, kapitola 3): 199, 200 and 9 lie beyond rank 100
    # in both lists and must be missing from the fusion; product 1 (keyword rank 103) keeps only its vector part,
    # product 198 (vector rank 109) only its keyword part.
    with catalogue() as cur:
        cur.executemany("INSERT INTO product (product_id, name, average_rating, embedding) "
                        "VALUES (%s, 'Oak table', 3.0, %s::vector)",
                        [(pid, vector(0, 1)) for pid in range(200, 100, -1)])
        keyword = ids(search(cur, "keyword", TEXT, QUERY_VECTOR, "TRUE", 1000))
        vector_list = ids(search(cur, "prefilter", TEXT, QUERY_VECTOR, "TRUE", 1000))
        assert keyword == [3, 8] + list(range(101, 201)) + [1, 10, 5, 12]
        assert vector_list == [2, 4, 7, 10, 5, 1, 11, 12, 3, 8, 6] + list(range(101, 201)) + [9]
        rows = search(cur, "rrf", TEXT, QUERY_VECTOR, "TRUE", 1000)
        hand = rrf_by_hand(keyword, vector_list)          # cuts both lists at RRF_DEPTH
        assert ids(rows) == [pid for pid, _ in hand]
        assert all(abs(float(r[1]) - float(s)) < 1e-12 for r, (_, s) in zip(rows, hand, strict=True))
        found = {r[0]: r for r in rows}
        assert not {199, 200, 9} & set(found)
        assert found[1][2:] == (None, 6) and found[198][2:] == (100, None)


def test_at_most_k_rows_prefix_and_stable_order() -> None:
    with catalogue() as cur:
        for approach in APPROACHES:
            for predicate in ("TRUE", MILD):
                full = search(cur, approach, TEXT, QUERY_VECTOR, predicate, K)
                assert len(full) <= K
                assert search(cur, approach, TEXT, QUERY_VECTOR, predicate, K) == full   # same on a repeated call
                for k in (1, 3, 5):
                    short = search(cur, approach, TEXT, QUERY_VECTOR, predicate, k)
                    assert len(short) <= k and short == full[:k]   # top k = first k of a longer list (run.py DEPTH)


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
    print(f"{passed} ok, {skipped} skipped")      # a skipped test was NOT checked against the database
