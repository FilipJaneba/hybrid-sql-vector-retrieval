"""The four retrieval approaches compared in the thesis (D-002), as parameterised SQL.

Every approach gets the same input (D-016): the query text, its embedding and a SQL predicate
over the product table `p` (`TRUE` when the query has no predicate). Each returns the top-K
product ids with a score, best first. Ties are broken by product_id, so every run is repeatable.

1. keyword     SQL baseline: predicate + full-text match ranked by ts_rank, no vectors (D-009, D-019)
2. prefilter   predicate first, then exact ranking by cosine distance
3. postfilter  the N nearest products by cosine distance first, then the predicate
4. rrf         keyword and vector rankings (both with the predicate) fused by Reciprocal Rank Fusion

There is no vector index, so every distance is computed exactly (D-017). Approach 3 therefore
has to be written explicitly as "N candidates, then filter".
"""

from psycopg import sql

# Fixed with a justification before the queries are frozen (D-008, D-025).
N_CANDIDATES = 100   # postfilter: size of the candidate set before the predicate is applied
RRF_K = 60           # RRF constant, literature default (Cormack et al., 2009)
RRF_DEPTH = 100      # rrf: how many results of each ranking enter the fusion
TS_RANK_NORMALIZATION = 0   # ts_rank default, no length normalisation; 1 (divide by the log of the length)
                            # was checked on development queries and rejected (D-019)

# Query words → English lexemes joined with OR, e.g. 'small' | 'ladi' | 'rocker'.
# OR instead of AND so that a product does not have to contain every query word.
TSQUERY = """
    q AS (
        SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS tsq
        FROM unnest(to_tsvector('english', %(text)s))
    )
"""

KEYWORD = "WITH" + TSQUERY + """
SELECT p.product_id, ts_rank(p.search_tsv, q.tsq, %(normalization)s) AS score
FROM product p, q
WHERE p.search_tsv @@ q.tsq AND ({predicate})
ORDER BY score DESC, p.product_id
LIMIT %(k)s
"""

PREFILTER = """
SELECT p.product_id, 1 - (p.embedding <=> %(embedding)s::vector) AS score
FROM product p
WHERE {predicate}
ORDER BY p.embedding <=> %(embedding)s::vector, p.product_id
LIMIT %(k)s
"""

POSTFILTER = """
WITH candidates AS (
    SELECT p.product_id, p.embedding <=> %(embedding)s::vector AS distance
    FROM product p
    ORDER BY distance, p.product_id
    LIMIT %(n_candidates)s
)
SELECT p.product_id, 1 - c.distance AS score
FROM candidates c JOIN product p USING (product_id)
WHERE {predicate}
ORDER BY c.distance, p.product_id
LIMIT %(k)s
"""

RRF = "WITH" + TSQUERY + """,
    keyword_list AS (
        SELECT p.product_id,
               row_number() OVER (ORDER BY ts_rank(p.search_tsv, q.tsq, %(normalization)s) DESC, p.product_id) AS rank
        FROM product p, q
        WHERE p.search_tsv @@ q.tsq AND ({predicate})
        ORDER BY rank
        LIMIT %(depth)s
    ),
    vector_list AS (
        SELECT p.product_id,
               row_number() OVER (ORDER BY p.embedding <=> %(embedding)s::vector, p.product_id) AS rank
        FROM product p
        WHERE {predicate}
        ORDER BY rank
        LIMIT %(depth)s
    )
SELECT product_id,
       coalesce(1.0 / (%(rrf_k)s + k.rank), 0) + coalesce(1.0 / (%(rrf_k)s + v.rank), 0) AS score,
       k.rank AS keyword_rank,   -- kept for VO3: which signal put the product where it is
       v.rank AS vector_rank
FROM keyword_list k FULL OUTER JOIN vector_list v USING (product_id)
ORDER BY score DESC, product_id
LIMIT %(k)s
"""

APPROACHES = {"keyword": KEYWORD, "prefilter": PREFILTER, "postfilter": POSTFILTER, "rrf": RRF}


def search(cur, approach: str, text: str, embedding: str, predicate: str = "TRUE", k: int = 10,
           normalization: int = TS_RANK_NORMALIZATION) -> list[tuple]:
    """Run one approach and return rows (product_id, score, ...) best first.

    `embedding` is the query vector in pgvector text format. `predicate` is a SQL condition over `p`
    written by the author and frozen with the test queries, so it is inserted as SQL, not as a value.
    `normalization` is only changed by the normalisation check on development queries (D-019).
    """
    query = sql.SQL(APPROACHES[approach]).format(predicate=sql.SQL(predicate))
    params = {"text": text, "embedding": embedding, "k": k,
              "n_candidates": N_CANDIDATES, "depth": RRF_DEPTH, "rrf_k": RRF_K, "normalization": normalization}
    return cur.execute(query, params).fetchall()
