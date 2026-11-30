-- WANDS schema (D-013). Recreates all tables; run by src/ingest/load_wands.py before loading.

CREATE EXTENSION IF NOT EXISTS vector;

DROP VIEW IF EXISTS relevance_label;
DROP TABLE IF EXISTS label_raw, wands_query, product_product_class, product_class, product, category CASCADE;
DROP TYPE IF EXISTS relevance;

-- Category tree: one row per distinct path; a product points to its (leaf) path.
CREATE TABLE category (
    category_id  integer PRIMARY KEY,
    path         text     NOT NULL UNIQUE,  -- 'Furniture / Living Room Furniture / Coffee Tables & End Tables / ...'
    path_parts   text[]   NOT NULL,         -- {'Furniture', 'Living Room Furniture', ...}
    depth        smallint NOT NULL,
    level1       text GENERATED ALWAYS AS (path_parts[1]) STORED,
    level2       text GENERATED ALWAYS AS (path_parts[2]) STORED
);

CREATE TABLE product (
    product_id      integer PRIMARY KEY,                -- WANDS product_id
    name            text    NOT NULL,
    description     text,                               -- NULL for ~14 % of products
    category_id     integer REFERENCES category,        -- NULL when WANDS has no hierarchy
    average_rating  numeric(3, 2),                      -- NULL when the product has no ratings
    rating_count    integer,
    review_count    integer,
    attributes      jsonb   NOT NULL DEFAULT '{}',      -- product_features as {key: value}
    -- Document text shared by keyword and vector search (D-014).
    doc_text        text GENERATED ALWAYS AS (name || coalesce(E'\n' || description, '')) STORED,
    search_tsv      tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', name), 'A') ||
                        setweight(to_tsvector('english', coalesce(description, '')), 'B')
                    ) STORED,
    embedding       vector(384)                         -- all-MiniLM-L6-v2, filled by the embedding step
);

CREATE TABLE product_class (
    class_id  integer PRIMARY KEY,
    name      text NOT NULL UNIQUE
);

-- A product can belong to several classes (2,247 products in WANDS).
CREATE TABLE product_product_class (
    product_id  integer NOT NULL REFERENCES product ON DELETE CASCADE,
    class_id    integer NOT NULL REFERENCES product_class,
    PRIMARY KEY (product_id, class_id)
);

CREATE TABLE wands_query (
    query_id     integer PRIMARY KEY,
    query_text   text NOT NULL,
    query_class  text,             -- class predicted by Wayfair; NULL for 6 queries
    embedding    vector(384)       -- all-MiniLM-L6-v2 of query_text, filled by the embedding step
);

-- Order matters: min() over this enum gives the most conservative label (D-015).
CREATE TYPE relevance AS ENUM ('Irrelevant', 'Partial', 'Exact');

-- Labels exactly as published (including 1,467 pairs labelled twice).
CREATE TABLE label_raw (
    label_id    integer PRIMARY KEY,   -- WANDS label id
    query_id    integer NOT NULL REFERENCES wands_query,
    product_id  integer NOT NULL REFERENCES product,
    label       relevance NOT NULL
);

-- One label per (query, product): the lowest label wins (D-015).
CREATE VIEW relevance_label AS
SELECT query_id, product_id, min(label) AS label
FROM label_raw
GROUP BY query_id, product_id;
