-- Indexes for filters and full-text search; run after loading.
-- No vector index: vector search is exact (thesis 3.4.6); the HNSW index of the exploratory analysis is built on
-- a copy of the table by src/evaluation/hnsw_exploratory.py.

CREATE INDEX product_search_tsv_idx     ON product USING gin (search_tsv);
CREATE INDEX product_attributes_idx     ON product USING gin (attributes jsonb_path_ops);
CREATE INDEX product_category_idx       ON product (category_id);
CREATE INDEX product_average_rating_idx ON product (average_rating);
CREATE INDEX product_review_count_idx   ON product (review_count);

CREATE INDEX category_level1_idx        ON category (level1);
CREATE INDEX category_path_prefix_idx   ON category (path text_pattern_ops);   -- subtree filter: path LIKE 'Furniture / %'

CREATE INDEX product_product_class_class_idx ON product_product_class (class_id);

CREATE INDEX label_raw_query_product_idx ON label_raw (query_id, product_id);

ANALYZE;
