"""Load WANDS into PostgreSQL: recreate the schema, copy all rows, build indexes, verify counts.

Usage (from the project root, database running via `docker compose up -d`):
    python -m src.ingest.load_wands
"""

import json

import pandas as pd

from src.db import ROOT, connect
from src.wands import load_raw, parse_category, parse_classes, parse_features

SQL = ROOT / "sql"


def none_if_missing(value):
    """NaN, None and blank strings → None (SQL NULL)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def int_or_none(value):
    value = none_if_missing(value)
    return None if value is None else int(value)


def build_rows(products: pd.DataFrame):
    """Turn the raw product table into rows for category, product, product_class and the link table."""
    paths = products["category hierarchy"].apply(parse_category)
    distinct_paths = sorted({tuple(p) for p in paths if p})
    category_ids = {p: i for i, p in enumerate(distinct_paths, start=1)}
    category_rows = [(i, " / ".join(p), list(p), len(p)) for p, i in category_ids.items()]

    classes = products["product_class"].apply(parse_classes)
    class_ids = {c: i for i, c in enumerate(sorted({c for cs in classes for c in cs}), start=1)}
    class_rows = [(i, c) for c, i in class_ids.items()]

    product_rows, link_rows = [], []
    for row, path, cls in zip(products.itertuples(index=False), paths, classes):
        product_rows.append((
            int(row.product_id),
            row.product_name.strip(),
            none_if_missing(row.product_description),
            category_ids.get(tuple(path)),
            none_if_missing(row.average_rating),
            int_or_none(row.rating_count),
            int_or_none(row.review_count),
            json.dumps(parse_features(row.product_features), ensure_ascii=False),
        ))
        link_rows.extend((int(row.product_id), class_ids[c]) for c in cls)
    return category_rows, product_rows, class_rows, link_rows


def copy_rows(cur, table: str, columns: tuple[str, ...], rows) -> None:
    with cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as copy:
        for r in rows:
            copy.write_row(r)


def main() -> None:
    products, queries, labels = load_raw()
    category_rows, product_rows, class_rows, link_rows = build_rows(products)

    with connect() as conn, conn.cursor() as cur:
        cur.execute((SQL / "01_schema.sql").read_text())
        copy_rows(cur, "category", ("category_id", "path", "path_parts", "depth"), category_rows)
        copy_rows(cur, "product", ("product_id", "name", "description", "category_id", "average_rating",
                                   "rating_count", "review_count", "attributes"), product_rows)
        copy_rows(cur, "product_class", ("class_id", "name"), class_rows)
        copy_rows(cur, "product_product_class", ("product_id", "class_id"), link_rows)
        copy_rows(cur, "wands_query", ("query_id", "query_text", "query_class"),
                  [(int(q.query_id), q.query.strip(), none_if_missing(q.query_class))
                   for q in queries.itertuples(index=False)])
        copy_rows(cur, "label_raw", ("label_id", "query_id", "product_id", "label"),
                  [(int(l.id), int(l.query_id), int(l.product_id), l.label) for l in labels.itertuples(index=False)])
        conn.commit()
        cur.execute((SQL / "02_indexes.sql").read_text())
        conn.commit()

        expected = {"category": len(category_rows), "product": len(products), "product_class": len(class_rows),
                    "product_product_class": len(link_rows), "wands_query": len(queries), "label_raw": len(labels)}
        print("table counts (database vs. source):")
        for table, n in expected.items():
            got = cur.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            status = "ok" if got == n else "MISMATCH"
            print(f"  {table:<22} {got:>8,} {n:>8,}  {status}")
        print("relevance_label:", dict(cur.execute(
            "SELECT label::text, count(*) FROM relevance_label GROUP BY label ORDER BY label").fetchall()))
        print("versions:", cur.execute(
            "SELECT current_setting('server_version'), extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone())


if __name__ == "__main__":
    main()
