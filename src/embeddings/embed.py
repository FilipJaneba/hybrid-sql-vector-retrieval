"""Compute all-MiniLM-L6-v2 embeddings for products and queries and store them in PostgreSQL.

Products are embedded from `doc_text` (name + description, D-014), queries from `query_text`.
Vectors are L2-normalised, so cosine similarity equals the dot product. The run writes
`results/embeddings/manifest.json` with the model revision, library versions and checksums.

Usage (from the project root, database running and loaded):
    python -m src.embeddings.embed
"""

import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import sentence_transformers
import torch
import transformers
from sentence_transformers import SentenceTransformer

from src.db import ROOT, connect

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # Hugging Face commit, pinned (D-003)
DEVICE = "cpu"       # CPU instead of the Apple GPU: slower, but the same numbers on every run
BATCH_SIZE = 64
OUT = ROOT / "results" / "embeddings"


def to_pgvector(vector: np.ndarray) -> str:
    """numpy vector → pgvector text format '[0.1,0.2,...]'."""
    return "[" + ",".join(str(x) for x in vector.tolist()) + "]"


def truncated_share(model: SentenceTransformer, texts: list[str]) -> float:
    """Share of texts longer than the model input limit (they are cut off, not split)."""
    lengths = [len(ids) for ids in model.tokenizer(texts, add_special_tokens=True)["input_ids"]]
    return sum(n > model.max_seq_length for n in lengths) / len(lengths)


def embed(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    return model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True)


def store(cur, table: str, id_column: str, ids: list[int], vectors: np.ndarray) -> None:
    """Copy the vectors into a temporary table, then update the target table in one statement."""
    cur.execute("CREATE TEMP TABLE new_embedding (id integer PRIMARY KEY, embedding vector(384)) ON COMMIT DROP")
    with cur.copy("COPY new_embedding (id, embedding) FROM STDIN") as copy:
        for i, v in zip(ids, vectors):
            copy.write_row((i, to_pgvector(v)))
    cur.execute(f"UPDATE {table} t SET embedding = n.embedding FROM new_embedding n WHERE t.{id_column} = n.id")


def git_commit() -> str:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    # Only changes to tracked files make the run "dirty"; new result files do not.
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    # ... and so does code that is not committed yet (a new script under src/), added 2026-11-09
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "src", "sql"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return commit + ("-dirty" if dirty or untracked else "")


def main() -> None:
    started = datetime.now(timezone.utc)
    model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device=DEVICE)

    with connect() as conn, conn.cursor() as cur:
        products = cur.execute("SELECT product_id, doc_text FROM product ORDER BY product_id").fetchall()
        queries = cur.execute("SELECT query_id, query_text FROM wands_query ORDER BY query_id").fetchall()
        product_ids, product_texts = [p[0] for p in products], [p[1] for p in products]
        query_ids, query_texts = [q[0] for q in queries], [q[1] for q in queries]

        t0 = time.perf_counter()
        product_vectors = embed(model, product_texts)
        query_vectors = embed(model, query_texts)
        seconds = time.perf_counter() - t0

        store(cur, "product", "product_id", product_ids, product_vectors)
        conn.commit()
        store(cur, "wands_query", "query_id", query_ids, query_vectors)
        conn.commit()

        filled = cur.execute("SELECT count(embedding), count(*) FROM product").fetchone()
        filled_q = cur.execute("SELECT count(embedding), count(*) FROM wands_query").fetchone()

    manifest = {
        "step": "embeddings",
        "started_utc": started.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "dimension": model.get_embedding_dimension(),
        "max_seq_length": model.max_seq_length,
        "normalized": True,
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "products": len(product_ids),
        "queries": len(query_ids),
        "products_truncated_share": round(truncated_share(model, product_texts), 4),
        "queries_truncated_share": round(truncated_share(model, query_texts), 4),
        "encode_seconds": round(seconds, 1),
        # Checksums of the float32 vectors in id order: a rerun must give the same values.
        "product_vectors_sha256": hashlib.sha256(product_vectors.astype(np.float32).tobytes()).hexdigest(),
        "query_vectors_sha256": hashlib.sha256(query_vectors.astype(np.float32).tobytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "platform": platform.platform(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"products with embedding: {filled[0]:,} / {filled[1]:,}")
    print(f"queries with embedding:  {filled_q[0]:,} / {filled_q[1]:,}")
    print(f"truncated at {model.max_seq_length} tokens: products {manifest['products_truncated_share']:.1%}, "
          f"queries {manifest['queries_truncated_share']:.1%}")
    print(f"encoding took {seconds:.0f} s on {DEVICE}; manifest → {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
