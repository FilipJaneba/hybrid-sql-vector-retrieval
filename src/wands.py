"""Shared parsing of the raw WANDS files, used by profiling and loading."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "wands"


def load_raw(raw_dir: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (products, queries, labels) exactly as published (tab-separated files)."""
    products = pd.read_csv(raw_dir / "product.csv", sep="\t")
    queries = pd.read_csv(raw_dir / "query.csv", sep="\t")
    labels = pd.read_csv(raw_dir / "label.csv", sep="\t")
    return products, queries, labels


def parse_features(text) -> dict:
    """'key:value|key : value|…' → {key: value}. Keys and values are stripped.

    The source contains values without a key (' : no'); those are dropped.
    """
    if not isinstance(text, str) or not text.strip():
        return {}
    out = {}
    for part in text.split("|"):
        if ":" in part:
            key, value = part.split(":", 1)
            if key.strip():
                out[key.strip()] = value.strip()
    return out


def parse_category(text) -> list[str]:
    """'Furniture / Bedroom Furniture / Beds' → ['Furniture', 'Bedroom Furniture', 'Beds']; missing → []."""
    if not isinstance(text, str):
        return []
    return [part.strip() for part in text.split("/") if part.strip()]


def parse_classes(text) -> list[str]:
    """'Beds|Kids Beds' → ['Beds', 'Kids Beds']; missing → []."""
    if not isinstance(text, str):
        return []
    return list(dict.fromkeys(part.strip() for part in text.split("|") if part.strip()))
