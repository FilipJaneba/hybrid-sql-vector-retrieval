"""Database connection using the settings in .env (environment variables take precedence)."""

import os
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]


def read_env(path: Path = ROOT / ".env") -> dict:
    """Parse simple KEY=VALUE lines; comments and blank lines are ignored."""
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def connect(**kwargs) -> psycopg.Connection:
    env = {**read_env(), **os.environ}
    return psycopg.connect(
        host=env.get("POSTGRES_HOST", "127.0.0.1"),
        port=env.get("POSTGRES_PORT", "5433"),
        dbname=env.get("POSTGRES_DB", "thesis"),
        user=env.get("POSTGRES_USER", "thesis"),
        password=env["POSTGRES_PASSWORD"],
        **kwargs,
    )
