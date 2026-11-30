"""Download raw candidate datasets into data/raw/ and record provenance in data/sources.json.

Usage:
    python -m src.data.download wands
    python -m src.data.download cfpb --date-min 2024-03-05 --date-max 2024-03-06

Only the standard library is used so the script runs before the project environment exists.
"""

import argparse
import csv
import hashlib
import io
import json
import struct
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SOURCES = ROOT / "data" / "sources.json"

# WANDS is pinned to the last commit of the repository (2022-01-18) so the download is reproducible.
WANDS_COMMIT = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"
WANDS_FILES = ["product.csv", "query.csv", "label.csv"]
WANDS_URL = "https://raw.githubusercontent.com/wayfair/WANDS/{commit}/dataset/{name}"

CFPB_API = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
CFPB_BULK = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"

# The CFPB CDN rejects unknown user agents with 403; a plain curl agent is accepted.
USER_AGENT = "curl/8.7.1"


def fetch(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record(key: str, entry: dict) -> None:
    sources = json.loads(SOURCES.read_text()) if SOURCES.exists() else {}
    sources[key] = entry
    SOURCES.write_text(json.dumps(sources, indent=2, ensure_ascii=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def download_wands() -> None:
    target = RAW / "wands"
    target.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in WANDS_FILES:
        url = WANDS_URL.format(commit=WANDS_COMMIT, name=name)
        data = fetch(url)
        (target / name).write_bytes(data)
        files[name] = {"url": url, "bytes": len(data), "sha256": sha256(data)}
        print(f"wands/{name}: {len(data):,} bytes")
    record("wands", {
        "description": "Wayfair ANnotation DataSet (Chen et al., ECIR 2022)",
        "repository": "https://github.com/wayfair/WANDS",
        "commit": WANDS_COMMIT,
        "license": "MIT",
        "downloaded_at": now(),
        "files": files,
    })


def bulk_header_columns() -> list[str]:
    """Read only the CSV header of the CFPB bulk zip via an HTTP range request.

    The first zip member starts at offset 0: a 30-byte local header, the file name, an extra
    field, then raw-deflate data. Decompressing the first chunk is enough to get the header row.
    """
    head = fetch(CFPB_BULK, headers={"Range": "bytes=0-262143"})
    sig, *_rest = struct.unpack("<I", head[:4])
    if sig != 0x04034B50:
        raise RuntimeError("unexpected zip layout")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    payload = head[30 + name_len + extra_len:]
    text = zlib.decompressobj(-15).decompress(payload).decode("utf-8", errors="replace")
    return next(csv.reader(io.StringIO(text)))


def download_cfpb(date_min: str, date_max: str) -> None:
    target = RAW / "cfpb"
    target.mkdir(parents=True, exist_ok=True)
    # The API ignores size/frm when format=csv and exports every complaint in the date window.
    url = (f"{CFPB_API}?format=csv&no_aggs=true"
           f"&date_received_min={date_min}&date_received_max={date_max}")
    data = fetch(url)
    name = f"complaints_{date_min}_{date_max}.csv"
    (target / name).write_bytes(data)
    print(f"cfpb/{name}: {len(data):,} bytes")
    bulk_cols = bulk_header_columns()
    print(f"bulk file columns: {bulk_cols}")
    record("cfpb", {
        "description": "CFPB Consumer Complaint Database, API CSV export for one date window",
        "api": CFPB_API,
        "query_url": url,
        "license": "CC0 (API spec); 'freely available for anyone to use' (CFPB site)",
        "downloaded_at": now(),
        "files": {name: {"bytes": len(data), "sha256": sha256(data)}},
        "bulk_file": CFPB_BULK,
        "bulk_header_columns": bulk_cols,
        "narrative_column_present": any("narrative" in c.lower() for c in bulk_cols),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["wands", "cfpb"])
    parser.add_argument("--date-min", default="2024-03-05")
    parser.add_argument("--date-max", default="2024-03-06")
    args = parser.parse_args()
    if args.dataset == "wands":
        download_wands()
    else:
        download_cfpb(args.date_min, args.date_max)


if __name__ == "__main__":
    main()
