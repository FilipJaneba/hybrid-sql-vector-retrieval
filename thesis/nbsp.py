"""Czech typography for the thesis Markdown: non-breaking spaces (CLAUDE.md §7).

Inserts U+00A0 (Pandoc keeps it in the DOCX)
- after the one-letter prepositions and conjunctions k, s, v, z, o, u, a, i (also capitalised),
- inside digit groups (42 994), between a number and %, h, s, ms, min, zn., NS, and inside dates (8. 11. 2026).
Code spans, math, HTML comments and link targets are left alone. Running it twice changes nothing.

Usage:  python thesis/nbsp.py thesis/chapters/02-metodika.md [more files]   (edits the files in place)
"""

import re
import sys
from pathlib import Path

NBSP = " "
PROTECTED = re.compile(r"(`[^`]*`|\$\$.*?\$\$|\$[^$\n]+\$|<!--.*?-->|\]\([^)]*\)|\{#[^}]*\})", re.S)
RULES = [
    (re.compile(r"(?<![\w.])([ksvzouaiKSVZOUAI]) (?=\S)"), r"\1" + NBSP),          # v textu
    (re.compile(r"(?<=\d) (?=\d{3}(?!\d))"), NBSP),                                    # 42 994
    (re.compile(r"(?<=\d) (?=(%|h|s|ms|min|zn\.|NS)(?!\w))"), NBSP),                    # 66,0 %
    (re.compile(r"(?<=\b\d\.) (?=\d{1,2}\.)|(?<=\b\d\d\.) (?=\d{1,2}\.)"), NBSP),       # 8. 11.
    (re.compile(r"(?<=\d\.) (?=\d{4}\b)"), NBSP),                                      # 11. 2026
]


def fix(text: str) -> str:
    parts = PROTECTED.split(text)
    for i in range(0, len(parts), 2):          # even indexes are unprotected text
        for pattern, repl in RULES:
            parts[i] = pattern.sub(repl, parts[i])
    return "".join(parts)


def main() -> None:
    for name in sys.argv[1:]:
        path = Path(name)
        old = path.read_text()
        new = fix(fix(old))                    # twice: "a v textu" needs two passes
        path.write_text(new)
        print(f"{name}: {new.count(NBSP) - old.count(NBSP)} non-breaking spaces added")


if __name__ == "__main__":
    main()
