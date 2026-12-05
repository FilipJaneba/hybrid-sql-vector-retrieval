"""Figures for chapter 4 (static PNG for the Word build, Czech labels, decimal comma).

Figure 1 (obr-p10-podminky.png): mean P@10 (WANDS Exact) of the four approaches per condition, with the 95 %
t-interval of each mean (descriptive; the tests of the differences are in table tbl:testy). Same numbers as
table tbl:p10. Without a predicate (semantic condition) post-filtering returns the same list as pre-filtering.
Figure 2 (obr-hnsw.png): exploratory analysis D-032, selective condition (review_count >= 100, 131 queries):
P@10 and the share of queries with fewer than 10 results for the exact pre-filter and the plain query with an
HNSW index under four settings; bars = mean over the index builds (the range between builds is at most a few
thousandths and is given in the note below the figure, not drawn: whiskers that short would not be visible).

Colours: a colour-blind-safe palette (blue, orange, aqua, yellow); approaches are also told apart by marker shape
and the legend, and the numbers are in the tables in the text. In Figure 2 the colours mean query settings, not
approaches (grey = exact pre-filter without an index, the reference; orange = pgvector default; blue = changed
settings), so the figure has its own legend.

Usage:  python -m src.evaluation.figures results/<run_id>
Output: thesis/figures/obr-p10-podminky.png, thesis/figures/obr-hnsw.png (300 dpi)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import stats  # noqa: E402

from src.db import ROOT  # noqa: E402

OUT = ROOT / "thesis" / "figures"
APPROACHES = [("keyword", "základní přístup", "#2a78d6", "o"), ("prefilter", "předběžná filtrace", "#eb6834", "s"),
              ("postfilter", "dodatečná filtrace", "#1baf7a", "^"), ("rrf", "hybridní (RRF)", "#eda100", "D")]
CONDITIONS = [("semantic", "sémantické"), ("mixed_mild", "smíšené,\nmírná podmínka"),
              ("mixed_selective", "smíšené,\npřísná podmínka"), ("structured", "strukturované")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
REF, DEFAULT, TUNED = "#9b9a96", "#eb6834", "#2a78d6"   # Figure 2: reference / pgvector default / changed settings
WIDTH = 15.5 / 2.54                       # text block of the FIS template, inches


def comma(x, _pos=None, d=1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def style() -> None:
    plt.rcParams.update({"font.family": "Georgia", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False, "savefig.dpi": 300, "savefig.facecolor": "white"})


def figure_conditions(metrics: pd.DataFrame) -> Path:
    m = metrics[metrics["relevance"] == "exact"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    offsets = np.linspace(-0.27, 0.27, len(APPROACHES))
    for (a, label, color, marker), off in zip(APPROACHES, offsets):
        means, lows, highs = [], [], []
        for c, _ in CONDITIONS:
            v = m[(m["condition"] == c) & (m["approach"] == a)]["p10"].to_numpy()
            mean, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            half = stats.t.ppf(0.975, len(v) - 1) * se
            means.append(mean), lows.append(half), highs.append(half)
        x = np.arange(len(CONDITIONS)) + off
        ax.errorbar(x, means, yerr=[lows, highs], fmt=marker, color=color, ecolor=color, elinewidth=1.4,
                    capsize=0, markersize=6.5, markeredgecolor="white", markeredgewidth=0.8, label=label)
    counts = [m[(m["condition"] == c) & (m["approach"] == "keyword")].shape[0] for c, _ in CONDITIONS]
    ax.set_xticks(range(len(CONDITIONS)), [f"{name}\n({n} dotazů)" for (_, name), n in zip(CONDITIONS, counts)])
    ax.set_ylabel("průměrná P@10 (hodnocení WANDS, Exact)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: comma(x, p, 1)))
    ax.set_ylim(0.3, 0.8)
    ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], linestyle="none", marker=marker, color=color, markersize=6.5, markeredgecolor="white",
                      markeredgewidth=0.8, label=label) for _, label, color, marker in APPROACHES]   # markers only
    ax.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), handletextpad=0.3,
              columnspacing=1.2)
    fig.tight_layout()
    path = OUT / "obr-p10-podminky.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_hnsw(hnsw: pd.DataFrame, metrics: pd.DataFrame) -> Path:
    h = hnsw[hnsw["condition"] == "mixed_selective"]
    exact = metrics[(metrics["relevance"] == "exact") & (metrics["condition"] == "mixed_selective")
                    & (metrics["approach"] == "prefilter")]
    rows = [("přesná předběžná filtrace\n(bez indexu)", exact["p10"].mean(), (exact["returned"] < 10).mean(), REF)]
    names = {"ef40_off": ("index, výchozí nastavení\n(ef_search 40)", DEFAULT),
             "ef40_relaxed": ("index, iterativní\nrelaxed_order", TUNED),
             "ef40_strict": ("index, iterativní\nstrict_order", TUNED),
             "ef100_off": ("index, ef_search 100", TUNED)}
    for v, (name, color) in names.items():
        g = h[h["variant"] == v]
        rows.append((name, g["p10"].mean(), g["share_below_10"].mean(), color))
    rows = rows[::-1]                                  # first row on top
    labels = [r[0] for r in rows]
    y = np.arange(len(rows))
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.35), sharey=True)
    colors = [r[3] for r in rows]
    for ax, col, fmt, title, lim in ((left, 1, lambda x: comma(x, None, 3), "P@10", 0.6),
                                     (right, 2, lambda x: comma(100 * x, None, 1) + "\u00a0%",
                                      "dotazy s méně než 10 výsledky", 1.0)):
        vals = [r[col] for r in rows]
        ax.barh(y, vals, height=0.55, color=colors, edgecolor="white", linewidth=1)
        for yi, v in zip(y, vals):
            ax.text(v + lim * 0.015, yi, fmt(v), va="center", fontsize=8, color=INK)
        ax.set_xlim(0, lim)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.xaxis.set_major_formatter(FuncFormatter(
            (lambda x, p: comma(x, p, 1)) if col == 1 else (lambda x, p: comma(100 * x, p, 0) + " %")))
        ax.grid(axis="y", visible=False)
    left.set_yticks(y, labels)
    handles = [Patch(color=REF, label="bez indexu (reference)"),
               Patch(color=DEFAULT, label="index, výchozí nastavení pgvectoru"),
               Patch(color=TUNED, label="index, upravené nastavení")]
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0), handlelength=1.2,
               handletextpad=0.4, columnspacing=1.2, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = OUT / "obr-hnsw.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    metrics = pd.read_csv(run / "metrics.csv")
    print(figure_conditions(metrics))
    print(figure_hnsw(pd.read_csv(run / "hnsw_summary.csv"), metrics))


if __name__ == "__main__":
    main()
