"""Result tables for the thesis in Czech format (decimal comma, Czech names), from the run's output files.

Every number in chapter 4 is taken from this file, never typed by hand (CLAUDE.md §8). The tables are
Pandoc pipe tables with a pandoc-crossref caption (`: … {#tbl:…}`) above and the note below, as the FIS
template wants (CLAUDE.md §7). Same number of decimals in a column; minus sign U+2212. Every table gets the
Czech non-breaking spaces of thesis/nbsp.py, so that the copies in the drafts stay identical to the output.

Also computes the VO3 measure fixed before the run (D-029): for each RRF top-10 product, whether it is in
the top 10 of both fused lists, of the keyword list only, of the vector list only, or of neither.

Usage (after run, unjudged --apply, significance, expectations_check, postfilter_budget):
    python -m src.evaluation.tables_cs results/<run_id>
Output: results/<run_id>/tables_cs.md and vo3.csv
"""

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

from src.db import ROOT
from src.embeddings.embed import git_commit

NBSP = " "
APPROACH = {"keyword": "základní přístup", "prefilter": "předběžná filtrace",
            "postfilter": "dodatečná filtrace", "rrf": "hybridní (RRF)"}
SHORT = {"keyword": "základní", "prefilter": "předběžná", "postfilter": "dodatečná", "rrf": "RRF"}
CONDITION = {"semantic": "sémantické", "mixed_mild": "smíšené, mírná podmínka",
             "mixed_selective": "smíšené, přísná podmínka", "structured": "strukturované"}
TYPE = {"semantic": "sémantické", "mixed": "smíšené", "structured": "strukturované"}
ORDER = ["semantic", "mixed_mild", "mixed_selective", "structured"]
APPROACHES = ["keyword", "prefilter", "postfilter", "rrf"]
LABEL = {"indicated, material": "naznačuje podstatný rozdíl",
         "indicated, at least noticeable": "naznačuje alespoň znatelný rozdíl",
         "indicated, negligible": "naznačuje rozdíl, prakticky zanedbatelný",
         "indicated, size uncertain": "naznačuje rozdíl, velikost nejistá",
         "comparable (negligible)": "srovnatelné", "undecided": "data nerozhodují",
         "described only": "jen popis"}
VERDICT = {"potvrzeno": "potvrzeno", "vyvráceno": "vyvráceno", "nerozhodnuto": "nerozhodnuto"}


def load_nbsp():
    """The typography script thesis/nbsp.py (not a package, so it is loaded from its path)."""
    spec = importlib.util.spec_from_file_location("nbsp", ROOT / "thesis" / "nbsp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NBSP_RULES = load_nbsp()


def czech_spaces(text: str) -> str:
    """Non-breaking spaces as thesis/nbsp.py writes them (two passes, as its main() does)."""
    return NBSP_RULES.fix(NBSP_RULES.fix(text))


def num(x: float, d: int = 3, sign: bool = False) -> str:
    if pd.isna(x):
        return "–"
    if abs(x) < 0.5 * 10 ** -d:          # no "−0,000"
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−").replace(".", ",")


def pct(x: float, d: int = 1) -> str:
    return "–" if pd.isna(x) else f"{x * 100:.{d}f}".replace(".", ",") + NBSP + "%"


def table(caption: str, ident: str, header: list[str], rows: list[list[str]], note: str,
          align: str | None = None) -> str:
    align = align or "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"
    lines = [f": {caption} {{#tbl:{ident}}}", "", "| " + " | ".join(header) + " |", align]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return czech_spaces("\n".join(lines + ["", f"Poznámka: {note}", ""]))


def main_tables(summary: pd.DataFrame, ceilings: pd.DataFrame) -> str:
    """The main result as two tables, P@10 and R@10 with its ceiling (split on 23. 11. 2026 at Filip's request:
    the former single table had 11 columns and its header words broke in the FIS template; same numbers)."""
    s = summary[summary["relevance"] == "exact"].set_index(["condition", "approach"])
    p_rows, r_rows = [], []
    for c in ORDER:
        n = int(s.loc[(c, "keyword"), "queries"])
        p_rows.append([CONDITION[c], str(n)] + [num(s.loc[(c, a), "p10"]) for a in APPROACHES])
        r_rows.append([CONDITION[c], str(n)] + [num(s.loc[(c, a), "r10"]) for a in APPROACHES]
                      + [num(ceilings.loc[c, "ceiling_r10"])])
    names = [APPROACH[a] for a in APPROACHES]
    p10 = table("Průměrná P@10 podle podmínky a přístupu (hodnocení WANDS, relevantní = Exact)",
                "p10", ["Podmínka", "Dotazy", *names], p_rows,
                "Neohodnocené produkty se počítají jako nerelevantní. Bez podmínky (sémantické dotazy) vrací "
                "dodatečná filtrace stejný seznam jako předběžná. Vlastní zpracování.")
    r10 = table("Průměrná R@10 a její strop podle podmínky a přístupu (hodnocení WANDS, relevantní = Exact)",
                "r10", ["Podmínka", "Dotazy", *names, "Strop R@10"], r_rows,
                "Neohodnocené produkty se počítají jako nerelevantní. Bez podmínky (sémantické dotazy) vrací "
                "dodatečná filtrace stejný seznam jako předběžná. Strop R@10 = průměr min(10, |R|)/|R|. "
                "Vlastní zpracování.")
    return p10 + "\n" + r10


def test_table(sig: pd.DataFrame) -> str:
    rows = []
    for r in sig[sig["query_type"].isin(["semantic", "mixed"])].itertuples():
        rows.append([TYPE[r.query_type], f"{SHORT[r.approach_a]} − {SHORT[r.approach_b]}", str(r.queries),
                     num(r.mean_diff, sign=True), f"[{num(r.ci_low)}; {num(r.ci_high)}]", num(r.effect, 2),
                     f"{r.wins}/{r.ties}/{r.losses}", num(r.p_holm, 4), LABEL[r.label]])
    header = ["Typ", "Dvojice A − B", "Dotazy", "Rozdíl P@10", "95% interval", "Účinek", "V/R/P", "p (Holm)",
              "Formulace"]
    return table("Párové testy rozdílů P@10 u sémantických a smíšených dotazů", "testy", header, rows,
                 "Rozdíl = průměr přes dotazy P@10 přístupu A minus P@10 přístupu B; u smíšených dotazů je hodnota "
                 "dotazu průměrem obou podmínek. Účinek a p-hodnota podle oddílu [-@sec:statistika]; V/R/P = "
                 "počet dotazů, kde A vyhrál / remizoval / prohrál. Nejmenší p-hodnota je při c = 0 rovna "
                 "1/100 001, po Holmově korekci přes 8 testů 8 × 1/100 001, po zaokrouhlení 0,0001 (vlastní "
                 "výpočet). Vlastní zpracování.",
                 "|---|---|---:|---:|---:|---:|---:|---:|---|")


def structured_table(sig: pd.DataFrame) -> str:
    rows = [[f"{SHORT[r.approach_a]} − {SHORT[r.approach_b]}", num(r.mean_diff, sign=True),
             f"[{num(r.ci_low)}; {num(r.ci_high)}]", num(r.effect, 2), f"{r.wins}/{r.ties}/{r.losses}"]
            for r in sig[sig["query_type"] == "structured"].itertuples()]
    return table("Rozdíly P@10 u strukturovaných dotazů (47 dotazů, jen popis)", "strukturovane",
                 ["Dvojice A − B", "Rozdíl P@10", "95% interval", "Účinek", "V/R/P"], rows,
                 "Strukturované dotazy se netestují (oddíl [-@sec:statistika]); intervaly jsou jen popisné. "
                 "Vlastní zpracování.")


def views_table(sig: pd.DataFrame, info: dict) -> str:
    tested = sig[sig["query_type"].isin(["semantic", "mixed"])]
    names = {"tieaware": "se zohledněním shodných skóre", "nodup": "bez téměř shodných dotazů",
             "upper": "horní mez (neohodnocené = relevantní)"}
    rows = []
    for view, name in names.items():
        same = tested[f"same_{view}"].astype(bool)
        changed = [f"{TYPE[r.query_type]}: {SHORT[r.approach_a]} − {SHORT[r.approach_b]}"
                   for r in tested[~same].itertuples()]
        rows.append([name, f"{int(same.sum())} z {len(tested)}", "; ".join(changed) if changed else "žádné"])
    rows.append(["doplněná P@10 (WANDS + autor)", "nevznikla", info["completed_view_cs"]])
    return table("Rozhodnutí osmi testů v pohledech citlivosti", "citlivost",
                 ["Pohled", "Beze změny", "Změněná rozhodnutí"], rows,
                 "Rozhodnutí se počítá jako nezměněné, je-li výsledek Holmova testu stejný, a pokud naznačuje "
                 "rozdíl, i jeho směr. Vlastní zpracování.", "|---|---:|---|")


def predicate_table(metrics: pd.DataFrame) -> str:
    """P@10 of the 131 queries that run as mixed: without a predicate (semantic condition) and with each level."""
    m = metrics[metrics["relevance"] == "exact"]
    mixed_ids = set(m.loc[m["condition"] == "mixed_mild", "query_id"])
    rows = []
    for cond in ("semantic", "mixed_mild", "mixed_selective"):
        g = m[(m["condition"] == cond) & m["query_id"].isin(mixed_ids)]
        means = g.groupby("approach")["p10"].mean()
        name = "bez podmínky" if cond == "semantic" else CONDITION[cond].replace("smíšené, ", "")
        rows.append([name, str(g["query_id"].nunique())] + [num(means[a]) for a in APPROACHES])
    return table("P@10 týchž 131 dotazů bez obchodní podmínky a s ní", "predikat",
                 ["Podmínka", "Dotazy"] + [APPROACH[a] for a in APPROACHES], rows,
                 "Jen dotazy, které se vyhodnocují i jako smíšené. Bez podmínky vrací dodatečná filtrace stejný "
                 "seznam jako předběžná. Vlastní zpracování.")


def holes_table(summary: pd.DataFrame, corrected: pd.DataFrame) -> str:
    s = summary[summary["relevance"] == "exact"].set_index(["condition", "approach"])
    c = corrected.set_index(["condition", "approach"])
    rows = []
    for cond in ORDER:
        for a in APPROACHES:
            rows.append([CONDITION[cond], APPROACH[a], pct(s.loc[(cond, a), "unjudged10"]),
                         num(s.loc[(cond, a), "p10"]), str(int(c.loc[(cond, a), "judged_holes"])),
                         pct(c.loc[(cond, a), "exact_rate_holes"], 0), num(c.loc[(cond, a), "p10_corrected"])])
    return table("Neohodnocené produkty mezi prvními deseti výsledky a opravený odhad P@10", "neohodnocene",
                 ["Podmínka", "Přístup", "Podíl neohodnocených", "P@10 (WANDS)", "Ohodnoceno ve vzorku",
                  "Z toho Exact", "Opravený odhad P@10"], rows,
                 "Opravený odhad podle rovnice [-@eq:opraveny-odhad]: P@10 + podíl neohodnocených × podíl Exact "
                 "ve vzorku 30 dotazů; "
                 "popisný, netestuje se. Kde ve vzorku není žádný neohodnocený produkt, odhad se rovná P@10. "
                 "Vlastní zpracování.", "|---|---|---:|---:|---:|---:|---:|")


def calibration_table(run: Path) -> str:
    """Cross table only; the agreement measures (judging_report.json) are quoted in the text of chapter 4."""
    key = pd.read_csv(run / "judging_key.csv")
    sheet = pd.read_excel(run / "judging_sheet.xlsx")
    cal = key.merge(sheet[["row", "judgment"]], on="row")
    cal = cal[cal["kind"] == "calibration"]
    labels = ["Exact", "Partial", "Irrelevant"]
    cross = pd.crosstab(cal["wands_label"], cal["judgment"]).reindex(index=labels, columns=labels, fill_value=0)
    rows = [[w] + [str(int(cross.loc[w, f])) for f in labels] + [str(int(cross.loc[w].sum()))] for w in labels]
    rows.append(["celkem"] + [str(int(cross[f].sum())) for f in labels] + [str(int(cross.values.sum()))])
    return table("Kalibrační dvojice: hodnocení WANDS (řádky) a autora (sloupce)", "kalibrace",
                 ["WANDS \\ autor"] + labels + ["celkem"], rows, "Vlastní zpracování.")


def budget_table(budget: pd.DataFrame) -> str:
    b = budget[budget["relevance"] == "exact"]
    rows = [[CONDITION[r.condition], str(r.n_candidates), num(r.mean_returned, 1), pct(r.share_below_10),
             num(r.prefilter_p10), num(r.p10), num(r.delta_p10, sign=True), num(r.delta_r10, sign=True)]
            for r in b.itertuples()]
    return table("Dodatečná filtrace se 40 a se 100 kandidáty", "kandidati",
                 ["Podmínka", "N", "Průměrně vráceno", "Méně než 10 výsledků", "P@10 předběžná",
                  "P@10 dodatečná", "ΔP@10", "ΔR@10"], rows,
                 "Δ = předběžná − dodatečná filtrace (průměr přes dotazy). N = 100 je hlavní běh, N = 40 doplňková "
                 "analýza ohlášená před během. Vlastní zpracování.")


def expectations_table(exp: dict) -> str:
    e = exp
    rows = [
        ["E1", "dotazy se značkou: základní > vektory", (f"{num(e['E1']['mean_diff'], sign=True)} "
         f"[{num(e['E1']['ci_low'])}; {num(e['E1']['ci_high'])}]"), VERDICT[e["E1"]["verdict"]]],
        ["E2", "sémantické: vektory > základní", (f"{num(e['E2']['mean_diff'], sign=True)}, "
         f"{LABEL[e['E2']['label']]}"), VERDICT[e["E2"]["verdict"]]],
        ["E3a", "RRF neprohraje se vstupy (sémantické)", "; ".join(
            f"{p['pair'].replace('keyword', 'základní').replace('prefilter', 'předběžná').replace('rrf', 'RRF')} "
            f"{num(p['mean_diff'], sign=True)}" for p in e["E3a"]["pairs"]), VERDICT[e["E3a"]["verdict"]]],
        ["E3b", "značky: vektory < RRF < základní", " < ".join(num(e["E3b"]["means"][a]) for a in
                                                            ("prefilter", "rrf", "keyword")),
         VERDICT[e["E3b"]["verdict"]]],
        ["E4", "strukturované: žádný interval celý mimo ±0,10",
         f"{e['E4']['pairs_entirely_outside']} z {len(e['E4']['pairs'])} intervalů mimo", VERDICT[e["E4"]["verdict"]]],
        ["E5", "smíšené: stejné směry, menší rozdíly", (f"průměrné \\|Δ\\| {num(e['E5']['mean_abs_diff_mixed'])} "
         f"proti {num(e['E5']['mean_abs_diff_semantic_same_queries'])}"), VERDICT[e["E5"]["verdict"]]],
    ]
    return table("Vyhodnocení očekávání zapsaných před během", "ocekavani",
                 ["", "Očekávání", "Výsledek (P@10)", "Verdikt"], rows,
                 f"Pravidla verdiktů jsou uvedena v příloze A. U E1 platí pro "
                 f"ostatních {e['E1_context_other_semantic']['queries']} sémantických dotazů rozdíl "
                 f"{num(e['E1_context_other_semantic']['mean_diff'], sign=True)}. Vlastní zpracování.",
                 "|---|---|---|---|")


def vo3(results: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    r = results[(results["approach"] == "rrf") & (results["rank"] <= 10)].copy()
    kw = r["keyword_rank"].fillna(10**6) <= 10
    vec = r["vector_rank"].fillna(10**6) <= 10
    r["category"] = "neither"
    r.loc[kw & vec, "category"] = "both"
    r.loc[kw & ~vec, "category"] = "keyword_only"
    r.loc[~kw & vec, "category"] = "vector_only"
    share = (r.groupby(["query_id", "condition"])["category"].value_counts(normalize=True)
             .unstack(fill_value=0.0).reindex(columns=["both", "keyword_only", "vector_only", "neither"],
                                              fill_value=0.0))
    return share.groupby("condition").mean().reindex(ORDER)


def vo3_table(share: pd.DataFrame) -> str:
    rows = [[CONDITION[c]] + [pct(share.loc[c, k]) for k in share.columns] for c in share.index]
    return table("Původ prvních deseti výsledků hybridního přístupu (VO3)", "vo3",
                 ["Podmínka", "V obou seznamech", "Jen fulltext", "Jen vektory", "V žádném"], rows,
                 "U každého produktu z prvních deseti výsledků RRF: zda je mezi prvními deseti ve fulltextovém, ve "
                 "vektorovém seznamu, v obou, nebo v žádném (místa 11–100 v obou). Průměrný podíl přes dotazy. "
                 "Vlastní zpracování.")


def supplementary(summary: pd.DataFrame) -> str:
    out = []
    for rel, ident, cap in (("exact", "doplnkove-k", "P@K a R@K pro K = 5 a K = 20 (relevantní = Exact)"),
                            ("exact_partial", "exact-partial", "P@10 a R@10 s relevantními Exact i Partial")):
        s = summary[summary["relevance"] == rel].set_index(["condition", "approach"])
        cols = ["p5", "p20", "r5", "r20"] if rel == "exact" else ["p10", "r10"]
        rows = [[CONDITION[c], APPROACH[a]] + [num(s.loc[(c, a), k]) for k in cols]
                for c in ORDER for a in APPROACHES]
        out.append(table(cap, ident, ["Podmínka", "Přístup"] + [k.upper().replace("P", "P@").replace("R", "R@")
                                                                for k in cols], rows,
                         "Vlastní zpracování.", "|---|---|" + "---:|" * len(cols)))
    return "\n".join(out)


def shortfall_table(short: pd.DataFrame) -> str:
    rows = [[CONDITION[r.condition], str(r.k), pct(r.share_short), num(r.mean_dp, sign=True),
             num(r.mean_dr, sign=True)] for r in short.itertuples()]
    return table("Ztráta dodatečné filtrace proti předběžné (100 kandidátů)", "ztrata",
                 ["Podmínka", "K", "Méně než K výsledků", "ΔP@K", "ΔR@K"], rows,
                 "Δ = předběžná − dodatečná filtrace. Seznam dodatečné filtrace je při přesném hledání začátkem "
                 "seznamu předběžné, proto se dvojice netestuje. Vlastní zpracování.")


VARIANT = {"ef40_off": "výchozí (ef_search 40, iterativní prohledávání vypnuto)",
           "ef40_relaxed": "ef_search 40, iterativní prohledávání relaxed_order",
           "ef40_strict": "ef_search 40, iterativní prohledávání strict_order",
           "ef100_off": "ef_search 100, iterativní prohledávání vypnuto"}


def hnsw_table(hnsw: pd.DataFrame, info: dict) -> str:
    """Exploratory D-032: the plain index query with an HNSW index next to the exact pre-filter (mean over builds)."""
    h = hnsw.groupby(["variant", "condition"], sort=False).mean(numeric_only=True).reset_index()
    rows = []
    for c in ORDER:
        for v, name in VARIANT.items():
            r = h[(h["condition"] == c) & (h["variant"] == v)].iloc[0]
            rows.append([CONDITION[c], name, pct(r["uses_hnsw"], 0), num(r["mean_returned"], 1),
                         pct(r["share_below_10"]), pct(r["agree10"]), num(r["exact_p10"]), num(r["p10"]),
                         num(r["delta_p10"], sign=True)])
    def spread(col):
        x = hnsw.pivot_table(index=["variant", "condition"], columns="build", values=col)
        return (x.max(axis=1) - x.min(axis=1)).max()
    header = ["Podmínka", "Nastavení indexu", "Plán s indexem", "Vráceno", "Méně než 10", "Shoda s přesným",
              "P@10 přesně", "P@10 s indexem", "Rozdíl"]
    return table("Dotaz s indexem HNSW při výchozím a upraveném nastavení pgvectoru proti přesné předběžné filtraci "
                 "(explorační analýza)", "hnsw", header, rows,
                 "Explorační analýza po zmrazení (mimo Holmovu korekci a C5). Dotaz `WHERE predikát ORDER BY "
                 "embedding <=> q LIMIT 20` nad kopií tabulky produktů s indexem HNSW (m = 16, ef_construction = 64, "
                 "výchozí hodnoty pgvectoru) a indexy B-strom na sloupcích predikátů; plán volí optimalizátor. "
                 "Hodnoty jsou průměrem přes všechna sestavení indexu (graf HNSW se při každém sestavení liší). "
                 "Plán s indexem = podíl dotazů, v jejichž plánu je index HNSW. Vráceno = průměrný počet vrácených "
                 "produktů (nejvýše 20). Shoda s přesným = podíl prvních deseti produktů přesné předběžné filtrace, "
                 "které dotaz s indexem vrátil. Rozdíl = P@10 přesně − P@10 s indexem. Index byl sestaven "
                 f"{len(info['build_seconds'])}×; průměrná P@10 se mezi sestaveními liší nejvýše o "
                 f"{num(spread('p10'), 3)}, podíl dotazů s méně než 10 výsledky nejvýše o "
                 f"{num(spread('share_below_10') * 100, 1)} procentního bodu. Vlastní zpracování.",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|")


def hnsw_short_table(hnsw: pd.DataFrame) -> str:
    """Chapter-4 version of tbl:hnsw: defaults for every condition, all settings for the selective condition."""
    h = hnsw.groupby(["variant", "condition"], sort=False).mean(numeric_only=True).reset_index()
    pick = [(c, "ef40_off") for c in ORDER if c != "mixed_selective"] + \
           [("mixed_selective", v) for v in VARIANT]
    rows = []
    for c, v in pick:
        r = h[(h["condition"] == c) & (h["variant"] == v)].iloc[0]
        rows.append([CONDITION[c], VARIANT[v], pct(r["share_below_10"]), num(r["exact_p10"]), num(r["p10"]),
                     num(r["delta_p10"], sign=True)])
    return table("Dotaz s indexem HNSW proti přesné předběžné filtraci: výchozí nastavení a nastavení pro přísnou "
                 "podmínku (explorační analýza)", "hnsw-kratce",
                 ["Podmínka", "Nastavení indexu", "Méně než 10", "P@10 přesně", "P@10 s indexem", "Rozdíl"], rows,
                 "Výběr z tabulky [-@tbl:hnsw] v příloze C, průměr přes sestavení indexu. Rozdíl = P@10 přesně − "
                 "P@10 s indexem. Explorační analýza po zmrazení. Vlastní zpracování.",
                 "|---|---|---:|---:|---:|---:|")


def rrf_table(rrf: pd.DataFrame) -> str:
    """Exploratory D-032: mean P@10 of RRF for k × depth, frozen setting k = 60, depth = 100."""
    depths = sorted(rrf["depth"].unique())
    rows = []
    for c in ORDER:
        g = rrf[rrf["condition"] == c]
        for k in sorted(g["rrf_k"].unique()):
            cells = [CONDITION[c], str(k)]
            for d in depths:
                v = g[(g["rrf_k"] == k) & (g["depth"] == d)]["p10"].iloc[0]
                cells.append(("**" + num(v) + "**") if (k, d) == (60, 100) else num(v))
            rows.append(cells)
    header = ["Podmínka", "k"] + [f"hloubka {d}" for d in depths]
    return table("Průměrná P@10 hybridního přístupu podle konstanty k a hloubky fúze (explorační analýza)",
                 "rrf-citlivost", header, rows,
                 "Explorační analýza po zmrazení; žádná hodnota z ní nebyla zvolena. Přepočet z uložených seznamů "
                 "základního přístupu a předběžné filtrace (prvních 100 produktů), shodný s hlavním během pro "
                 "k = 60 a hloubku 100 (tučně) u všech 535 kombinací dotazu a podmínky. Relevantní = Exact, "
                 "neohodnocené produkty jako nerelevantní. Vlastní zpracování.", "|---|---:|---:|---:|---:|")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    summary = pd.read_csv(run / "summary.csv")
    ceilings = pd.read_csv(ROOT / "results" / "test-set" / "summary.csv")
    ceilings = ceilings[ceilings["relevance"] == "exact"].set_index("condition")
    sig = pd.read_csv(run / "significance.csv")
    sig_info = json.loads((run / "significance.json").read_text())
    exp = json.loads((run / "expectations.json").read_text())
    share = vo3(pd.read_csv(run / "results.csv"), pd.read_csv(run / "metrics.csv"))
    share.to_csv(run / "vo3.csv")
    info = {"completed_view_cs": "vzorek 30 dotazů místo všech neohodnocených produktů (1 174 > 1 000); "
            "doporučení stojí na hlavním výsledku"} if sig_info.get("completed_view", "").startswith("none") else \
        {"completed_view_cs": sig_info.get("completed_view", "")}
    parts = [f"<!-- generated by python -m src.evaluation.tables_cs {run.name}; git {git_commit()} -->", "",
             main_tables(summary, ceilings), test_table(sig), structured_table(sig), views_table(sig, info),
             predicate_table(pd.read_csv(run / "metrics.csv")), shortfall_table(pd.read_csv(run / "shortfall.csv")),
             holes_table(summary, pd.read_csv(run / "corrected.csv")),
             calibration_table(run), budget_table(pd.read_csv(run / "postfilter_n40_summary.csv")),
             expectations_table(exp), vo3_table(share), supplementary(summary)]
    if (run / "hnsw_summary.csv").exists():                                  # exploratory, D-032
        parts.append(hnsw_table(pd.read_csv(run / "hnsw_summary.csv"), json.loads((run / "hnsw.json").read_text())))
        parts.append(hnsw_short_table(pd.read_csv(run / "hnsw_summary.csv")))
    if (run / "rrf_sensitivity_summary.csv").exists():                       # exploratory, D-032
        parts.append(rrf_table(pd.read_csv(run / "rrf_sensitivity_summary.csv")))
    (run / "tables_cs.md").write_text("\n".join(parts))
    print(f"output → {run / 'tables_cs.md'}, {run / 'vo3.csv'}")


if __name__ == "__main__":
    main()
