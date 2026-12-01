"""Exploratory error analysis (D-032, after the freeze): why full text or vectors win on a query. Designed but not
carried out: the selection and the coding sheet exist, no query was coded (thesis, appendix D.7).

Selection rule, fixed before any coding: every test query in its base condition (semantic queries without a
predicate, structured queries with their class predicate) whose P@10 (WANDS Exact) differs between the keyword
baseline and the vector pre-filter by at least 0.3. No sampling, no look at the reasons before the rule.

Two steps:
  sheet    writes results/<run>/error_analysis_sheet.xlsx: one row per selected query (text, type, named entity,
           P@10 of both approaches, which one wins) with empty coding columns, a sheet with both top-10 lists
           (product name, class, WANDS label or "neohodnoceno"), and the codebook (kódovník). The coder was to
           finalise the codebook BEFORE coding, code without AI tools and record the time spent.
  summary  reads the coded sheet and writes results/<run>/error_analysis.md and error_analysis_summary.csv:
           counts of the primary cause by winner, and the share of queries where the cause is "artefakt
           hodnocení" (K7). Descriptive only; outside Holm and C5. The coder is not blind to the winner (the P@10
           values show it); this is a limit stated in the thesis. Optional: recode 10 queries a week later to
           estimate the coder's own agreement.

Usage (database running for `sheet`):  python -m src.evaluation.error_analysis sheet results/<run_id>
                                       python -m src.evaluation.error_analysis summary results/<run_id>
"""

import argparse
from pathlib import Path

import pandas as pd

from src.db import connect

THRESHOLD = 0.3
SHEET = "error_analysis_sheet.xlsx"
# Codebook v2 (9. 11. 2026): categories are properties of the query or of the losing list, so
# that each can occur for either approach; a priority order makes the choice of the primary cause unique.
# Draft proposed with an AI assistant (thesis, appendix E); to be finalised by the author BEFORE coding
# (sheet "kódovník").
CODEBOOK = [
    ("K7", "Artefakt hodnocení",
     "Rozdíl vzniká hlavně neohodnocenými produkty nebo hranicí Exact/Partial, ne skutečnou kvalitou.",
     "Přiřadit jako první, jsou-li alespoň 5 z 10 produktů prohrávajícího seznamu neohodnocené nebo Partial "
     "a podle pokynů WANDS by mohly být Exact."),
    ("K1", "Vlastní název (značka, kolekce, model)",
     "Dotaz obsahuje vlastní název; prohrávající seznam produkty s tímto názvem nemá nebo jich má málo.",
     "Název je v dotazu a ve vyhrávajícím seznamu, v prohrávajícím chybí."),
    ("K3", "Jiný typ produktu",
     "Prohrávající seznam obsahuje příbuzný, ale jiný typ produktu (např. stolek místo židle).",
     "Typ produktu ve většině chyb prohrávajícího seznamu nesedí."),
    ("K2", "Atribut nebo číselný údaj",
     "Typ produktu sedí, ale vlastnost z dotazu ne (barva, materiál, rozměr, počet kusů, číslo modelu).",
     "Typ sedí, vlastnost ne; platí pro kterýkoli přístup."),
    ("K5", "Rozpad víceslovného pojmu",
     "Dotaz je ustálené spojení (např. „accent chair“); prohrávající seznam obsahuje produkty jen s jedním "
     "(často běžným) slovem spojení.", "Chyby obsahují jen část spojení."),
    ("K6", "Významový posun",
     "Prohrávající seznam obsahuje produkty významově blízké, které ale potřebě neodpovídají (souvisí s tématem, "
     "ne s věcí).", "Chyby nemají společné slovo s dotazem, jen souvisejí s tématem."),
    ("K4", "Rozdíl ve slovníku",
     "Relevantní produkty ve vyhrávajícím seznamu popisují potřebu jinými slovy, než má dotaz.",
     "Vyhrávající seznam má relevantní produkty bez slov dotazu."),
    ("K8", "Jiné", "Nic z uvedeného; popsat v poznámce.", "Použít výjimečně."),
]
PRIORITY = "K7 → K1 → K3 → K2 → K5 → K6 → K4 → K8 (první kategorie, jejíž pravidlo platí, je hlavní příčina)"


def select(metrics: pd.DataFrame) -> pd.DataFrame:
    m = metrics[(metrics["relevance"] == "exact") & metrics["condition"].isin(["semantic", "structured"])]
    p = m.pivot_table(index=["query_id", "condition", "query_type", "named_entity"], columns="approach",
                      values="p10").reset_index()
    p["delta"] = p["keyword"] - p["prefilter"]
    s = p[p["delta"].abs() >= THRESHOLD - 1e-9].copy()
    s["winner"] = s["delta"].map(lambda d: "fulltext" if d > 0 else "vektory")
    return s.sort_values(["winner", "delta"], ascending=[True, False])


def sheet(run: Path) -> None:
    metrics, results = pd.read_csv(run / "metrics.csv"), pd.read_csv(run / "results.csv")
    chosen = select(metrics)
    with connect() as conn, conn.cursor() as cur:
        texts = dict(cur.execute("SELECT query_id, query_text FROM wands_query").fetchall())
        names = {r[0]: (r[1], r[2]) for r in cur.execute(
            "SELECT p.product_id, p.name, string_agg(pc.name, '; ' ORDER BY pc.name) FROM product p "
            "LEFT JOIN product_product_class ppc USING (product_id) LEFT JOIN product_class pc USING (class_id) "
            "GROUP BY p.product_id, p.name").fetchall()}
    coding = pd.DataFrame({
        "query_id": chosen["query_id"], "dotaz": chosen["query_id"].map(texts), "typ": chosen["query_type"],
        "značka": chosen["named_entity"], "P@10 fulltext": chosen["keyword"].round(1),
        "P@10 vektory": chosen["prefilter"].round(1), "vyhrává": chosen["winner"],
        "hlavní příčina (K1–K8)": "", "vedlejší příčina": "", "poznámka": ""})
    lists = []
    for r in chosen.itertuples():
        for approach, label in (("keyword", "fulltext"), ("prefilter", "vektory")):
            top = results[(results["query_id"] == r.query_id) & (results["condition"] == r.condition)
                          & (results["approach"] == approach) & (results["rank"] <= 10)].sort_values("rank")
            for t in top.itertuples():
                name, cls = names.get(t.product_id, ("", ""))
                lists.append({"query_id": r.query_id, "dotaz": texts[r.query_id], "přístup": label,
                              "pořadí": t.rank, "produkt": name, "třída": cls,
                              "WANDS": {"unjudged": "neohodnoceno"}.get(t.label, t.label)
                              if isinstance(t.label, str) else "neohodnoceno"})
    book = pd.DataFrame(CODEBOOK, columns=["kód", "příčina", "definice", "rozhodovací pravidlo"])
    book.loc[len(book)] = ["pořadí", "", PRIORITY, "Návrh AI; před kódováním upravit a zapsat datum finální verze."]
    with pd.ExcelWriter(run / SHEET) as xl:
        coding.to_excel(xl, sheet_name="kódování", index=False)
        pd.DataFrame(lists).to_excel(xl, sheet_name="seznamy", index=False)
        book.to_excel(xl, sheet_name="kódovník", index=False)
    print(f"{len(coding)} queries ({(chosen['winner'] == 'fulltext').sum()} fulltext, "
          f"{(chosen['winner'] == 'vektory').sum()} vektory) → {run / SHEET}")


def summary(run: Path) -> None:
    coded = pd.read_excel(run / SHEET, sheet_name="kódování")
    col = "hlavní příčina (K1–K8)"
    codes = coded[col].fillna("").astype(str).str.strip().str.upper()
    valid = {k for k, *_ in CODEBOOK}
    bad = coded.loc[~codes.isin(valid), "query_id"].tolist()
    if bad:
        raise SystemExit(f"{len(bad)} queries have no valid primary cause (one of {sorted(valid)}): {bad[:10]}")
    coded["kód"] = codes
    book = {k: name for k, name, _, _ in CODEBOOK}
    table = coded.groupby(["kód", "vyhrává"]).size().unstack(fill_value=0)
    table["celkem"] = table.sum(axis=1)
    assert int(table["celkem"].sum()) == len(coded)
    k7 = (coded["kód"] == "K7").mean()
    table.insert(0, "příčina", table.index.map(book))
    table.to_csv(run / "error_analysis_summary.csv")
    lines = ["# Rozbor chyb (explorační, D-032; kódoval autor bez AI)", "",
             f"{len(coded)} dotazů s |ΔP@10| ≥ {THRESHOLD} mezi fulltextem a vektory (výchozí podmínka); "
             f"artefakt hodnocení (K7) u {k7:.1%} dotazů.", "",
             "| Kód | Příčina | " + " | ".join(c for c in table.columns if c not in ("příčina",)) + " |",
             "|---|---|" + "---:|" * (len(table.columns) - 1)]
    for k, row in table.iterrows():
        lines.append(f"| {k} | {row['příčina']} | " + " | ".join(str(int(row[c])) for c in table.columns
                                                              if c != "příčina") + " |")
    (run / "error_analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["sheet", "summary"])
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    sheet(args.run) if args.step == "sheet" else summary(args.run)


if __name__ == "__main__":
    main()
