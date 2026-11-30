"""Profile candidate predicates for the test queries (input for the open points of D-016).

Uses only the catalogue and the WANDS labels. No retrieval approach is run, so nothing here
depends on approach results (D-008). Development queries (D-018) are excluded.

1. Mixed-query predicates: for each eligible query and predicate, the share of the query's judged
   products (the WANDS pool) that pass, and how many Exact products are left (Exact ∩ predicate).
2. Product-class filter: share of a query's Exact products that belong to its WANDS query_class.
3. Attribute filters for structured queries: for query words naming a colour, material or style,
   how many Exact products a filter on that attribute keeps, and why the others fail.
4. Rare query words (possible brand or product names): words that occur in few products.

Writes results/profiling/predicates_profile.md, predicates_profile.json and per-query CSVs.

Usage (database running):
    python -m src.data.profile_predicates
"""

import json
import re
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from src.db import ROOT, connect
from src.embeddings.embed import git_commit

OUT = ROOT / "results" / "profiling"
MIN_EXACT = 5   # eligible query: at least this many Exact labels (selection rule still to be fixed)
RARE_DF = 20    # rare word: occurs in at most this many products (≈ 0.05 % of the catalogue)

# Candidate business predicates for mixed queries, from mild to very selective.
# A product without ratings has NaN here and fails, as NULL does in SQL (D-016).
PREDICATES = {
    "average_rating >= 4.5": lambda p: p["average_rating"] >= 4.5,
    "review_count >= 10": lambda p: p["review_count"] >= 10,
    "rating_count >= 50": lambda p: p["rating_count"] >= 50,
    "average_rating >= 4.8": lambda p: p["average_rating"] >= 4.8,
    "review_count >= 100": lambda p: p["review_count"] >= 100,
    "review_count >= 500": lambda p: p["review_count"] >= 500,
    # Category subtree: the level-1 category most products of the query's class belong to.
    "same level-1 category as the query class": lambda p: p["level1"] == p["query_level1"],
}

# Attribute words for structured queries. Short hand-made lists (the automatic vocabulary of
# attribute values contains words like "with" and "coffee"); an attribute group is every key
# ending in the suffix, e.g. color, basecolor, legcolor.
ATTRIBUTE_WORDS = {
    "color": {"black", "white", "gray", "brown", "blue", "green", "red", "pink", "yellow", "orange",
              "purple", "beige", "ivory", "cream", "navy", "teal", "turquoise", "gold", "silver",
              "bronze", "copper", "tan", "olive"},
    "material": {"wood", "metal", "glass", "leather", "velvet", "marble", "rattan", "wicker", "ceramic",
                 "porcelain", "stone", "steel", "iron", "brass", "acrylic", "wool", "cotton", "linen",
                 "bamboo", "concrete", "resin", "vinyl", "canvas", "aluminum", "teak", "oak", "walnut"},
    "style": {"modern", "contemporary", "farmhouse", "rustic", "industrial", "traditional", "coastal",
              "nautical", "glam", "boho", "bohemian", "vintage", "scandinavian", "cottage", "country",
              "tropical", "victorian", "eclectic", "transitional", "century"},
}
SYNONYMS = {"grey": "gray", "wooden": "wood"}


def words(text: str) -> list[str]:
    return [SYNONYMS.get(w, w) for w in re.findall(r"[a-z]+", text.lower())]


def load(cur) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    dev = [q["query_id"] for q in json.loads((ROOT / "queries" / "dev_queries.json").read_text())["queries"]]
    products = pd.DataFrame(cur.execute("""
        SELECT p.product_id, p.average_rating::float, p.review_count, p.rating_count, c.level1,
               p.attributes, p.doc_text
        FROM product p LEFT JOIN category c USING (category_id)
    """).fetchall(), columns=["product_id", "average_rating", "review_count", "rating_count", "level1",
                              "attributes", "doc_text"]).set_index("product_id")
    classes = {}
    for product_id, name in cur.execute("""
        SELECT ppc.product_id, pc.name FROM product_product_class ppc JOIN product_class pc USING (class_id)
    """).fetchall():
        classes.setdefault(product_id, set()).add(name)
    queries = pd.DataFrame(cur.execute("""
        SELECT q.query_id, q.query_text, q.query_class, count(*) FILTER (WHERE l.label = 'Exact') AS exact
        FROM wands_query q LEFT JOIN relevance_label l USING (query_id)
        GROUP BY q.query_id
    """).fetchall(), columns=["query_id", "query_text", "query_class", "exact"]).set_index("query_id")
    queries = queries[(queries["exact"] >= MIN_EXACT) & ~queries.index.isin(dev)]
    labels = pd.DataFrame(cur.execute("""
        SELECT query_id, product_id, label::text FROM relevance_label WHERE query_id = ANY(%s)
    """, (list(queries.index),)).fetchall(), columns=["query_id", "product_id", "label"])
    return products, queries, labels, classes


def class_level1(products: pd.DataFrame, classes: dict) -> dict:
    """Level-1 category most products of each class belong to (ties: alphabetically first)."""
    counts = Counter((name, products.at[pid, "level1"]) for pid, names in classes.items()
                     for name in names if pd.notna(products.at[pid, "level1"]))
    best = {}
    for (name, level1), n in sorted(counts.items(), key=lambda x: (-x[1], x[0][1])):
        best.setdefault(name, level1)
    return best


def profile_mixed(products, queries, labels, level1_of_class) -> pd.DataFrame:
    """One row per query × predicate: pool pass share and Exact ∩ predicate."""
    pool = labels.join(products, on="product_id")
    pool["query_level1"] = pool["query_id"].map(queries["query_class"].map(level1_of_class))
    rows = []
    for name, predicate in PREDICATES.items():
        pool["pass"] = predicate(pool)
        for query_id, g in pool.groupby("query_id"):
            if name.startswith("same level-1"):
                if pd.isna(g["query_level1"].iloc[0]):
                    continue   # query without a query_class: no category to filter on
                table = (products["level1"] == g["query_level1"].iloc[0]).mean()
            else:
                table = predicate(products).mean()
            exact = g["label"] == "Exact"
            rows.append({"query_id": query_id, "query_text": queries.at[query_id, "query_text"],
                         "predicate": name, "table_pass": round(float(table), 4), "pool": len(g),
                         "pool_pass": round(float(g["pass"].mean()), 4), "exact": int(exact.sum()),
                         "exact_kept": int((exact & g["pass"]).sum())})
    return pd.DataFrame(rows)


def summarise_mixed(per_query: pd.DataFrame) -> list[dict]:
    out = []
    for name, g in per_query.groupby("predicate", sort=False):
        out.append({
            "predicate": name,
            "table_pass": round(float(g["table_pass"].median()), 3),
            "pool_pass_p10": round(float(g["pool_pass"].quantile(0.1)), 3),
            "pool_pass_median": round(float(g["pool_pass"].median()), 3),
            "pool_pass_p90": round(float(g["pool_pass"].quantile(0.9)), 3),
            "queries_pool_pass_below_10pct": int((g["pool_pass"] < 0.10).sum()),
            "exact_kept_median": float(g["exact_kept"].median()),
            "exact_kept_share_median": round(float((g["exact_kept"] / g["exact"]).median()), 3),
            "queries_exact_kept_ge5": int((g["exact_kept"] >= 5).sum()),
            "queries_exact_kept_ge10": int((g["exact_kept"] >= 10).sum()),
        })
    return out


def profile_class(queries, labels, classes) -> pd.DataFrame:
    """Share of each query's Exact products that belong to the query's WANDS query_class."""
    rows = []
    exact = labels[labels["label"] == "Exact"]
    for query_id, g in exact.groupby("query_id"):
        query_class = queries.at[query_id, "query_class"]
        if query_class is None:
            continue
        in_class = g["product_id"].map(lambda pid: query_class in classes.get(pid, set()))
        no_class = g["product_id"].map(lambda pid: pid not in classes)
        rows.append({"query_id": query_id, "query_text": queries.at[query_id, "query_text"],
                     "query_class": query_class, "exact": len(g), "in_class": int(in_class.sum()),
                     "no_class": int(no_class.sum()), "kept_share": round(float(in_class.mean()), 4)})
    return pd.DataFrame(rows)


def profile_attributes(products, queries, labels) -> pd.DataFrame:
    """For each eligible query word that names a colour / material / style: what happens to the
    query's Exact products under a filter "some <group> attribute contains the word"."""
    rows = []
    exact = labels[labels["label"] == "Exact"]
    for query_id, g in exact.groupby("query_id"):
        query_words = set(words(queries.at[query_id, "query_text"]))
        for group, vocabulary in ATTRIBUTE_WORDS.items():
            for word in sorted(query_words & vocabulary):
                status = Counter()
                for pid in g["product_id"]:
                    attrs = products.at[pid, "attributes"]
                    values = [v for k, v in attrs.items() if k.endswith(group) and isinstance(v, str)]
                    if any(word in words(v) for v in values):
                        status["match"] += 1
                    else:
                        state = "other_value" if values else "missing"
                        status[state] += 1
                        if word in words(products.at[pid, "doc_text"]):
                            status[state + "_word_in_text"] += 1
                rows.append({"query_id": query_id, "query_text": queries.at[query_id, "query_text"],
                             "group": group, "word": word, "exact": len(g),
                             **{k: status[k] for k in ("match", "other_value", "missing",
                                                       "other_value_word_in_text", "missing_word_in_text")}})
    return pd.DataFrame(rows)


def summarise_attributes(per_word: pd.DataFrame) -> list[dict]:
    out = []
    for group, g in per_word.groupby("group", sort=False):
        total = g["exact"].sum()
        lost = g["other_value"].sum() + g["missing"].sum()
        out.append({
            "group": group, "query_words": len(g), "queries": int(g["query_id"].nunique()),
            "exact_products": int(total),
            "kept_share": round(float(g["match"].sum() / total), 3),
            "kept_share_median_per_query_word": round(float((g["match"] / g["exact"]).median()), 3),
            "lost_missing_share": round(float(g["missing"].sum() / total), 3),
            "lost_other_value_share": round(float(g["other_value"].sum() / total), 3),
            "lost_with_word_in_text_share": round(float(
                (g["missing_word_in_text"].sum() + g["other_value_word_in_text"].sum()) / lost), 3) if lost else None,
        })
    return out


def profile_rare_words(products, queries) -> pd.DataFrame:
    df = Counter()
    for text in products["doc_text"]:
        df.update(set(words(text)))
    rows = []
    for query_id, q in queries.iterrows():
        rare = [(w, df[w]) for w in words(q["query_text"]) if len(w) >= 3 and df[w] <= RARE_DF]
        if rare:
            rows.append({"query_id": query_id, "query_text": q["query_text"], "exact": int(q["exact"]),
                         "rare_words": " ".join(f"{w}({n})" for w, n in rare)})
    return pd.DataFrame(rows)


def to_markdown(res: dict) -> str:
    lines = [
        "# Predicate profile (input for the D-016 open points)",
        "",
        f"Generated by `src/data/profile_predicates.py` at {res['generated_at']} (commit `{res['git_commit']}`). "
        "Uses only the catalogue and the WANDS labels; no retrieval approach was run (D-008).",
        "",
        f"Eligible queries: ≥ {MIN_EXACT} Exact labels, development queries (D-018) excluded: "
        f"**{res['eligible_queries']}**. The **pool** of a query = all products WANDS judged for it "
        "(Exact, Partial or Irrelevant); WANDS built it with lexical and neural retrieval, so it stands for "
        "the products near the query without depending on this thesis's approaches.",
        "",
        "## 1 Mixed-query predicates",
        "",
        "| predicate | pass, whole table | pass in pool: p10 / median / p90 | queries with pool pass < 10 % "
        "| Exact kept per query: median (share) | queries with ≥ 5 / ≥ 10 Exact kept |",
        "|---|---|---|---|---|---|",
    ]
    for s in res["mixed"]:
        lines.append(f"| `{s['predicate']}` | {s['table_pass']:.1%} | {s['pool_pass_p10']:.0%} / "
                     f"{s['pool_pass_median']:.0%} / {s['pool_pass_p90']:.0%} | {s['queries_pool_pass_below_10pct']} | "
                     f"{s['exact_kept_median']:g} ({s['exact_kept_share_median']:.0%}) | "
                     f"{s['queries_exact_kept_ge5']} / {s['queries_exact_kept_ge10']} |")
    lines += [
        "",
        "- Pass share in the pool is a rough guide to post-filtering (approach 3): with N = 100 candidates "
        "and K = 10, about 10 % of the candidates must pass, otherwise the post-filter returns fewer than K "
        "results. The pool is not the vector top-100, so this is an expectation, not a measurement.",
        "- For the category predicate, \"whole table\" is the median over queries (the category differs per query).",
        "",
        "## 2 Product-class filter (structured queries)",
        "",
        f"Queries with a WANDS query_class: {res['class']['queries']}. Share of a query's Exact products that "
        f"belong to the query_class: median **{res['class']['kept_share_median']:.0%}**, pooled over all Exact "
        f"products {res['class']['kept_share_pooled']:.0%}. Queries where the class filter keeps ≥ 90 % of the "
        f"Exact products: {res['class']['queries_kept_ge90']}; keeps < 50 %: {res['class']['queries_kept_lt50']}. "
        f"Exact products with no class at all: {res['class']['exact_without_class_share']:.1%}.",
        "",
        "WANDS query_class is Wayfair's predicted class for the query, used here as a stand-in for a "
        "rule that maps query words to class names.",
        "",
        "## 3 Attribute filters (structured queries)",
        "",
        "Filter = \"some attribute of the group contains the word\" (e.g. any key ending in `color`). That is "
        "the most lenient filter one could write, so the real loss is at least this large.",
        "",
        "| group | query words (queries) | Exact products | kept (pooled / median per word) "
        "| lost: attribute missing | lost: other value | lost but word in name/description |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in res["attributes"]:
        in_text = f"{s['lost_with_word_in_text_share']:.0%}" if s["lost_with_word_in_text_share"] is not None else "—"
        lines.append(f"| {s['group']} | {s['query_words']} ({s['queries']}) | {s['exact_products']} | "
                     f"{s['kept_share']:.0%} / {s['kept_share_median_per_query_word']:.0%} | "
                     f"{s['lost_missing_share']:.0%} | {s['lost_other_value_share']:.0%} | {in_text} |")
    lines += [
        "",
        "Word lists: " + "; ".join(f"{g}: {', '.join(sorted(w))}" for g, w in ATTRIBUTE_WORDS.items()) + ".",
        "",
        "## 4 Rare query words (possible brand or product names)",
        "",
        f"WANDS has no brand field, so a brand or product name cannot become a SQL predicate. Eligible queries "
        f"with a word that occurs in at most {RARE_DF} products: **{res['rare']['queries']}**. The list also "
        "catches misspellings and rare ordinary words, so it needs a manual check "
        "(`predicates_rare_words.csv`). Examples:",
        "",
    ]
    lines += [f"- {e}" for e in res["rare"]["examples"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    with connect() as conn, conn.cursor() as cur:
        products, queries, labels, classes = load(cur)

    mixed = profile_mixed(products, queries, labels, class_level1(products, classes))
    by_class = profile_class(queries, labels, classes)
    by_word = profile_attributes(products, queries, labels)
    rare = profile_rare_words(products, queries)

    exact = labels[labels["label"] == "Exact"]
    res = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "parameters": {"min_exact": MIN_EXACT, "rare_df": RARE_DF, "predicates": list(PREDICATES),
                       "attribute_words": {g: sorted(w) for g, w in ATTRIBUTE_WORDS.items()},
                       "synonyms": SYNONYMS},
        "eligible_queries": len(queries),
        "mixed": summarise_mixed(mixed),
        "class": {
            "queries": len(by_class),
            "kept_share_median": round(float(by_class["kept_share"].median()), 3),
            "kept_share_pooled": round(float(by_class["in_class"].sum() / by_class["exact"].sum()), 3),
            "queries_kept_ge90": int((by_class["kept_share"] >= 0.9).sum()),
            "queries_kept_lt50": int((by_class["kept_share"] < 0.5).sum()),
            "exact_without_class_share": round(float((~exact["product_id"].isin(classes.keys())).mean()), 4),
        },
        "attributes": summarise_attributes(by_word),
        "rare": {"queries": len(rare),
                 "examples": [f"{r.query_text} — {r.rare_words}, {r.exact} Exact"
                              for r in rare.sort_values("exact", ascending=False).head(15).itertuples()]},
    }

    OUT.mkdir(parents=True, exist_ok=True)
    mixed.to_csv(OUT / "predicates_mixed.csv", index=False)
    by_class.to_csv(OUT / "predicates_class.csv", index=False)
    by_word.to_csv(OUT / "predicates_attributes.csv", index=False)
    rare.to_csv(OUT / "predicates_rare_words.csv", index=False)
    (OUT / "predicates_profile.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    (OUT / "predicates_profile.md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
