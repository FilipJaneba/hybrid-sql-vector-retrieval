"""Profile the WANDS dataset for the dataset decision (D-004).

Reads data/raw/wands/*.csv and writes results/profiling/wands_profile.md (+ .json with the raw numbers).

Usage (from the project root):
    python -m src.data.profile_wands
"""

import json

import pandas as pd

from src.wands import ROOT, load_raw, parse_features

OUT = ROOT / "results" / "profiling"
SEED = 42

# English WordPiece produces roughly 1.3 tokens per word. all-MiniLM-L6-v2 truncates input
# at 256 word pieces; exact token counts come later with the real tokenizer.
TOKENS_PER_WORD = 1.3
MODEL_MAX_TOKENS = 256

# Candidate structured filters for mixed queries (selectivity check only, not final choices).
FILTERS = {
    "average_rating >= 4.5": lambda p: p["average_rating"] >= 4.5,
    "review_count >= 10": lambda p: p["review_count"] >= 10,
    "rating_count >= 50": lambda p: p["rating_count"] >= 50,
    "average_rating >= 4.5 AND review_count >= 10": lambda p: (p["average_rating"] >= 4.5) & (p["review_count"] >= 10),
}


def quantiles(s: pd.Series) -> dict:
    s = s.dropna()
    q = s.quantile([0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0])
    return {"n": int(s.size), "mean": round(float(s.mean()), 2),
            **{f"p{int(k * 100)}": round(float(v), 2) for k, v in q.items()}}


def keyless_feature_share(features: pd.Series) -> float:
    has_keyless = features.fillna("").apply(
        lambda s: any(":" in part and not part.split(":", 1)[0].strip() for part in s.split("|")))
    return round(float(has_keyless.mean()), 4)


def word_count(s: pd.Series) -> pd.Series:
    return s.fillna("").str.split().str.len()


def profile_products(p: pd.DataFrame) -> dict:
    r = {"rows": len(p), "product_id_unique": bool(p["product_id"].is_unique)}
    r["missing_share"] = {c: round(float(p[c].isna().mean()), 4) for c in p.columns}
    r["empty_description_share"] = round(float((p["product_description"].fillna("").str.strip() == "").mean()), 4)
    r["duplicate_name_and_description"] = int(p.duplicated(["product_name", "product_description"]).sum())

    classes = p["product_class"].fillna("").str.split("|").explode().str.strip()
    classes = classes[classes != ""]
    r["product_class_unique"] = int(classes.nunique())
    r["products_with_multiple_classes"] = int(p["product_class"].fillna("").str.contains("|", regex=False).sum())
    r["product_class_top15"] = classes.value_counts().head(15).to_dict()

    levels = p["category hierarchy"].fillna("").str.split("/").apply(lambda xs: [x.strip() for x in xs if x.strip()])
    r["category_depth"] = levels.str.len().value_counts().sort_index().to_dict()
    r["category_level1"] = levels.str[0].value_counts().to_dict()
    r["category_level2_unique"] = int(levels.apply(lambda xs: " / ".join(xs[:2])).nunique())

    for col in ["average_rating", "rating_count", "review_count"]:
        r[col] = quantiles(p[col])
    r["no_reviews_share"] = round(float((p["review_count"].fillna(0) == 0).mean()), 4)

    name_words = word_count(p["product_name"])
    desc_words = word_count(p["product_description"])
    text_words = name_words + desc_words
    est_tokens = text_words * TOKENS_PER_WORD
    r["name_words"] = quantiles(name_words)
    r["description_words"] = quantiles(desc_words)
    r["name_plus_description_est_tokens"] = quantiles(est_tokens)
    r["share_over_model_limit"] = round(float((est_tokens > MODEL_MAX_TOKENS).mean()), 4)
    r["share_over_128_tokens"] = round(float((est_tokens > 128).mean()), 4)
    desc = p["product_description"].fillna("")
    r["description_is_lowercase_share"] = round(float((desc == desc.str.lower()).mean()), 4)
    r["description_has_html_share"] = round(float(desc.str.contains(r"<[a-z/][^>]*>", regex=True).mean()), 4)

    feats = p["product_features"].apply(parse_features)
    r["features_per_product"] = quantiles(feats.str.len())
    r["products_with_keyless_feature_values_share"] = keyless_feature_share(p["product_features"])
    key_counts = pd.Series([k for d in feats for k in d]).value_counts()
    r["feature_keys_unique"] = int(key_counts.size)
    r["feature_keys_top30_coverage"] = (key_counts.head(30) / len(p)).round(3).to_dict()
    interesting = [k for k in key_counts.index if any(t in k for t in ("color", "material", "style"))][:12]
    r["feature_keys_color_material_style"] = {
        k: {"coverage": round(float(key_counts[k] / len(p)), 3),
            "distinct_values": int(feats.apply(lambda d: d.get(k)).dropna().nunique()),
            "top_values": feats.apply(lambda d: d.get(k)).dropna().value_counts().head(6).to_dict()}
        for k in interesting
    }
    return r, feats


def profile_queries(q: pd.DataFrame) -> dict:
    words = word_count(q["query"])
    return {
        "rows": len(q),
        "query_words": quantiles(words),
        "query_class_unique": int(q["query_class"].nunique()),
        "query_class_missing": int(q["query_class"].isna().sum()),
        "query_class_top10": q["query_class"].value_counts().head(10).to_dict(),
        "examples": q.sample(15, random_state=SEED)[["query", "query_class"]].values.tolist(),
    }


def profile_labels(lab: pd.DataFrame, p: pd.DataFrame, q: pd.DataFrame) -> dict:
    dup = lab[lab.duplicated(["query_id", "product_id"], keep=False)]
    dup_labels = dup.groupby(["query_id", "product_id"])["label"].nunique()
    r = {"rows": len(lab), "label_counts": lab["label"].value_counts().to_dict(),
         "duplicate_pairs": int(dup_labels.size),
         "duplicate_pairs_with_conflicting_labels": int((dup_labels > 1).sum())}
    per_q = lab.pivot_table(index="query_id", columns="label", values="id", aggfunc="count", fill_value=0)
    per_q = per_q.reindex(q["query_id"], fill_value=0)
    for lbl in ["Exact", "Partial", "Irrelevant"]:
        r[f"{lbl.lower()}_per_query"] = quantiles(per_q[lbl])
    r["judged_per_query"] = quantiles(per_q.sum(axis=1))
    exact = per_q["Exact"]
    r["queries_with_0_exact"] = int((exact == 0).sum())
    r["queries_with_lt5_exact"] = int((exact < 5).sum())
    r["queries_with_lt10_exact"] = int((exact < 10).sum())
    r["products_with_any_label_share"] = round(float(p["product_id"].isin(lab["product_id"]).mean()), 4)
    exact_ids = lab.loc[lab["label"] == "Exact", "product_id"]
    r["products_with_exact_label_share"] = round(float(p["product_id"].isin(exact_ids).mean()), 4)

    # Upper bound of Recall@K for strict relevance (Exact only), averaged over queries with ≥1 Exact.
    has = exact[exact > 0]
    r["recall_at_k_upper_bound_mean"] = {k: round(float((has.clip(upper=k) / has).mean()), 3) for k in (10, 20, 50, 100)}
    return r, per_q


def profile_mixed_feasibility(lab: pd.DataFrame, p: pd.DataFrame, q: pd.DataFrame) -> dict:
    """How many Exact products survive typical SQL filters per query (mixed query feasibility)."""
    exact = lab[lab["label"] == "Exact"].merge(p, on="product_id", how="left")
    out = {}
    for name, cond in FILTERS.items():
        selectivity = float(cond(p).fillna(False).mean())
        kept = exact[cond(exact).fillna(False)].groupby("query_id").size().reindex(q["query_id"], fill_value=0)
        out[name] = {
            "products_passing_share": round(selectivity, 3),
            "exact_kept_per_query": quantiles(kept),
            "queries_with_ge5_exact_kept": int((kept >= 5).sum()),
            "queries_with_ge10_exact_kept": int((kept >= 10).sum()),
        }
    # Does product_class of Exact products match the query_class? (Is class usable as a filter?)
    exact_q = exact.merge(q[["query_id", "query_class"]], on="query_id")
    match = exact_q.apply(lambda row: isinstance(row["product_class"], str) and isinstance(row["query_class"], str)
                          and row["query_class"] in [c.strip() for c in row["product_class"].split("|")], axis=1)
    out["exact_product_class_equals_query_class_share"] = round(float(match.mean()), 3)
    return out


def to_markdown(res: dict) -> str:
    pr, qu, la, mx = res["products"], res["queries"], res["labels"], res["mixed"]
    lines = [
        "# WANDS profile",
        "",
        "Generated by `src/data/profile_wands.py` from `data/raw/wands/` (commit pinned in `data/sources.json`). "
        f"Token counts are estimates ({TOKENS_PER_WORD} tokens per word); model limit {MODEL_MAX_TOKENS}.",
        "",
        "## Products",
        f"- rows: {pr['rows']:,}; product_id unique: {pr['product_id_unique']}; duplicate name+description: {pr['duplicate_name_and_description']}",
        f"- missing share per column: {pr['missing_share']}",
        f"- empty description share: {pr['empty_description_share']}",
        f"- description lowercase share: {pr['description_is_lowercase_share']}; HTML tags share: {pr['description_has_html_share']}",
        f"- product classes: {pr['product_class_unique']} unique; products with multiple classes: {pr['products_with_multiple_classes']}",
        f"- top classes: {pr['product_class_top15']}",
        f"- category depth (levels → products): {pr['category_depth']}",
        f"- level-1 categories: {pr['category_level1']}",
        f"- distinct level-1/level-2 paths: {pr['category_level2_unique']}",
        f"- average_rating: {pr['average_rating']}",
        f"- rating_count: {pr['rating_count']}",
        f"- review_count: {pr['review_count']}; products without reviews: {pr['no_reviews_share']}",
        f"- name words: {pr['name_words']}",
        f"- description words: {pr['description_words']}",
        f"- name+description est. tokens: {pr['name_plus_description_est_tokens']}",
        f"- share over {MODEL_MAX_TOKENS} est. tokens: {pr['share_over_model_limit']}; over 128: {pr['share_over_128_tokens']}",
        f"- features per product: {pr['features_per_product']}; distinct feature keys: {pr['feature_keys_unique']}",
        f"- products with keyless feature values (' : no', dropped): {pr['products_with_keyless_feature_values_share']}",
        "",
        "Top 30 feature keys by coverage (share of products):",
        "",
        "| key | coverage |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in pr["feature_keys_top30_coverage"].items()],
        "",
        "Colour / material / style keys:",
        "",
        "| key | coverage | distinct values | top values |", "|---|---|---|---|",
        *[f"| {k} | {v['coverage']} | {v['distinct_values']} | {v['top_values']} |"
          for k, v in pr["feature_keys_color_material_style"].items()],
        "",
        "## Queries",
        f"- rows: {qu['rows']}; words per query: {qu['query_words']}",
        f"- query classes: {qu['query_class_unique']} unique, missing: {qu['query_class_missing']}",
        f"- top classes: {qu['query_class_top10']}",
        "",
        "Random examples (seed 42):",
        "",
        "| query | query_class |", "|---|---|",
        *[f"| {a} | {b} |" for a, b in qu["examples"]],
        "",
        "## Labels",
        f"- rows: {la['rows']:,}; counts: {la['label_counts']}",
        f"- (query, product) pairs labelled more than once: {la['duplicate_pairs']}, of which with conflicting labels: "
        f"{la['duplicate_pairs_with_conflicting_labels']}",
        f"- Exact per query: {la['exact_per_query']}",
        f"- Partial per query: {la['partial_per_query']}",
        f"- Irrelevant per query: {la['irrelevant_per_query']}",
        f"- judged per query: {la['judged_per_query']}",
        f"- queries with 0 / <5 / <10 Exact: {la['queries_with_0_exact']} / {la['queries_with_lt5_exact']} / {la['queries_with_lt10_exact']}",
        f"- products with any label: {la['products_with_any_label_share']}; with an Exact label: {la['products_with_exact_label_share']}",
        f"- mean upper bound of Recall@K (strict, queries with ≥1 Exact): {la['recall_at_k_upper_bound_mean']}",
        "",
        "## Mixed-query feasibility (Exact products surviving a SQL filter)",
        "",
        "| filter | products passing | Exact kept per query (median) | queries ≥5 kept | queries ≥10 kept |",
        "|---|---|---|---|---|",
        *[f"| `{k}` | {v['products_passing_share']} | {v['exact_kept_per_query']['p50']} | "
          f"{v['queries_with_ge5_exact_kept']} | {v['queries_with_ge10_exact_kept']} |"
          for k, v in mx.items() if isinstance(v, dict)],
        "",
        f"- share of Exact products whose product_class contains the query_class: {mx['exact_product_class_equals_query_class_share']}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    products, queries, labels = load_raw()
    prod, _ = profile_products(products)
    lab, _ = profile_labels(labels, products, queries)
    res = {"products": prod, "queries": profile_queries(queries), "labels": lab,
           "mixed": profile_mixed_feasibility(labels, products, queries)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "wands_profile.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str) + "\n")
    md = to_markdown(res)
    (OUT / "wands_profile.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
