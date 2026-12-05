# Semantically Enhanced SQL Queries for Enterprise Data Retrieval: replication package

## Stručně česky

Replikační balíček diplomové práce **Sémanticky rozšířené SQL dotazy pro vyhledávání v podnikových datech**
(Bc. Filip Janeba, VŠE v Praze, Fakulta informatiky a statistiky, 2026). Práce porovnává čtyři přístupy ke kombinaci
SQL dotazů s vektorovým vyhledáváním v PostgreSQL s rozšířením pgvector (základní přístup s fulltextem, předběžnou
filtraci, dodatečnou filtraci a hybridní přístup RRF) na datové sadě WANDS pomocí metrik Precision@K a Recall@K.
Kód a podrobná dokumentace níže jsou v angličtině.

| Část práce | Kde v repozitáři |
|---|---|
| kap. 2 Metodika: testovací dotazy, očekávání E1–E5 | `queries/test_queries.csv`, `queries/expectations.md` |
| kap. 3 Návrh a implementace: čtyři přístupy jako SQL, obrázek 3.1 | `src/retrieval/approaches.py`, `sql/01_schema.sql`, `thesis/schema_figure.py` |
| kap. 4 Výsledky: tabulky, testy, obrázky 4.1 a 4.2 | `results/test-20261108T144042Z/` (`tables_cs.md`, `summary.csv`, `significance.csv`), `src/evaluation/figures.py` |
| příloha C: hodnocení relevance a výsledky běhů | `results/test-20261108T144042Z/` |
| příloha D: postup reprodukce a zmrazení | oddíl *Reproduce* níže, `FREEZE.md` |

Statistické testy a tabulky kapitoly 4 lze přepočítat bez databáze (instalace závislostí včetně PyTorch trvá
několik minut):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.evaluation.significance results/test-20261108T144042Z
.venv/bin/python -m src.evaluation.tables_cs results/test-20261108T144042Z
git diff --stat
```

Přepočet dá stejné hodnoty jako v práci: `git diff` ukáže jen dva změněné řádky, a to hash commitu
v `significance.json` a v hlavičce `tables_cs.md`.
Celý postup včetně databáze popisuje oddíl *Reproduce*.

## About

Code, frozen test queries and results of the diploma thesis *Semantically Enhanced SQL Queries for Enterprise
Data Retrieval* (Filip Janeba, Prague University of Economics and Business, Faculty of Informatics and Statistics,
2026; thesis text in Czech). The thesis compares four ways of combining SQL keyword search with vector similarity
search in PostgreSQL + pgvector, evaluated with Precision@K and Recall@K on the WANDS dataset:

1. baseline: SQL predicate + PostgreSQL full-text search (`ts_rank`),
2. pre-filtering: SQL predicate first, then exact vector search,
3. post-filtering: vector search first (100 nearest candidates), then the SQL predicate,
4. hybrid: Reciprocal Rank Fusion of the full-text and the vector list.

Appendix D of the thesis describes the reproduction; the numbers in chapter 4 come from
`results/test-20261108T144042Z/`.

## Contents

| Path | What it is |
|---|---|
| `sql/` | schema and indexes |
| `src/data/`, `src/ingest/`, `src/embeddings/` | download of WANDS (pinned commit, SHA-256), loading, embeddings (all-MiniLM-L6-v2, pinned revision) |
| `src/retrieval/` | the four approaches as parameterised SQL (`approaches.py`), demo, latency check |
| `src/selection/` | selection and checks of the 273 test queries |
| `src/evaluation/` | main run, metrics, unjudged products and blind judging sheet, significance tests, exploratory analyses, Czech tables, figures |
| `queries/` | frozen test queries, selection rules, expectations E1–E5 written before the run |
| `results/` | all runs; `test-20261108T144042Z` is the main run reported in the thesis |
| `tests/` | tests of metrics, permutation test, unjudged bounds and SQL of the approaches |
| `thesis/nbsp.py` | Czech typography helper used by `src/evaluation/tables_cs.py` |
| `thesis/schema_figure.py` | diagram of the database schema (figure 3.1, SVG) |
| `FREEZE.md` | the freeze of the test queries and analysis files before the first run |

## Reproduce

Requirements: Docker, Python 3.13 (the thesis used 3.13.13 on macOS arm64; installation was checked only there;
library versions in `requirements.txt` and in the run manifests). PostgreSQL 18.6 is fixed by the image digest in
`docker-compose.yml`. Commands run from the repository root. Clone with tags: `run.py` refuses to start unless the tag
`queries-frozen` exists and the frozen files are unchanged (see `FREEZE.md`). The ZIP attached to the thesis in
InSIS holds this repository including its git history and tags, so it can be unpacked and used the same way.

```bash
cp .env.example .env                 # then set POSTGRES_PASSWORD
docker compose up -d                 # PostgreSQL 18.6 + pgvector 0.8.7 on 127.0.0.1:5433
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.data.download wands     # raw data → data/raw/wands (pinned commit, SHA-256 in data/sources.json)
.venv/bin/python -m src.ingest.load_wands       # schema (sql/01_schema.sql), data, indexes (sql/02_indexes.sql)
.venv/bin/python -m src.embeddings.embed        # all-MiniLM-L6-v2 embeddings (pinned revision) → results/embeddings/manifest.json
.venv/bin/python -m src.retrieval.demo          # optional: four approaches on the development queries
```

What these steps change in the working tree, and how to compare with the thesis:

- `src.data.download` records the size and SHA-256 of the downloaded files in `data/sources.json`; afterwards
  `git diff data/sources.json` should show only the new `downloaded_at`.
- `src.embeddings.embed` rewrites `results/embeddings/manifest.json` and `src.retrieval.demo` rewrites
  `queries/dev_queries.json`; `git diff` shows whether a fresh computation matches. The vector checksums
  (`product_vectors_sha256`, `query_vectors_sha256`) can differ on other hardware or library builds in the last
  bits of the floats, which can reorder tied scores and change P@K slightly.
- The selection of the 273 test queries (`src/selection/`) is not re-run: it would rewrite frozen files and
  `run.py` would then refuse to start. `python -m src.selection.check_test_queries` checks the frozen file against
  the database without changing it.

Evaluation (thesis appendix D.2, steps 7–12). `RUN` is the run folder; step 7 creates a new one named by the
start time, the thesis reports `results/test-20261108T144042Z`.

```bash
.venv/bin/python -m src.evaluation.run                        # 7: four approaches on the 273 frozen test queries → results/test-<UTC time>/
RUN=results/test-20261108T144042Z                              #    or the folder that step 7 printed
.venv/bin/python -m src.evaluation.unjudged $RUN               # 8: P@K bounds, unjudged share, blind judging sheet
.venv/bin/python -m src.evaluation.unjudged $RUN --apply       #    after the sheet is filled in (the filled sheet exists only in the reported run)
.venv/bin/python -m src.evaluation.significance $RUN           # 9: paired permutation tests, Holm, intervals, sensitivity views
.venv/bin/python -m src.evaluation.expectations_check $RUN     # 10: rules of the expectations E1–E5 written before the run
.venv/bin/python -m src.evaluation.postfilter_budget $RUN      # 11: post-filter with 40 candidates (needs the database)
.venv/bin/python -m src.evaluation.tables_cs $RUN              # 12: Czech tables of chapter 4 and the VO3 measure
```

Exploratory analyses after the freeze (outside the pre-registered plan) and tests:

```bash
.venv/bin/python -m src.evaluation.corrected_sensitivity $RUN  # leave-one-out stability of the corrected estimate
.venv/bin/python -m src.evaluation.rrf_sensitivity $RUN        # RRF for other k and fusion depths
.venv/bin/python -m src.evaluation.hnsw_exploratory $RUN       # plain query with an HNSW index, 5 index builds (needs the database)
.venv/bin/python -m src.evaluation.error_analysis sheet $RUN   # sheet for the designed error analysis (not carried out)
.venv/bin/python -m src.evaluation.breakeven $RUN --force      # break-even share of relevant unjudged products (outputs are stored; --force overwrites them)
.venv/bin/python -m src.evaluation.figures $RUN                # figures 4.1 and 4.2 → thesis/figures/
.venv/bin/python thesis/schema_figure.py                       # figure 3.1 (schema diagram, SVG) → thesis/figures/
.venv/bin/python -m tests.test_significance
.venv/bin/python -m tests.test_unjudged
.venv/bin/python -m tests.test_metrics
.venv/bin/python -m tests.test_approaches_sql                 # needs the database
.venv/bin/python -m src.evaluation.run --dev                  # the same pipeline on the development queries
```

Optional data checks: `src.data.profile_wands` (dataset profile) and `src.data.scan_personal_data` (pattern
check of the product text for personal data, counts only), both → `results/profiling/`.

## Data

WANDS (Wayfair ANnotation DataSet; Chen et al., ECIR 2022) is not redistributed here as a whole.
`src.data.download` fetches it from <https://github.com/wayfair/WANDS> at the commit recorded in
`data/sources.json`. `results/` holds derived outputs (product and query ids, scores, metrics, test statistics);
the judging sheets (`*.xlsx`) and the query files in `queries/` also contain query texts and the names and
descriptions of the judged products taken from WANDS, which is licensed under the MIT License (copy in
`LICENSE-WANDS`).

`src.data.download cfpb` and `src.data.profile_cfpb` belong to a candidate dataset (CFPB complaints) that the
thesis considered and rejected; they are not needed for the replication.

## Notes

- Comments in the code refer to decision records (`D-NNN`) and other notes of the author's
  development repository, which is not public. The thesis (methodology chapter and appendices B–E) describes the
  decisions; appendix E also describes the use of generative AI tools in the code.
- `queries/expectations.md` and the other frozen files are kept byte for byte as frozen.

## Licence

Code: MIT (see `LICENSE`). WANDS excerpts: MIT, © the WANDS authors (see `LICENSE-WANDS`).
