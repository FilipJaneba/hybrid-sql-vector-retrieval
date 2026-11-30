# Query latency (ms, median over 30 queries of the per-query median of 5 runs; max in brackets)

| approach | no predicate | review_count >= 100 |
|---|---:|---:|
| keyword | 7.5 (25.1) | 2.2 (10.0) |
| prefilter | 99.8 (101.8) | 26.0 (26.6) |
| postfilter | 33.9 (35.2) | 34.3 (35.3) |
| rrf | 79.4 (133.9) | 22.4 (30.1) |
