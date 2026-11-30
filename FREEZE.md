# Freeze of the test queries and the analysis plan

Before the first run on the test queries, the files below were frozen in the author's development
repository with the annotated git tag `queries-frozen` (commit `77a29b37583e8c2adb28df1b180f0475918a857d`, 2026-11-08T15:36:41+01:00; tag message:
„Freeze test queries, predicates, expectations and analysis plan (D-026 v2, D-028 v2, D-029, D-030)“). The main run `results/test-20261108T144042Z` records this commit in its
`manifest.json` (`freeze_tag`). `src/evaluation/run.py` refuses to start when the tag is missing or a frozen
file differs from it.

This package starts a new git history. Its tag of the same name marks the first commit, whose frozen files
are byte-identical to the original tag; the checksums below were computed from the original tag and can be
compared with `shasum -a 256 <file>`.

| File | SHA-256 at the original tag |
|---|---|
| `queries/test_queries.csv` | `8e6f8f5a864048366515d8ff446a7163b205fbb9a8e15ff6f5ea598c49a99b16` |
| `queries/selection.json` | `e5057a1f849b56a82bde1bf34ee004ea413a374cc0c5baa18bd93a9ac1f7430e` |
| `src/retrieval/approaches.py` | `741547fa17a2f404d084d13d2797439ee9bea6e4ae64734079eb83883ae9d97d` |
| `src/selection/select_test_queries.py` | `8c0de90264600262157e4146c629a4b5783aee9c3d78c0a8ba82cf922dcac6ed` |
| `src/selection/check_test_queries.py` | `24f35649270d163f8f23891c967d18775478781bc97fc94128af239307007167` |
| `src/evaluation/run.py` | `41519f612bc071b547461b52021c502e7389de5932095008db53beff23443acc` |
| `src/evaluation/metrics.py` | `d416cfa1835b151196c17fc2af662886e8ebab4435f1525920c5f793177bad6d` |
| `src/evaluation/significance.py` | `30b3d4b363ada1af09873e92cbc114395e30188a36df626990058afbb05a3217` |
| `src/evaluation/unjudged.py` | `c76e928ece56f3f46b9d0cc84c76b594ae3237dc460c207a3080ff1fde3117f6` |
| `sql/01_schema.sql` | `a049b3f0aba0639f27eb9cda854fb3f3c6be357689dd33d418579870e91845b8` |
| `queries/duplicates.csv` | `8c0bd64549c08f922ef0c6b8112bf35ea9001ff5241279d801668d6b35eb539a` |
| `queries/expectations.md` | `373014712aa35f5a2b5cd2afb579c12a9f6c68704926fc2c08d116983b54b914` |
