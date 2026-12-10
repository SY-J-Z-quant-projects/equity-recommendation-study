# Validation

Checked on December 10, 2026 with Python 3.14.5, pandas 3.1.2, and pytest 9.2.0.

## Reproducible public checks

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m recommendation_study --data-dir data/demo --output-dir results/demo
```

The suite contains 43 tests: nine deterministic function checks, a 100-case randomized comparison against independent reference calculations, metamorphic invariants, contrasts with five known faulty behaviors, ten CLI/input-validation cases, nine calendar/empty-position boundary cases, and twelve CSV-identity/export regression cases. CLI integration runs from an unrelated temporary working directory to check that execution does not rely on local project paths.

Delivery checks preserve text ticker identities such as `0001` and `NA`, reject duplicate CSV headers, and verify that expected destination or serialization errors leave prior result files unchanged. Calendar checks reject intraday timestamps and invalid indexes before mapping dates; empty position expansion retains the schema required by downstream functions.

CI builds the wheel and source archive in both supported dependency families, installs the wheel, then runs the complete suite and both command-line entry points from the extracted source archive. Demo data, documentation, and tests are included in that archive; no private input files are required.

Expected synthetic-demo counts:

| Measure | Count |
| --- | ---: |
| Recommendations | 11 |
| Positions | 7 |
| Position-days | 28 |
| Candidate paired position-days | 14 |
| Complete paired position-days | 10 |
| Excluded incomplete pairs | 4 |
| Event panel | 7 × 6 |

The first event day has six observed buy returns, of which five are positive. The expected positive share is `5 / 6`. A Saturday recommendation followed by a Monday closure first earns a return on Tuesday.

## Scope of validation

These checks establish calculation behavior under the documented input contract. The included data are synthetic fixtures, and the analysis has no transaction-cost or execution model. Passing the checks does not establish predictive skill, tradability, or trading profitability.
