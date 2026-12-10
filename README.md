# Recommendation Event Study

[![Tests](https://github.com/SY-J-Z-quant-projects/equity-recommendation-study/actions/workflows/tests.yml/badge.svg)](https://github.com/SY-J-Z-quant-projects/equity-recommendation-study/actions/workflows/tests.yml)

A Python toolkit for evaluating stock recommendations over calendar-based holding windows. It aligns recommendations to trading dates, measures market-adjusted returns, and builds paired buy-minus-sell and event-time summaries.

The emphasis is on getting the observation set right: match the recommended ticker, pair both legs within the same position, and keep missing returns out of statistical denominators.

## Quick start

Requires Python 3.11 or newer. Clone the repository and run:

```bash
git clone https://github.com/SY-J-Z-quant-projects/equity-recommendation-study.git
cd equity-recommendation-study
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m recommendation_study --data-dir data/demo --output-dir results/demo
python -m pytest -q
```

On Windows, activate with `.venv\Scripts\activate`. The bundled data are synthetic and require no account, API key, or download. The demo illustrates calculation rules; its returns are not historical investment results.

Expected demo output:

```text
Analyzed 11 recommendations into 7 positions
Expanded position-days: 28
Complete pair-days: 10 / 14
Outputs: results/demo
```

The installed `recommendation-study` command accepts the same arguments as `python -m recommendation_study`.

To build distributions, run `python -m build` after installing the development
dependencies. The source archive includes the demo data, tests, and documentation;
the wheel contains the Python package. Run the demo from a checkout or extracted
source archive, or supply your own CSV directory to the installed command.

## What the pipeline does

```mermaid
flowchart LR
    A[Recommendations] --> C[Position windows]
    B[Trading calendar] --> C
    D[Stock returns] --> E[Market adjustment]
    F[Market factors] --> E
    C --> G[Position-date observations]
    G --> H[Buy and sell series]
    E --> H
    G --> I[Complete-pair spreads]
    D --> I
    G --> J[Event-time panel]
    E --> J
    J --> K[Observed positive share]
```

| Calculation | Rule |
| --- | --- |
| Holding window | Roll the recommendation date and date + `n` calendar days forward to trading dates; include both endpoints. |
| Market adjustment | Subtract `(Mkt-RF + RF) / 100` from decimal stock returns. |
| Buy / sell series | Match on **date and ticker**; average observed position returns with equal position weights. |
| Paired spread | Compute buy minus sell within each **position and date**, then average complete pairs. |
| Event time | Calendar days since the first return date, with closed-market gaps retained. |
| Positive share | Strictly positive returns / non-missing returns at each event time. |

## Outputs

The command writes inspectable files to `results/demo/`:

- `positions.csv`: recommendation pairs and their return windows.
- `portfolios.csv`: daily buy, sell, and complete-pair spread series.
- `event_panel.csv`: buy-side daily adjusted returns by event time and position.
- `event_statistics.csv`: observed counts, positive counts, and positive shares.
- `summary.json`: sample counts and descriptive return statistics.

Use `--holding-days 10` to change the window. For your own data, follow the [CSV input contract](data/README.md), keep files in the ignored `data/private/` directory, and pass `--data-dir data/private`.

## Engineering and validation

The public package separates calculation, CSV validation, and execution. Core tests compare calculations with explicit reference implementations across deterministic edge cases and 100 seeded random sparse datasets. Additional checks cover input-order invariance, irrelevant tickers, missing observations, and five common calculation mistakes. Integration tests exercise the CLI and input rejection.

CI builds both distributions, installs the wheel, and runs the tests and demo
from the extracted source archive on Python 3.11/pandas 2.x and Python 3.14/pandas
3.x. This checks the files actually shipped as well as the source checkout.

See the [validation notes](docs/validation.md) for reproducible commands, test coverage, and expected synthetic-demo results.

```text
src/recommendation_study/
  core.py          # Calendar alignment and return calculations
  data.py          # CSV readers and input validation
  pipeline.py      # Analysis orchestration and output files
  __main__.py      # Command-line entry point
data/demo/         # Small synthetic example
tests/             # Reference, invariant, and integration checks
docs/              # Methodology and walkthrough
```

## Interpretation

The sell series is the adjusted return of sell-recommended stocks, not a short position's profit. Paired spreads are return differences, not returns on a specified capital base. The workflow has no execution model, transaction costs, borrow fees, or intraday timestamps, so same-day tradability is unverified. Market adjustment is subtraction, not a fitted factor model. Ordinary t-statistics do not correct for serial dependence or overlapping windows.

See the [methodology](docs/methodology.md) for assumptions and the [中文运行说明](docs/walkthrough.zh-CN.md) for a technical walkthrough.
