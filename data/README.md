# Input data

`demo/` contains a small, deterministic **synthetic** example. All identifiers,
recommendations and returns are fictitious. Its output demonstrates calculation
rules and is not evidence of investment performance. No external dataset is
required or downloaded.

The demo calendar covers January 8–26, 2024. Weekends and January 15 are closed.
It includes weekend and holiday recommendations, one-sided positions, and missing
returns on individual legs so complete-pair filtering can be inspected.

## CSV schema

| File | Required columns | Convention |
| --- | --- | --- |
| `recommendations.csv` | `influencer_id,rec_date,signal,ticker` | Integer source ID; `buy` or `sell`; one row per source/date/signal |
| `returns.csv` | `date,ticker,ret` | Decimal daily returns, e.g. `0.01` means 1%; blanks are unobserved |
| `factors.csv` | `date,Mkt-RF,RF` | Percentage units, e.g. `1.0` means 1%; market return is `(Mkt-RF + RF) / 100` |
| `trading_dates.csv` | `date` | Unique dates on which the market is open |

Dates use `YYYY-MM-DD`. Tickers are stripped and uppercased; signals are stripped
and lowercased. Tickers remain text: leading zeros and symbols such as `NA` and
`NULL` are preserved. Only blank return cells represent unobserved returns;
textual placeholders in numeric fields are rejected. Duplicate column names or
keys, invalid signals, infinite numbers and missing identifiers are rejected.
Factors must cover each supplied return date. Return
dates must belong to the trading calendar, and each recommended ticker must occur
in the returns file.

Missing stock returns remain missing, rather than becoming zero. A recommendation
window extending beyond the calendar is excluded and counted in `summary.json`.
Use a sufficiently long calendar when changing the holding window.

To analyze your own authorized data, place files with these schemas in a separate
folder and pass `--data-dir /path/to/data`. Keep private datasets out of version
control.
