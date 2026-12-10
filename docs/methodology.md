# Methodology

## Inputs and observation units

One recommendation is identified by source (`influencer_id`), calendar date, and side (`buy` or `sell`). Each key must be unique. A position combines the buy and sell sides for the same source and date; either side can be absent. Distinct positions may reference the same ticker, and each position keeps its weight.

The trading-date file is the calendar authority. A weekday is not automatically a trading date. A recommendation at date `d` is aligned to the first trading date on or after `d`; its final return date is the first trading date on or after `d + n` calendar days. Both dates earn returns. With `n = 0`, a position has one trading date. Positions whose endpoints fall outside calendar coverage are excluded.

## Market-adjusted returns

Stock returns use decimal units. Factor inputs use percentage units:

```text
market_return[d] = (Mkt-RF[d] + RF[d]) / 100
adjusted_return[d, ticker] = stock_return[d, ticker] - market_return[d]
```

For example, a 2% stock return and a 0.5% market return give an adjusted return of 0.015. No beta is estimated. Missing stock returns remain missing. The CSV interface requires factors for every supplied stock-return date and rejects gaps; when called directly, the lower-level `subtract_mkt` function propagates missing factor dates as missing adjusted returns.

## Portfolio construction

The buy and sell series each average the observed adjusted returns of the positions held on a date. Matching only the date would incorrectly introduce unrelated tickers; the join therefore uses both date and ticker. Repeated tickers across distinct positions are counted repeatedly.

The spread calculation uses raw returns. Both sides must be observed for the same position and date before their difference is computed. Suppose position A has a buy return but no sell return, and position B has a sell return but no buy return: neither contributes a spread. Independently averaging available legs would create a return from an unobserved pair.

Dates with no contributing observations are absent from the individual series. The combined CSV takes their union and leaves unavailable series values empty.

## Event-time statistics

Event time is elapsed calendar days from the first return date. The panel contains daily market-adjusted buy returns, not cumulative returns. Weekends and holidays create gaps within a position's observations.

At each event time:

```text
positive_share = count(return > 0) / count(observed return)
```

A zero return enters the denominator only. Missing returns enter neither count. If every observation is missing, the share is missing rather than zero. This prevents a shrinking observation set from mechanically depressing the measured positive share.

## Scope

Summary standard deviations use the sample estimator. The ordinary mean t-statistic is `mean / (std / sqrt(n))` when at least two observations and nonzero dispersion exist; otherwise it is missing. Overlapping event windows can induce dependence, so this statistic is descriptive and does not provide dependence-robust inference.

The implementation does not infer recommendation timestamps, execution prices, investable capital, financing costs, or causality. It does not establish predictive skill or profitable trading. The bundled fictitious data are designed to make date alignment and missing-data behavior inspectable.
