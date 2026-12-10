"""Calendar alignment and return analysis for recommendation events."""

import pandas as pd



def wide_to_long_rets(wide, ret_col="ret"):
    """Reshape observed returns to date/ticker/value rows."""
    frame = wide.rename_axis(index="date", columns="ticker").reset_index()
    return (frame.melt(id_vars="date", var_name="ticker", value_name=ret_col)
            .dropna(subset=[ret_col])
            .sort_values(["date", "ticker"])
            .reset_index(drop=True))


def mk_trade_date_map(
        valid_trade_dates,
        ):
    """Map calendar dates to the next available trading date.

    The input index must be a nonempty, sorted, unique DatetimeIndex of
    timezone-naive dates at midnight, without NaT values. Coverage runs
    from the first trading date through the last, inclusive.
    """
    index = valid_trade_dates.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError('Trading calendar index must be a DatetimeIndex')
    if index.empty:
        raise ValueError('Trading calendar must contain at least one date')
    if index.hasnans:
        raise ValueError('Trading calendar must not contain NaT values')
    if index.tz is not None:
        raise ValueError('Trading calendar dates must be timezone-naive')
    if not index.equals(index.normalize()):
        raise ValueError('Trading calendar dates must be normalized to midnight')
    if not index.is_unique:
        raise ValueError('Trading calendar dates must be unique')
    if not index.is_monotonic_increasing:
        raise ValueError('Trading calendar dates must be sorted')
    trade_dates = pd.Series(
        index,
        index=index,
    )
    calendar_dates = pd.date_range(index[0], index[-1], freq='D')
    return trade_dates.reindex(calendar_dates).bfill().rename('next_trade_date')


def mk_positions(
        recommends,
        trade_dates,
        n,
        ):
    """Pair buy and sell recommendations by source and recommendation date.

    Each (influencer_id, rec_date, signal) must be unique. The holding
    window spans n calendar days, with both endpoints rolled forward to
    the next trading date and included. Rows outside calendar coverage
    are excluded. Missing buy or sell legs remain missing.
    """
    work = recommends.copy()

    work = work.set_index('rec_date', drop=False)
    work.loc[:, 'first_ret_date'] = trade_dates
    work.index = work.index + pd.Timedelta(days=n)
    work.loc[:, 'last_ret_date'] = trade_dates
    work = work.reset_index(drop=True)
    work = work.dropna(subset=['first_ret_date', 'last_ret_date'])

    key = ['influencer_id', 'rec_date']
    keep = key + ['first_ret_date', 'last_ret_date', 'ticker']
    buys = work.loc[work.loc[:, 'signal'] == 'buy', keep]
    buys = buys.rename(columns={'ticker': 'buy_tic'}).set_index(key)
    sells = work.loc[work.loc[:, 'signal'] == 'sell', keep]
    sells = sells.rename(columns={'ticker': 'sell_tic'}).set_index(key)
    out = buys.merge(sells, how='outer', left_index=True,
                     right_index=True, suffixes=('', '_s'))

    for col in ['first_ret_date', 'last_ret_date']:
        out[col] = out.loc[:, col].fillna(out.loc[:, col + '_s'])
    out = out.drop(columns=[c for c in out.columns if c.endswith('_s')])

    out = out.reset_index().sort_values(key).reset_index(drop=True)
    out.insert(0, 'position_id', range(len(out)))
    return out.loc[:, ['position_id', 'influencer_id', 'rec_date',
                       'buy_tic', 'sell_tic', 'first_ret_date',
                       'last_ret_date']]


def subtract_mkt(
        stk_rets,
        factors,
        ):
    """Subtract the market return from each decimal stock return.

    Factors are in percentage units: market = (Mkt-RF + RF) / 100.
    Missing factor dates or stock returns yield missing adjusted returns.
    """
    cond = factors.index.isin(stk_rets.index)
    ff_df = factors.loc[cond]
    mkt = (ff_df.loc[:, 'Mkt-RF'] + ff_df.loc[:, 'RF']) / 100

    return stk_rets.sub(mkt, axis=0)


def expand_positions(
        positions,
        trade_dates,
        ):
    """Expand positions into their inclusive trading-date windows.

    event_time counts calendar days since the first return date. Gaps
    therefore represent closed-market days, not missing trading rows.
    If there are no matching position dates, return the same typed schema
    with zero rows so downstream return calculations remain composable.
    """
    dates = trade_dates.drop_duplicates().values

    rows = []
    for _, pos in positions.iterrows():
        first = pos['first_ret_date']
        last = pos['last_ret_date']
        window = dates[(dates >= first) & (dates <= last)]
        for date in window:
            row = pos.to_dict()
            row['date'] = date
            row['event_time'] = (date - first).days
            rows.append(row)
    if not rows:
        out = positions.iloc[:0].copy()
        out['date'] = pd.Series(index=out.index, dtype=trade_dates.dtype)
        out['event_time'] = pd.Series(index=out.index, dtype='int64')
        return out.reset_index(drop=True)
    out = pd.DataFrame(rows)
    out = out.sort_values(['position_id', 'event_time'])
    return out.reset_index(drop=True)


def collapse_rets(
        df,
        date_col,
        value_col,
        ):
    """Return the date-sorted mean of observed values for each date.

    Missing values are excluded from the mean; an all-missing date
    remains missing. Every row is one equally weighted observation.
    """
    dates = df.loc[:, date_col].unique()
    out = pd.Series(None, index=dates, dtype=float)
    values = df.set_index(date_col).loc[:, value_col]
    for date in dates:
        out.loc[date] = values.loc[[date]].mean()
    return out.sort_index()


def mk_signal_rets(
        expanded,
        adj_rets,
        tic_col,
        ):
    """Compute daily, equally weighted market-adjusted recommendation returns.

    Match both date and ticker. tic_col selects buy_tic or sell_tic.
    The sell series describes the recommended stocks, not short profit.
    Repeated tickers in distinct positions retain their position weights.
    """
    rets = wide_to_long_rets(adj_rets, ret_col='aret')

    idx_cols = ['date', 'ticker']
    events = expanded.loc[:, ['date', tic_col]]
    events = events.rename(columns={tic_col: 'ticker'})
    events = events.loc[events.loc[:, 'ticker'].notna(), :]

    joined = events.set_index(idx_cols).join(
        rets.set_index(idx_cols), how='inner')
    return collapse_rets(joined.reset_index(), date_col='date',
                         value_col='aret')


def mk_spread_rets(
        expanded,
        stk_rets,
        ):
    """Average buy-minus-sell returns across complete position-date pairs.

    Both legs must have observed raw returns for the same position and
    date. Unrelated available legs are never combined. Dates with no
    complete pair are omitted. This is a return difference, not a
    capital-normalized or cost-adjusted trading profit.
    """
    rets = wide_to_long_rets(stk_rets)
    idx_cols = ['date', 'ticker']

    buys = expanded.loc[:, ['position_id', 'date', 'buy_tic']]
    buys = buys.rename(columns={'buy_tic': 'ticker'})
    buys = buys.dropna(subset=['ticker'])
    buys = buys.merge(rets, on=idx_cols, how='inner')
    buys = buys.loc[:, ['position_id', 'date', 'ret']]
    buys = buys.rename(columns={'ret': 'buy_ret'})

    sells = expanded.loc[:, ['position_id', 'date', 'sell_tic']]
    sells = sells.rename(columns={'sell_tic': 'ticker'})
    sells = sells.dropna(subset=['ticker'])
    sells = sells.merge(rets, on=idx_cols, how='inner')
    sells = sells.loc[:, ['position_id', 'date', 'ret']]
    sells = sells.rename(columns={'ret': 'sell_ret'})

    paired = buys.merge(sells, on=['position_id', 'date'], how='inner')
    paired.loc[:, 'spread_ret'] = (
        paired.loc[:, 'buy_ret'] - paired.loc[:, 'sell_ret']
    )
    return collapse_rets(paired, date_col='date', value_col='spread_ret')


def mk_event_time_panel(
        expanded,
        adj_rets,
        ):
    """Arrange buy-side adjusted returns by calendar event time and position.

    Columns identify buy positions and rows identify elapsed calendar
    days. Unavailable returns remain missing; values are daily returns,
    not cumulative holding-period returns.
    """
    df = expanded.loc[expanded.loc[:, 'buy_tic'].notna(), :]
    times = sorted(df.loc[:, 'event_time'].unique())
    positions = sorted(df.loc[:, 'position_id'].unique())
    out = pd.DataFrame(None, index=times, columns=positions, dtype=float)

    for _, row in df.iterrows():
        date = row['date']
        tic = row['buy_tic']
        if date not in adj_rets.index or tic not in adj_rets.columns:
            continue
        out.loc[row['event_time'], row['position_id']] = adj_rets.loc[
            date, tic]

    out = out.sort_index()
    return out


def share_positive(
        event_panel,
        ):
    """Compute strictly positive returns divided by observed returns per row.

    Zero returns count as observations but not positives. Missing returns
    enter neither count. Rows without observations return NaN.
    """
    positive = (event_panel > 0).sum(axis=1)
    observed = event_panel.notna().sum(axis=1)
    return positive / observed
