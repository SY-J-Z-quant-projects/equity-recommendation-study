"""Regression tests for date alignment, paired returns, and sparse panels.

Reference calculations use explicit loops to verify the analysis independently
of the implementation's joins. Randomized inputs are deterministic.
"""

import random

import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from recommendation_study.core import (
    mk_trade_date_map,
    mk_positions,
    subtract_mkt,
    expand_positions,
    collapse_rets,
    mk_signal_rets,
    mk_spread_rets,
    mk_event_time_panel,
    share_positive,
)


N_DAYS = 5
BUY_TIC = 'buy_tic'
SELL_TIC = 'sell_tic'


def _calendar_trade_map():
    """Return a known calendar-to-trading-date map for test inputs."""
    calendar = pd.date_range('2026-03-05', '2026-03-31', freq='D')
    open_dates = calendar[calendar.day_of_week < 5]
    seed = pd.Series(open_dates, index=open_dates)
    return seed.reindex(calendar).bfill().rename('next_trade_date')


def _sample_recommends():
    """Return the recommendations from a small synthetic example."""
    return pd.DataFrame(
        {
            'influencer_id': [1, 1, 2, 3, 1, 1],
            'rec_date': pd.to_datetime([
                '2026-03-05', '2026-03-05', '2026-03-07',
                '2026-03-06', '2026-03-11', '2026-03-11',
            ]),
            'signal': ['buy', 'sell', 'buy', 'sell', 'buy', 'sell'],
            'ticker': ['AAA', 'BBB', 'CCC', 'AAA', 'BBB', 'CCC'],
        }
    )


def _sample_positions():
    """Return the expected N_DAYS=5 positions from the synthetic example."""
    return pd.DataFrame(
        {
            'position_id': [0, 1, 2, 3],
            'influencer_id': [1, 1, 2, 3],
            'rec_date': pd.to_datetime([
                '2026-03-05', '2026-03-11',
                '2026-03-07', '2026-03-06',
            ]),
            'buy_tic': ['AAA', 'BBB', 'CCC', float('nan')],
            'sell_tic': ['BBB', 'CCC', float('nan'), 'AAA'],
            'first_ret_date': pd.to_datetime([
                '2026-03-05', '2026-03-11',
                '2026-03-09', '2026-03-06',
            ]),
            'last_ret_date': pd.to_datetime([
                '2026-03-10', '2026-03-16',
                '2026-03-12', '2026-03-11',
            ]),
        }
    )


def _sample_returns():
    """Return raw stock returns and factors for the synthetic example."""
    dates = pd.to_datetime([
        '2026-03-05', '2026-03-06', '2026-03-09', '2026-03-10',
        '2026-03-11', '2026-03-12', '2026-03-13', '2026-03-16',
    ])
    stk_rets = pd.DataFrame(
        {
            'AAA': [0.02, 0.03, 0.01, 0.02, 0.00, 0.01, 0.02, 0.01],
            'BBB': [0.01, None, 0.02, 0.00, 0.03, 0.01, 0.02, 0.00],
            'CCC': [0.00, 0.01, 0.02, 0.01, 0.02, 0.00, 0.01, 0.02],
        },
        index=pd.DatetimeIndex(dates, name='date'),
    )
    market = [0.005, 0.010, 0.005, 0.000,
              0.010, 0.005, 0.010, 0.005]
    factors = pd.DataFrame(
        {
            'Mkt-RF': [value * 100 for value in market],
            'SMB': [0.0] * len(dates),
            'HML': [0.0] * len(dates),
            'RF': [0.0] * len(dates),
        },
        index=pd.DatetimeIndex(dates, name='date'),
    )
    return stk_rets, factors


def _ref_trade_date_map(valid_trade_dates):
    """Return a simple search-based calendar-to-trading-date map."""
    trading = valid_trade_dates.index.sort_values()
    calendar = pd.date_range(trading.min(), trading.max(), freq='D')
    values = []
    for date in calendar:
        values.append(trading[trading.searchsorted(date)])
    return pd.Series(values, index=calendar, name='next_trade_date')


def _ref_positions(recommends, trade_dates, n):
    """Build positions with explicit grouping and date lookup."""
    rows = []
    keys = ['influencer_id', 'rec_date']
    for (influencer_id, rec_date), group in recommends.groupby(keys):
        end_date = rec_date + pd.Timedelta(days=n)
        if rec_date not in trade_dates.index or end_date not in trade_dates.index:
            continue
        buys = group.loc[group.loc[:, 'signal'] == 'buy', 'ticker']
        sells = group.loc[group.loc[:, 'signal'] == 'sell', 'ticker']
        rows.append({
            'influencer_id': influencer_id,
            'rec_date': rec_date,
            'buy_tic': buys.iloc[0] if len(buys) else float('nan'),
            'sell_tic': sells.iloc[0] if len(sells) else float('nan'),
            'first_ret_date': trade_dates.loc[rec_date],
            'last_ret_date': trade_dates.loc[end_date],
        })
    out = pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
    out.insert(0, 'position_id', range(len(out)))
    return out


def _ref_subtract_mkt(stk_rets, factors):
    """Subtract a separately constructed decimal market return."""
    out = stk_rets.copy()
    for date in stk_rets.index:
        market = (factors.loc[date, 'Mkt-RF']
                  + factors.loc[date, 'RF']) / 100
        for ticker in stk_rets.columns:
            value = stk_rets.loc[date, ticker]
            out.loc[date, ticker] = value - market if pd.notna(value) else None
    return out


def _ref_expand_positions(positions, trade_dates):
    """Expand positions by iterating over unique trading dates."""
    dates = pd.DatetimeIndex(sorted(trade_dates.unique()))
    rows = []
    for position in positions.to_dict('records'):
        for date in dates:
            if position['first_ret_date'] <= date <= position['last_ret_date']:
                row = position.copy()
                row['date'] = date
                row['event_time'] = (date - position['first_ret_date']).days
                rows.append(row)
    columns = positions.columns.tolist() + ['date', 'event_time']
    return pd.DataFrame(rows, columns=columns).sort_values(
        ['position_id', 'event_time']
    ).reset_index(drop=True)


def _ref_collapse_rets(df, date_col, value_col):
    """Compute each date mean with an explicit loop."""
    dates = sorted(df.loc[:, date_col].unique())
    values = []
    for date in dates:
        observed = df.loc[df.loc[:, date_col] == date, value_col].dropna()
        values.append(observed.mean() if len(observed) else None)
    if pd.api.types.is_datetime64_any_dtype(df.loc[:, date_col].dtype):
        index = pd.DatetimeIndex(pd.array(
            dates, dtype=df.loc[:, date_col].dtype
        ))
    else:
        index = pd.DatetimeIndex(dates)
    return pd.Series(values, index=index, dtype=float)


def _ref_signal_rets(expanded, adj_rets, tic_col):
    """Collect each position's matching adjusted return explicitly."""
    rows = []
    for _, event in expanded.iterrows():
        date = event['date']
        ticker = event[tic_col]
        if pd.isna(ticker) or date not in adj_rets.index:
            continue
        if ticker not in adj_rets.columns:
            continue
        value = adj_rets.loc[date, ticker]
        if pd.notna(value):
            rows.append({'date': date, 'aret': value})
    frame = pd.DataFrame(rows, columns=['date', 'aret'])
    frame['date'] = pd.array(
        frame.loc[:, 'date'], dtype=expanded.loc[:, 'date'].dtype
    )
    return _ref_collapse_rets(frame, 'date', 'aret')


def _ref_spread_rets(expanded, stk_rets):
    """Collect complete same-position buy-minus-sell returns explicitly."""
    rows = []
    for _, event in expanded.iterrows():
        date = event['date']
        buy_tic = event['buy_tic']
        sell_tic = event['sell_tic']
        if pd.isna(buy_tic) or pd.isna(sell_tic):
            continue
        if date not in stk_rets.index:
            continue
        buy_ret = stk_rets.loc[date, buy_tic]
        sell_ret = stk_rets.loc[date, sell_tic]
        if pd.notna(buy_ret) and pd.notna(sell_ret):
            rows.append({'date': date, 'spread': buy_ret - sell_ret})
    frame = pd.DataFrame(rows, columns=['date', 'spread'])
    frame['date'] = pd.array(
        frame.loc[:, 'date'], dtype=expanded.loc[:, 'date'].dtype
    )
    return _ref_collapse_rets(frame, 'date', 'spread')


def _ref_event_time_panel(expanded, adj_rets):
    """Construct the buy event panel with explicit cell assignment."""
    buys = expanded.loc[expanded.loc[:, 'buy_tic'].notna(), :]
    times = sorted(buys.loc[:, 'event_time'].unique())
    position_ids = sorted(buys.loc[:, 'position_id'].unique())
    out = pd.DataFrame(None, index=times, columns=position_ids, dtype=float)
    for _, event in buys.iterrows():
        date = event['date']
        ticker = event['buy_tic']
        if date in adj_rets.index and ticker in adj_rets.columns:
            out.loc[event['event_time'], event['position_id']] = adj_rets.loc[
                date, ticker]
    return out


def _ref_share_positive(event_panel):
    """Divide positive observations by non-missing observations."""
    values = []
    for _, row in event_panel.iterrows():
        observed = row.dropna()
        values.append((observed > 0).sum() / len(observed)
                      if len(observed) else None)
    return pd.Series(values, index=event_panel.index, dtype=float)


def test_mk_trade_date_map():
    """Test trading dates, weekends, a weekday holiday, and metadata."""
    trade_dates = pd.to_datetime([
        '2026-03-05', '2026-03-06', '2026-03-09', '2026-03-10',
        '2026-03-12', '2026-03-13', '2026-03-16',
    ])
    valid = pd.DataFrame(index=pd.DatetimeIndex(trade_dates, name='date'))

    actual = mk_trade_date_map(valid)
    expected = pd.Series(
        pd.to_datetime([
            '2026-03-05', '2026-03-06',
            '2026-03-09', '2026-03-09', '2026-03-09',
            '2026-03-10',
            '2026-03-12', '2026-03-12',
            '2026-03-13',
            '2026-03-16', '2026-03-16', '2026-03-16',
        ]),
        index=pd.date_range('2026-03-05', '2026-03-16', freq='D'),
        name='next_trade_date',
    )

    assert_series_equal(actual, expected, check_freq=False)
    assert isinstance(actual.index, pd.DatetimeIndex)
    assert actual.name == 'next_trade_date'
    assert (actual >= actual.index).all()


def test_mk_positions():
    """Test pairing signals and mapping inclusive holding endpoints."""
    recommends = _sample_recommends()
    trade_dates = _calendar_trade_map()

    actual = mk_positions(recommends, trade_dates, N_DAYS)
    expected = _sample_positions()
    assert_frame_equal(actual, expected)
    assert isinstance(actual.index, pd.RangeIndex)
    assert actual.columns.tolist() == [
        'position_id', 'influencer_id', 'rec_date', 'buy_tic',
        'sell_tic', 'first_ret_date', 'last_ret_date',
    ]

    for n in [0, 1, 2, 5, 7, 10]:
        positions = mk_positions(recommends, trade_dates, n)
        for row in positions.itertuples(index=False):
            assert row.first_ret_date == trade_dates.loc[row.rec_date]
            end = row.rec_date + pd.Timedelta(days=n)
            assert row.last_ret_date == trade_dates.loc[end]


def test_subtract_mkt():
    """Test market construction, percentage conversion, and missing data."""
    dates = pd.to_datetime(['2026-03-05', '2026-03-06'])
    stk_rets = pd.DataFrame(
        {'AAA': [0.02, 0.03], 'BBB': [0.01, None]},
        index=pd.DatetimeIndex(dates, name='date'),
    )
    factors = pd.DataFrame(
        {
            'Mkt-RF': [0.4, -0.2],
            'SMB': [0.0, 0.0],
            'HML': [0.0, 0.0],
            'RF': [0.1, 0.0],
        },
        index=pd.DatetimeIndex(dates, name='date'),
    )
    expected = pd.DataFrame(
        {'AAA': [0.015, 0.032], 'BBB': [0.005, None]},
        index=pd.DatetimeIndex(dates, name='date'),
    )

    actual = subtract_mkt(stk_rets, factors)
    assert_frame_equal(actual, expected)
    assert actual.index.equals(stk_rets.index)
    assert actual.columns.equals(stk_rets.columns)


def test_expand_positions():
    """Test inclusive trading dates and calendar-day event time."""
    positions = pd.DataFrame(
        {
            'position_id': [0, 1],
            'influencer_id': [1, 2],
            'rec_date': pd.to_datetime(['2026-03-05', '2026-03-07']),
            'buy_tic': ['AAA', 'CCC'],
            'sell_tic': ['BBB', None],
            'first_ret_date': pd.to_datetime(['2026-03-05', '2026-03-09']),
            'last_ret_date': pd.to_datetime(['2026-03-10', '2026-03-12']),
        }
    )
    trade_dates = _calendar_trade_map()

    actual = expand_positions(positions, trade_dates)
    observed = actual.loc[:, ['position_id', 'date', 'event_time']]
    expected = pd.DataFrame(
        {
            'position_id': [0, 0, 0, 0, 1, 1, 1, 1],
            'date': pd.to_datetime([
                '2026-03-05', '2026-03-06',
                '2026-03-09', '2026-03-10',
                '2026-03-09', '2026-03-10',
                '2026-03-11', '2026-03-12',
            ]),
            'event_time': [0, 1, 4, 5, 0, 1, 2, 3],
        }
    )

    assert_frame_equal(observed, expected)
    assert isinstance(actual.index, pd.RangeIndex)
    assert actual.loc[0, 'date'] == positions.loc[0, 'first_ret_date']
    assert actual.loc[3, 'date'] == positions.loc[0, 'last_ret_date']


def test_collapse_rets():
    """Test date-level means, sorting, and missing-value handling."""
    frame = pd.DataFrame(
        {
            'date': pd.to_datetime([
                '2026-03-06', '2026-03-05',
                '2026-03-05', '2026-03-06', '2026-03-09',
            ]),
            'ret': [None, 0.01, 0.03, 0.02, None],
        }
    )
    expected = pd.Series(
        [0.02, 0.02, None],
        index=pd.to_datetime(['2026-03-05', '2026-03-06', '2026-03-09']),
        dtype=float,
    )

    actual = collapse_rets(frame, 'date', 'ret')
    assert_series_equal(actual, expected)
    assert isinstance(actual.index, pd.DatetimeIndex)
    assert actual.index.is_monotonic_increasing


def test_mk_signal_rets():
    """Test ticker matching, equal weighting, and missing contributions."""
    d1, d2 = pd.to_datetime(['2026-03-05', '2026-03-06'])
    expanded = pd.DataFrame(
        {
            'position_id': [0, 1, 2, 0, 1],
            'date': [d1, d1, d1, d2, d2],
            'buy_tic': ['AAA', 'CCC', None, 'AAA', 'CCC'],
            'sell_tic': ['BBB', None, 'AAA', 'BBB', None],
        }
    )
    adj_rets = pd.DataFrame(
        {
            'AAA': [0.01, -0.02],
            'BBB': [0.02, 0.03],
            'CCC': [0.03, None],
        },
        index=pd.DatetimeIndex([d1, d2], name='date'),
    )

    buy = mk_signal_rets(expanded, adj_rets, BUY_TIC)
    sell = mk_signal_rets(expanded, adj_rets, SELL_TIC)
    expected_buy = pd.Series([0.02, -0.02], index=[d1, d2])
    expected_sell = pd.Series([0.015, 0.03], index=[d1, d2])

    assert_series_equal(buy, expected_buy)
    assert_series_equal(sell, expected_sell)


def test_mk_spread_rets():
    """Test same-position pairing and omission of incomplete pairs."""
    d1, d2, d3 = pd.to_datetime([
        '2026-03-05', '2026-03-06', '2026-03-09',
    ])
    expanded = pd.DataFrame(
        {
            'position_id': [0, 1, 2, 0, 2, 0],
            'date': [d1, d1, d1, d2, d2, d3],
            'buy_tic': ['AAA', 'CCC', None, 'AAA', None, 'AAA'],
            'sell_tic': ['BBB', None, 'DDD', 'BBB', 'DDD', 'BBB'],
        }
    )
    stk_rets = pd.DataFrame(
        {
            'AAA': [0.02, 0.03, -0.01],
            'BBB': [0.01, None, -0.02],
            'CCC': [0.04, 0.01, 0.00],
            'DDD': [0.05, 0.06, 0.01],
        },
        index=pd.DatetimeIndex([d1, d2, d3], name='date'),
    )
    expected = pd.Series([0.01, 0.01], index=[d1, d3])

    actual = mk_spread_rets(expanded, stk_rets)
    assert_series_equal(actual, expected)
    assert d2 not in actual.index


def test_mk_event_time_panel():
    """Test buy-only columns, calendar event times, and missing returns."""
    d1, d2 = pd.to_datetime(['2026-03-05', '2026-03-06'])
    expanded = pd.DataFrame(
        {
            'position_id': [0, 0, 1, 1, 2],
            'date': [d1, d2, d1, d2, d1],
            'event_time': [0, 1, 0, 1, 0],
            'buy_tic': ['AAA', 'AAA', 'CCC', 'CCC', None],
        }
    )
    adj_rets = pd.DataFrame(
        {'AAA': [0.01, -0.02], 'CCC': [0.03, None]},
        index=pd.DatetimeIndex([d1, d2], name='date'),
    )
    expected = pd.DataFrame(
        {0: [0.01, -0.02], 1: [0.03, None]},
        index=[0, 1],
        dtype=float,
    )

    actual = mk_event_time_panel(expanded, adj_rets)
    assert_frame_equal(actual, expected)
    assert actual.columns.tolist() == [0, 1]


def test_share_positive():
    """Test strict positivity and exclusion of missing observations."""
    event_panel = pd.DataFrame(
        {
            0: [0.10, 0.00, None, None],
            1: [None, -0.10, None, 0.20],
            2: [-0.20, 0.30, None, 0.00],
        },
        index=[0, 1, 2, 3],
        dtype=float,
    )
    expected = pd.Series([0.5, 1 / 3, None, 0.5],
                         index=[0, 1, 2, 3])

    actual = share_positive(event_panel)
    assert_series_equal(actual, expected)


def test_randomized_reference_oracles():
    """Compare all functions with independent oracles on sparse data."""
    rng = random.Random(73149)
    tickers = ['AAA', 'BBB', 'CCC', 'DDD']

    for trial in range(100):
        start = pd.Timestamp('2024-01-01') + pd.Timedelta(days=trial * 50)
        calendar = pd.date_range(start, periods=rng.randint(25, 45), freq='D')
        weekdays = [date for date in calendar if date.day_of_week < 5]
        open_dates = [
            date for index, date in enumerate(weekdays)
            if index in (0, len(weekdays) - 1) or rng.random() > 0.15
        ]
        open_dates = pd.DatetimeIndex(open_dates, name='date')
        valid = pd.DataFrame(index=open_dates)

        trade_dates = mk_trade_date_map(valid)
        expected_trade_dates = _ref_trade_date_map(valid)
        assert_series_equal(
            trade_dates, expected_trade_dates, check_freq=False
        )

        n = rng.randint(0, 7)
        eligible_dates = [
            date for date in trade_dates.index
            if date + pd.Timedelta(days=n) <= trade_dates.index.max()
        ]
        all_keys = [
            (influencer_id, date)
            for influencer_id in range(1, 5)
            for date in eligible_dates
        ]
        key_count = rng.randint(1, min(8, len(all_keys)))
        keys = rng.sample(all_keys, key_count)

        recommendation_rows = []
        for influencer_id, rec_date in keys:
            signal_choice = rng.choice(['buy', 'sell', 'both'])
            if signal_choice in ('buy', 'both'):
                recommendation_rows.append({
                    'influencer_id': influencer_id,
                    'rec_date': rec_date,
                    'signal': 'buy',
                    'ticker': rng.choice(tickers),
                })
            if signal_choice in ('sell', 'both'):
                recommendation_rows.append({
                    'influencer_id': influencer_id,
                    'rec_date': rec_date,
                    'signal': 'sell',
                    'ticker': rng.choice(tickers),
                })
        rng.shuffle(recommendation_rows)
        recommends = pd.DataFrame(recommendation_rows)

        positions = mk_positions(recommends, trade_dates, n)
        expected_positions = _ref_positions(recommends, trade_dates, n)
        assert_frame_equal(
            positions, expected_positions,
            check_dtype=False, check_names=False,
        )

        expanded = expand_positions(positions, trade_dates)
        expected_expanded = _ref_expand_positions(positions, trade_dates)
        assert_frame_equal(
            expanded, expected_expanded,
            check_dtype=False, check_names=False,
        )

        return_data = {}
        for ticker in tickers:
            return_data[ticker] = [
                None if rng.random() < 0.25 else rng.uniform(-0.08, 0.08)
                for _ in open_dates
            ]
        stk_rets = pd.DataFrame(return_data, index=open_dates)
        factors = pd.DataFrame(
            {
                'Mkt-RF': [rng.uniform(-2.0, 2.0) for _ in open_dates],
                'SMB': [0.0] * len(open_dates),
                'HML': [0.0] * len(open_dates),
                'RF': [rng.uniform(0.0, 0.05) for _ in open_dates],
            },
            index=open_dates,
        )

        adj_rets = subtract_mkt(stk_rets, factors)
        expected_adj_rets = _ref_subtract_mkt(stk_rets, factors)
        assert_frame_equal(
            adj_rets, expected_adj_rets,
            check_exact=False, rtol=1e-13, atol=1e-13,
        )

        collapse_frame = pd.DataFrame({
            'date': [rng.choice(list(open_dates)) for _ in range(20)],
            'value': [
                None if rng.random() < 0.25 else rng.uniform(-1.0, 1.0)
                for _ in range(20)
            ],
        })
        collapsed = collapse_rets(collapse_frame, 'date', 'value')
        expected_collapsed = _ref_collapse_rets(
            collapse_frame, 'date', 'value'
        )
        assert_series_equal(
            collapsed, expected_collapsed,
            check_exact=False, rtol=1e-13, atol=1e-13,
        )

        for tic_col in [BUY_TIC, SELL_TIC]:
            actual = mk_signal_rets(expanded, adj_rets, tic_col)
            expected = _ref_signal_rets(expanded, adj_rets, tic_col)
            assert_series_equal(
                actual, expected,
                check_exact=False, rtol=1e-13, atol=1e-13,
            )

        spread = mk_spread_rets(expanded, stk_rets)
        expected_spread = _ref_spread_rets(expanded, stk_rets)
        assert_series_equal(
            spread, expected_spread,
            check_exact=False, rtol=1e-13, atol=1e-13,
        )

        event_panel = mk_event_time_panel(expanded, adj_rets)
        expected_panel = _ref_event_time_panel(expanded, adj_rets)
        assert_frame_equal(
            event_panel, expected_panel,
            check_exact=False, rtol=1e-13, atol=1e-13,
        )

        actual_share = share_positive(event_panel)
        expected_share = _ref_share_positive(event_panel)
        assert_series_equal(
            actual_share, expected_share,
            check_exact=False, rtol=1e-13, atol=1e-13,
        )


def test_metamorphic_properties():
    """Test invariants under irrelevant or equivalent input changes."""
    recommends = _sample_recommends()
    trade_dates = _calendar_trade_map()
    positions = mk_positions(recommends, trade_dates, N_DAYS)

    shuffled_recommends = recommends.sample(frac=1, random_state=73149)
    shuffled_positions = mk_positions(
        shuffled_recommends, trade_dates, N_DAYS
    )
    assert_frame_equal(positions, shuffled_positions)

    expanded = expand_positions(positions, trade_dates)
    shuffled_input = positions.sample(frac=1, random_state=73149)
    assert_frame_equal(
        expanded,
        expand_positions(shuffled_input, trade_dates),
    )

    stk_rets, factors = _sample_returns()
    adj_rets = subtract_mkt(stk_rets, factors)
    buy_rets = mk_signal_rets(expanded, adj_rets, BUY_TIC)
    sell_rets = mk_signal_rets(expanded, adj_rets, SELL_TIC)
    spread_rets = mk_spread_rets(expanded, stk_rets)

    adj_extra = adj_rets.copy()
    adj_extra.loc[:, 'UNUSED'] = 99.0
    assert_series_equal(
        buy_rets, mk_signal_rets(expanded, adj_extra, BUY_TIC)
    )
    assert_series_equal(
        sell_rets, mk_signal_rets(expanded, adj_extra, SELL_TIC)
    )

    raw_extra = stk_rets.copy()
    raw_extra.loc[:, 'UNUSED'] = 99.0
    assert_series_equal(
        spread_rets, mk_spread_rets(expanded, raw_extra)
    )

    shift = 0.01
    shifted_stocks = stk_rets + shift
    shifted_factors = factors.copy()
    shifted_factors.loc[:, 'Mkt-RF'] = (
        shifted_factors.loc[:, 'Mkt-RF'] + shift * 100
    )
    assert_frame_equal(
        adj_rets,
        subtract_mkt(shifted_stocks, shifted_factors),
        check_exact=False, rtol=1e-13, atol=1e-13,
    )
    assert_series_equal(
        spread_rets,
        mk_spread_rets(expanded, stk_rets + shift),
        check_exact=False, rtol=1e-13, atol=1e-13,
    )

    panel = mk_event_time_panel(expanded, adj_rets)
    panel_with_missing = panel.copy()
    panel_with_missing.loc[:, 999999] = None
    assert_series_equal(
        share_positive(panel), share_positive(panel_with_missing)
    )

    date = pd.Timestamp('2026-03-05')
    weighted_events = pd.DataFrame({
        'position_id': [0, 1, 2],
        'date': [date, date, date],
        'buy_tic': ['AAA', 'BBB', 'AAA'],
    })
    weighted_rets = pd.DataFrame(
        {'AAA': [0.10], 'BBB': [0.00]},
        index=pd.DatetimeIndex([date], name='date'),
    )
    weighted = mk_signal_rets(weighted_events, weighted_rets, BUY_TIC)
    assert abs(weighted.loc[date] - (0.10 + 0.00 + 0.10) / 3) < 1e-14


def test_known_mutations_are_detected():
    """Confirm the suite distinguishes all five known faulty behaviors."""
    trade_dates = pd.to_datetime([
        '2026-03-05', '2026-03-06', '2026-03-09',
    ])
    valid = pd.DataFrame(index=trade_dates)
    correct_map = mk_trade_date_map(valid)

    mutant_trade_dates = pd.Series(trade_dates, index=trade_dates)
    calendar = pd.date_range(trade_dates.min(), trade_dates.max(), freq='D')
    mutant_map = pd.DataFrame(
        calendar, index=calendar, columns=['calendar_date']
    )
    mutant_map.loc[:, 'next_trade_date'] = mutant_trade_dates
    cond = mutant_map.loc[:, 'next_trade_date'].isna().values
    while cond.any():
        mutant_map.index = mutant_map.index + pd.Timedelta(days=1)
        mutant_map.loc[cond, 'next_trade_date'] = mutant_trade_dates
        cond = mutant_map.loc[:, 'next_trade_date'].isna().values
    mutant_map = mutant_map.loc[:, 'next_trade_date'].rename(
        'next_trade_date'
    )
    assert not correct_map.equals(mutant_map)

    date = pd.Timestamp('2026-03-05')
    stocks = pd.DataFrame(
        {'AAA': [0.02]}, index=pd.DatetimeIndex([date], name='date')
    )
    factors = pd.DataFrame(
        {'Mkt-RF': [0.5], 'SMB': [0.0], 'HML': [0.0], 'RF': [0.0]},
        index=pd.DatetimeIndex([date], name='date'),
    )
    correct_adjusted = subtract_mkt(stocks, factors)
    mutant_adjusted = stocks.sub(
        factors.loc[:, 'Mkt-RF'] + factors.loc[:, 'RF'], axis=0
    )
    assert not correct_adjusted.equals(mutant_adjusted)

    expanded = pd.DataFrame({
        'position_id': [0],
        'date': [date],
        'buy_tic': ['AAA'],
        'sell_tic': ['BBB'],
    })
    adjusted = pd.DataFrame(
        {'AAA': [0.10], 'BBB': [-0.10], 'CCC': [0.30]},
        index=pd.DatetimeIndex([date], name='date'),
    )
    correct_signal = mk_signal_rets(expanded, adjusted, BUY_TIC)
    mutant_signal = pd.Series(
        [adjusted.loc[date].mean()], index=pd.DatetimeIndex([date])
    )
    assert not correct_signal.equals(mutant_signal)

    spread_events = pd.DataFrame({
        'position_id': [0, 1],
        'date': [date, date],
        'buy_tic': ['AAA', 'CCC'],
        'sell_tic': ['BBB', None],
    })
    raw = pd.DataFrame(
        {'AAA': [0.01], 'BBB': [0.02], 'CCC': [0.50]},
        index=pd.DatetimeIndex([date], name='date'),
    )
    correct_spread = mk_spread_rets(spread_events, raw)
    mutant_spread = pd.Series(
        [raw.loc[date, ['AAA', 'CCC']].mean() - raw.loc[date, 'BBB']],
        index=pd.DatetimeIndex([date]),
    )
    assert not correct_spread.equals(mutant_spread)

    event_panel = pd.DataFrame(
        {0: [0.10], 1: [None], 2: [-0.10]}, index=[0], dtype=float
    )
    correct_share = share_positive(event_panel)
    mutant_share = (event_panel > 0).mean(axis=1)
    assert not correct_share.equals(mutant_share)
