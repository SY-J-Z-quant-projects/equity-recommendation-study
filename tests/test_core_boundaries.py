"""Boundary checks for standalone calendar and position calculations."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from recommendation_study.core import (
    expand_positions,
    mk_event_time_panel,
    mk_positions,
    mk_signal_rets,
    mk_spread_rets,
    mk_trade_date_map,
    share_positive,
    subtract_mkt,
)


@pytest.mark.parametrize(
    ('index', 'message'),
    [
        (pd.DatetimeIndex([]), 'at least one date'),
        (pd.to_datetime(['2024-01-02', '2024-01-02']), 'unique'),
        (pd.to_datetime(['2024-01-03', '2024-01-02']), 'sorted'),
        (pd.DatetimeIndex(['2024-01-02', pd.NaT]), 'NaT'),
        (pd.to_datetime(['2024-01-02 09:00', '2024-01-03 16:00']), 'midnight'),
        (pd.date_range('2024-01-02', periods=2, tz='UTC'), 'timezone-naive'),
        (pd.RangeIndex(2), 'DatetimeIndex'),
    ],
    ids=['empty', 'duplicate', 'unsorted', 'missing', 'intraday', 'timezone', 'not-datetime'],
)
def test_invalid_trading_calendar_is_rejected(index, message):
    with pytest.raises(ValueError, match=message):
        mk_trade_date_map(pd.DataFrame(index=index))


def _inputs():
    dates = pd.date_range('2024-01-02', periods=2, name='date')
    calendar = mk_trade_date_map(pd.DataFrame(index=dates))
    recommendations = pd.DataFrame({
        'influencer_id': [1],
        'rec_date': pd.to_datetime(['2024-01-02']),
        'signal': ['buy'],
        'ticker': ['AAA'],
    })
    return calendar, recommendations


def _expected_empty(positions, calendar):
    expected = positions.iloc[:0].copy()
    expected['date'] = pd.Series(dtype=calendar.dtype)
    expected['event_time'] = pd.Series(dtype='int64')
    return expected.reset_index(drop=True)


def test_empty_positions_support_downstream_return_calculations():
    calendar, recommendations = _inputs()
    positions = mk_positions(recommendations, calendar, 5)
    assert positions.empty
    expanded = expand_positions(positions, calendar)
    assert_frame_equal(expanded, _expected_empty(positions, calendar))

    dates = pd.DatetimeIndex(calendar.drop_duplicates(), name='date')
    stocks = pd.DataFrame({'AAA': [0.01, 0.02]}, index=dates)
    factors = pd.DataFrame({'Mkt-RF': [0.2, 0.3], 'RF': [0.01, 0.01]}, index=dates)
    adjusted = subtract_mkt(stocks, factors)
    assert mk_signal_rets(expanded, adjusted, 'buy_tic').empty
    assert mk_signal_rets(expanded, adjusted, 'sell_tic').empty
    assert mk_spread_rets(expanded, stocks).empty
    panel = mk_event_time_panel(expanded, adjusted)
    assert panel.empty
    assert share_positive(panel).empty


def test_positions_outside_trading_dates_return_typed_empty_rows():
    calendar, recommendations = _inputs()
    positions = mk_positions(recommendations, calendar, 0)
    positions['first_ret_date'] = pd.Timestamp('2024-01-10')
    positions['last_ret_date'] = pd.Timestamp('2024-01-11')
    expanded = expand_positions(positions, calendar)
    assert_frame_equal(expanded, _expected_empty(positions, calendar))
