"""Run the event study and export inspectable tables and summary statistics."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .core import (
    expand_positions, mk_event_time_panel, mk_positions, mk_signal_rets,
    mk_spread_rets, mk_trade_date_map, share_positive, subtract_mkt,
)
from .data import StudyData


@dataclass(frozen=True)
class StudyResults:
    portfolios: pd.DataFrame
    event_statistics: pd.DataFrame
    positions: pd.DataFrame
    event_panel: pd.DataFrame
    summary: dict


def _number(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _summarize(series: pd.Series) -> dict:
    values = series.dropna()
    count = len(values)
    mean = float(values.mean())
    std = float(values.std())
    tstat = mean / (std / count ** 0.5) if count > 1 and std > 0 else float('nan')
    return {'nobs': count, 'mean': _number(mean), 'std': _number(std),
            'tstat': _number(tstat), 'mean_basis_points': _number(mean * 10_000)}


def run_study(data: StudyData, holding_days: int = 5) -> StudyResults:
    """Calculate daily portfolios and event-time statistics.

    Windows are measured in calendar days with both mapped trading endpoints
    included. Recommendation windows outside the supplied calendar are
    excluded and counted in the summary.
    """
    if isinstance(holding_days, bool) or not isinstance(holding_days, int) or holding_days < 0:
        raise ValueError('holding_days must be a non-negative integer')
    calendar = mk_trade_date_map(data.trading_dates)
    positions = mk_positions(data.recommendations, calendar, holding_days)
    if positions.empty:
        raise ValueError('No complete holding windows fit the supplied trading calendar')
    expanded = expand_positions(positions, calendar)
    adjusted = subtract_mkt(data.stock_returns, data.factors)
    buy = mk_signal_rets(expanded, adjusted, 'buy_tic')
    sell = mk_signal_rets(expanded, adjusted, 'sell_tic')
    spread = mk_spread_rets(expanded, data.stock_returns)
    portfolios = pd.concat({
        'buy_market_adjusted': buy,
        'sell_market_adjusted': sell,
        'paired_buy_minus_sell': spread,
    }, axis=1).rename_axis('date').sort_index()
    panel = mk_event_time_panel(expanded, adjusted).rename_axis('event_time')
    event_statistics = pd.DataFrame({
        'mean_market_adjusted_return': panel.mean(axis=1),
        'positive_count': (panel > 0).sum(axis=1),
        'observed_count': panel.notna().sum(axis=1),
        'share_positive': share_positive(panel),
    }).rename_axis('event_time')

    paired = expanded.dropna(subset=['buy_tic', 'sell_tic'])
    raw = data.stock_returns.rename_axis('date').reset_index().melt(
        id_vars='date', var_name='ticker', value_name='ret'
    ).dropna(subset=['ret'])
    complete = paired.merge(
        raw.rename(columns={'ticker': 'buy_tic', 'ret': 'buy_ret'}),
        on=['date', 'buy_tic'], how='inner', validate='many_to_one',
    ).merge(
        raw.rename(columns={'ticker': 'sell_tic', 'ret': 'sell_ret'}),
        on=['date', 'sell_tic'], how='inner', validate='many_to_one',
    )
    candidates = len(data.recommendations[['influencer_id', 'rec_date']].drop_duplicates())
    summary = {
        'holding_days': holding_days,
        'window_convention': 'Calendar days, next available trading date, inclusive endpoints',
        'sample': {
            'recommendations': len(data.recommendations),
            'influencers': int(data.recommendations['influencer_id'].nunique()),
            'recommended_tickers': int(data.recommendations['ticker'].nunique()),
            'observed_stock_returns': int(data.stock_returns.notna().sum().sum()),
            'positions': len(positions),
            'excluded_positions_outside_calendar': candidates - len(positions),
            'expanded_position_days': len(expanded),
            'candidate_pair_days': len(paired),
            'complete_pair_days': len(complete),
            'excluded_incomplete_pair_days': len(paired) - len(complete),
            'event_panel_shape': list(panel.shape),
        },
        'portfolios': {name: _summarize(portfolios[name]) for name in portfolios},
        'interpretation': {
            'sell_market_adjusted': 'Return of sell-recommended stocks, not short-sale profit',
            'paired_buy_minus_sell': 'Complete same-position raw return differences, not capital-normalized profit',
            'tstat': 'Ordinary mean / (sample standard deviation / sqrt(n)); no HAC or cluster adjustment',
            'event_time': 'Calendar days since first return date; values are daily returns, not cumulative returns',
            'execution': 'Same-day eligibility assumed; no intraday timing, transaction costs, or execution model',
        },
    }
    return StudyResults(portfolios, event_statistics, positions, panel, summary)


def write_results(result: StudyResults, output_dir: str | Path) -> None:
    """Stage complete output files before replacing existing result files.

    Invalid destinations and serialization failures leave existing results
    untouched. Individual replacements are atomic; a process or filesystem
    failure during replacement is not a transaction across all five files.
    """
    directory = Path(output_dir)
    filenames = ('positions.csv', 'portfolios.csv', 'event_statistics.csv',
                 'event_panel.csv', 'summary.json')

    def check_destinations() -> None:
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError('Output directory must be a directory, not a file or symbolic link')
        for name in filenames:
            target = directory / name
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError(f'Output target must be a regular file, not a directory or symbolic link: {name}')

    check_destinations()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{directory.name}-', dir=directory.parent) as temporary:
        staged = Path(temporary)
        result.positions.to_csv(staged / 'positions.csv', index=False, date_format='%Y-%m-%d')
        result.portfolios.to_csv(staged / 'portfolios.csv', date_format='%Y-%m-%d')
        result.event_statistics.to_csv(staged / 'event_statistics.csv')
        result.event_panel.to_csv(staged / 'event_panel.csv')
        (staged / 'summary.json').write_text(
            json.dumps(result.summary, indent=2, allow_nan=False) + '\n', encoding='utf-8'
        )
        check_destinations()
        directory.mkdir(exist_ok=True)
        for name in filenames:
            (staged / name).replace(directory / name)
