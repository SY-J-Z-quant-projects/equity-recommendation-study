"""Validated CSV inputs for recommendation event studies."""

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class StudyData:
    """Normalized inputs; returns are decimal and factors are percentages."""

    recommendations: pd.DataFrame
    stock_returns: pd.DataFrame
    factors: pd.DataFrame
    trading_dates: pd.DataFrame


def _read_csv(directory: Path, filename: str, columns: list[str]) -> pd.DataFrame:
    with (directory / filename).open(encoding='utf-8-sig', newline='') as source:
        header = next(csv.reader(source), [])
        if len(header) != len(set(header)):
            raise ValueError(f'{filename}: duplicate column headers')
        source.seek(0)
        # Identifiers are text even when they look numeric or like NA tokens.
        # Only numeric columns interpret an empty CSV field as missing.
        frame = pd.read_csv(
            source, dtype='string', keep_default_na=False,
            na_values={name: [''] for name in ['ret', 'Mkt-RF', 'RF']},
        )
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{filename}: missing columns {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError(f"{filename}: at least one row is required")
    return frame.loc[:, columns].copy()


def _dates(frame: pd.DataFrame, column: str, filename: str) -> None:
    values = frame[column].astype('string')
    if not values.str.fullmatch(r'\d{4}-\d{2}-\d{2}', na=False).all():
        raise ValueError(f'{filename}: {column} must contain dates in YYYY-MM-DD format')
    try:
        frame[column] = pd.to_datetime(values, format='%Y-%m-%d').dt.normalize()
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{filename}: invalid date in {column}') from exc


def _tickers(frame: pd.DataFrame, filename: str) -> None:
    values = frame['ticker'].astype('string').str.strip().str.upper()
    if values.isna().any() or values.eq('').any():
        raise ValueError(f'{filename}: ticker values must not be missing or blank')
    frame['ticker'] = values


def _numeric(frame: pd.DataFrame, column: str, filename: str, *, allow_missing: bool = False) -> None:
    try:
        text = frame[column].astype('string').str.strip().replace('', pd.NA)
        values = pd.to_numeric(text, errors='raise').astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{filename}: {column} must be numeric') from exc
    if values.isin([float('inf'), float('-inf')]).any() or (not allow_missing and values.isna().any()):
        raise ValueError(f'{filename}: {column} must contain finite numeric values')
    frame[column] = values


def _unique(frame: pd.DataFrame, columns: list[str], filename: str) -> None:
    if frame.duplicated(columns).any():
        raise ValueError(f"{filename}: duplicate key ({', '.join(columns)})")


def load_data(data_dir: str | Path) -> StudyData:
    """Read four CSV files, rejecting ambiguous keys and malformed values.

    Missing stock returns are allowed and remain unobserved. Factor values
    must cover every date with a supplied stock-return row. The supplied
    trading calendar is authoritative; weekdays are not inferred as open.
    """
    directory = Path(data_dir)
    recs = _read_csv(directory, 'recommendations.csv',
                     ['influencer_id', 'rec_date', 'signal', 'ticker'])
    _dates(recs, 'rec_date', 'recommendations.csv')
    _tickers(recs, 'recommendations.csv')
    identifiers = recs['influencer_id'].str.strip()
    if not identifiers.str.fullmatch(r'-?\d+', na=False).all():
        raise ValueError('recommendations.csv: influencer_id must be an integer')
    integer_ids = identifiers.map(int)
    if not integer_ids.map(lambda value: -(2 ** 63) <= value < 2 ** 63).all():
        raise ValueError('recommendations.csv: influencer_id must fit a signed 64-bit integer')
    recs['influencer_id'] = integer_ids.astype('int64')
    recs['signal'] = recs['signal'].astype('string').str.strip().str.lower()
    if not recs['signal'].isin(['buy', 'sell']).all():
        raise ValueError('recommendations.csv: signal must be buy or sell')
    _unique(recs, ['influencer_id', 'rec_date', 'signal'], 'recommendations.csv')
    recs = recs.sort_values(['influencer_id', 'rec_date', 'signal']).reset_index(drop=True)

    returns = _read_csv(directory, 'returns.csv', ['date', 'ticker', 'ret'])
    _dates(returns, 'date', 'returns.csv')
    _tickers(returns, 'returns.csv')
    _numeric(returns, 'ret', 'returns.csv', allow_missing=True)
    _unique(returns, ['date', 'ticker'], 'returns.csv')
    if returns['ret'].notna().sum() == 0:
        raise ValueError('returns.csv: at least one observed return is required')
    stocks = returns.pivot(index='date', columns='ticker', values='ret').sort_index()
    stocks.columns.name = None

    factors = _read_csv(directory, 'factors.csv', ['date', 'Mkt-RF', 'RF'])
    _dates(factors, 'date', 'factors.csv')
    _unique(factors, ['date'], 'factors.csv')
    for column in ['Mkt-RF', 'RF']:
        _numeric(factors, column, 'factors.csv')
    factors = factors.set_index('date').sort_index()

    calendar = _read_csv(directory, 'trading_dates.csv', ['date'])
    _dates(calendar, 'date', 'trading_dates.csv')
    _unique(calendar, ['date'], 'trading_dates.csv')
    calendar = calendar.set_index('date').sort_index()

    if not stocks.index.isin(calendar.index).all():
        raise ValueError('returns.csv: return dates must belong to trading_dates.csv')
    if not stocks.index.isin(factors.index).all():
        raise ValueError('factors.csv: factors are required for every stock-return date')
    if not recs['ticker'].isin(stocks.columns).all():
        raise ValueError('recommendations.csv: every recommended ticker must occur in returns.csv')
    return StudyData(recs, stocks, factors, calendar)
