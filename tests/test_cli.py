"""Integration checks for installed command-line execution and input validation."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from recommendation_study.data import load_data


DEMO = Path(__file__).resolve().parents[1] / 'data' / 'demo'


@pytest.fixture
def data_dir(tmp_path):
    """Give each validation test its own copy of the synthetic inputs."""
    return Path(shutil.copytree(DEMO, tmp_path / 'inputs'))


def _run_cli(cwd, *args):
    # Removing PYTHONPATH ensures the installed package works outside its repo.
    environment = os.environ.copy()
    environment.pop('PYTHONPATH', None)
    return subprocess.run(
        [sys.executable, '-m', 'recommendation_study', *map(str, args)],
        cwd=cwd, env=environment, capture_output=True, text=True, timeout=30,
    )


def test_installed_cli_exports_reproducible_demo(data_dir, tmp_path):
    before = {path.name: path.read_bytes() for path in data_dir.glob('*.csv')}
    output = tmp_path / 'analysis'
    completed = _run_cli(
        tmp_path, '--data-dir', data_dir, '--output-dir', output,
        '--holding-days', '5',
    )
    assert completed.returncode == 0, completed.stderr
    assert '11 recommendations into 7 positions' in completed.stdout
    assert {path.name for path in output.iterdir()} == {
        'positions.csv', 'portfolios.csv', 'event_panel.csv',
        'event_statistics.csv', 'summary.json',
    }
    assert before == {path.name: path.read_bytes() for path in data_dir.glob('*.csv')}

    def reject_nonstandard_constant(value):
        raise AssertionError(f'Non-standard JSON numeric value: {value}')

    summary = json.loads(
        (output / 'summary.json').read_text(),
        parse_constant=reject_nonstandard_constant,
    )
    expected_counts = {
        'recommendations': 11, 'positions': 7, 'expanded_position_days': 28,
        'candidate_pair_days': 14, 'complete_pair_days': 10,
        'excluded_incomplete_pair_days': 4,
    }
    for field, expected in expected_counts.items():
        assert summary['sample'][field] == expected
    portfolios = pd.read_csv(output / 'portfolios.csv', index_col='date')
    assert list(portfolios) == [
        'buy_market_adjusted', 'sell_market_adjusted', 'paired_buy_minus_sell',
    ]
    for column in portfolios:
        observed = portfolios[column].dropna()
        assert summary['portfolios'][column]['nobs'] == len(observed)
        assert summary['portfolios'][column]['mean'] == pytest.approx(observed.mean())

    event = pd.read_csv(output / 'event_statistics.csv', index_col='event_time')
    # First-day adjusted returns are 0.0049, 0.0079, 0.0089,
    # 0.0009, 0.0019, and -0.0021 for the six buy positions.
    assert event.loc[0, 'positive_count'] == 5
    assert event.loc[0, 'observed_count'] == 6
    assert event.loc[0, 'share_positive'] == pytest.approx(5 / 6)
    positions = pd.read_csv(output / 'positions.csv')
    # Saturday and the following Monday holiday both map to Tuesday.
    weekend = positions.loc[positions['rec_date'].eq('2024-01-13')].iloc[0]
    assert weekend['first_ret_date'] == '2024-01-16'
    assert weekend['last_ret_date'] == '2024-01-18'


@pytest.mark.parametrize('filename', ['recommendations.csv', 'returns.csv'])
def test_duplicate_input_keys_are_rejected(data_dir, filename):
    path = data_dir / filename
    frame = pd.read_csv(path)
    pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_csv(path, index=False)
    with pytest.raises(ValueError, match='duplicate key'):
        load_data(data_dir)


@pytest.mark.parametrize(
    ('filename', 'column', 'value', 'message'),
    [
        ('recommendations.csv', 'signal', 'hold', 'signal must be buy or sell'),
        ('recommendations.csv', 'rec_date', '01/11/2024', 'YYYY-MM-DD'),
        ('recommendations.csv', 'ticker', 'UNKNOWN', 'every recommended ticker'),
        ('returns.csv', 'ret', float('inf'), 'finite numeric'),
    ],
)
def test_invalid_input_values_are_rejected(data_dir, filename, column, value, message):
    path = data_dir / filename
    frame = pd.read_csv(path)
    frame.loc[0, column] = value
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_data(data_dir)


def test_missing_market_factor_date_is_rejected(data_dir):
    path = data_dir / 'factors.csv'
    frame = pd.read_csv(path)
    frame.iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match='every stock-return date'):
        load_data(data_dir)


def test_invalid_signal_cli_error_leaves_no_outputs(data_dir, tmp_path):
    path = data_dir / 'recommendations.csv'
    frame = pd.read_csv(path)
    frame.loc[0, 'signal'] = 'hold'
    frame.to_csv(path, index=False)
    output = tmp_path / 'invalid-output'
    completed = _run_cli(tmp_path, '--data-dir', data_dir, '--output-dir', output)
    assert completed.returncode == 2
    assert 'signal must be buy or sell' in completed.stderr
    assert 'Traceback' not in completed.stderr
    assert not output.exists()


def test_negative_holding_period_cli_error(tmp_path):
    completed = _run_cli(tmp_path, '--holding-days', '-1')
    assert completed.returncode == 2
    assert 'must be non-negative' in completed.stderr
    assert 'Traceback' not in completed.stderr
