"""Regression checks for CSV identity and safe result replacement."""

from dataclasses import replace
from pathlib import Path
import json
import shutil

import pandas as pd
import pytest

from recommendation_study.data import load_data
from recommendation_study.pipeline import run_study, write_results


DEMO = Path(__file__).resolve().parents[1] / 'data' / 'demo'


@pytest.fixture
def inputs(tmp_path):
    return Path(shutil.copytree(DEMO, tmp_path / 'inputs'))


@pytest.fixture
def result():
    return run_study(load_data(DEMO))


@pytest.mark.parametrize('ticker', ['0001', '00123', 'NA', 'NULL'])
def test_text_ticker_identity_selects_the_correct_stock(tmp_path, ticker):
    pd.DataFrame({
        'influencer_id': [1], 'rec_date': ['2024-01-08'],
        'signal': ['buy'], 'ticker': [ticker],
    }).to_csv(tmp_path / 'recommendations.csv', index=False)
    # The numeric-looking ticker must not be coerced to the unrelated '1'.
    pd.DataFrame({
        'date': ['2024-01-08'] * 3,
        'ticker': [ticker, '1', 'ABC'], 'ret': [0.10, -0.20, 0.30],
    }).to_csv(tmp_path / 'returns.csv', index=False)
    pd.DataFrame({'date': ['2024-01-08'], 'Mkt-RF': [0.0], 'RF': [0.0]}).to_csv(
        tmp_path / 'factors.csv', index=False,
    )
    pd.DataFrame({'date': ['2024-01-08']}).to_csv(
        tmp_path / 'trading_dates.csv', index=False,
    )
    data = load_data(tmp_path)
    assert data.recommendations['ticker'].tolist() == [ticker]
    assert ticker in data.stock_returns.columns
    computed = run_study(data, holding_days=0)
    assert computed.portfolios['buy_market_adjusted'].iloc[0] == pytest.approx(0.10)


@pytest.mark.parametrize('column', ['ticker', 'influencer_id'])
def test_blank_identifiers_are_rejected(inputs, column):
    path = inputs / 'recommendations.csv'
    frame = pd.read_csv(path, dtype='string', keep_default_na=False)
    frame.loc[0, column] = '  '
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=column):
        load_data(inputs)


def test_blank_return_is_missing_but_blank_factor_is_invalid(inputs):
    data = load_data(inputs)
    assert pd.isna(data.stock_returns.loc['2024-01-12', 'BBB'])
    path = inputs / 'factors.csv'
    factors = pd.read_csv(path, dtype='string', keep_default_na=False)
    factors.loc[0, 'RF'] = ' '
    factors.to_csv(path, index=False)
    with pytest.raises(ValueError, match='finite numeric'):
        load_data(inputs)


def test_duplicate_column_headers_are_rejected(inputs):
    path = inputs / 'returns.csv'
    rows = path.read_text().splitlines()
    path.write_text(rows[0] + ',ret\n' + '\n'.join(row + ',999' for row in rows[1:]) + '\n')
    with pytest.raises(ValueError, match='duplicate column headers'):
        load_data(inputs)


def test_invalid_output_target_preserves_existing_results(result, tmp_path):
    output = tmp_path / 'results'
    output.mkdir()
    original = b'previous positions\n'
    (output / 'positions.csv').write_bytes(original)
    (output / 'portfolios.csv').mkdir()
    with pytest.raises(ValueError, match='regular file'):
        write_results(result, output)
    assert (output / 'positions.csv').read_bytes() == original
    assert (output / 'portfolios.csv').is_dir()
    assert not (output / 'summary.json').exists()


def test_serialization_failure_preserves_complete_previous_result(result, tmp_path):
    output = tmp_path / 'results'
    write_results(result, output)
    original = {path.name: path.read_bytes() for path in output.iterdir()}
    invalid = replace(result, summary={'nonfinite': float('nan')})
    with pytest.raises(ValueError, match='Out of range float'):
        write_results(invalid, output)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ['results']


def test_symbolic_link_output_cannot_overwrite_another_file(result, tmp_path):
    output = tmp_path / 'results'
    output.mkdir()
    protected = tmp_path / 'protected.csv'
    original = b'data must stay unchanged\n'
    protected.write_bytes(original)
    try:
        (output / 'positions.csv').symlink_to(protected)
    except (OSError, NotImplementedError):
        pytest.skip('Symbolic links are unavailable')
    with pytest.raises(ValueError, match='symbolic link'):
        write_results(result, output)
    assert protected.read_bytes() == original
    assert not (output / 'summary.json').exists()


def test_same_input_output_directory_preserves_input_files(inputs):
    original = {path.name: path.read_bytes() for path in inputs.iterdir()}
    write_results(run_study(load_data(inputs)), inputs)
    assert all((inputs / name).read_bytes() == content for name, content in original.items())
    summary = json.loads((inputs / 'summary.json').read_text())
    assert summary['sample']['positions'] == 7
