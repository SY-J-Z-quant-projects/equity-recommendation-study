"""Command-line interface for the recommendation event study."""

import argparse
from pathlib import Path

import pandas as pd

from .data import load_data
from .pipeline import run_study, write_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Analyze recommendation event returns from CSV inputs.')
    parser.add_argument('--data-dir', type=Path, default=Path('data/demo'),
                        help='Input directory containing four CSV files (default: data/demo)')
    parser.add_argument('--output-dir', type=Path, default=Path('results/demo'),
                        help='Output directory (default: results/demo)')
    parser.add_argument('--holding-days', type=int, default=5,
                        help='Holding window in calendar days (default: 5)')
    args = parser.parse_args(argv)
    if args.holding_days < 0:
        parser.error('--holding-days must be non-negative')
    try:
        data = load_data(args.data_dir)
        result = run_study(data, args.holding_days)
        write_results(result, args.output_dir)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.error(str(exc))
    counts = result.summary['sample']
    print(f"Analyzed {counts['recommendations']} recommendations into {counts['positions']} positions")
    print(f"Expanded position-days: {counts['expanded_position_days']}")
    print(f"Complete pair-days: {counts['complete_pair_days']} / {counts['candidate_pair_days']}")
    print(f"Outputs: {args.output_dir}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
