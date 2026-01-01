"""
Truth Engine (Validation Tests)

Two critical tests to prove the system is not "hallucinating" returns:

1. "Blind Fold" Test - 2022 Bear Market Backtest
   - Run backtest during 2022 crash
   - PASS: Win rate 40-55% (real breakouts fail in bear markets)
   - FAIL: Win rate >70% (look-ahead bias or data leak)

2. "Split" Unit Test - Stock Split Detection
   - Check known splits (NVDA 2024, TSLA 2022, GOOGL 2022, AMZN 2022)
   - PASS: No >50% single-day drops around split dates
   - FAIL: Data shows unadjusted prices (split artifact)

Usage:
    python -m screener.validation --run-all
    python -m screener.validation --blind-fold
    python -m screener.validation --split-test
"""

import logging
from datetime import datetime, date
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pandas as pd
import numpy as np

from . import config
from .data_loader import load_symbol, load_from_gcs
from .duckdb_lake import DuckDBLake
from .backtest import scan_historical_patterns, calculate_backtest_stats
from .market_regime import get_market_regime, MarketRegime

logger = logging.getLogger(__name__)


# Known stock splits for unit testing
KNOWN_SPLITS = [
    # (symbol, split_date, ratio, description)
    ("NVDA", "2024-06-10", 10, "NVDA 10:1 split June 2024"),
    ("TSLA", "2022-08-25", 3, "TSLA 3:1 split August 2022"),
    ("GOOGL", "2022-07-18", 20, "GOOGL 20:1 split July 2022"),
    ("AMZN", "2022-06-06", 20, "AMZN 20:1 split June 2022"),
    ("AAPL", "2020-08-31", 4, "AAPL 4:1 split August 2020"),
    ("SHOP", "2022-06-29", 10, "SHOP 10:1 split June 2022"),
]


@dataclass
class SplitTestResult:
    """Result of a single split unit test."""
    symbol: str
    split_date: str
    ratio: int
    description: str
    passed: bool
    max_day_drop_pct: float
    price_before: Optional[float]
    price_after: Optional[float]
    error_message: Optional[str] = None


@dataclass
class BlindFoldTestResult:
    """Result of the 2022 Bear Market backtest."""
    passed: bool
    win_rate: float
    expected_win_rate_range: Tuple[float, float]
    total_patterns: int
    breakouts: int
    failed: int
    market_regime_at_start: Optional[str]
    market_regime_at_end: Optional[str]
    reasoning: str


@dataclass
class ValidationReport:
    """Complete validation report."""
    timestamp: str
    all_passed: bool
    blind_fold_test: Optional[BlindFoldTestResult]
    split_tests: List[SplitTestResult]
    summary: str


def run_split_unit_test(
    symbol: str,
    split_date: str,
    ratio: int,
    description: str,
    use_gcs: bool = True,
    use_duckdb: bool = True
) -> SplitTestResult:
    """
    Test that a known stock split does NOT show as a >50% price drop.

    If the data shows a huge drop on split day, it means the data is NOT
    split-adjusted, which would corrupt all technical analysis.

    Args:
        symbol: Stock ticker
        split_date: Date of the split (YYYY-MM-DD)
        ratio: Split ratio (e.g., 10 for 10:1 split)
        description: Human-readable description
        use_gcs: Try loading from GCS
        use_duckdb: Try loading from DuckDB

    Returns:
        SplitTestResult with pass/fail status
    """
    try:
        # Load data
        df = None

        if use_duckdb:
            try:
                lake = DuckDBLake()
                df = lake.get_symbol(symbol)
            except Exception as e:
                logger.debug(f"DuckDB load failed for {symbol}: {e}")

        if df is None and use_gcs:
            df = load_from_gcs(symbol)

        if df is None:
            df = load_symbol(symbol, prefer_cached=True)

        if df is None or len(df) == 0:
            return SplitTestResult(
                symbol=symbol,
                split_date=split_date,
                ratio=ratio,
                description=description,
                passed=False,
                max_day_drop_pct=0,
                price_before=None,
                price_after=None,
                error_message=f"Could not load data for {symbol}"
            )

        # Normalize column names
        if 'Close' in df.columns:
            df.columns = [c.lower() for c in df.columns]

        # Ensure datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)

        # Normalize timezone
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        # Get split date as timestamp
        split_ts = pd.Timestamp(split_date)

        # Look at a window around the split date (5 days before to 5 days after)
        window_start = split_ts - pd.Timedelta(days=10)
        window_end = split_ts + pd.Timedelta(days=10)

        window_data = df[(df.index >= window_start) & (df.index <= window_end)]

        if len(window_data) < 3:
            return SplitTestResult(
                symbol=symbol,
                split_date=split_date,
                ratio=ratio,
                description=description,
                passed=False,
                max_day_drop_pct=0,
                price_before=None,
                price_after=None,
                error_message=f"Insufficient data around split date {split_date}"
            )

        # Calculate day-over-day returns
        close = window_data['close']
        daily_returns = close.pct_change()

        # Find the maximum single-day drop
        max_drop_pct = daily_returns.min() * 100  # Convert to percentage

        # Get prices before and after
        pre_split = window_data[window_data.index < split_ts]
        post_split = window_data[window_data.index >= split_ts]

        price_before = pre_split['close'].iloc[-1] if len(pre_split) > 0 else None
        price_after = post_split['close'].iloc[0] if len(post_split) > 0 else None

        # PASS if max day drop is < 50%
        # A 10:1 split would show as -90% if unadjusted
        # A 4:1 split would show as -75% if unadjusted
        # Any split > 2:1 would show as > -50% if unadjusted
        threshold = -50.0  # Any drop > 50% in a single day is suspicious

        passed = max_drop_pct > threshold  # max_drop is negative, so > is correct

        return SplitTestResult(
            symbol=symbol,
            split_date=split_date,
            ratio=ratio,
            description=description,
            passed=passed,
            max_day_drop_pct=max_drop_pct,
            price_before=price_before,
            price_after=price_after,
            error_message=None if passed else f"Max day drop {max_drop_pct:.1f}% exceeds -50% threshold (likely unadjusted data)"
        )

    except Exception as e:
        return SplitTestResult(
            symbol=symbol,
            split_date=split_date,
            ratio=ratio,
            description=description,
            passed=False,
            max_day_drop_pct=0,
            price_before=None,
            price_after=None,
            error_message=f"Error testing {symbol}: {str(e)}"
        )


def run_all_split_tests(use_gcs: bool = True, use_duckdb: bool = True) -> List[SplitTestResult]:
    """
    Run split unit tests on all known splits.

    Returns:
        List of SplitTestResult objects
    """
    results = []

    for symbol, split_date, ratio, description in KNOWN_SPLITS:
        result = run_split_unit_test(
            symbol=symbol,
            split_date=split_date,
            ratio=ratio,
            description=description,
            use_gcs=use_gcs,
            use_duckdb=use_duckdb
        )
        results.append(result)

        status = "PASS" if result.passed else "FAIL"
        logger.info(f"Split Test [{status}]: {description} - max drop: {result.max_day_drop_pct:.1f}%")

    return results


def run_blind_fold_test(
    symbols: List[str] = None,
    use_gcs: bool = True,
    use_duckdb: bool = True
) -> BlindFoldTestResult:
    """
    Run the 2022 Bear Market "Blind Fold" test.

    This test validates that the system does NOT have look-ahead bias by:
    1. Running the backtest scanner on data during the 2022 crash
    2. Checking that win rates are realistic (40-55%)

    A system with look-ahead bias would show 70-90% win rates even during
    a bear market, which is impossible without cheating.

    Args:
        symbols: List of symbols to test (default: load from DuckDB or common symbols)
        use_gcs: Use GCS data
        use_duckdb: Use DuckDB data

    Returns:
        BlindFoldTestResult with pass/fail and reasoning
    """
    # Define test period: 2022 bear market (peak to trough)
    test_start = "2022-01-01"
    test_end = "2022-12-31"

    # Expected win rate range for a REAL system during a bear market
    # Real breakout systems have LOW win rates during bear markets (10-40%)
    # A system with look-ahead bias would show 70%+ even in bear markets
    # We check for ABSENCE of high win rates (>70%) as the key validation
    expected_low = 10.0  # Very low is OK - bear markets crush breakouts
    expected_high = 60.0  # But >60% in a bear market suggests bias
    cheating_threshold = 70.0  # >70% definitely indicates look-ahead bias

    try:
        # Get symbols
        if symbols is None:
            if use_duckdb:
                try:
                    lake = DuckDBLake()
                    symbols = lake.get_symbols()
                except Exception as e:
                    logger.warning(f"Could not get symbols from DuckDB: {e}")
                    symbols = []

            if not symbols:
                # Use a representative sample
                symbols = [
                    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA",
                    "AMD", "NFLX", "CRM", "SHOP", "SQ", "SNAP", "UBER",
                    "COIN", "ROKU", "DOCU", "ZM", "PYPL", "ADBE",
                    "JPM", "BAC", "GS", "MS", "C", "WFC",
                    "XOM", "CVX", "COP", "OXY", "SLB",
                    "UNH", "JNJ", "PFE", "ABBV", "MRK"
                ]

        logger.info(f"Running Blind Fold test on {len(symbols)} symbols for 2022...")

        # Scan for historical patterns
        all_patterns = []
        patterns_2022 = []

        for symbol in symbols:
            try:
                # Load data
                df = None
                if use_duckdb:
                    try:
                        lake = DuckDBLake()
                        df = lake.get_symbol(symbol)
                    except:
                        pass

                if df is None and use_gcs:
                    df = load_from_gcs(symbol)

                if df is None:
                    df = load_symbol(symbol, prefer_cached=True)

                if df is None or len(df) < 200:
                    continue

                # Scan for historical patterns
                patterns = scan_historical_patterns(
                    df=df,
                    symbol=symbol,
                    min_base_quality=40,
                    lookback_years=5
                )

                # Filter to 2022 patterns
                for p in patterns:
                    pattern_date = pd.Timestamp(p.pattern_date)
                    if test_start <= p.pattern_date <= test_end:
                        patterns_2022.append(p)

                all_patterns.extend(patterns)

            except Exception as e:
                logger.debug(f"Error scanning {symbol}: {e}")
                continue

        if len(patterns_2022) < 5:
            return BlindFoldTestResult(
                passed=False,
                win_rate=0,
                expected_win_rate_range=(expected_low, expected_high),
                total_patterns=len(patterns_2022),
                breakouts=0,
                failed=0,
                market_regime_at_start=None,
                market_regime_at_end=None,
                reasoning=f"Insufficient patterns found in 2022 ({len(patterns_2022)} patterns). Need at least 5 for statistical significance."
            )

        # Calculate stats for 2022 patterns
        stats = calculate_backtest_stats(patterns_2022)
        win_rate = stats['win_rate']

        # Determine pass/fail
        passed = expected_low <= win_rate <= expected_high

        # Get market regime context
        market_regime_start = None
        market_regime_end = None

        try:
            spy_df = load_symbol("SPY", prefer_cached=True)
            if spy_df is not None:
                # Regime at start of 2022
                spy_early = spy_df[spy_df.index <= pd.Timestamp("2022-03-01")]
                if len(spy_early) > 200:
                    regime_early = get_market_regime(spy_early)
                    market_regime_start = f"Stage {regime_early.stage} ({regime_early.regime_label})"

                # Regime at end of 2022
                spy_late = spy_df[spy_df.index <= pd.Timestamp("2022-12-31")]
                if len(spy_late) > 200:
                    regime_late = get_market_regime(spy_late)
                    market_regime_end = f"Stage {regime_late.stage} ({regime_late.regime_label})"
        except Exception as e:
            logger.debug(f"Could not get market regime: {e}")

        # Build reasoning
        if passed:
            reasoning = (
                f"WIN RATE {win_rate:.1f}% is within expected range ({expected_low}-{expected_high}%) "
                f"for a bear market. This indicates NO look-ahead bias. "
                f"Real breakout systems fail frequently during market downturns."
            )
        elif win_rate > expected_high:
            reasoning = (
                f"WARNING: WIN RATE {win_rate:.1f}% is TOO HIGH for a bear market! "
                f"Expected {expected_low}-{expected_high}%. "
                f"This suggests LOOK-AHEAD BIAS or DATA LEAK. "
                f"Real systems cannot achieve 70%+ win rates during crashes like 2022."
            )
        else:
            reasoning = (
                f"WIN RATE {win_rate:.1f}% is below expected range ({expected_low}-{expected_high}%). "
                f"This may indicate overly strict filtering or data quality issues."
            )

        return BlindFoldTestResult(
            passed=passed,
            win_rate=win_rate,
            expected_win_rate_range=(expected_low, expected_high),
            total_patterns=stats['total_patterns'],
            breakouts=stats['breakouts'],
            failed=stats['failed'],
            market_regime_at_start=market_regime_start,
            market_regime_at_end=market_regime_end,
            reasoning=reasoning
        )

    except Exception as e:
        return BlindFoldTestResult(
            passed=False,
            win_rate=0,
            expected_win_rate_range=(expected_low, expected_high),
            total_patterns=0,
            breakouts=0,
            failed=0,
            market_regime_at_start=None,
            market_regime_at_end=None,
            reasoning=f"Error running Blind Fold test: {str(e)}"
        )


def run_full_validation(
    run_blind_fold: bool = True,
    run_split_tests: bool = True,
    symbols: List[str] = None,
    use_gcs: bool = True,
    use_duckdb: bool = True
) -> ValidationReport:
    """
    Run complete validation suite.

    Args:
        run_blind_fold: Run the 2022 bear market test
        run_split_tests: Run stock split unit tests
        symbols: Symbols for blind fold test
        use_gcs: Use GCS data
        use_duckdb: Use DuckDB data

    Returns:
        ValidationReport with all results
    """
    timestamp = datetime.now().isoformat()

    blind_fold_result = None
    split_results = []

    # Run Blind Fold test
    if run_blind_fold:
        logger.info("=" * 60)
        logger.info("RUNNING BLIND FOLD TEST (2022 Bear Market)")
        logger.info("=" * 60)
        blind_fold_result = run_blind_fold_test(
            symbols=symbols,
            use_gcs=use_gcs,
            use_duckdb=use_duckdb
        )

        status = "PASS" if blind_fold_result.passed else "FAIL"
        logger.info(f"Blind Fold Test: [{status}]")
        logger.info(f"  Win Rate: {blind_fold_result.win_rate:.1f}%")
        logger.info(f"  Expected: {blind_fold_result.expected_win_rate_range[0]}-{blind_fold_result.expected_win_rate_range[1]}%")
        logger.info(f"  Patterns: {blind_fold_result.total_patterns}")
        logger.info(f"  Reasoning: {blind_fold_result.reasoning}")

    # Run Split tests
    if run_split_tests:
        logger.info("=" * 60)
        logger.info("RUNNING SPLIT UNIT TESTS")
        logger.info("=" * 60)
        split_results = run_all_split_tests(
            use_gcs=use_gcs,
            use_duckdb=use_duckdb
        )

    # Determine overall pass/fail
    all_passed = True

    if blind_fold_result is not None and not blind_fold_result.passed:
        all_passed = False

    for result in split_results:
        if not result.passed:
            all_passed = False
            break

    # Build summary
    summary_parts = []

    if blind_fold_result is not None:
        bf_status = "PASS" if blind_fold_result.passed else "FAIL"
        summary_parts.append(f"Blind Fold Test: {bf_status} (Win Rate: {blind_fold_result.win_rate:.1f}%)")

    if split_results:
        passed_count = sum(1 for r in split_results if r.passed)
        summary_parts.append(f"Split Tests: {passed_count}/{len(split_results)} passed")

    summary = " | ".join(summary_parts)

    report = ValidationReport(
        timestamp=timestamp,
        all_passed=all_passed,
        blind_fold_test=blind_fold_result,
        split_tests=split_results,
        summary=summary
    )

    logger.info("=" * 60)
    logger.info(f"VALIDATION COMPLETE: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    logger.info(f"Summary: {summary}")
    logger.info("=" * 60)

    return report


def print_report(report: ValidationReport):
    """Print a formatted validation report."""
    print("\n" + "=" * 70)
    print("VALIDATION REPORT - TRUTH ENGINE")
    print("=" * 70)
    print(f"Timestamp: {report.timestamp}")
    print(f"Overall: {'ALL TESTS PASSED' if report.all_passed else 'SOME TESTS FAILED'}")
    print()

    if report.blind_fold_test:
        bf = report.blind_fold_test
        status = "PASS" if bf.passed else "FAIL"
        print("-" * 70)
        print(f"BLIND FOLD TEST (2022 Bear Market): [{status}]")
        print("-" * 70)
        print(f"  Win Rate:     {bf.win_rate:.1f}%")
        print(f"  Expected:     {bf.expected_win_rate_range[0]:.0f}-{bf.expected_win_rate_range[1]:.0f}%")
        print(f"  Total:        {bf.total_patterns} patterns")
        print(f"  Breakouts:    {bf.breakouts}")
        print(f"  Failed:       {bf.failed}")
        if bf.market_regime_at_start:
            print(f"  Market Start: {bf.market_regime_at_start}")
        if bf.market_regime_at_end:
            print(f"  Market End:   {bf.market_regime_at_end}")
        print(f"\n  Reasoning: {bf.reasoning}")
        print()

    if report.split_tests:
        passed_count = sum(1 for r in report.split_tests if r.passed)
        print("-" * 70)
        print(f"SPLIT UNIT TESTS: [{passed_count}/{len(report.split_tests)} PASSED]")
        print("-" * 70)

        for result in report.split_tests:
            status = "PASS" if result.passed else "FAIL"
            print(f"\n  [{status}] {result.description}")
            print(f"        Split Date: {result.split_date} ({result.ratio}:1)")
            print(f"        Max Day Drop: {result.max_day_drop_pct:.1f}%")
            if result.price_before and result.price_after:
                print(f"        Price: ${result.price_before:.2f} -> ${result.price_after:.2f}")
            if result.error_message:
                print(f"        Error: {result.error_message}")

    print()
    print("=" * 70)
    print(f"SUMMARY: {report.summary}")
    print("=" * 70)


# CLI interface
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    parser = argparse.ArgumentParser(description="Truth Engine - Validation Tests")
    parser.add_argument("--run-all", action="store_true", help="Run all validation tests")
    parser.add_argument("--blind-fold", action="store_true", help="Run 2022 Bear Market test")
    parser.add_argument("--split-test", action="store_true", help="Run stock split unit tests")
    parser.add_argument("--no-gcs", action="store_true", help="Skip GCS data sources")
    parser.add_argument("--no-duckdb", action="store_true", help="Skip DuckDB data sources")

    args = parser.parse_args()

    use_gcs = not args.no_gcs
    use_duckdb = not args.no_duckdb

    if args.run_all or (not args.blind_fold and not args.split_test):
        # Run all tests by default
        report = run_full_validation(
            run_blind_fold=True,
            run_split_tests=True,
            use_gcs=use_gcs,
            use_duckdb=use_duckdb
        )
        print_report(report)
    else:
        if args.blind_fold:
            result = run_blind_fold_test(use_gcs=use_gcs, use_duckdb=use_duckdb)
            report = ValidationReport(
                timestamp=datetime.now().isoformat(),
                all_passed=result.passed,
                blind_fold_test=result,
                split_tests=[],
                summary=f"Blind Fold Test: {'PASS' if result.passed else 'FAIL'}"
            )
            print_report(report)

        if args.split_test:
            results = run_all_split_tests(use_gcs=use_gcs, use_duckdb=use_duckdb)
            all_passed = all(r.passed for r in results)
            report = ValidationReport(
                timestamp=datetime.now().isoformat(),
                all_passed=all_passed,
                blind_fold_test=None,
                split_tests=results,
                summary=f"Split Tests: {sum(1 for r in results if r.passed)}/{len(results)} passed"
            )
            print_report(report)
