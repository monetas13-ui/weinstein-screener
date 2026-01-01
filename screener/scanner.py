"""
Batch Scanner

Scans multiple stocks for Weinstein Stage 4→1 transitions.
"""

import pandas as pd
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from . import config
from .weinstein import detect_stage4_to_stage1_transition
from .data_loader import load_symbol, load_benchmark, get_tickers_from_csv, batch_load
from .fundamentals import load_fundamentals_cache, filter_by_fundamentals


@dataclass
class ScreenResult:
    """Data class holding screening results for a single stock."""
    symbol: str
    is_transitioning: bool
    confidence: float
    current_stage: int
    current_price: float
    wma_30: float
    wma_slope: float
    decline_pct: float
    decline_duration_weeks: int
    peak_price: float
    peak_date: str
    trough_price: float
    trough_date: str
    volume_pattern: str
    base_score: float
    rs_score: float
    stage4_weeks_recent: int

    # NEW: Base quality metrics
    base_quality: float = 0.0
    is_bottoming: bool = False
    volatility_contracting: bool = False
    volume_drying: bool = False
    box_height_pct: float = 0.0
    atr_change_pct: float = 0.0
    up_down_vol_ratio: float = 1.0
    support_level: float = 0.0
    resistance_level: float = 0.0

    # Score breakdown (for UI display)
    contraction_score: float = 0.0
    dryup_score: float = 0.0
    box_score: float = 0.0
    slope_score: float = 0.0
    decline_score: float = 0.0

    # Fundamentals (optional)
    market_cap: Optional[float] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    avg_volume: Optional[float] = None
    short_name: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


def scan_symbol(
    symbol: str,
    stock_data: pd.DataFrame,
    benchmark_data: pd.DataFrame,
    fundamentals: Dict = None
) -> Optional[ScreenResult]:
    """
    Scan a single symbol for Stage 4→1 transition.

    Args:
        symbol: Stock ticker symbol
        stock_data: Stock's OHLCV DataFrame
        benchmark_data: Benchmark's OHLCV DataFrame for RS calculation
        fundamentals: Optional fundamentals dict for this symbol

    Returns:
        ScreenResult if analysis successful, None if error/insufficient data
    """
    try:
        is_transitioning, confidence, metrics = detect_stage4_to_stage1_transition(
            stock_data,
            benchmark_data
        )

        # Format dates as strings
        peak_date = metrics.get('peak_date')
        trough_date = metrics.get('trough_date')
        if hasattr(peak_date, 'strftime'):
            peak_date = peak_date.strftime('%Y-%m-%d')
        if hasattr(trough_date, 'strftime'):
            trough_date = trough_date.strftime('%Y-%m-%d')

        result = ScreenResult(
            symbol=symbol,
            is_transitioning=is_transitioning,
            confidence=confidence,
            current_stage=metrics.get('current_stage', 0),
            current_price=metrics.get('current_price', 0),
            wma_30=metrics.get('wma_30', 0),
            wma_slope=metrics.get('wma_slope', 0),
            decline_pct=metrics.get('decline_pct', 0),
            decline_duration_weeks=metrics.get('decline_duration_weeks', 0),
            peak_price=metrics.get('peak_price', 0),
            peak_date=str(peak_date),
            trough_price=metrics.get('trough_price', 0),
            trough_date=str(trough_date),
            volume_pattern=metrics.get('volume_pattern', 'neutral'),
            base_score=metrics.get('base_score', 0),
            rs_score=metrics.get('rs_score', 0),
            stage4_weeks_recent=metrics.get('stage4_weeks_recent', 0),
            # NEW: Base quality metrics
            base_quality=metrics.get('base_quality', 0),
            is_bottoming=metrics.get('is_bottoming', False),
            volatility_contracting=metrics.get('volatility_contracting', False),
            volume_drying=metrics.get('volume_drying', False),
            box_height_pct=metrics.get('box_height_pct', 0),
            atr_change_pct=metrics.get('atr_change_pct', 0),
            up_down_vol_ratio=metrics.get('up_down_vol_ratio', 1.0),
            support_level=metrics.get('support_level', 0),
            resistance_level=metrics.get('resistance_level', 0),
            # Score breakdown
            contraction_score=metrics.get('score_breakdown', {}).get('contraction_score', 0),
            dryup_score=metrics.get('score_breakdown', {}).get('dryup_score', 0),
            box_score=metrics.get('score_breakdown', {}).get('box_score', 0),
            slope_score=metrics.get('score_breakdown', {}).get('slope_score', 0),
            decline_score=metrics.get('score_breakdown', {}).get('decline_score', 0),
        )

        # Add fundamentals if available
        if fundamentals:
            result.market_cap = fundamentals.get('market_cap')
            result.sector = fundamentals.get('sector')
            result.industry = fundamentals.get('industry')
            result.avg_volume = fundamentals.get('avg_volume')
            result.short_name = fundamentals.get('short_name')

        return result

    except Exception as e:
        print(f"Error scanning {symbol}: {e}")
        return None


def scan_all_tickers(
    tickers_csv: str = 'tickers.csv',
    max_workers: int = 10,
    show_progress: bool = True,
    include_fundamentals: bool = True
) -> List[ScreenResult]:
    """
    Scan all tickers from CSV for Stage 4→1 transitions.

    Args:
        tickers_csv: Path to CSV file with ticker symbols
        max_workers: Number of parallel workers
        show_progress: If True, show progress bar
        include_fundamentals: If True, include fundamental data

    Returns:
        List of ScreenResult objects for all analyzed stocks
    """
    # Load ticker list
    symbols = get_tickers_from_csv(tickers_csv)
    if not symbols:
        print("No symbols found in tickers CSV")
        return []

    print(f"Scanning {len(symbols)} symbols...")

    # Load benchmark data first
    print("Loading benchmark data (SPY)...")
    benchmark_data = load_benchmark()
    if benchmark_data is None:
        print("Warning: Could not load benchmark data, RS calculations will be limited")

    # Load fundamentals cache
    fundamentals_cache = {}
    if include_fundamentals:
        fundamentals_cache = load_fundamentals_cache()
        print(f"Loaded fundamentals for {len(fundamentals_cache)} symbols from cache")

    # Batch load all stock data
    print("Loading stock data...")
    stock_data_dict = batch_load(symbols, max_workers=max_workers, show_progress=show_progress)

    print(f"Successfully loaded data for {len(stock_data_dict)} symbols")

    # Scan each stock
    results = []

    iterator = stock_data_dict.items()
    if show_progress:
        iterator = tqdm(iterator, total=len(stock_data_dict), desc="Scanning")

    for symbol, stock_data in iterator:
        fundamentals = fundamentals_cache.get(symbol, {})
        result = scan_symbol(symbol, stock_data, benchmark_data, fundamentals)
        if result is not None:
            results.append(result)

    return results


def filter_stage4_to_stage1(
    results: List[ScreenResult],
    min_confidence: float = 0
) -> List[ScreenResult]:
    """
    Filter results to only Stage 4→1 transition candidates.

    Args:
        results: List of all scan results
        min_confidence: Minimum confidence score to include

    Returns:
        Filtered list of candidates
    """
    return [
        r for r in results
        if r.is_transitioning and r.confidence >= min_confidence
    ]


def rank_by_confidence(
    results: List[ScreenResult],
    descending: bool = True
) -> List[ScreenResult]:
    """
    Sort results by confidence score.

    Args:
        results: List of scan results
        descending: If True, highest confidence first

    Returns:
        Sorted list
    """
    return sorted(results, key=lambda r: r.confidence, reverse=descending)


def filter_results(
    results: List[ScreenResult],
    min_decline_pct: float = None,
    min_duration_weeks: int = None,
    volume_patterns: List[str] = None,
    min_market_cap: float = None,
    max_market_cap: float = None,
    min_avg_volume: float = None,
    sectors: List[str] = None,
    min_confidence: float = None
) -> List[ScreenResult]:
    """
    Apply multiple filters to scan results.

    Args:
        results: List of scan results
        min_decline_pct: Minimum decline (as negative number, e.g., -50)
        min_duration_weeks: Minimum Stage 4 duration
        volume_patterns: List of acceptable volume patterns
        min_market_cap: Minimum market cap
        max_market_cap: Maximum market cap
        min_avg_volume: Minimum average volume
        sectors: List of sectors to include
        min_confidence: Minimum confidence score

    Returns:
        Filtered list of results
    """
    filtered = results

    if min_decline_pct is not None:
        filtered = [r for r in filtered if r.decline_pct <= min_decline_pct]

    if min_duration_weeks is not None:
        filtered = [r for r in filtered if r.decline_duration_weeks >= min_duration_weeks]

    if volume_patterns is not None:
        filtered = [r for r in filtered if r.volume_pattern in volume_patterns]

    if min_market_cap is not None:
        filtered = [r for r in filtered if r.market_cap is None or r.market_cap >= min_market_cap]

    if max_market_cap is not None:
        filtered = [r for r in filtered if r.market_cap is None or r.market_cap <= max_market_cap]

    if min_avg_volume is not None:
        filtered = [r for r in filtered if r.avg_volume is None or r.avg_volume >= min_avg_volume]

    if sectors is not None and len(sectors) > 0:
        filtered = [r for r in filtered if r.sector in sectors]

    if min_confidence is not None:
        filtered = [r for r in filtered if r.confidence >= min_confidence]

    return filtered


def results_to_dataframe(results: List[ScreenResult]) -> pd.DataFrame:
    """
    Convert list of ScreenResults to a pandas DataFrame.

    Args:
        results: List of ScreenResult objects

    Returns:
        DataFrame with all result fields
    """
    if not results:
        return pd.DataFrame()

    data = [r.to_dict() for r in results]
    df = pd.DataFrame(data)

    # Format columns
    if 'market_cap' in df.columns:
        df['market_cap_fmt'] = df['market_cap'].apply(format_market_cap)

    if 'avg_volume' in df.columns:
        df['avg_volume_fmt'] = df['avg_volume'].apply(format_volume)

    return df


def format_market_cap(value: float) -> str:
    """Format market cap as human-readable string."""
    if value is None or pd.isna(value):
        return "N/A"
    if value >= 1e12:
        return f"${value/1e12:.1f}T"
    if value >= 1e9:
        return f"${value/1e9:.1f}B"
    if value >= 1e6:
        return f"${value/1e6:.1f}M"
    return f"${value:,.0f}"


def format_volume(value: float) -> str:
    """Format volume as human-readable string."""
    if value is None or pd.isna(value):
        return "N/A"
    if value >= 1e6:
        return f"{value/1e6:.1f}M"
    if value >= 1e3:
        return f"{value/1e3:.1f}K"
    return f"{value:,.0f}"


def export_results_csv(
    results: List[ScreenResult],
    output_path: str = 'screening_results.csv'
) -> str:
    """
    Export results to CSV file.

    Args:
        results: List of ScreenResult objects
        output_path: Output file path

    Returns:
        Path to created file
    """
    df = results_to_dataframe(results)
    df.to_csv(output_path, index=False)
    print(f"Exported {len(results)} results to {output_path}")
    return output_path


# CLI interface
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Weinstein Stage 4→1 Scanner")
    parser.add_argument("--tickers", default="tickers.csv", help="Path to tickers CSV")
    parser.add_argument("--output", default="screening_results.csv", help="Output CSV path")
    parser.add_argument("--min-confidence", type=float, default=50, help="Minimum confidence score")
    parser.add_argument("--min-decline", type=float, default=-50, help="Minimum decline %")
    parser.add_argument("--workers", type=int, default=10, help="Parallel workers")

    args = parser.parse_args()

    print("=" * 60)
    print("Weinstein Stage 4→1 Scanner")
    print("=" * 60)

    # Run scan
    results = scan_all_tickers(
        tickers_csv=args.tickers,
        max_workers=args.workers
    )

    # Filter to candidates
    candidates = filter_stage4_to_stage1(results, min_confidence=args.min_confidence)
    candidates = filter_results(candidates, min_decline_pct=args.min_decline)
    candidates = rank_by_confidence(candidates)

    print(f"\nFound {len(candidates)} Stage 4→1 candidates")

    if candidates:
        # Display top results
        print("\nTop candidates:")
        print("-" * 60)
        for r in candidates[:10]:
            print(f"{r.symbol:6s} | Conf: {r.confidence:5.1f}% | Decline: {r.decline_pct:6.1f}% | "
                  f"Duration: {r.decline_duration_weeks:3d}w | Vol: {r.volume_pattern:12s}")

        # Export to CSV
        export_results_csv(candidates, args.output)
