"""
Historical Pattern Backtester

Scans historical data to find past Stage 4→1 transitions and tracks
whether they subsequently broke out into Stage 2.

This helps:
1. Validate the screening methodology
2. Show users real examples of the pattern
3. Calculate historical win rates
"""

import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

from .weinstein import (
    resample_to_weekly,
    calculate_30wma,
    calculate_wma_slope,
    detect_stage,
    is_true_bottoming_pattern,
    get_decline_metrics,
    calculate_volume_pattern,
)
from . import config


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DataFrame index is timezone-naive for consistent comparisons."""
    if df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_localize(None)
    return df


def _to_naive_timestamp(dt) -> pd.Timestamp:
    """Convert any datetime-like to timezone-naive pandas Timestamp."""
    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts


@dataclass
class HistoricalPattern:
    """A historical Stage 4→1 pattern with outcome tracking."""
    symbol: str

    # Pattern detection point
    pattern_date: str
    pattern_price: float
    base_quality: float
    decline_pct: float
    box_height_pct: float
    volatility_contracting: bool
    volume_drying: bool

    # Outcome tracking
    outcome: str  # 'breakout', 'failed', 'still_basing', 'unknown'
    breakout_date: Optional[str] = None
    breakout_price: Optional[float] = None
    max_gain_pct: Optional[float] = None
    max_loss_pct: Optional[float] = None
    weeks_to_breakout: Optional[int] = None

    # Current status (if still holding)
    current_price: Optional[float] = None
    current_gain_pct: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


def find_historical_stage1_periods(
    df: pd.DataFrame,
    min_stage1_weeks: int = 4
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Find all periods where a stock was in Stage 1.

    Args:
        df: Daily OHLCV DataFrame
        min_stage1_weeks: Minimum consecutive weeks in Stage 1

    Returns:
        List of (start_date, end_date) tuples for Stage 1 periods (timezone-naive)
    """
    weekly = resample_to_weekly(df)
    weekly = _normalize_index(weekly)

    if len(weekly) < config.WMA_PERIOD + 10:
        return []

    wma = calculate_30wma(weekly)
    slope = calculate_wma_slope(wma)
    stages = detect_stage(weekly, wma, slope)

    # Normalize stages index
    if hasattr(stages, 'index') and stages.index.tz is not None:
        stages.index = stages.index.tz_localize(None)

    # Find consecutive Stage 1 periods
    periods = []
    in_stage1 = False
    start_date = None
    consecutive_weeks = 0

    for date, stage in stages.items():
        # Normalize date
        date = _to_naive_timestamp(date)

        if stage == 1:
            if not in_stage1:
                start_date = date
                in_stage1 = True
                consecutive_weeks = 1
            else:
                consecutive_weeks += 1
        else:
            if in_stage1 and consecutive_weeks >= min_stage1_weeks:
                periods.append((start_date, date))
            in_stage1 = False
            consecutive_weeks = 0

    # Handle case where still in Stage 1 at end
    if in_stage1 and consecutive_weeks >= min_stage1_weeks:
        last_date = _to_naive_timestamp(stages.index[-1])
        periods.append((start_date, last_date))

    return periods


def check_breakout_outcome(
    df: pd.DataFrame,
    pattern_date,
    lookforward_weeks: int = 26
) -> Dict:
    """
    Check what happened after a Stage 1 pattern was identified.

    Args:
        df: Daily OHLCV DataFrame
        pattern_date: Date when pattern was identified
        lookforward_weeks: How many weeks to track outcome

    Returns:
        Dict with outcome details
    """
    # Normalize pattern_date
    pattern_date = _to_naive_timestamp(pattern_date)

    weekly = resample_to_weekly(df)
    weekly = _normalize_index(weekly)

    # Get data after pattern date
    future_data = weekly[weekly.index > pattern_date]

    if len(future_data) < 4:
        return {
            'outcome': 'unknown',
            'reason': 'Insufficient future data'
        }

    # Calculate stages for future period
    # Need to include some history for WMA calculation
    analysis_start = pattern_date - pd.Timedelta(weeks=config.WMA_PERIOD + 10)
    analysis_data = weekly[weekly.index >= analysis_start]

    if len(analysis_data) < config.WMA_PERIOD + 10:
        return {
            'outcome': 'unknown',
            'reason': 'Insufficient historical data for analysis'
        }

    wma = calculate_30wma(analysis_data)
    slope = calculate_wma_slope(wma)
    stages = detect_stage(analysis_data, wma, slope)

    # Normalize stages index
    if hasattr(stages, 'index') and stages.index.tz is not None:
        stages.index = stages.index.tz_localize(None)

    # Get pattern price
    close = weekly['close'] if 'close' in weekly.columns else weekly['Close']
    pattern_idx = weekly.index.get_indexer([pattern_date], method='nearest')[0]
    pattern_price = close.iloc[pattern_idx]

    # Track what happened
    future_stages = stages[stages.index > pattern_date].head(lookforward_weeks)
    future_close = close[close.index > pattern_date].head(lookforward_weeks)

    if len(future_close) == 0:
        return {
            'outcome': 'unknown',
            'reason': 'No future price data'
        }

    # Calculate max gain/loss
    max_price = future_close.max()
    min_price = future_close.min()
    max_gain_pct = (max_price - pattern_price) / pattern_price * 100
    max_loss_pct = (min_price - pattern_price) / pattern_price * 100

    # Check for Stage 2 breakout
    stage2_entries = future_stages[future_stages == 2]

    if len(stage2_entries) > 0:
        breakout_date = _to_naive_timestamp(stage2_entries.index[0])
        breakout_idx = weekly.index.get_indexer([breakout_date], method='nearest')[0]
        breakout_price = close.iloc[breakout_idx]
        weeks_to_breakout = (breakout_date - pattern_date).days // 7

        return {
            'outcome': 'breakout',
            'breakout_date': breakout_date.strftime('%Y-%m-%d'),
            'breakout_price': float(breakout_price),
            'weeks_to_breakout': int(weeks_to_breakout),
            'max_gain_pct': float(max_gain_pct),
            'max_loss_pct': float(max_loss_pct),
        }

    # Check if still in Stage 1 (basing)
    recent_stage = future_stages.iloc[-1] if len(future_stages) > 0 else 0
    if recent_stage == 1:
        current_price = future_close.iloc[-1]
        current_gain_pct = (current_price - pattern_price) / pattern_price * 100

        return {
            'outcome': 'still_basing',
            'current_price': float(current_price),
            'current_gain_pct': float(current_gain_pct),
            'max_gain_pct': float(max_gain_pct),
            'max_loss_pct': float(max_loss_pct),
        }

    # Check if went back to Stage 4 (failed)
    stage4_entries = future_stages[future_stages == 4]
    if len(stage4_entries) > 0:
        return {
            'outcome': 'failed',
            'reason': 'Returned to Stage 4 decline',
            'max_gain_pct': float(max_gain_pct),
            'max_loss_pct': float(max_loss_pct),
        }

    return {
        'outcome': 'unknown',
        'max_gain_pct': float(max_gain_pct),
        'max_loss_pct': float(max_loss_pct),
    }


def scan_historical_patterns(
    df: pd.DataFrame,
    symbol: str,
    min_base_quality: float = 40,
    lookback_years: int = 5
) -> List[HistoricalPattern]:
    """
    Scan a stock's history for all Stage 4→1 patterns.

    Args:
        df: Daily OHLCV DataFrame
        symbol: Stock ticker
        min_base_quality: Minimum base quality to consider
        lookback_years: How far back to scan

    Returns:
        List of HistoricalPattern objects
    """
    patterns = []

    try:
        weekly = resample_to_weekly(df)
        weekly = _normalize_index(weekly)
    except Exception as e:
        logger.debug(f"Failed to resample weekly data for {symbol}: {e}")
        return patterns

    if len(weekly) < config.WMA_PERIOD + 26:
        return patterns

    # Find Stage 1 periods (these are now guaranteed timezone-naive)
    try:
        stage1_periods = find_historical_stage1_periods(df, min_stage1_weeks=4)
    except Exception as e:
        logger.debug(f"Failed to find Stage 1 periods for {symbol}: {e}")
        return patterns

    # Get current time for comparison (timezone-naive)
    now = pd.Timestamp.now()

    for start_date, end_date in stage1_periods:
        try:
            # Dates are already normalized by find_historical_stage1_periods
            start_ts = start_date
            end_ts = end_date

            # Skip very recent patterns (let current scanner handle those)
            if end_ts > now - pd.Timedelta(weeks=8):
                continue

            # Skip patterns older than lookback period
            if start_ts < now - pd.Timedelta(days=lookback_years * 365):
                continue

            # Get data up to pattern start for base quality calculation
            pattern_data = weekly[weekly.index <= start_ts]

            if len(pattern_data) < config.WMA_PERIOD + 16:
                continue

            # Calculate base quality at pattern detection time
            try:
                is_bottoming, base_quality, metrics = is_true_bottoming_pattern(
                    pattern_data, lookback_weeks=16
                )
            except Exception as e:
                logger.debug(f"Failed to check bottoming pattern for {symbol}: {e}")
                continue

            if base_quality < min_base_quality:
                continue

            # Get decline metrics
            try:
                decline_metrics = get_decline_metrics(pattern_data)
            except Exception as e:
                logger.debug(f"Failed to get decline metrics for {symbol}: {e}")
                decline_metrics = {'decline_pct': 0}

            # Check outcome
            try:
                outcome_data = check_breakout_outcome(df, start_ts)
            except Exception as e:
                logger.debug(f"Failed to check breakout outcome for {symbol}: {e}")
                outcome_data = {'outcome': 'unknown'}

            close = weekly['close'] if 'close' in weekly.columns else weekly['Close']
            pattern_idx = weekly.index.get_indexer([start_ts], method='nearest')[0]
            pattern_price = close.iloc[pattern_idx] if pattern_idx < len(close) else 0

            # Get metrics safely
            box_height = metrics.get('box_box_height_pct', metrics.get('box_height_pct', 0))
            vol_contracting = metrics.get('vol_is_contracting', metrics.get('is_contracting', False))
            vol_drying = metrics.get('volume_is_drying', metrics.get('is_drying', False))

            pattern = HistoricalPattern(
                symbol=symbol,
                pattern_date=start_ts.strftime('%Y-%m-%d'),
                pattern_price=float(pattern_price) if pd.notna(pattern_price) else 0.0,
                base_quality=float(base_quality) if pd.notna(base_quality) else 0.0,
                decline_pct=float(decline_metrics.get('decline_pct', 0)),
                box_height_pct=float(box_height) if box_height else 0.0,
                volatility_contracting=bool(vol_contracting),
                volume_drying=bool(vol_drying),
                outcome=outcome_data.get('outcome', 'unknown'),
                breakout_date=outcome_data.get('breakout_date'),
                breakout_price=outcome_data.get('breakout_price'),
                max_gain_pct=outcome_data.get('max_gain_pct'),
                max_loss_pct=outcome_data.get('max_loss_pct'),
                weeks_to_breakout=outcome_data.get('weeks_to_breakout'),
                current_price=outcome_data.get('current_price'),
                current_gain_pct=outcome_data.get('current_gain_pct'),
            )

            patterns.append(pattern)

        except Exception as e:
            # Skip this pattern on any error
            logger.debug(f"Failed to process pattern for {symbol} at {start_date}: {e}")
            continue

    return patterns


def calculate_backtest_stats(patterns: List[HistoricalPattern]) -> Dict:
    """
    Calculate statistics from historical patterns.

    Args:
        patterns: List of HistoricalPattern objects

    Returns:
        Dict with win rate, average gain, etc.
    """
    if not patterns:
        return {
            'total_patterns': 0,
            'win_rate': 0,
            'avg_gain': 0,
            'avg_loss': 0,
        }

    total = len(patterns)
    breakouts = [p for p in patterns if p.outcome == 'breakout']
    failed = [p for p in patterns if p.outcome == 'failed']
    still_basing = [p for p in patterns if p.outcome == 'still_basing']

    win_rate = len(breakouts) / total * 100 if total > 0 else 0

    avg_gain = np.mean([p.max_gain_pct for p in breakouts if p.max_gain_pct]) if breakouts else 0
    avg_loss = np.mean([p.max_loss_pct for p in failed if p.max_loss_pct]) if failed else 0
    avg_weeks_to_breakout = np.mean([p.weeks_to_breakout for p in breakouts if p.weeks_to_breakout]) if breakouts else 0

    return {
        'total_patterns': total,
        'breakouts': len(breakouts),
        'failed': len(failed),
        'still_basing': len(still_basing),
        'unknown': total - len(breakouts) - len(failed) - len(still_basing),
        'win_rate': round(win_rate, 1),
        'avg_gain_pct': round(avg_gain, 1),
        'avg_loss_pct': round(avg_loss, 1),
        'avg_weeks_to_breakout': round(avg_weeks_to_breakout, 1),
    }


def patterns_to_dataframe(patterns: List[HistoricalPattern]) -> pd.DataFrame:
    """Convert list of patterns to DataFrame."""
    if not patterns:
        return pd.DataFrame()

    data = [p.to_dict() for p in patterns]
    df = pd.DataFrame(data)

    # Sort by pattern date descending
    if 'pattern_date' in df.columns:
        df = df.sort_values('pattern_date', ascending=False)

    return df
