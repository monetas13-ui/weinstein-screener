"""
Market Regime Filter for Weinstein Screener

PROBLEM: Issuing buy signals during bear markets (e.g., March 2020) is damaging:
- "Everything looks cheap" during market crashes
- Most stocks fail to complete Stage 4→1 transitions during downturns
- Buying into falling knives destroys capital

SOLUTION: Circuit breaker that checks SPY's stage before issuing signals.
If SPY is in Stage 3 (distribution) or Stage 4 (decline), either suppress
signals entirely or add a prominent warning.

Usage:
    from screener.market_regime import get_market_regime, is_bullish_regime

    regime = get_market_regime(spy_data)
    if not is_bullish_regime(regime):
        # Either suppress signal or add warning
"""

import logging
from typing import Dict, Optional
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import numpy as np

from . import config
from . import weinstein

logger = logging.getLogger(__name__)


@dataclass
class MarketRegime:
    """Market regime information for circuit breaker logic."""
    symbol: str  # Typically SPY
    stage: int  # Current Weinstein stage (1-4)
    is_bullish: bool  # True if regime is favorable for longs
    is_bearish: bool  # True if circuit breaker should activate
    wma_distance_pct: float  # % distance from 30-week WMA
    wma_slope: float  # Current WMA slope
    recent_decline_pct: float  # Decline from recent high
    regime_label: str  # Human-readable label
    warning_message: Optional[str]  # Warning to display if bearish
    as_of_date: datetime  # Date of analysis


def get_market_regime(
    benchmark_df: pd.DataFrame,
    symbol: str = None
) -> MarketRegime:
    """
    Analyze the market (SPY) to determine current regime.

    Args:
        benchmark_df: Daily OHLCV DataFrame for benchmark (SPY)
        symbol: Symbol name (default: config.BENCHMARK_SYMBOL)

    Returns:
        MarketRegime dataclass with regime information
    """
    if symbol is None:
        symbol = config.BENCHMARK_SYMBOL

    # Convert to weekly
    weekly = weinstein.resample_to_weekly(benchmark_df)

    if len(weekly) < 40:
        logger.warning(f"Insufficient data for regime analysis: {len(weekly)} weeks")
        return MarketRegime(
            symbol=symbol,
            stage=0,
            is_bullish=True,  # Default to bullish if no data
            is_bearish=False,
            wma_distance_pct=0,
            wma_slope=0,
            recent_decline_pct=0,
            regime_label="unknown",
            warning_message=None,
            as_of_date=datetime.now()
        )

    # Calculate indicators
    wma = weinstein.calculate_30wma(weekly)
    slope = weinstein.calculate_wma_slope(wma)
    stages = weinstein.detect_stage(weekly, wma, slope)

    # Get current values
    current_stage = int(stages.iloc[-1]) if not stages.empty else 0
    current_price = weekly['close'].iloc[-1]
    current_wma = wma.iloc[-1]
    current_slope = slope.iloc[-1] if not slope.empty else 0

    # Calculate WMA distance
    wma_distance_pct = ((current_price - current_wma) / current_wma) * 100 if current_wma else 0

    # Calculate recent decline from high
    lookback_weeks = config.REGIME_LOOKBACK_WEEKS
    recent_high = weekly['high'].tail(lookback_weeks).max()
    recent_decline_pct = ((current_price - recent_high) / recent_high) * 100 if recent_high else 0

    # Determine regime
    bearish_stages = config.REGIME_BEARISH_STAGES
    is_bearish_stage = current_stage in bearish_stages
    is_below_wma_threshold = wma_distance_pct < config.REGIME_MIN_WMA_DISTANCE_PCT

    is_bearish = is_bearish_stage or is_below_wma_threshold
    is_bullish = not is_bearish

    # Generate label and warning
    if current_stage == 1:
        regime_label = "accumulation"
    elif current_stage == 2:
        regime_label = "advancing"
    elif current_stage == 3:
        regime_label = "distribution"
    elif current_stage == 4:
        regime_label = "declining"
    else:
        regime_label = "unknown"

    warning_message = None
    if is_bearish:
        warnings = []
        if is_bearish_stage:
            warnings.append(f"{symbol} is in Stage {current_stage} ({regime_label})")
        if is_below_wma_threshold:
            warnings.append(f"{symbol} is {wma_distance_pct:.1f}% below 30-WMA")
        if recent_decline_pct < -10:
            warnings.append(f"{symbol} down {abs(recent_decline_pct):.1f}% from recent high")

        warning_message = "BEAR MARKET WARNING: " + "; ".join(warnings)

    return MarketRegime(
        symbol=symbol,
        stage=current_stage,
        is_bullish=is_bullish,
        is_bearish=is_bearish,
        wma_distance_pct=wma_distance_pct,
        wma_slope=current_slope,
        recent_decline_pct=recent_decline_pct,
        regime_label=regime_label,
        warning_message=warning_message,
        as_of_date=weekly.index[-1].to_pydatetime() if hasattr(weekly.index[-1], 'to_pydatetime') else datetime.now()
    )


def is_bullish_regime(regime: MarketRegime) -> bool:
    """Check if regime is favorable for long positions."""
    return regime.is_bullish


def is_bearish_regime(regime: MarketRegime) -> bool:
    """Check if regime triggers circuit breaker."""
    return regime.is_bearish


def should_suppress_signals(regime: MarketRegime) -> bool:
    """
    Check if signals should be suppressed based on regime.

    Returns True only if:
    - Regime is bearish AND
    - Config says to suppress (REGIME_SUPPRESS_ON_BEARISH=True)
    """
    if not config.ENABLE_MARKET_REGIME_FILTER:
        return False

    return regime.is_bearish and config.REGIME_SUPPRESS_ON_BEARISH


def get_regime_warning(regime: MarketRegime) -> Optional[str]:
    """Get warning message if regime is bearish."""
    if not config.ENABLE_MARKET_REGIME_FILTER:
        return None

    if regime.is_bearish:
        return regime.warning_message

    return None


def apply_regime_filter(
    scan_results: list,
    regime: MarketRegime
) -> tuple:
    """
    Apply market regime filter to scan results.

    Args:
        scan_results: List of scan result dicts or ScreenResult objects
        regime: Current market regime

    Returns:
        Tuple of (filtered_results, warning_message)

    If suppress mode: removes all results during bearish regime
    If warn mode: returns all results with warning message
    """
    if not config.ENABLE_MARKET_REGIME_FILTER:
        return scan_results, None

    warning = get_regime_warning(regime)

    if should_suppress_signals(regime):
        logger.warning(f"Suppressing {len(scan_results)} signals due to bearish regime")
        return [], warning

    return scan_results, warning


def get_regime_summary(regime: MarketRegime) -> Dict:
    """
    Get a summary dict of regime for API/dashboard use.

    Returns:
        Dict with regime information suitable for JSON serialization
    """
    return {
        'symbol': regime.symbol,
        'stage': regime.stage,
        'stage_label': regime.regime_label,
        'is_bullish': regime.is_bullish,
        'is_bearish': regime.is_bearish,
        'wma_distance_pct': round(regime.wma_distance_pct, 2),
        'wma_slope': round(regime.wma_slope, 4) if regime.wma_slope else 0,
        'recent_decline_pct': round(regime.recent_decline_pct, 2),
        'warning': regime.warning_message,
        'as_of_date': regime.as_of_date.isoformat() if regime.as_of_date else None,
        'circuit_breaker_active': should_suppress_signals(regime),
        'filter_enabled': config.ENABLE_MARKET_REGIME_FILTER
    }
