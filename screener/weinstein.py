"""
Weinstein Stage Analysis Engine

Implements Stan Weinstein's stage analysis methodology for identifying
stocks transitioning from Stage 4 (decline) to Stage 1 (accumulation).
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
from . import config


def resample_to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert daily OHLCV data to weekly OHLCV.

    Args:
        df: DataFrame with OHLCV columns and DatetimeIndex

    Returns:
        Weekly OHLCV DataFrame
    """
    if df.empty:
        return df

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    # Standardize column names to lowercase
    df.columns = [c.lower() for c in df.columns]

    # Resample to weekly (Friday close)
    weekly = df.resample('W-FRI').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()

    return weekly


def calculate_30wma(df: pd.DataFrame, period: int = None) -> pd.Series:
    """
    Calculate the 30-week Weighted Moving Average.

    The WMA gives more weight to recent prices:
    WMA = (P1*n + P2*(n-1) + ... + Pn*1) / (n + (n-1) + ... + 1)

    Args:
        df: Weekly OHLCV DataFrame
        period: MA period (default: config.WMA_PERIOD)

    Returns:
        Series with WMA values
    """
    if period is None:
        period = config.WMA_PERIOD

    close = df['close'] if 'close' in df.columns else df['Close']

    # Calculate weights: [1, 2, 3, ..., period]
    weights = np.arange(1, period + 1)

    # Calculate WMA using rolling window
    wma = close.rolling(window=period).apply(
        lambda x: np.dot(x, weights) / weights.sum(),
        raw=True
    )

    return wma


def calculate_wma_slope(wma: pd.Series, lookback: int = None) -> pd.Series:
    """
    Calculate the slope of the WMA as a percentage change.

    Slope = (WMA_current - WMA_n_periods_ago) / WMA_n_periods_ago

    Args:
        wma: Series of WMA values
        lookback: Number of periods for slope calculation

    Returns:
        Series with slope values (as decimal, e.g., 0.02 = 2%)
    """
    if lookback is None:
        lookback = config.SLOPE_LOOKBACK

    slope = (wma - wma.shift(lookback)) / wma.shift(lookback)
    return slope


def calculate_normalized_slope(
    wma: pd.Series,
    df: pd.DataFrame,
    lookback: int = None,
    atr_period: int = None
) -> pd.Series:
    """
    Calculate ATR-normalized slope for volatility-adjusted stage detection.

    THE PROBLEM: Fixed slope thresholds (like 0.002) don't work across all stocks:
    - High-beta stocks (biotech, crypto-related) have 3-5% weekly moves normally
    - Low-beta stocks (utilities, staples) move 0.5-1% per week
    - A "flat" slope of 0.2% looks flat for NVDA but wild for JNJ

    THE SOLUTION: Normalize slope by the stock's own volatility (ATR):
    Normalized Slope = Raw Slope / ATR%

    This creates a "Z-Score" where:
    - < 1.0 = slope is within 1 standard deviation of "flat" for this stock
    - > 2.0 = slope is significantly trending for this stock

    Args:
        wma: Series of WMA values
        df: OHLCV DataFrame (for ATR calculation)
        lookback: Periods for slope calculation
        atr_period: ATR period (default from config)

    Returns:
        Series with normalized slope values (Z-scores)
    """
    if lookback is None:
        lookback = config.SLOPE_LOOKBACK
    if atr_period is None:
        atr_period = getattr(config, 'ATR_PERIOD', 14)

    # Calculate raw slope
    raw_slope = (wma - wma.shift(lookback)) / wma.shift(lookback)

    # Calculate ATR
    atr = calculate_atr(df, period=atr_period)

    # Get close price for ATR percentage
    close = df['close'] if 'close' in df.columns else df['Close']

    # ATR as percentage of price (typical weekly volatility)
    atr_pct = atr / close

    # Handle edge cases
    atr_pct = atr_pct.replace(0, np.nan)

    # Normalized slope = raw slope / atr%
    # This gives us a "Z-score" of how much the slope deviates from typical volatility
    normalized = raw_slope / atr_pct

    # Fill NaN with 0 (assume flat if we can't calculate)
    normalized = normalized.fillna(0)

    return normalized


def detect_stage(
    df: pd.DataFrame,
    wma: pd.Series = None,
    slope: pd.Series = None,
    use_normalized_slope: bool = None
) -> pd.Series:
    """
    Detect the Weinstein stage for each period using VECTORIZED operations.

    Stage 1 (Accumulation): Price oscillating around flat WMA
    Stage 2 (Advancing): Price above rising WMA
    Stage 3 (Distribution): Price oscillating around flattening WMA (after advance)
    Stage 4 (Declining): Price below falling WMA

    PERFORMANCE: Vectorized implementation - processes 10,000 rows in milliseconds
    instead of minutes with row-by-row iteration.

    ATR-NORMALIZED SLOPE (when enabled):
    Uses volatility-adjusted slope thresholds to prevent high-beta bias.
    A biotech with 5% weekly volatility and a utility with 1% volatility
    will be evaluated fairly - "flat" means flat relative to their own behavior.

    Args:
        df: Weekly OHLCV DataFrame
        wma: Pre-calculated WMA (optional)
        slope: Pre-calculated slope (optional) - ignored if use_normalized_slope=True
        use_normalized_slope: Override config.USE_ATR_NORMALIZED_SLOPE

    Returns:
        Series with stage labels (1, 2, 3, or 4)
    """
    if wma is None:
        wma = calculate_30wma(df)

    # Determine whether to use ATR-normalized slope
    if use_normalized_slope is None:
        use_normalized_slope = getattr(config, 'USE_ATR_NORMALIZED_SLOPE', False)

    close = df['close'] if 'close' in df.columns else df['Close']
    proximity_threshold = getattr(config, 'WMA_PROXIMITY_THRESHOLD', 0.05)

    # Calculate slope based on mode
    if use_normalized_slope:
        # ATR-normalized slope: "Z-score" approach
        # Threshold is in standard deviations, not raw percentage
        slope = calculate_normalized_slope(wma, df)
        flat_threshold = getattr(config, 'NORMALIZED_SLOPE_FLAT_THRESHOLD', 1.0)
    else:
        # Traditional fixed-threshold approach
        if slope is None:
            slope = calculate_wma_slope(wma)
        flat_threshold = config.SLOPE_FLAT_THRESHOLD

    # Create boolean masks for the entire array (VECTORIZED)
    price_above_wma = close > wma
    slope_rising = slope > flat_threshold
    slope_falling = slope < -flat_threshold
    slope_flat = slope.abs() <= flat_threshold
    has_data = wma.notna() & slope.notna()

    # Calculate proximity to WMA (percentage distance from WMA)
    # This catches "Power Plays" where price is near the WMA regardless of above/below
    wma_distance_pct = ((close - wma) / wma).abs()
    price_near_wma = wma_distance_pct <= proximity_threshold

    # Stage 2: Price clearly above rising WMA (true advancing stage)
    # Requires price above WMA AND slope rising
    is_stage2 = has_data & price_above_wma & slope_rising

    # Stage 4: Price below falling WMA (true declining stage)
    is_stage4 = has_data & ~price_above_wma & slope_falling

    # Stage 3: Price above WMA but slope not rising (distribution)
    # Only if NOT near the WMA with flat slope (that would be Stage 1 continuation)
    is_stage3 = has_data & price_above_wma & ~slope_rising & ~(price_near_wma & slope_flat)

    # Stage 1: Accumulation - use PROXIMITY logic instead of strict above/below
    # Stage 1 = price oscillating NEAR flat WMA (not necessarily below)
    # This catches "Power Plays" where price just moved slightly above flat WMA
    is_stage1 = has_data & price_near_wma & slope_flat & ~slope_rising
    # Also include traditional Stage 1: price below WMA with flat/rising slope
    is_stage1 = is_stage1 | (has_data & ~price_above_wma & ~slope_falling)

    # Apply conditions using np.select (vectorized switch/case)
    conditions = [
        ~has_data,   # No data -> 0
        is_stage2,   # Advancing -> 2
        is_stage4,   # Declining -> 4
        is_stage3,   # Distribution -> 3
        is_stage1,   # Accumulation -> 1
    ]
    choices = [0, 2, 4, 3, 1]

    stages = pd.Series(
        np.select(conditions, choices, default=0),
        index=df.index,
        dtype=int
    )

    # Refine Stage 1 vs Stage 3 for flat slopes based on recent history
    # This requires looking at prior stages, so we do a single pass
    # using rolling window (still vectorized)
    if slope_flat.any():
        flat_mask = has_data & slope_flat

        # Calculate rolling sum of stage 4 occurrences in last 12 periods
        stage4_rolling = (stages == 4).rolling(window=12, min_periods=1).sum()
        stage2_rolling = (stages == 2).rolling(window=12, min_periods=1).sum()

        # Where slope is flat: Stage 1 if more recent Stage 4, else Stage 3
        more_recent_stage4 = stage4_rolling > stage2_rolling

        # Update flat-slope periods
        stages = stages.where(
            ~flat_mask,
            np.where(more_recent_stage4, 1, 3)
        )

    return stages


def get_decline_metrics(df: pd.DataFrame) -> Dict:
    """
    Calculate metrics about the decline from peak.

    Args:
        df: Weekly OHLCV DataFrame

    Returns:
        Dict with peak_price, peak_date, trough_price, trough_date,
        decline_pct, decline_duration_weeks
    """
    close = df['close'] if 'close' in df.columns else df['Close']

    # Find the all-time high
    peak_idx = close.idxmax()
    peak_price = close[peak_idx]

    # Find the low after the peak
    post_peak = close[peak_idx:]
    trough_idx = post_peak.idxmin()
    trough_price = post_peak[trough_idx]

    # Calculate decline percentage
    decline_pct = (trough_price - peak_price) / peak_price * 100

    # Calculate duration in weeks
    decline_duration = (trough_idx - peak_idx).days // 7

    return {
        'peak_price': peak_price,
        'peak_date': peak_idx,
        'trough_price': trough_price,
        'trough_date': trough_idx,
        'decline_pct': decline_pct,
        'decline_duration_weeks': decline_duration
    }


def calculate_volume_pattern(df: pd.DataFrame, lookback_weeks: int = 12) -> str:
    """
    Analyze volume pattern to detect accumulation or distribution.

    Accumulation: Higher volume on up days than down days
    Distribution: Higher volume on down days than up days

    Args:
        df: Weekly OHLCV DataFrame
        lookback_weeks: Period to analyze

    Returns:
        'accumulation', 'distribution', or 'neutral'
    """
    if len(df) < lookback_weeks:
        return 'neutral'

    recent = df.tail(lookback_weeks).copy()
    close = recent['close'] if 'close' in recent.columns else recent['Close']
    volume = recent['volume'] if 'volume' in recent.columns else recent['Volume']

    # Calculate price change
    price_change = close.diff()

    # Separate up and down days
    up_volume = volume[price_change > 0].sum()
    down_volume = volume[price_change < 0].sum()

    if down_volume == 0:
        return 'accumulation'

    ratio = up_volume / down_volume

    if ratio > config.ACCUMULATION_VOLUME_RATIO:
        return 'accumulation'
    elif ratio < (1 / config.ACCUMULATION_VOLUME_RATIO):
        return 'distribution'
    else:
        return 'neutral'


def calculate_relative_strength(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    lookback_weeks: int = None
) -> pd.Series:
    """
    Calculate relative strength vs benchmark (typically S&P 500).

    RS = Stock Price / Benchmark Price (normalized)

    Args:
        df: Stock's weekly OHLCV DataFrame
        benchmark_df: Benchmark's weekly OHLCV DataFrame
        lookback_weeks: Period for RS calculation

    Returns:
        Series with RS values (normalized to start at 100)
    """
    if lookback_weeks is None:
        lookback_weeks = config.RS_LOOKBACK_WEEKS

    stock_close = df['close'] if 'close' in df.columns else df['Close']
    bench_close = benchmark_df['close'] if 'close' in benchmark_df.columns else benchmark_df['Close']

    # Align indices
    aligned = pd.DataFrame({
        'stock': stock_close,
        'bench': bench_close
    }).dropna()

    if len(aligned) < 2:
        return pd.Series(dtype=float)

    # Calculate RS line
    rs = (aligned['stock'] / aligned['bench']) * 100

    # Normalize to 100 at start of lookback period
    if len(rs) >= lookback_weeks:
        start_val = rs.iloc[-lookback_weeks]
        rs = rs / start_val * 100

    return rs


def calculate_rs_momentum(rs: pd.Series, lookback: int = 12) -> float:
    """
    Calculate RS momentum - is RS turning up from lows?

    Args:
        rs: Relative strength series
        lookback: Weeks to evaluate momentum

    Returns:
        RS momentum score (0-1, higher = stronger momentum)
    """
    if len(rs) < lookback:
        return 0.5

    recent_rs = rs.tail(lookback)

    # Find the low in the lookback period
    rs_low_idx = recent_rs.idxmin()
    rs_low = recent_rs[rs_low_idx]
    current_rs = recent_rs.iloc[-1]

    # Calculate how much RS has risen from recent low
    if rs_low > 0:
        rs_change = (current_rs - rs_low) / rs_low
    else:
        rs_change = 0

    # Normalize to 0-1 score
    score = min(max(rs_change * 5 + 0.5, 0), 1)  # 10% rise = 1.0 score

    return score


def calculate_price_base_score(df: pd.DataFrame, lookback_weeks: int = 12) -> float:
    """
    Calculate how tight the price base is forming.

    Tighter base (lower volatility) = higher score

    Args:
        df: Weekly OHLCV DataFrame
        lookback_weeks: Period to analyze

    Returns:
        Base formation score (0-1, higher = tighter base)
    """
    if len(df) < lookback_weeks:
        return 0.5

    recent = df.tail(lookback_weeks)
    high = recent['high'] if 'high' in recent.columns else recent['High']
    low = recent['low'] if 'low' in recent.columns else recent['Low']
    close = recent['close'] if 'close' in recent.columns else recent['Close']

    # Calculate the range as percentage of price
    price_range = (high.max() - low.min()) / close.mean()

    # Lower range = tighter base = higher score
    # Typical Stage 1 base might be 15-30% range
    score = max(0, 1 - (price_range - 0.15) / 0.30)
    score = min(max(score, 0), 1)

    return score


# =============================================================================
# NEW: Advanced Base Detection Methods
# =============================================================================

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Average True Range (ATR).

    Args:
        df: OHLCV DataFrame
        period: ATR period

    Returns:
        ATR series
    """
    high = df['high'] if 'high' in df.columns else df['High']
    low = df['low'] if 'low' in df.columns else df['Low']
    close = df['close'] if 'close' in df.columns else df['Close']

    # True Range = max(H-L, |H-prev_C|, |L-prev_C|)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = abs(high - prev_close)
    tr3 = abs(low - prev_close)

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=period).mean()

    return atr


def calculate_volatility_contraction(df: pd.DataFrame, lookback_weeks: int = 16) -> Dict:
    """
    Detect volatility contraction pattern (VCP-style).

    A true base shows ATR declining over time as price consolidates.

    Args:
        df: Weekly OHLCV DataFrame
        lookback_weeks: Period to analyze

    Returns:
        Dict with volatility metrics and contraction score (0-1)
    """
    if len(df) < lookback_weeks:
        return {'contraction_score': 0.5, 'atr_change_pct': 0, 'is_contracting': False}

    recent = df.tail(lookback_weeks)
    close = recent['close'] if 'close' in recent.columns else recent['Close']

    # Calculate ATR
    atr = calculate_atr(recent, period=min(10, lookback_weeks // 2))

    if atr.isna().all():
        return {'contraction_score': 0.5, 'atr_change_pct': 0, 'is_contracting': False}

    # Compare ATR at start vs end of period
    first_half_atr = atr.iloc[:lookback_weeks//2].mean()
    second_half_atr = atr.iloc[lookback_weeks//2:].mean()

    if first_half_atr == 0:
        return {'contraction_score': 0.5, 'atr_change_pct': 0, 'is_contracting': False}

    atr_change_pct = (second_half_atr - first_half_atr) / first_half_atr * 100

    # Negative change = contraction = good
    is_contracting = atr_change_pct < -10  # At least 10% reduction

    # Score: bigger contraction = higher score
    # -50% change = score 1.0, 0% change = score 0.5, +50% change = score 0
    contraction_score = max(0, min(1, 0.5 - atr_change_pct / 100))

    # Also check for Bollinger Band squeeze
    bb_width = calculate_bollinger_width(recent)
    bb_contracting = bb_width.iloc[-1] < bb_width.iloc[:lookback_weeks//2].mean() if len(bb_width) > 0 else False

    # Boost score if both ATR and BB are contracting
    if bb_contracting and is_contracting:
        contraction_score = min(1, contraction_score + 0.15)

    return {
        'contraction_score': round(contraction_score, 3),
        'atr_change_pct': round(atr_change_pct, 1),
        'is_contracting': is_contracting,
        'bb_contracting': bb_contracting
    }


def calculate_bollinger_width(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.Series:
    """
    Calculate Bollinger Band width (measure of volatility).

    Args:
        df: OHLCV DataFrame
        period: MA period for bands
        std_dev: Standard deviation multiplier

    Returns:
        Series of band width as % of price
    """
    close = df['close'] if 'close' in df.columns else df['Close']

    ma = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()

    upper = ma + (std * std_dev)
    lower = ma - (std * std_dev)

    # Width as percentage of middle band
    width = (upper - lower) / ma * 100

    return width


def calculate_volume_dryup(df: pd.DataFrame, lookback_weeks: int = 12) -> Dict:
    """
    Detect volume dry-up pattern during base formation.

    Classic accumulation shows:
    - Overall volume declining (drying up)
    - Volume spikes on up weeks (accumulation days)
    - Low volume on down weeks

    Args:
        df: Weekly OHLCV DataFrame
        lookback_weeks: Period to analyze

    Returns:
        Dict with volume metrics and dryup score (0-1)
    """
    if len(df) < lookback_weeks + 10:
        return {'dryup_score': 0.5, 'volume_trend': 0, 'up_down_ratio': 1.0}

    recent = df.tail(lookback_weeks)
    prior = df.iloc[-(lookback_weeks + 10):-lookback_weeks]

    close = recent['close'] if 'close' in recent.columns else recent['Close']
    volume = recent['volume'] if 'volume' in recent.columns else recent['Volume']
    prior_volume = prior['volume'] if 'volume' in prior.columns else prior['Volume']

    # 1. Volume trend: is recent volume lower than prior period?
    recent_avg_vol = volume.mean()
    prior_avg_vol = prior_volume.mean()

    if prior_avg_vol == 0:
        return {'dryup_score': 0.5, 'volume_trend': 0, 'up_down_ratio': 1.0}

    volume_trend = (recent_avg_vol - prior_avg_vol) / prior_avg_vol * 100
    is_drying = volume_trend < -15  # At least 15% lower volume

    # 2. Up/down volume ratio
    price_change = close.diff()
    up_volume = volume[price_change > 0].sum()
    down_volume = volume[price_change <= 0].sum()

    up_down_ratio = up_volume / down_volume if down_volume > 0 else 2.0

    # 3. Check for accumulation spikes (unusually high volume on up days)
    vol_ma = volume.rolling(5).mean()
    vol_spikes_on_up = ((volume > vol_ma * 1.5) & (price_change > 0)).sum()

    # Calculate score
    # Drying volume = good, high up/down ratio = good, spikes on up days = good
    dryup_component = max(0, min(0.4, -volume_trend / 100))  # Max 0.4 for -40% volume
    ratio_component = min(0.3, (up_down_ratio - 1) * 0.15)   # Max 0.3 for 3:1 ratio
    spike_component = min(0.3, vol_spikes_on_up * 0.1)        # Max 0.3 for 3+ spikes

    dryup_score = 0.3 + dryup_component + ratio_component + spike_component
    dryup_score = max(0, min(1, dryup_score))

    return {
        'dryup_score': round(dryup_score, 3),
        'volume_trend': round(volume_trend, 1),
        'up_down_ratio': round(up_down_ratio, 2),
        'is_drying': is_drying,
        'accumulation_spikes': vol_spikes_on_up
    }


def detect_support_resistance_box(df: pd.DataFrame, lookback_weeks: int = 16) -> Dict:
    """
    Detect horizontal support/resistance trading range (box pattern).

    A proper Stage 1 base forms a defined trading range with:
    - Clear support level (multiple touches)
    - Clear resistance level (multiple touches)
    - Price oscillating between them

    Args:
        df: Weekly OHLCV DataFrame
        lookback_weeks: Period to analyze

    Returns:
        Dict with box metrics and score (0-1)
    """
    if len(df) < lookback_weeks:
        return {
            'box_score': 0.5, 'support': 0, 'resistance': 0,
            'box_height_pct': 0, 'support_touches': 0, 'resistance_touches': 0
        }

    recent = df.tail(lookback_weeks)
    high = recent['high'] if 'high' in recent.columns else recent['High']
    low = recent['low'] if 'low' in recent.columns else recent['Low']
    close = recent['close'] if 'close' in recent.columns else recent['Close']

    # Find support and resistance levels
    # Support: cluster of lows
    # Resistance: cluster of highs

    # Simple approach: use percentiles
    support = low.quantile(0.1)   # 10th percentile of lows
    resistance = high.quantile(0.9)  # 90th percentile of highs

    avg_price = close.mean()
    box_height_pct = (resistance - support) / avg_price * 100

    # Count touches of support/resistance (within 2% tolerance)
    tolerance = avg_price * 0.02
    support_touches = ((low >= support - tolerance) & (low <= support + tolerance)).sum()
    resistance_touches = ((high >= resistance - tolerance) & (high <= resistance + tolerance)).sum()

    # Check if price is contained within box (not breaking out)
    recent_close = close.iloc[-1]
    is_in_box = support <= recent_close <= resistance

    # Check if price is oscillating (not trending in one direction)
    price_crosses_midpoint = 0
    midpoint = (support + resistance) / 2
    for i in range(1, len(close)):
        if (close.iloc[i-1] < midpoint and close.iloc[i] >= midpoint) or \
           (close.iloc[i-1] >= midpoint and close.iloc[i] < midpoint):
            price_crosses_midpoint += 1

    # Calculate box score
    # Tighter box = better (< 25% is tight, > 50% is loose)
    tightness_score = max(0, min(0.35, (50 - box_height_pct) / 100))

    # More touches = better defined levels
    touch_score = min(0.25, (support_touches + resistance_touches) * 0.05)

    # More oscillation = proper base
    oscillation_score = min(0.25, price_crosses_midpoint * 0.05)

    # Currently in box = good
    in_box_score = 0.15 if is_in_box else 0

    box_score = tightness_score + touch_score + oscillation_score + in_box_score
    box_score = max(0, min(1, box_score))

    return {
        'box_score': round(box_score, 3),
        'support': round(support, 2),
        'resistance': round(resistance, 2),
        'box_height_pct': round(box_height_pct, 1),
        'support_touches': support_touches,
        'resistance_touches': resistance_touches,
        'midpoint_crosses': price_crosses_midpoint,
        'is_in_box': is_in_box
    }


def is_true_bottoming_pattern(df: pd.DataFrame, lookback_weeks: int = 16) -> Tuple[bool, float, Dict]:
    """
    Comprehensive check for true Stage 4→1 bottoming pattern.

    SIMPLIFIED CRITERIA:
    A quality base must show AT LEAST 2 of these 3 characteristics:
    1. Volatility contracting (ATR declining by 10%+)
    2. Volume drying up (volume declining by 15%+)
    3. Tight trading range (box height < 35%)

    This filters out:
    - Volatile spike-and-crash stocks (no real base)
    - Stocks still in active decline
    - Stocks without proper consolidation

    Args:
        df: Weekly OHLCV DataFrame
        lookback_weeks: Period to analyze base

    Returns:
        Tuple of (is_bottoming, base_quality_score, detailed_metrics)
    """
    # Get all component scores
    volatility = calculate_volatility_contraction(df, lookback_weeks)
    volume = calculate_volume_dryup(df, lookback_weeks)
    box = detect_support_resistance_box(df, lookback_weeks)

    # Calculate composite base quality score (0-100)
    base_quality = (
        volatility['contraction_score'] * 35 +  # Volatility contracting
        volume['dryup_score'] * 30 +             # Volume drying up
        box['box_score'] * 35                    # Defined trading range
    )

    # SIMPLIFIED PASS/FAIL CRITERIA
    # Clear thresholds that are easy to understand

    # 1. Volatility contracting: ATR declining OR score > 55
    vol_pass = volatility['atr_change_pct'] < -10 or volatility['contraction_score'] > 0.55
    vol_reason = "ATR declining" if volatility['atr_change_pct'] < -10 else (
        "Score > 55" if volatility['contraction_score'] > 0.55 else "Failed"
    )

    # 2. Volume drying up: Volume trend negative OR score > 55
    volume_pass = volume['volume_trend'] < -15 or volume['dryup_score'] > 0.55
    volume_reason = "Volume declining" if volume['volume_trend'] < -15 else (
        "Score > 55" if volume['dryup_score'] > 0.55 else "Failed"
    )

    # 3. Tight box: Height < 35% AND score > 40
    box_pass = box['box_height_pct'] < 35 and box['box_score'] > 0.4
    box_reason = "Tight range" if box_pass else f"Box {box['box_height_pct']:.0f}% too wide"

    # Count passed criteria
    criteria_results = [vol_pass, volume_pass, box_pass]
    criteria_passed = sum(criteria_results)

    # SIMPLE RULE: Need 2 of 3 criteria AND base quality > 40
    is_bottoming = criteria_passed >= 2 and base_quality > 40

    metrics = {
        'base_quality_score': round(base_quality, 1),
        'criteria_passed': criteria_passed,
        'criteria_needed': 2,
        # Individual criteria pass/fail
        'vol_pass': vol_pass,
        'vol_reason': vol_reason,
        'volume_pass': volume_pass,
        'volume_reason': volume_reason,
        'box_pass': box_pass,
        'box_reason': box_reason,
        # Raw metrics
        **{f'vol_{k}': v for k, v in volatility.items()},
        **{f'volume_{k}': v for k, v in volume.items()},
        **{f'box_{k}': v for k, v in box.items()},
    }

    return is_bottoming, base_quality, metrics


def detect_stage4_to_stage1_transition(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame = None,
    verbose: bool = False
) -> Tuple[bool, float, Dict]:
    """
    Detect if a stock is transitioning from Stage 4 to Stage 1.

    UPDATED: Now prioritizes BASE QUALITY over decline size.
    Filters out volatile spike-crash stocks without proper consolidation.

    Args:
        df: Daily OHLCV DataFrame (will be converted to weekly)
        benchmark_df: Benchmark daily OHLCV for RS calculation
        verbose: If True, return detailed metrics

    Returns:
        Tuple of (is_transitioning, confidence_score, metrics_dict)
    """
    # Convert to weekly
    weekly = resample_to_weekly(df)

    if len(weekly) < config.WMA_PERIOD + config.SLOPE_LOOKBACK:
        return False, 0.0, {'error': 'Insufficient data'}

    # Calculate indicators
    wma = calculate_30wma(weekly)
    slope = calculate_wma_slope(wma)
    stages = detect_stage(weekly, wma, slope)

    # Get current values
    current_stage = stages.iloc[-1]
    current_slope = slope.iloc[-1]
    current_price = weekly['close'].iloc[-1] if 'close' in weekly.columns else weekly['Close'].iloc[-1]
    current_wma = wma.iloc[-1]

    # Get decline metrics
    decline_metrics = get_decline_metrics(weekly)

    # Volume pattern (old method)
    volume_pattern = calculate_volume_pattern(weekly)

    # Relative strength (if benchmark provided)
    rs_score = 0.5
    if benchmark_df is not None:
        bench_weekly = resample_to_weekly(benchmark_df)
        rs = calculate_relative_strength(weekly, bench_weekly)
        rs_score = calculate_rs_momentum(rs, lookback=12)

    # === NEW: Advanced base detection ===
    is_bottoming, base_quality, base_metrics = is_true_bottoming_pattern(weekly, lookback_weeks=16)

    # Check recent history for Stage 4
    recent_stages = stages.tail(26)  # Last 6 months
    stage4_count = (recent_stages == 4).sum()
    stage1_count = (recent_stages == 1).sum()

    # === UPDATED CRITERIA ===
    # Focus on BASE QUALITY, not just decline size

    # 1. Must have some prior decline (but not the main criteria)
    has_meaningful_decline = decline_metrics['decline_pct'] <= -30  # Reduced from -50%

    # 2. Must show consolidation (WMA flattening)
    slope_is_flattening = abs(current_slope) < config.SLOPE_FLAT_THRESHOLD * 3

    # 3. Must be in transition zone (Stage 1 or late Stage 4)
    is_in_transition_zone = (
        (current_stage == 1) or
        (current_stage == 4 and slope_is_flattening)
    )

    # 4. NEW: Must pass base quality check
    has_quality_base = is_bottoming and base_quality > 45

    # Combined criteria - NOW REQUIRES QUALITY BASE
    is_transitioning = (
        is_in_transition_zone and
        has_meaningful_decline and
        slope_is_flattening and
        has_quality_base  # NEW: This is the key filter
    )

    # === UPDATED CONFIDENCE SCORE ===
    # Now returns both score and breakdown
    confidence, score_breakdown = calculate_confidence_score_v2(
        base_quality=base_quality,
        contraction_score=base_metrics.get('vol_contraction_score', 0.5),
        dryup_score=base_metrics.get('volume_dryup_score', 0.5),
        box_score=base_metrics.get('box_box_score', 0.5),
        slope=current_slope,
        decline_pct=decline_metrics['decline_pct'],
        rs_score=rs_score
    )

    metrics = {
        'current_stage': current_stage,
        'current_price': current_price,
        'wma_30': current_wma,
        'wma_slope': current_slope,
        'decline_pct': decline_metrics['decline_pct'],
        'decline_duration_weeks': decline_metrics['decline_duration_weeks'],
        'peak_price': decline_metrics['peak_price'],
        'peak_date': decline_metrics['peak_date'],
        'trough_price': decline_metrics['trough_price'],
        'trough_date': decline_metrics['trough_date'],
        'volume_pattern': volume_pattern,
        'base_score': base_quality / 100,  # Normalize to 0-1 for compatibility
        'rs_score': rs_score,
        'stage4_weeks_recent': stage4_count,
        'stage1_weeks_recent': stage1_count,
        # NEW: Detailed base metrics
        'base_quality': base_quality,
        'is_bottoming': is_bottoming,
        'volatility_contracting': base_metrics.get('vol_is_contracting', False),
        'volume_drying': base_metrics.get('volume_is_drying', False),
        'box_height_pct': base_metrics.get('box_box_height_pct', 0),
        'atr_change_pct': base_metrics.get('vol_atr_change_pct', 0),
        'up_down_vol_ratio': base_metrics.get('volume_up_down_ratio', 1.0),
        'support_level': base_metrics.get('box_support', 0),
        'resistance_level': base_metrics.get('box_resistance', 0),
        # NEW: Score breakdown for UI
        'score_breakdown': score_breakdown,
    }

    return is_transitioning, confidence, metrics


def calculate_confidence_score_v2(
    base_quality: float,
    contraction_score: float,
    dryup_score: float,
    box_score: float,
    slope: float,
    decline_pct: float,
    rs_score: float
) -> Tuple[float, Dict]:
    """
    FIXED confidence score - no double-counting.

    Uses base_quality as primary score, with small adjustments for
    factors NOT already included in base_quality.

    Args:
        base_quality: Overall base quality score (0-100) - already includes
                      contraction, dryup, and box scores
        contraction_score: Volatility contraction score (0-1) - for breakdown only
        dryup_score: Volume dry-up score (0-1) - for breakdown only
        box_score: Support/resistance box score (0-1) - for breakdown only
        slope: Current WMA slope
        decline_pct: Decline from peak (negative number)
        rs_score: Relative strength momentum score (0-1)

    Returns:
        Tuple of (confidence_score, score_breakdown_dict)
    """
    # Base quality already contains: contraction (35%) + dryup (30%) + box (35%)
    # So we DON'T add those again. We only add factors NOT in base_quality.

    # Slope score (flatter = better) - NOT in base_quality
    slope_score = max(0, min(1, 1 - abs(slope) / 0.008))

    # Decline score - NOT in base_quality
    # Moderate decline (30-60%) is ideal, extreme declines don't add value
    if decline_pct >= -30:
        decline_score = 0.3  # Minimal decline
    elif decline_pct >= -60:
        decline_score = 1.0  # Sweet spot
    else:
        decline_score = 0.7  # Extreme decline (might be broken stock)

    # RS score - NOT in base_quality
    # Already 0-1

    # FIXED WEIGHTS - no double counting
    # Base quality: 70% (contains vol contraction, volume dryup, box)
    # Other factors: 30% (slope, decline, RS)
    confidence = (
        base_quality * 0.70 +           # 70% - base quality (no double-count)
        slope_score * 100 * 0.12 +      # 12% - WMA flattening
        decline_score * 100 * 0.08 +    # 8% - meaningful decline
        rs_score * 100 * 0.10           # 10% - relative strength improving
    )

    # Score breakdown for UI display
    breakdown = {
        'base_quality': round(base_quality, 1),
        'base_quality_contribution': round(base_quality * 0.70, 1),
        'contraction_score': round(contraction_score * 100, 1),
        'dryup_score': round(dryup_score * 100, 1),
        'box_score': round(box_score * 100, 1),
        'slope_score': round(slope_score * 100, 1),
        'slope_contribution': round(slope_score * 100 * 0.12, 1),
        'decline_score': round(decline_score * 100, 1),
        'decline_contribution': round(decline_score * 100 * 0.08, 1),
        'rs_score': round(rs_score * 100, 1),
        'rs_contribution': round(rs_score * 100 * 0.10, 1),
    }

    return round(min(100, max(0, confidence)), 1), breakdown


def calculate_confidence_score(
    slope: float,
    base_score: float,
    decline_pct: float,
    stage4_weeks: int,
    volume_pattern: str,
    rs_score: float
) -> float:
    """
    DEPRECATED: Old confidence score calculation.
    Kept for backwards compatibility.
    Use calculate_confidence_score_v2 instead.
    """
    weights = config.CONFIDENCE_WEIGHTS

    slope_score = max(0, 1 - abs(slope) / config.SLOPE_FLAT_THRESHOLD)
    slope_score = min(slope_score, 1)

    decline_score = min(abs(decline_pct) / 80, 1)
    duration_score = min(stage4_weeks / 40, 1)

    volume_scores = {'accumulation': 1.0, 'neutral': 0.5, 'distribution': 0.0}
    volume_score = volume_scores.get(volume_pattern, 0.5)

    confidence = (
        slope_score * weights['wma_slope_flattening'] +
        base_score * weights['price_base_formation'] +
        decline_score * weights['decline_depth'] +
        duration_score * weights['stage4_duration'] +
        volume_score * weights['volume_pattern'] +
        rs_score * weights['relative_strength']
    ) * 100

    return round(confidence, 1)


# =============================================================================
# Smart Filters: Mansfield RS, VCP Volume, Sector Overlay
# =============================================================================

def calculate_mansfield_rs(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    lookback_weeks: int = 52
) -> pd.Series:
    """
    Calculate Mansfield Relative Strength.

    Mansfield RS = (Stock Performance / Benchmark Performance - 1) * 100

    This creates a zero-line based RS where:
    - Positive values = outperforming benchmark
    - Negative values = underperforming benchmark
    - Zero crossover = key signal for Stage 1 entry

    Args:
        df: Stock's weekly OHLCV DataFrame
        benchmark_df: Benchmark's weekly OHLCV DataFrame
        lookback_weeks: Period for RS calculation (typically 52 weeks)

    Returns:
        Series with Mansfield RS values
    """
    stock_close = df['close'] if 'close' in df.columns else df['Close']
    bench_close = benchmark_df['close'] if 'close' in benchmark_df.columns else benchmark_df['Close']

    # Align indices
    aligned = pd.DataFrame({
        'stock': stock_close,
        'bench': bench_close
    }).dropna()

    if len(aligned) < lookback_weeks:
        return pd.Series(dtype=float)

    # Calculate rolling performance vs benchmark
    # Mansfield RS = ((Stock / Stock_n_weeks_ago) / (Bench / Bench_n_weeks_ago) - 1) * 100
    stock_return = aligned['stock'] / aligned['stock'].shift(lookback_weeks)
    bench_return = aligned['bench'] / aligned['bench'].shift(lookback_weeks)

    mansfield_rs = (stock_return / bench_return - 1) * 100

    return mansfield_rs


def detect_rs_zero_crossover(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    lookback_weeks: int = 12
) -> Dict:
    """
    Detect Mansfield RS zero-line crossover.

    A bullish signal occurs when:
    1. RS was below zero (underperforming)
    2. RS crosses above zero (starting to outperform)
    3. Price is basing (not in free fall)

    Args:
        df: Stock's weekly OHLCV DataFrame
        benchmark_df: Benchmark's weekly OHLCV DataFrame
        lookback_weeks: Period to check for crossover

    Returns:
        Dict with crossover detection results
    """
    weekly = resample_to_weekly(df) if not isinstance(df.index.freq, pd.offsets.Week) else df
    bench_weekly = resample_to_weekly(benchmark_df) if not isinstance(benchmark_df.index.freq, pd.offsets.Week) else benchmark_df

    mansfield_rs = calculate_mansfield_rs(weekly, bench_weekly)

    if len(mansfield_rs) < lookback_weeks:
        return {
            'has_crossover': False,
            'current_rs': None,
            'rs_trend': 'unknown',
            'weeks_since_crossover': None
        }

    recent_rs = mansfield_rs.tail(lookback_weeks)
    current_rs = recent_rs.iloc[-1] if not pd.isna(recent_rs.iloc[-1]) else 0

    # Check for zero crossover in recent period
    crossover_idx = None
    for i in range(1, len(recent_rs)):
        prev_rs = recent_rs.iloc[i-1]
        curr_rs = recent_rs.iloc[i]
        if pd.notna(prev_rs) and pd.notna(curr_rs):
            if prev_rs < 0 and curr_rs >= 0:
                crossover_idx = i

    has_crossover = crossover_idx is not None
    weeks_since_crossover = (len(recent_rs) - crossover_idx) if has_crossover else None

    # Determine RS trend
    if len(recent_rs) >= 4:
        rs_start = recent_rs.iloc[:4].mean()
        rs_end = recent_rs.iloc[-4:].mean()
        if pd.notna(rs_start) and pd.notna(rs_end):
            if rs_end > rs_start + 2:
                rs_trend = 'improving'
            elif rs_end < rs_start - 2:
                rs_trend = 'declining'
            else:
                rs_trend = 'flat'
        else:
            rs_trend = 'unknown'
    else:
        rs_trend = 'unknown'

    return {
        'has_crossover': has_crossover,
        'current_rs': round(current_rs, 2) if pd.notna(current_rs) else None,
        'rs_trend': rs_trend,
        'weeks_since_crossover': weeks_since_crossover,
        'is_above_zero': current_rs > 0 if pd.notna(current_rs) else False
    }


def calculate_vcp_volume_ratio(
    df: pd.DataFrame,
    lookback_weeks: int = 12
) -> Dict:
    """
    Calculate VCP-style Up/Down Volume Ratio.

    For a valid Stage 1 base:
    - Up-day volume should exceed down-day volume (accumulation)
    - Ratio > 1.2 is bullish (institutional buying)
    - Ratio < 0.8 is bearish (distribution)

    Args:
        df: Weekly OHLCV DataFrame
        lookback_weeks: Period to analyze

    Returns:
        Dict with VCP volume metrics
    """
    if len(df) < lookback_weeks + 5:
        return {
            'up_down_ratio': 1.0,
            'is_accumulating': False,
            'volume_score': 0.5
        }

    recent = df.tail(lookback_weeks)
    close = recent['close'] if 'close' in recent.columns else recent['Close']
    volume = recent['volume'] if 'volume' in recent.columns else recent['Volume']

    # Calculate daily/weekly price changes
    price_change = close.diff()

    # Separate up and down volume
    up_volume = volume[price_change > 0].sum()
    down_volume = volume[price_change <= 0].sum()

    # Calculate ratio
    up_down_ratio = up_volume / down_volume if down_volume > 0 else 2.0

    # Determine if accumulating
    is_accumulating = up_down_ratio > 1.2

    # Calculate score (0-1)
    # Ratio of 1.0 = 0.5 score, 2.0 = 1.0 score, 0.5 = 0.0 score
    volume_score = min(1.0, max(0.0, (up_down_ratio - 0.5) / 1.5))

    # Check for volume contraction (VCP characteristic)
    prior = df.iloc[-(lookback_weeks + 10):-lookback_weeks]
    if len(prior) > 5:
        prior_volume = prior['volume'] if 'volume' in prior.columns else prior['Volume']
        prior_avg = prior_volume.mean()
        recent_avg = volume.mean()
        volume_contracting = recent_avg < prior_avg * 0.85
    else:
        volume_contracting = False

    return {
        'up_down_ratio': round(up_down_ratio, 2),
        'is_accumulating': is_accumulating,
        'volume_score': round(volume_score, 3),
        'volume_contracting': volume_contracting,
        'up_volume': int(up_volume),
        'down_volume': int(down_volume)
    }


def detect_sector_stage(
    sector_df: pd.DataFrame
) -> int:
    """
    Detect Weinstein stage for a sector/industry ETF.

    Args:
        sector_df: Sector ETF OHLCV DataFrame

    Returns:
        Current stage (1, 2, 3, or 4)
    """
    weekly = resample_to_weekly(sector_df)

    if len(weekly) < config.WMA_PERIOD + config.SLOPE_LOOKBACK:
        return 0

    wma = calculate_30wma(weekly)
    slope = calculate_wma_slope(wma)
    stages = detect_stage(weekly, wma, slope)

    return int(stages.iloc[-1])


def check_sector_overlay(
    stock_stage: int,
    sector_stage: int
) -> Dict:
    """
    Check sector overlay filter.

    Pass condition: Stock is Stage 1 AND Sector is Stage 1 or 2

    This ensures we're buying Stage 1 stocks in sectors that are
    either also bottoming (Stage 1) or already advancing (Stage 2).

    Args:
        stock_stage: Current stage of the stock
        sector_stage: Current stage of the sector

    Returns:
        Dict with overlay check results
    """
    # Stock must be in Stage 1
    stock_qualifies = stock_stage == 1

    # Sector must be in Stage 1 or Stage 2 (bottoming or advancing)
    sector_qualifies = sector_stage in [1, 2]

    # Pass if both conditions met
    passes_overlay = stock_qualifies and sector_qualifies

    # Bonus: Extra strong if both stock AND sector are Stage 1
    is_synchronized = stock_stage == 1 and sector_stage == 1

    return {
        'passes_overlay': passes_overlay,
        'stock_stage': stock_stage,
        'sector_stage': sector_stage,
        'sector_qualifies': sector_qualifies,
        'is_synchronized': is_synchronized,
        'reason': _get_overlay_reason(stock_stage, sector_stage)
    }


def _get_overlay_reason(stock_stage: int, sector_stage: int) -> str:
    """Get human-readable reason for overlay result."""
    if stock_stage != 1:
        return f"Stock in Stage {stock_stage}, needs Stage 1"

    if sector_stage == 1:
        return "Stock & Sector both Stage 1 (synchronized bottom)"
    elif sector_stage == 2:
        return "Stock Stage 1, Sector Stage 2 (sector leading)"
    elif sector_stage == 3:
        return "Sector in Stage 3 (distribution) - caution"
    elif sector_stage == 4:
        return "Sector in Stage 4 (decline) - avoid"
    else:
        return "Unknown sector stage"


# Sector ETF mappings for overlay analysis
SECTOR_ETFS = {
    'XLK': 'Technology',
    'XLF': 'Financials',
    'XLV': 'Healthcare',
    'XLE': 'Energy',
    'XLI': 'Industrials',
    'XLP': 'Consumer Staples',
    'XLY': 'Consumer Discretionary',
    'XLB': 'Materials',
    'XLU': 'Utilities',
    'XLRE': 'Real Estate',
    'XLC': 'Communication Services',
}
