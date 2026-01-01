"""
Centralized Feature Registry for Weinstein Screener

Task 4.1: Extract feature calculation logic into shared functions
used by both the live scanner and the ML training pipeline.

This enables:
1. Consistent feature calculation across scanner and model
2. Dynamic feature reconstruction for historical feedback
3. Easy addition of new features without schema changes

Usage:
    from screener.features import FeatureRegistry, compute_all_features

    # Compute all features for a symbol
    features = compute_all_features(df, benchmark_df)

    # Get specific feature
    wma_slope = FeatureRegistry.wma_slope(df)

    # List available features
    print(FeatureRegistry.list_features())
"""

import logging
from datetime import date
from typing import Dict, Optional, List, Callable
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class FeatureRegistry:
    """
    Centralized registry of all features used in the screener.

    Each feature is a static method that takes a DataFrame and returns
    a float value. This enables dynamic reconstruction of features
    from historical price data.
    """

    # Feature metadata for documentation and validation
    _features: Dict[str, Dict] = {}

    @classmethod
    def register(cls, name: str, description: str, version: int = 1):
        """Decorator to register a feature function."""
        def decorator(func: Callable):
            cls._features[name] = {
                'func': func,
                'description': description,
                'version': version
            }
            return func
        return decorator

    @classmethod
    def list_features(cls) -> List[str]:
        """List all registered feature names."""
        return list(cls._features.keys())

    @classmethod
    def get_feature(cls, name: str, df: pd.DataFrame, **kwargs) -> Optional[float]:
        """Compute a specific feature by name."""
        if name not in cls._features:
            logger.warning(f"Unknown feature: {name}")
            return None
        try:
            return cls._features[name]['func'](df, **kwargs)
        except Exception as e:
            logger.warning(f"Error computing feature {name}: {e}")
            return None

    # =========================================================================
    # Trend Features
    # =========================================================================

    @staticmethod
    @register('wma_slope', 'Slope of 30-week weighted moving average', version=1)
    def wma_slope(df: pd.DataFrame, period: int = 30) -> float:
        """
        Calculate the slope of the 30-week weighted moving average.

        Positive slope = uptrend (Stage 2)
        Negative slope = downtrend (Stage 4)
        Near-zero slope = consolidation (Stage 1 or 3)
        """
        if len(df) < period * 5:  # Need enough daily data for weekly conversion
            return 0.0

        # Get close prices
        close = df['Close'] if 'Close' in df.columns else df['close']

        # Resample to weekly
        df_weekly = close.resample('W').last().dropna()

        if len(df_weekly) < period + 5:
            return 0.0

        # Calculate WMA
        weights = np.arange(1, period + 1)
        wma = df_weekly.rolling(window=period).apply(
            lambda x: np.dot(x, weights) / weights.sum(),
            raw=True
        )

        if len(wma.dropna()) < 5:
            return 0.0

        # Calculate slope (5-week change in WMA as percentage)
        current_wma = wma.iloc[-1]
        past_wma = wma.iloc[-5]

        if past_wma <= 0:
            return 0.0

        slope = ((current_wma - past_wma) / past_wma) * 100
        return round(slope, 4)

    @staticmethod
    @register('price_vs_wma', 'Price position relative to 30-week WMA', version=1)
    def price_vs_wma(df: pd.DataFrame, period: int = 30) -> float:
        """
        Calculate how far price is from the 30-week WMA (as percentage).

        Positive = above WMA (bullish)
        Negative = below WMA (bearish)
        """
        if len(df) < period * 5:
            return 0.0

        close = df['Close'] if 'Close' in df.columns else df['close']
        df_weekly = close.resample('W').last().dropna()

        if len(df_weekly) < period:
            return 0.0

        weights = np.arange(1, period + 1)
        wma = df_weekly.rolling(window=period).apply(
            lambda x: np.dot(x, weights) / weights.sum(),
            raw=True
        )

        current_price = close.iloc[-1]
        current_wma = wma.iloc[-1]

        if current_wma <= 0:
            return 0.0

        return round(((current_price - current_wma) / current_wma) * 100, 2)

    # =========================================================================
    # Decline/Base Features
    # =========================================================================

    @staticmethod
    @register('decline_pct', 'Percentage decline from 52-week high', version=1)
    def decline_pct(df: pd.DataFrame, lookback_days: int = 252) -> float:
        """
        Calculate decline from 52-week high.

        Used to identify Stage 4 candidates that have declined significantly.
        """
        if len(df) < lookback_days:
            return 0.0

        high = df['High'] if 'High' in df.columns else df['high']
        close = df['Close'] if 'Close' in df.columns else df['close']

        high_52w = high.tail(lookback_days).max()
        current_price = close.iloc[-1]

        if high_52w <= 0:
            return 0.0

        decline = ((high_52w - current_price) / high_52w) * 100
        return round(decline, 2)

    @staticmethod
    @register('base_quality', 'Quality score of base formation (0-100)', version=1)
    def base_quality(df: pd.DataFrame, base_weeks: int = 12) -> float:
        """
        Calculate base quality score.

        A high-quality base has:
        - Tight price range (low volatility)
        - Declining volume (volume dry-up)
        - Price holding above key support
        """
        if len(df) < base_weeks * 5:
            return 50.0

        # Get recent data for base analysis
        recent = df.tail(base_weeks * 5)

        high = recent['High'] if 'High' in recent.columns else recent['high']
        low = recent['Low'] if 'Low' in recent.columns else recent['low']
        close = recent['Close'] if 'Close' in recent.columns else recent['close']
        volume = recent['Volume'] if 'Volume' in recent.columns else recent['volume']

        # 1. Price range tightness (40 points max)
        price_range = (high.max() - low.min()) / close.mean() * 100
        # Ideal range is 15-25%, penalize wider ranges
        if price_range <= 15:
            range_score = 40
        elif price_range <= 25:
            range_score = 35
        elif price_range <= 35:
            range_score = 25
        elif price_range <= 50:
            range_score = 15
        else:
            range_score = 5

        # 2. Volume contraction (30 points max)
        recent_vol = volume.tail(10).mean()
        base_vol = volume.mean()
        vol_ratio = recent_vol / base_vol if base_vol > 0 else 1.0

        if vol_ratio < 0.5:
            vol_score = 30
        elif vol_ratio < 0.7:
            vol_score = 25
        elif vol_ratio < 0.9:
            vol_score = 15
        else:
            vol_score = 5

        # 3. Support holding (30 points max)
        base_low = low.min()
        current = close.iloc[-1]
        support_margin = (current - base_low) / base_low * 100 if base_low > 0 else 0

        if support_margin > 10:
            support_score = 30
        elif support_margin > 5:
            support_score = 25
        elif support_margin > 2:
            support_score = 15
        elif support_margin > 0:
            support_score = 10
        else:
            support_score = 0

        total_score = range_score + vol_score + support_score
        return round(total_score, 1)

    # =========================================================================
    # Volume Features
    # =========================================================================

    @staticmethod
    @register('volume_dryup', 'Volume dry-up ratio (recent vs average)', version=1)
    def volume_dryup(df: pd.DataFrame, recent_days: int = 10, baseline_days: int = 50) -> float:
        """
        Calculate volume dry-up ratio.

        Ratio < 1.0 indicates volume is drying up (bullish for breakout setups).
        """
        if len(df) < baseline_days:
            return 1.0

        volume = df['Volume'] if 'Volume' in df.columns else df['volume']

        recent_vol = volume.tail(recent_days).mean()
        baseline_vol = volume.tail(baseline_days).mean()

        if baseline_vol <= 0:
            return 1.0

        return round(recent_vol / baseline_vol, 3)

    @staticmethod
    @register('up_down_volume_ratio', 'Ratio of up-day volume to down-day volume', version=1)
    def up_down_volume_ratio(df: pd.DataFrame, lookback_days: int = 60) -> float:
        """
        Calculate up/down volume ratio.

        Ratio > 1.0 indicates accumulation (more volume on up days).
        Ratio < 1.0 indicates distribution (more volume on down days).
        """
        if len(df) < lookback_days:
            return 1.0

        recent = df.tail(lookback_days)
        close = recent['Close'] if 'Close' in recent.columns else recent['close']
        volume = recent['Volume'] if 'Volume' in recent.columns else recent['volume']

        price_change = close.diff()

        up_volume = volume[price_change > 0].sum()
        down_volume = volume[price_change < 0].sum()

        if down_volume <= 0:
            return 2.0

        return round(up_volume / down_volume, 3)

    # =========================================================================
    # Relative Strength Features
    # =========================================================================

    @staticmethod
    @register('rs_score', 'Relative strength vs SPY (percentile 0-100)', version=1)
    def rs_score(df: pd.DataFrame, benchmark_df: pd.DataFrame = None, lookback_days: int = 252) -> float:
        """
        Calculate relative strength score vs benchmark (SPY).

        Score of 80+ indicates stock is outperforming 80% of the market.
        """
        if benchmark_df is None or len(df) < lookback_days or len(benchmark_df) < lookback_days:
            return 50.0

        close = df['Close'] if 'Close' in df.columns else df['close']
        bench_close = benchmark_df['Close'] if 'Close' in benchmark_df.columns else benchmark_df['close']

        # Calculate returns
        stock_return = (close.iloc[-1] / close.iloc[-lookback_days] - 1) * 100
        bench_return = (bench_close.iloc[-1] / bench_close.iloc[-lookback_days] - 1) * 100

        # RS = stock return - benchmark return
        rs = stock_return - bench_return

        # Convert to percentile-like score (rough approximation)
        # Assume RS of +20% is excellent (90), -20% is poor (10)
        score = 50 + (rs * 2)
        score = max(0, min(100, score))

        return round(score, 1)

    @staticmethod
    @register('rs_rating', 'IBD-style RS rating (1-99)', version=1)
    def rs_rating(df: pd.DataFrame, lookback_days: int = 252) -> float:
        """
        Calculate IBD-style Relative Strength rating.

        Based on price performance over multiple timeframes.
        """
        if len(df) < lookback_days:
            return 50.0

        close = df['Close'] if 'Close' in df.columns else df['close']

        # Calculate returns over multiple periods
        returns = []
        periods = [63, 126, 189, 252]  # 3mo, 6mo, 9mo, 12mo

        for period in periods:
            if len(close) >= period:
                ret = (close.iloc[-1] / close.iloc[-period] - 1) * 100
                returns.append(ret)

        if not returns:
            return 50.0

        # Weight recent performance more heavily
        weights = [0.4, 0.3, 0.2, 0.1][:len(returns)]
        weighted_return = sum(r * w for r, w in zip(returns, weights))

        # Convert to 1-99 scale (assume -50% to +100% range)
        rating = 50 + (weighted_return / 1.5)
        rating = max(1, min(99, rating))

        return round(rating, 0)

    # =========================================================================
    # Volatility Features
    # =========================================================================

    @staticmethod
    @register('atr_pct', 'ATR as percentage of price', version=1)
    def atr_pct(df: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range as percentage of price."""
        if len(df) < period + 1:
            return 0.0

        high = df['High'] if 'High' in df.columns else df['high']
        low = df['Low'] if 'Low' in df.columns else df['low']
        close = df['Close'] if 'Close' in df.columns else df['close']

        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = abs(high - prev_close)
        tr3 = abs(low - prev_close)

        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.ewm(span=period, adjust=False).mean().iloc[-1]

        current_price = close.iloc[-1]
        if current_price <= 0:
            return 0.0

        return round((atr / current_price) * 100, 3)

    @staticmethod
    @register('contraction_ratio', 'ATR contraction vs baseline (VCP)', version=1)
    def contraction_ratio(df: pd.DataFrame, current_period: int = 14, baseline_period: int = 20) -> float:
        """
        Calculate ATR contraction ratio for VCP detection.

        Ratio < 1.0 indicates volatility is contracting (squeeze forming).
        """
        if len(df) < baseline_period + current_period:
            return 1.0

        high = df['High'] if 'High' in df.columns else df['high']
        low = df['Low'] if 'Low' in df.columns else df['low']
        close = df['Close'] if 'Close' in df.columns else df['close']

        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = abs(high - prev_close)
        tr3 = abs(low - prev_close)
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr_series = true_range.ewm(span=current_period, adjust=False).mean()

        current_atr = atr_series.iloc[-1]
        baseline_atr = atr_series.tail(baseline_period).mean()

        if baseline_atr <= 0:
            return 1.0

        return round(current_atr / baseline_atr, 3)

    # =========================================================================
    # NEW FEATURES for ML Upgrade (Phase 3)
    # =========================================================================

    @staticmethod
    @register('relative_volume_zscore', 'Volume z-score vs 20-day mean', version=1)
    def relative_volume_zscore(df: pd.DataFrame, lookback: int = 20) -> float:
        """
        Calculate relative volume as z-score.
        
        Positive z-score = volume higher than average (potential breakout)
        Negative z-score = volume lower than average (consolidation)
        """
        if len(df) < lookback + 5:
            return 0.0
        
        volume = df['Volume'] if 'Volume' in df.columns else df['volume']
        
        recent_vol = volume.tail(lookback)
        mean_vol = recent_vol.mean()
        std_vol = recent_vol.std()
        
        if std_vol <= 0:
            return 0.0
        
        current_vol = volume.iloc[-1]
        zscore = (current_vol - mean_vol) / std_vol
        
        return round(zscore, 3)

    @staticmethod
    @register('proximity_52w_high', 'Distance from 52-week high (%)', version=1)
    def proximity_52w_high(df: pd.DataFrame, lookback_days: int = 252) -> float:
        """
        Calculate proximity to 52-week high as percentage.
        
        0% = at 52-week high
        >0% = below 52-week high
        
        Breakout candidates often tighten to within 5-15% of highs.
        """
        if len(df) < lookback_days:
            lookback_days = len(df)
        
        high = df['High'] if 'High' in df.columns else df['high']
        close = df['Close'] if 'Close' in df.columns else df['close']
        
        high_52w = high.tail(lookback_days).max()
        current_price = close.iloc[-1]
        
        if high_52w <= 0:
            return 0.0
        
        distance = ((high_52w - current_price) / high_52w) * 100
        return round(distance, 2)

    @staticmethod
    @register('dollar_volume_zscore', 'Price × Volume z-score (liquidity)', version=1)
    def dollar_volume_zscore(df: pd.DataFrame, lookback: int = 20) -> float:
        """
        Calculate dollar volume (price × volume) as z-score.
        
        Captures liquidity changes - useful for detecting institutional activity.
        """
        if len(df) < lookback + 5:
            return 0.0
        
        close = df['Close'] if 'Close' in df.columns else df['close']
        volume = df['Volume'] if 'Volume' in df.columns else df['volume']
        
        dollar_vol = close * volume
        recent = dollar_vol.tail(lookback)
        
        mean_dv = recent.mean()
        std_dv = recent.std()
        
        if std_dv <= 0:
            return 0.0
        
        current_dv = dollar_vol.iloc[-1]
        zscore = (current_dv - mean_dv) / std_dv
        
        return round(zscore, 3)

    @staticmethod
    @register('range_contraction_5_20', 'ATR(5)/ATR(20) ratio for VCP squeeze', version=1)
    def range_contraction_5_20(df: pd.DataFrame) -> float:
        """
        Calculate 5-day vs 20-day ATR ratio for VCP detection.
        
        Ratio < 1.0 indicates tightening volatility (squeeze forming).
        Ideal VCP shows ratio of 0.5-0.7.
        """
        if len(df) < 25:
            return 1.0
        
        high = df['High'] if 'High' in df.columns else df['high']
        low = df['Low'] if 'Low' in df.columns else df['low']
        close = df['Close'] if 'Close' in df.columns else df['close']
        
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            abs(high - prev_close),
            abs(low - prev_close)
        ], axis=1).max(axis=1)
        
        atr_5 = tr.tail(5).mean()
        atr_20 = tr.tail(20).mean()
        
        if atr_20 <= 0:
            return 1.0
        
        return round(atr_5 / atr_20, 3)

    @staticmethod
    @register('accumulation_distribution_slope', 'A/D line slope (5-day)', version=1)
    def accumulation_distribution_slope(df: pd.DataFrame, lookback: int = 5) -> float:
        """
        Calculate slope of Accumulation/Distribution line.
        
        Positive slope = accumulation (buying pressure)
        Negative slope = distribution (selling pressure)
        
        Based on CLV (Close Location Value) × Volume.
        """
        if len(df) < lookback + 5:
            return 0.0
        
        high = df['High'] if 'High' in df.columns else df['high']
        low = df['Low'] if 'Low' in df.columns else df['low']
        close = df['Close'] if 'Close' in df.columns else df['close']
        volume = df['Volume'] if 'Volume' in df.columns else df['volume']
        
        # CLV = ((close - low) - (high - close)) / (high - low)
        hl_range = high - low
        clv = np.where(hl_range > 0,
                      ((close - low) - (high - close)) / hl_range,
                      0)
        
        # A/D = sum(CLV × Volume)
        ad = (clv * volume).cumsum()
        
        # Calculate slope
        recent_ad = ad.tail(lookback)
        if len(recent_ad) < 2:
            return 0.0
        
        # Simple linear regression slope
        x = np.arange(len(recent_ad))
        slope = np.polyfit(x, recent_ad.values, 1)[0]
        
        # Normalize by average volume
        avg_vol = volume.tail(20).mean()
        if avg_vol > 0:
            slope = slope / avg_vol
        
        return round(slope, 4)

    @staticmethod
    @register('higher_lows_count', 'Count of higher lows in last 12 weeks', version=1)
    def higher_lows_count(df: pd.DataFrame, weeks: int = 12) -> int:
        """
        Count consecutive higher lows in base formation.
        
        More higher lows = stronger base support.
        """
        if len(df) < weeks * 5:
            return 0
        
        low = df['Low'] if 'Low' in df.columns else df['low']
        
        # Weekly lows
        weekly_low = low.resample('W').min().dropna()
        
        if len(weekly_low) < weeks:
            return 0
        
        recent = weekly_low.tail(weeks)
        
        # Count higher lows
        count = 0
        for i in range(1, len(recent)):
            if recent.iloc[i] > recent.iloc[i-1]:
                count += 1
        
        return count

    @staticmethod
    @register('price_momentum_score', 'Multi-timeframe momentum score (0-100)', version=1)
    def price_momentum_score(df: pd.DataFrame) -> float:
        """
        Calculate multi-timeframe momentum score.
        
        Combines:
        - 5-day ROC (25%)
        - 10-day ROC (25%)
        - 20-day ROC (25%)
        - 50-day ROC (25%)
        
        Score 0-100, higher = stronger momentum.
        """
        if len(df) < 55:
            return 50.0
        
        close = df['Close'] if 'Close' in df.columns else df['close']
        
        rocs = []
        periods = [5, 10, 20, 50]
        
        for period in periods:
            if len(close) >= period:
                roc = ((close.iloc[-1] / close.iloc[-period]) - 1) * 100
                rocs.append(roc)
        
        if not rocs:
            return 50.0
        
        # Average ROC and scale to 0-100
        # Assume -20% to +20% range maps to 0-100
        avg_roc = np.mean(rocs)
        score = 50 + (avg_roc * 2.5)
        
        return round(max(0, min(100, score)), 1)

    @staticmethod
    @register('market_cap_bucket', 'Market cap category (1=Small, 2=Mid, 3=Large)', version=1)
    def market_cap_bucket(df: pd.DataFrame, market_cap: float = None) -> int:
        """
        Categorize by market cap.
        
        1 = Small cap (<$2B)
        2 = Mid cap ($2B-$10B)
        3 = Large cap (>$10B)
        
        Note: Requires market_cap to be passed externally.
        Uses volume × price as proxy if not provided.
        """
        if market_cap is not None:
            if market_cap < 2e9:
                return 1
            elif market_cap < 10e9:
                return 2
            else:
                return 3
        
        # Fallback: use average dollar volume as rough proxy
        if len(df) < 20:
            return 2
        
        close = df['Close'] if 'Close' in df.columns else df['close']
        volume = df['Volume'] if 'Volume' in df.columns else df['volume']
        
        avg_dollar_vol = (close * volume).tail(20).mean()
        
        # Very rough heuristic
        if avg_dollar_vol < 10e6:
            return 1
        elif avg_dollar_vol < 50e6:
            return 2
        else:
            return 3


# =========================================================================
# Convenience Functions
# =========================================================================

def compute_all_features(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame = None,
    feature_names: List[str] = None
) -> Dict[str, float]:
    """
    Compute all (or specified) features for a DataFrame.

    Args:
        df: OHLCV DataFrame for the symbol
        benchmark_df: OHLCV DataFrame for benchmark (SPY)
        feature_names: List of specific features to compute (all if None)

    Returns:
        Dict mapping feature name to computed value
    """
    if feature_names is None:
        feature_names = FeatureRegistry.list_features()

    results = {}
    for name in feature_names:
        if name in ['rs_score']:
            # Features that need benchmark
            results[name] = FeatureRegistry.get_feature(name, df, benchmark_df=benchmark_df)
        else:
            results[name] = FeatureRegistry.get_feature(name, df)

    return results


def compute_features_for_date(
    symbol: str,
    as_of_date: date,
    lake,  # DuckDBLake instance
    benchmark_symbol: str = 'SPY'
) -> Dict[str, float]:
    """
    Compute features for a symbol as of a specific historical date.

    This enables dynamic feature reconstruction for historical feedback.

    Args:
        symbol: Stock ticker
        as_of_date: Date to compute features for
        lake: DuckDBLake instance for data access
        benchmark_symbol: Benchmark symbol for RS calculations

    Returns:
        Dict of computed features
    """
    # Get historical data up to as_of_date
    df = lake.get_symbol(symbol, end_date=as_of_date.isoformat())
    benchmark_df = lake.get_symbol(benchmark_symbol, end_date=as_of_date.isoformat())

    if df is None or len(df) < 252:
        logger.warning(f"Insufficient data for {symbol} as of {as_of_date}")
        return {}

    return compute_all_features(df, benchmark_df)


# Initialize the registry by calling static methods
# (This triggers the @register decorators)
_registry_initialized = True
