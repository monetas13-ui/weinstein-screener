"""
Market Regime Classifier

Classifies market conditions for regime-aware model selection:
- Bull: SPY > 200 MA, VIX < 20
- Bear: SPY < 200 MA, VIX > 25
- High Volatility: VIX > 30
- Neutral: Default

Used by RegimeAwareClassifier to select appropriate model.
"""

import logging
from enum import Enum
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
from datetime import date
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class MarketRegime(Enum):
    """Market regime classification."""
    BULL = "bull"          # SPY > 200 MA, low volatility
    BEAR = "bear"          # SPY < 200 MA, elevated volatility
    HIGH_VOL = "high_vol"  # Extreme volatility (VIX > 30)
    NEUTRAL = "neutral"    # Default / transitional


@dataclass
class RegimeState:
    """Current market regime state."""
    regime: MarketRegime
    confidence: float  # 0.0 - 1.0
    spy_vs_200ma_pct: float
    vix_level: Optional[float]
    pct_above_200ma: Optional[float]
    spy_30w_slope: Optional[float]
    as_of_date: date
    
    def __str__(self):
        return f"{self.regime.value} (conf: {self.confidence:.0%}, SPY vs 200MA: {self.spy_vs_200ma_pct:+.1f}%)"


class MarketRegimeClassifier:
    """
    Classify current market regime for model selection.
    
    Inputs:
    - SPY price vs 200-day MA
    - VIX level (optional)
    - Market breadth (% stocks above 200d MA) (optional)
    - SPY 30-week WMA slope
    """
    
    # Thresholds
    BULL_SPY_ABOVE_200MA_PCT = 2.0   # SPY > 200 MA by at least 2%
    BEAR_SPY_BELOW_200MA_PCT = -2.0  # SPY < 200 MA by at least 2%
    VIX_LOW = 18.0                   # Low volatility threshold
    VIX_ELEVATED = 25.0              # Elevated volatility
    VIX_HIGH = 30.0                  # High volatility (regime override)
    BREADTH_BULL = 60.0              # 60% of stocks above 200 MA
    BREADTH_BEAR = 40.0              # 40% of stocks above 200 MA
    
    def __init__(self, lake=None):
        """
        Initialize classifier.
        
        Args:
            lake: Optional DuckDBLake for historical data access
        """
        self.lake = lake
    
    def classify(
        self,
        spy_df: pd.DataFrame,
        vix: Optional[float] = None,
        pct_above_200ma: Optional[float] = None
    ) -> RegimeState:
        """
        Classify current market regime.
        
        Args:
            spy_df: SPY OHLCV DataFrame
            vix: Current VIX level (optional)
            pct_above_200ma: % of stocks above 200d MA (optional)
            
        Returns:
            RegimeState with classification
        """
        if spy_df is None or len(spy_df) < 200:
            return RegimeState(
                regime=MarketRegime.NEUTRAL,
                confidence=0.0,
                spy_vs_200ma_pct=0.0,
                vix_level=vix,
                pct_above_200ma=pct_above_200ma,
                spy_30w_slope=None,
                as_of_date=date.today()
            )
        
        # Calculate SPY vs 200 MA
        close = spy_df['Close'] if 'Close' in spy_df.columns else spy_df['close']
        ma_200 = close.rolling(200).mean().iloc[-1]
        current_price = close.iloc[-1]
        
        if ma_200 <= 0:
            spy_vs_200ma_pct = 0.0
        else:
            spy_vs_200ma_pct = ((current_price - ma_200) / ma_200) * 100
        
        # Calculate 30-week WMA slope
        spy_30w_slope = self._calculate_wma_slope(spy_df)
        
        # Determine as_of_date
        if isinstance(spy_df.index, pd.DatetimeIndex):
            as_of = spy_df.index[-1].date()
        else:
            as_of = date.today()
        
        # Classify regime
        regime, confidence = self._determine_regime(
            spy_vs_200ma_pct=spy_vs_200ma_pct,
            vix=vix,
            pct_above_200ma=pct_above_200ma,
            spy_30w_slope=spy_30w_slope
        )
        
        return RegimeState(
            regime=regime,
            confidence=confidence,
            spy_vs_200ma_pct=spy_vs_200ma_pct,
            vix_level=vix,
            pct_above_200ma=pct_above_200ma,
            spy_30w_slope=spy_30w_slope,
            as_of_date=as_of
        )
    
    def _calculate_wma_slope(self, df: pd.DataFrame, period: int = 30) -> Optional[float]:
        """Calculate 30-week WMA slope."""
        if len(df) < period * 5:
            return None
        
        close = df['Close'] if 'Close' in df.columns else df['close']
        
        # Resample to weekly
        try:
            weekly = close.resample('W').last().dropna()
        except Exception:
            return None
        
        if len(weekly) < period + 5:
            return None
        
        # Calculate WMA
        weights = np.arange(1, period + 1)
        wma = weekly.rolling(window=period).apply(
            lambda x: np.dot(x, weights) / weights.sum(),
            raw=True
        )
        
        if len(wma.dropna()) < 5:
            return None
        
        current_wma = wma.iloc[-1]
        past_wma = wma.iloc[-5]
        
        if past_wma <= 0:
            return None
        
        slope = ((current_wma - past_wma) / past_wma) * 100
        return round(slope, 4)
    
    def _determine_regime(
        self,
        spy_vs_200ma_pct: float,
        vix: Optional[float],
        pct_above_200ma: Optional[float],
        spy_30w_slope: Optional[float]
    ) -> Tuple[MarketRegime, float]:
        """
        Determine regime using multiple signals.
        
        Returns (regime, confidence).
        """
        # Start with signals
        signals = {
            'bull': 0,
            'bear': 0,
            'high_vol': 0
        }
        
        # VIX override: HIGH_VOL regime if VIX > 30
        if vix is not None and vix >= self.VIX_HIGH:
            return MarketRegime.HIGH_VOL, 0.9
        
        # SPY vs 200 MA signal
        if spy_vs_200ma_pct >= self.BULL_SPY_ABOVE_200MA_PCT:
            signals['bull'] += 2
        elif spy_vs_200ma_pct <= self.BEAR_SPY_BELOW_200MA_PCT:
            signals['bear'] += 2
        
        # VIX level signal
        if vix is not None:
            if vix < self.VIX_LOW:
                signals['bull'] += 1
            elif vix >= self.VIX_ELEVATED:
                signals['bear'] += 1
        
        # Breadth signal
        if pct_above_200ma is not None:
            if pct_above_200ma >= self.BREADTH_BULL:
                signals['bull'] += 1
            elif pct_above_200ma <= self.BREADTH_BEAR:
                signals['bear'] += 1
        
        # WMA slope signal
        if spy_30w_slope is not None:
            if spy_30w_slope > 0.5:
                signals['bull'] += 1
            elif spy_30w_slope < -0.5:
                signals['bear'] += 1
        
        # Determine winner
        max_signal = max(signals.values())
        
        if max_signal == 0:
            return MarketRegime.NEUTRAL, 0.5
        
        if signals['bull'] > signals['bear']:
            confidence = min(0.95, 0.5 + signals['bull'] * 0.1)
            return MarketRegime.BULL, confidence
        elif signals['bear'] > signals['bull']:
            confidence = min(0.95, 0.5 + signals['bear'] * 0.1)
            return MarketRegime.BEAR, confidence
        else:
            return MarketRegime.NEUTRAL, 0.5
    
    def get_regime_history(
        self,
        lookback_days: int = 252,
        as_of_date: date = None
    ) -> pd.DataFrame:
        """
        Get historical regime classifications.
        
        Requires lake to be set.
        
        Returns DataFrame with columns: date, regime, confidence
        """
        if self.lake is None:
            logger.warning("Lake not set, cannot get regime history")
            return pd.DataFrame()
        
        # Get SPY data
        end_date = as_of_date.isoformat() if as_of_date else None
        spy_df = self.lake.get_symbol('SPY', end_date=end_date)
        
        if spy_df is None or len(spy_df) < 200:
            return pd.DataFrame()
        
        # Calculate regime for each day (last N days)
        results = []
        
        for i in range(min(lookback_days, len(spy_df) - 200)):
            idx = -(i + 1)
            historical_df = spy_df.iloc[:len(spy_df) + idx + 1]
            
            if len(historical_df) >= 200:
                state = self.classify(historical_df)
                results.append({
                    'date': state.as_of_date,
                    'regime': state.regime.value,
                    'confidence': state.confidence,
                    'spy_vs_200ma_pct': state.spy_vs_200ma_pct
                })
        
        if not results:
            return pd.DataFrame()
        
        df = pd.DataFrame(results)
        df = df.sort_values('date').reset_index(drop=True)
        
        return df


def get_current_regime(lake=None) -> RegimeState:
    """
    Convenience function to get current market regime.
    
    Args:
        lake: Optional DuckDBLake instance
        
    Returns:
        RegimeState
    """
    classifier = MarketRegimeClassifier(lake=lake)
    
    if lake is not None:
        spy_df = lake.get_symbol('SPY')
    else:
        # Fallback: try yfinance
        try:
            import yfinance as yf
            spy = yf.Ticker('SPY')
            spy_df = spy.history(period='2y')
        except Exception as e:
            logger.warning(f"Could not fetch SPY data: {e}")
            return RegimeState(
                regime=MarketRegime.NEUTRAL,
                confidence=0.0,
                spy_vs_200ma_pct=0.0,
                vix_level=None,
                pct_above_200ma=None,
                spy_30w_slope=None,
                as_of_date=date.today()
            )
    
    # Try to get VIX
    vix = None
    try:
        import yfinance as yf
        vix_ticker = yf.Ticker('^VIX')
        vix_df = vix_ticker.history(period='5d')
        if len(vix_df) > 0:
            vix = vix_df['Close'].iloc[-1]
    except Exception:
        pass
    
    return classifier.classify(spy_df, vix=vix)
