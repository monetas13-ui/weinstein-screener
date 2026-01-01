"""
Edge Optimizer Module

Enhances the base Weinstein screening with backtested optimizations:
1. Probability-weighted scoring based on historical win rates
2. Breakout confirmation detection (Stage 1→2 triggers)
3. Risk management with calculated stop levels
4. Position sizing recommendations
5. Entry trigger alerts

Based on backtest findings:
- Base Quality >= 70: 90.9% win rate
- Tight Base (box <= 15%): 87% win rate
- Decline 60-70%: 90.9% win rate
- Average winner: +25.7%, Average loser: -35.9%
- Average weeks to breakout: 10.7
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from datetime import datetime, timedelta
from enum import Enum

from .weinstein import (
    resample_to_weekly,
    calculate_30wma,
    calculate_wma_slope,
    detect_stage,
    calculate_volume_pattern,
)
from . import config


class SignalStrength(Enum):
    """Signal strength classification based on backtested probabilities."""
    ELITE = "elite"      # 85%+ expected win rate
    STRONG = "strong"    # 75-85% expected win rate
    MODERATE = "moderate"  # 65-75% expected win rate
    WEAK = "weak"        # < 65% expected win rate


class EntryTrigger(Enum):
    """Entry trigger types for position management."""
    WATCHLIST = "watchlist"           # Add to watchlist, no entry yet
    STARTER = "starter"               # Small starter position (25%)
    ADD = "add"                       # Add to position (50%)
    FULL = "full"                     # Full position on breakout confirmation
    EXIT = "exit"                     # Exit signal


@dataclass
class EdgeScore:
    """Enhanced scoring with probability weighting."""
    symbol: str

    # Core metrics
    base_quality: float
    decline_pct: float
    box_height_pct: float
    volatility_contracting: bool
    volume_drying: bool

    # Probability-weighted score (0-100)
    edge_score: float
    expected_win_rate: float
    signal_strength: SignalStrength

    # Risk management
    support_level: float
    resistance_level: float
    stop_loss: float
    stop_loss_pct: float
    risk_reward_ratio: float

    # Position sizing
    suggested_position_size: float  # 0-1 (percentage of max position)
    entry_trigger: EntryTrigger

    # Breakout detection
    breakout_proximity: float  # 0-100, how close to breakout
    days_in_base: int
    volume_trend: str  # 'accumulating', 'neutral', 'distributing'

    # Expected outcomes (based on backtest)
    expected_gain: float
    expected_loss: float
    expected_weeks_to_breakout: int

    def to_dict(self) -> dict:
        return {
            'symbol': self.symbol,
            'edge_score': round(self.edge_score, 1),
            'expected_win_rate': round(self.expected_win_rate, 1),
            'signal_strength': self.signal_strength.value,
            'base_quality': round(self.base_quality, 1),
            'decline_pct': round(self.decline_pct, 1),
            'box_height_pct': round(self.box_height_pct, 1),
            'support_level': round(self.support_level, 2),
            'resistance_level': round(self.resistance_level, 2),
            'stop_loss': round(self.stop_loss, 2),
            'stop_loss_pct': round(self.stop_loss_pct, 1),
            'risk_reward_ratio': round(self.risk_reward_ratio, 2),
            'suggested_position_size': round(self.suggested_position_size, 2),
            'entry_trigger': self.entry_trigger.value,
            'breakout_proximity': round(self.breakout_proximity, 1),
            'volume_trend': self.volume_trend,
            'expected_gain': round(self.expected_gain, 1),
            'expected_loss': round(self.expected_loss, 1),
            'expected_weeks_to_breakout': self.expected_weeks_to_breakout,
        }


@dataclass
class BreakoutAlert:
    """Alert for breakout confirmation."""
    symbol: str
    alert_type: str  # 'approaching', 'testing', 'confirmed', 'failed'
    current_price: float
    resistance_level: float
    volume_confirmation: bool
    wma_slope_turning: bool
    message: str
    urgency: str  # 'low', 'medium', 'high'
    timestamp: datetime = field(default_factory=datetime.now)


# Backtest-derived probability weights
PROBABILITY_WEIGHTS = {
    'base_quality_70+': 0.909,    # 90.9% win rate
    'base_quality_60+': 0.763,    # 76.3% win rate
    'base_quality_50+': 0.769,    # 76.9% win rate
    'tight_base_15': 0.870,       # 87% win rate
    'decline_60_70': 0.909,       # 90.9% win rate
    'decline_30_40': 0.889,       # 88.9% win rate
    'baseline': 0.750,            # 75% baseline win rate
}

# Expected outcomes from backtest
EXPECTED_OUTCOMES = {
    'avg_winner_gain': 25.7,
    'avg_loser_loss': -35.9,
    'avg_weeks_to_breakout': 10.7,
    'median_weeks_to_breakout': 7,
}


def calculate_expected_win_rate(
    base_quality: float,
    decline_pct: float,
    box_height_pct: float,
    volatility_contracting: bool = False
) -> float:
    """
    Calculate expected win rate based on backtested probabilities.

    Uses weighted combination of factors that showed highest predictive power.
    """
    probabilities = []
    weights = []

    # Base quality tiers (strongest predictor)
    if base_quality >= 70:
        probabilities.append(0.909)
        weights.append(3.0)
    elif base_quality >= 60:
        probabilities.append(0.763)
        weights.append(2.0)
    elif base_quality >= 50:
        probabilities.append(0.769)
        weights.append(1.5)
    else:
        probabilities.append(0.741)
        weights.append(1.0)

    # Tight base (very strong predictor)
    if 0 < box_height_pct <= 15:
        probabilities.append(0.870)
        weights.append(2.5)
    elif 0 < box_height_pct <= 25:
        probabilities.append(0.800)
        weights.append(1.5)

    # Decline depth sweet spot
    if -70 <= decline_pct < -60:
        probabilities.append(0.909)
        weights.append(2.0)
    elif -40 <= decline_pct < -30:
        probabilities.append(0.889)
        weights.append(1.5)
    elif decline_pct <= -70:
        probabilities.append(0.761)
        weights.append(1.0)

    # Calculate weighted average
    if probabilities:
        total_weight = sum(weights)
        weighted_prob = sum(p * w for p, w in zip(probabilities, weights)) / total_weight
        return weighted_prob * 100

    return 75.0  # Baseline


def calculate_edge_score(
    base_quality: float,
    decline_pct: float,
    box_height_pct: float,
    volatility_contracting: bool,
    volume_drying: bool,
    wma_slope: float,
    rs_score: float = 50
) -> float:
    """
    Calculate enhanced edge score (0-100) incorporating backtest learnings.

    This score predicts the quality of the setup, not just whether it's
    a Stage 4→1 transition.
    """
    score = 0

    # Base Quality (35 points max) - strongest predictor
    if base_quality >= 70:
        score += 35
    elif base_quality >= 60:
        score += 28
    elif base_quality >= 50:
        score += 22
    elif base_quality >= 40:
        score += 15
    else:
        score += base_quality / 40 * 10

    # Box Tightness (25 points max) - second strongest
    if 0 < box_height_pct <= 10:
        score += 25
    elif 0 < box_height_pct <= 15:
        score += 22
    elif 0 < box_height_pct <= 20:
        score += 18
    elif 0 < box_height_pct <= 30:
        score += 12
    else:
        score += max(0, 10 - box_height_pct / 10)

    # Decline Depth (15 points max) - sweet spot 60-70%
    abs_decline = abs(decline_pct)
    if 60 <= abs_decline <= 70:
        score += 15
    elif 50 <= abs_decline < 60:
        score += 12
    elif 70 < abs_decline <= 80:
        score += 11
    elif 40 <= abs_decline < 50:
        score += 10
    elif abs_decline > 80:
        score += 8
    else:
        score += max(0, abs_decline / 10)

    # WMA Slope Flattening (10 points max)
    slope_score = max(0, 10 - abs(wma_slope) * 1000)
    score += min(10, slope_score)

    # Volatility Contraction (8 points)
    if volatility_contracting:
        score += 8

    # Volume Dry-up (7 points)
    if volume_drying:
        score += 7

    return min(100, score)


def classify_signal_strength(expected_win_rate: float) -> SignalStrength:
    """Classify signal strength based on expected win rate."""
    if expected_win_rate >= 85:
        return SignalStrength.ELITE
    elif expected_win_rate >= 75:
        return SignalStrength.STRONG
    elif expected_win_rate >= 65:
        return SignalStrength.MODERATE
    else:
        return SignalStrength.WEAK


def calculate_stop_loss(
    current_price: float,
    support_level: float,
    atr: float = None,
    method: str = 'support'
) -> Tuple[float, float]:
    """
    Calculate stop loss level.

    Methods:
    - 'support': Below support level (default)
    - 'atr': ATR-based stop
    - 'percentage': Fixed percentage

    Returns:
        Tuple of (stop_price, stop_percentage)
    """
    if method == 'support' and support_level > 0:
        # 3% below support to avoid false triggers
        stop_price = support_level * 0.97
    elif method == 'atr' and atr:
        # 2 ATR below current price
        stop_price = current_price - (2 * atr)
    else:
        # Default: 8% below current price
        stop_price = current_price * 0.92

    stop_pct = (stop_price - current_price) / current_price * 100
    return stop_price, stop_pct


def calculate_risk_reward(
    current_price: float,
    stop_loss: float,
    target_gain_pct: float = 25.7  # Average winner gain from backtest
) -> float:
    """Calculate risk/reward ratio."""
    risk = abs(current_price - stop_loss)
    reward = current_price * (target_gain_pct / 100)

    if risk > 0:
        return reward / risk
    return 0


def calculate_position_size(
    edge_score: float,
    expected_win_rate: float,
    risk_reward_ratio: float,
    signal_strength: SignalStrength
) -> float:
    """
    Calculate suggested position size (0-1 scale).

    Higher edge scores and better risk/reward = larger positions.
    """
    # Base size on signal strength
    base_sizes = {
        SignalStrength.ELITE: 1.0,
        SignalStrength.STRONG: 0.75,
        SignalStrength.MODERATE: 0.5,
        SignalStrength.WEAK: 0.25,
    }
    base_size = base_sizes.get(signal_strength, 0.25)

    # Adjust for risk/reward
    if risk_reward_ratio >= 2.0:
        rr_multiplier = 1.0
    elif risk_reward_ratio >= 1.5:
        rr_multiplier = 0.85
    elif risk_reward_ratio >= 1.0:
        rr_multiplier = 0.7
    else:
        rr_multiplier = 0.5

    # Adjust for edge score
    edge_multiplier = edge_score / 100

    final_size = base_size * rr_multiplier * edge_multiplier
    return min(1.0, max(0.1, final_size))


def determine_entry_trigger(
    signal_strength: SignalStrength,
    breakout_proximity: float,
    volume_confirmation: bool
) -> EntryTrigger:
    """Determine appropriate entry trigger based on conditions."""

    if breakout_proximity >= 90 and volume_confirmation:
        return EntryTrigger.FULL
    elif breakout_proximity >= 75:
        return EntryTrigger.ADD
    elif signal_strength in [SignalStrength.ELITE, SignalStrength.STRONG]:
        return EntryTrigger.STARTER
    else:
        return EntryTrigger.WATCHLIST


def calculate_breakout_proximity(
    df: pd.DataFrame,
    resistance_level: float
) -> float:
    """
    Calculate how close price is to breaking out (0-100).

    100 = at resistance
    0 = far from resistance
    """
    if resistance_level <= 0:
        return 0

    close = df['close'] if 'close' in df.columns else df['Close']
    current_price = close.iloc[-1]

    # Find recent low
    recent_low = close.tail(20).min()

    # Calculate proximity
    range_size = resistance_level - recent_low
    if range_size <= 0:
        return 100

    current_position = current_price - recent_low
    proximity = (current_position / range_size) * 100

    return min(100, max(0, proximity))


def detect_volume_trend(df: pd.DataFrame, lookback: int = 10) -> str:
    """Detect recent volume trend for accumulation/distribution."""
    volume = df['volume'] if 'volume' in df.columns else df['Volume']
    close = df['close'] if 'close' in df.columns else df['Close']

    if len(df) < lookback * 2:
        return 'neutral'

    recent = df.tail(lookback)
    prior = df.iloc[-(lookback*2):-lookback]

    # Calculate up-day and down-day volume
    recent_up_vol = volume[close > close.shift(1)].tail(lookback).sum()
    recent_down_vol = volume[close < close.shift(1)].tail(lookback).sum()

    if recent_down_vol > 0:
        ratio = recent_up_vol / recent_down_vol
        if ratio > 1.3:
            return 'accumulating'
        elif ratio < 0.7:
            return 'distributing'

    return 'neutral'


def analyze_edge(
    symbol: str,
    df: pd.DataFrame,
    metrics: dict
) -> EdgeScore:
    """
    Comprehensive edge analysis for a Stage 4→1 candidate.

    Args:
        symbol: Stock ticker
        df: OHLCV DataFrame
        metrics: Metrics from detect_stage4_to_stage1_transition

    Returns:
        EdgeScore with full analysis
    """
    # Extract metrics
    base_quality = metrics.get('base_quality', 50)
    decline_pct = metrics.get('decline_pct', -50)
    box_height_pct = metrics.get('box_height_pct', 20)
    volatility_contracting = metrics.get('volatility_contracting', False)
    volume_drying = metrics.get('volume_drying', False)
    wma_slope = metrics.get('wma_slope', 0)
    support_level = metrics.get('support_level', 0)
    resistance_level = metrics.get('resistance_level', 0)
    current_price = metrics.get('current_price', 0)
    rs_score = metrics.get('rs_score', 50)

    # Calculate expected win rate
    expected_win_rate = calculate_expected_win_rate(
        base_quality, decline_pct, box_height_pct, volatility_contracting
    )

    # Calculate edge score
    edge_score = calculate_edge_score(
        base_quality, decline_pct, box_height_pct,
        volatility_contracting, volume_drying, wma_slope, rs_score
    )

    # Classify signal strength
    signal_strength = classify_signal_strength(expected_win_rate)

    # Calculate stop loss
    stop_loss, stop_loss_pct = calculate_stop_loss(
        current_price, support_level, method='support'
    )

    # Calculate risk/reward
    risk_reward = calculate_risk_reward(
        current_price, stop_loss, EXPECTED_OUTCOMES['avg_winner_gain']
    )

    # Calculate position size
    position_size = calculate_position_size(
        edge_score, expected_win_rate, risk_reward, signal_strength
    )

    # Calculate breakout proximity
    breakout_proximity = calculate_breakout_proximity(df, resistance_level)

    # Detect volume trend
    volume_trend = detect_volume_trend(df)

    # Determine entry trigger
    volume_confirmation = volume_trend == 'accumulating'
    entry_trigger = determine_entry_trigger(
        signal_strength, breakout_proximity, volume_confirmation
    )

    # Calculate days in base
    weekly = resample_to_weekly(df)
    wma = calculate_30wma(weekly)
    slope = calculate_wma_slope(wma)
    stages = detect_stage(weekly, wma, slope)

    # Count recent Stage 1 weeks
    recent_stage1 = 0
    for stage in reversed(stages.values):
        if stage == 1:
            recent_stage1 += 1
        else:
            break
    days_in_base = recent_stage1 * 7

    return EdgeScore(
        symbol=symbol,
        base_quality=base_quality,
        decline_pct=decline_pct,
        box_height_pct=box_height_pct,
        volatility_contracting=volatility_contracting,
        volume_drying=volume_drying,
        edge_score=edge_score,
        expected_win_rate=expected_win_rate,
        signal_strength=signal_strength,
        support_level=support_level,
        resistance_level=resistance_level,
        stop_loss=stop_loss,
        stop_loss_pct=stop_loss_pct,
        risk_reward_ratio=risk_reward,
        suggested_position_size=position_size,
        entry_trigger=entry_trigger,
        breakout_proximity=breakout_proximity,
        days_in_base=days_in_base,
        volume_trend=volume_trend,
        expected_gain=EXPECTED_OUTCOMES['avg_winner_gain'],
        expected_loss=EXPECTED_OUTCOMES['avg_loser_loss'],
        expected_weeks_to_breakout=int(EXPECTED_OUTCOMES['avg_weeks_to_breakout']),
    )


def check_breakout_confirmation(
    df: pd.DataFrame,
    resistance_level: float,
    volume_avg_period: int = 20
) -> BreakoutAlert:
    """
    Check if price is confirming a breakout from Stage 1.

    Breakout confirmation requires:
    1. Price closes above resistance
    2. Volume > 1.5x average
    3. WMA slope turning positive
    """
    close = df['close'] if 'close' in df.columns else df['Close']
    volume = df['volume'] if 'volume' in df.columns else df['Volume']

    current_price = close.iloc[-1]
    current_volume = volume.iloc[-1]
    avg_volume = volume.tail(volume_avg_period).mean()

    # Check WMA slope
    weekly = resample_to_weekly(df)
    wma = calculate_30wma(weekly)
    slope = calculate_wma_slope(wma)
    current_slope = slope.iloc[-1] if len(slope) > 0 else 0
    wma_turning = current_slope > -0.001  # Nearly flat or positive

    # Volume confirmation
    volume_confirm = current_volume > avg_volume * 1.5

    # Determine alert type
    price_vs_resistance = (current_price - resistance_level) / resistance_level * 100

    if price_vs_resistance > 3 and volume_confirm and wma_turning:
        alert_type = 'confirmed'
        urgency = 'high'
        message = f"BREAKOUT CONFIRMED: Price {price_vs_resistance:.1f}% above resistance with volume confirmation"
    elif price_vs_resistance > 0 and volume_confirm:
        alert_type = 'testing'
        urgency = 'high'
        message = f"Testing resistance with strong volume - watch for follow-through"
    elif price_vs_resistance > -3:
        alert_type = 'approaching'
        urgency = 'medium'
        message = f"Approaching resistance at ${resistance_level:.2f}"
    elif price_vs_resistance < -10:
        alert_type = 'failed'
        urgency = 'low'
        message = "Below support zone - pattern may be failing"
    else:
        alert_type = 'approaching'
        urgency = 'low'
        message = "Building base, watching for breakout"

    return BreakoutAlert(
        symbol="",  # Will be set by caller
        alert_type=alert_type,
        current_price=current_price,
        resistance_level=resistance_level,
        volume_confirmation=volume_confirm,
        wma_slope_turning=wma_turning,
        message=message,
        urgency=urgency,
    )


def generate_trade_plan(edge: EdgeScore) -> str:
    """Generate a structured trade plan for a candidate."""
    plan = f"""
=== TRADE PLAN: {edge.symbol} ===

SIGNAL: {edge.signal_strength.value.upper()} ({edge.expected_win_rate:.0f}% expected win rate)
EDGE SCORE: {edge.edge_score:.0f}/100

ENTRY STRATEGY:
- Entry Trigger: {edge.entry_trigger.value.upper()}
- Position Size: {edge.suggested_position_size*100:.0f}% of max position
- Breakout Proximity: {edge.breakout_proximity:.0f}%

RISK MANAGEMENT:
- Stop Loss: ${edge.stop_loss:.2f} ({edge.stop_loss_pct:.1f}%)
- Support: ${edge.support_level:.2f}
- Resistance: ${edge.resistance_level:.2f}
- Risk/Reward: {edge.risk_reward_ratio:.1f}:1

EXPECTED OUTCOMES (based on backtesting):
- Win Rate: {edge.expected_win_rate:.0f}%
- Avg Winner: +{edge.expected_gain:.0f}%
- Avg Loser: {edge.expected_loss:.0f}%
- Expected Time to Breakout: ~{edge.expected_weeks_to_breakout} weeks

SETUP QUALITY:
- Base Quality: {edge.base_quality:.0f}
- Decline from Peak: {edge.decline_pct:.0f}%
- Box Tightness: {edge.box_height_pct:.0f}%
- Volume Trend: {edge.volume_trend}
- Days in Base: {edge.days_in_base}

ACTION:
"""

    if edge.entry_trigger == EntryTrigger.FULL:
        plan += "  -> ENTER FULL POSITION - Breakout confirmed with volume"
    elif edge.entry_trigger == EntryTrigger.ADD:
        plan += "  -> ADD TO POSITION - Near breakout, accumulate"
    elif edge.entry_trigger == EntryTrigger.STARTER:
        plan += "  -> STARTER POSITION - Quality setup, begin accumulating"
    else:
        plan += "  -> WATCHLIST ONLY - Wait for better entry trigger"

    return plan


def rank_by_edge(edges: List[EdgeScore]) -> List[EdgeScore]:
    """Rank candidates by edge score, with ELITE signals first."""
    def sort_key(e):
        strength_order = {
            SignalStrength.ELITE: 0,
            SignalStrength.STRONG: 1,
            SignalStrength.MODERATE: 2,
            SignalStrength.WEAK: 3,
        }
        return (strength_order.get(e.signal_strength, 4), -e.edge_score)

    return sorted(edges, key=sort_key)


def filter_actionable(edges: List[EdgeScore]) -> List[EdgeScore]:
    """Filter to only actionable signals (not just watchlist)."""
    return [e for e in edges if e.entry_trigger != EntryTrigger.WATCHLIST]


def calculate_portfolio_risk(
    edges: List[EdgeScore],
    portfolio_value: float,
    max_risk_per_trade_pct: float = 2.0
) -> Dict:
    """
    Calculate portfolio-level risk metrics.

    Args:
        edges: List of EdgeScore objects for positions
        portfolio_value: Total portfolio value
        max_risk_per_trade_pct: Maximum risk per trade (% of portfolio)

    Returns:
        Dict with risk metrics
    """
    total_positions = len(edges)
    total_risk = 0
    position_sizes = []

    for edge in edges:
        # Calculate dollar risk per position
        position_value = portfolio_value * edge.suggested_position_size / total_positions
        dollar_risk = position_value * abs(edge.stop_loss_pct) / 100
        total_risk += dollar_risk
        position_sizes.append(position_value)

    return {
        'total_positions': total_positions,
        'total_risk_dollars': round(total_risk, 2),
        'total_risk_pct': round(total_risk / portfolio_value * 100, 2),
        'avg_position_size': round(np.mean(position_sizes), 2) if position_sizes else 0,
        'avg_expected_win_rate': round(np.mean([e.expected_win_rate for e in edges]), 1) if edges else 0,
    }
