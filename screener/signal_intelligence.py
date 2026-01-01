"""
Signal Intelligence Module

FEATURES:
1. Signal Rationales - Human-readable explanations for WHY a signal triggered
2. Historical Pattern Matching - Find similar setups from the past with outcomes
3. Risk/Reward Visualization - Calculate and display R-multiples, targets, stops

Usage:
    from screener.signal_intelligence import (
        generate_signal_rationale,
        find_similar_patterns,
        calculate_risk_reward
    )

    # Get explanation for a signal
    rationale = generate_signal_rationale(scan_result)

    # Find historical matches
    matches = find_similar_patterns(symbol, signal_date, top_k=5)

    # Calculate risk/reward profile
    rr = calculate_risk_reward(entry=100, stop=95, targets=[110, 120, 130])
"""

import logging
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from enum import Enum
import numpy as np
import pandas as pd

from .duckdb_lake import DuckDBLake
from .feedback_loop import FeedbackStore, FeedbackLabel
from .features import compute_features_for_date, FEATURE_REGISTRY

logger = logging.getLogger(__name__)


# =============================================================================
# 1. SIGNAL RATIONALES
# =============================================================================

class SignalStrength(Enum):
    """Signal strength classification."""
    ELITE = "ELITE"          # 80+ confidence, all criteria met
    STRONG = "STRONG"        # 65-80 confidence, most criteria met
    MODERATE = "MODERATE"    # 50-65 confidence, key criteria met
    WEAK = "WEAK"            # <50 confidence, few criteria met


@dataclass
class RationaleComponent:
    """A single component of the signal rationale."""
    category: str           # 'stage', 'base', 'volume', 'relative_strength', 'risk'
    criterion: str          # Human-readable criterion name
    status: str             # 'bullish', 'bearish', 'neutral'
    score: float            # 0-100 contribution to overall confidence
    explanation: str        # Human-readable explanation
    data_point: Any = None  # The actual value that triggered this


@dataclass
class SignalRationale:
    """Complete rationale for a signal."""
    symbol: str
    signal_date: date
    overall_confidence: float
    signal_strength: SignalStrength
    thesis: str                              # One-sentence summary
    components: List[RationaleComponent]     # Detailed breakdown
    key_levels: Dict[str, float]            # support, resistance, stop, targets
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            'symbol': self.symbol,
            'signal_date': self.signal_date.isoformat() if self.signal_date else None,
            'overall_confidence': self.overall_confidence,
            'signal_strength': self.signal_strength.value,
            'thesis': self.thesis,
            'components': [asdict(c) for c in self.components],
            'key_levels': self.key_levels,
            'warnings': self.warnings
        }

    def to_text(self) -> str:
        """Generate human-readable rationale text."""
        lines = [
            f"{'='*60}",
            f"SIGNAL RATIONALE: {self.symbol}",
            f"{'='*60}",
            f"",
            f"STRENGTH: {self.signal_strength.value} ({self.overall_confidence:.0f}%)",
            f"",
            f"THESIS: {self.thesis}",
            f"",
            f"KEY LEVELS:",
        ]

        for level_name, level_value in self.key_levels.items():
            lines.append(f"  {level_name}: ${level_value:.2f}")

        lines.append("")
        lines.append("DETAILED BREAKDOWN:")
        lines.append("-" * 40)

        # Group by category
        categories = {}
        for comp in self.components:
            if comp.category not in categories:
                categories[comp.category] = []
            categories[comp.category].append(comp)

        status_symbols = {'bullish': '[+]', 'bearish': '[-]', 'neutral': '[~]'}

        for category, comps in categories.items():
            lines.append(f"\n{category.upper()}:")
            for comp in comps:
                symbol = status_symbols.get(comp.status, '[?]')
                lines.append(f"  {symbol} {comp.criterion}: {comp.explanation}")

        if self.warnings:
            lines.append("")
            lines.append("WARNINGS:")
            for warning in self.warnings:
                lines.append(f"  [!] {warning}")

        return "\n".join(lines)


def generate_signal_rationale(
    scan_result: Dict,
    price_df: pd.DataFrame = None,
    benchmark_df: pd.DataFrame = None
) -> SignalRationale:
    """
    Generate a human-readable rationale explaining WHY a signal triggered.

    Args:
        scan_result: Dict from scanner with all metrics
        price_df: OHLCV DataFrame for the symbol (optional, for extra analysis)
        benchmark_df: SPY DataFrame for relative strength (optional)

    Returns:
        SignalRationale with complete explanation
    """
    symbol = scan_result.get('symbol', 'UNKNOWN')
    confidence = scan_result.get('confidence', 0)

    components = []
    warnings = []

    # 1. STAGE ANALYSIS
    current_stage = scan_result.get('current_stage', 0)
    is_transitioning = scan_result.get('is_transitioning', False)

    if is_transitioning:
        components.append(RationaleComponent(
            category='stage',
            criterion='Stage Transition',
            status='bullish',
            score=25,
            explanation=f"Transitioning from Stage 4 (decline) to Stage 1 (accumulation)",
            data_point={'from_stage': 4, 'to_stage': 1}
        ))
    else:
        components.append(RationaleComponent(
            category='stage',
            criterion='Current Stage',
            status='neutral',
            score=0,
            explanation=f"Currently in Stage {current_stage}",
            data_point={'current_stage': current_stage}
        ))

    # 2. DECLINE ANALYSIS
    decline_pct = scan_result.get('decline_pct', 0)
    if decline_pct >= 50:
        components.append(RationaleComponent(
            category='stage',
            criterion='Prior Decline',
            status='bullish',
            score=15,
            explanation=f"Stock declined {decline_pct:.0f}% from peak - significant washout",
            data_point={'decline_pct': decline_pct}
        ))
    elif decline_pct >= 30:
        components.append(RationaleComponent(
            category='stage',
            criterion='Prior Decline',
            status='neutral',
            score=8,
            explanation=f"Stock declined {decline_pct:.0f}% from peak - moderate correction",
            data_point={'decline_pct': decline_pct}
        ))
    else:
        components.append(RationaleComponent(
            category='stage',
            criterion='Prior Decline',
            status='bearish',
            score=0,
            explanation=f"Only {decline_pct:.0f}% decline - may not be fully washed out",
            data_point={'decline_pct': decline_pct}
        ))
        warnings.append(f"Shallow decline ({decline_pct:.0f}%) may indicate more downside ahead")

    # 3. BASE QUALITY
    base_quality = scan_result.get('base_quality', 0)
    if base_quality >= 70:
        components.append(RationaleComponent(
            category='base',
            criterion='Base Formation',
            status='bullish',
            score=20,
            explanation=f"High-quality base formation (score: {base_quality:.0f})",
            data_point={'base_quality': base_quality}
        ))
    elif base_quality >= 50:
        components.append(RationaleComponent(
            category='base',
            criterion='Base Formation',
            status='neutral',
            score=10,
            explanation=f"Acceptable base formation (score: {base_quality:.0f})",
            data_point={'base_quality': base_quality}
        ))
    else:
        components.append(RationaleComponent(
            category='base',
            criterion='Base Formation',
            status='bearish',
            score=0,
            explanation=f"Weak base formation (score: {base_quality:.0f})",
            data_point={'base_quality': base_quality}
        ))
        warnings.append("Base formation is loose/sloppy - higher failure risk")

    # 4. VOLATILITY CONTRACTION
    volatility_contracting = scan_result.get('volatility_contracting', False)
    contraction_score = scan_result.get('contraction_score', 0)

    if volatility_contracting:
        components.append(RationaleComponent(
            category='base',
            criterion='Volatility Contraction',
            status='bullish',
            score=15,
            explanation=f"Volatility is contracting (VCP pattern) - score: {contraction_score:.0f}",
            data_point={'contraction_score': contraction_score}
        ))
    else:
        components.append(RationaleComponent(
            category='base',
            criterion='Volatility Contraction',
            status='neutral',
            score=5,
            explanation="No clear volatility contraction pattern",
            data_point={'contraction_score': contraction_score}
        ))

    # 5. VOLUME ANALYSIS
    volume_drying = scan_result.get('volume_drying', False)
    dryup_score = scan_result.get('dryup_score', 0)
    volume_pattern = scan_result.get('volume_pattern', 'unknown')

    if volume_drying:
        components.append(RationaleComponent(
            category='volume',
            criterion='Volume Dry-Up',
            status='bullish',
            score=15,
            explanation=f"Volume drying up in base (selling exhaustion) - score: {dryup_score:.0f}",
            data_point={'dryup_score': dryup_score, 'pattern': volume_pattern}
        ))
    else:
        components.append(RationaleComponent(
            category='volume',
            criterion='Volume Pattern',
            status='neutral',
            score=5,
            explanation=f"Volume pattern: {volume_pattern}",
            data_point={'pattern': volume_pattern}
        ))

    # 6. RELATIVE STRENGTH
    rs_score = scan_result.get('rs_score', 0)
    if rs_score >= 70:
        components.append(RationaleComponent(
            category='relative_strength',
            criterion='Relative Strength',
            status='bullish',
            score=10,
            explanation=f"Strong relative strength vs market (RS: {rs_score:.0f})",
            data_point={'rs_score': rs_score}
        ))
    elif rs_score >= 50:
        components.append(RationaleComponent(
            category='relative_strength',
            criterion='Relative Strength',
            status='neutral',
            score=5,
            explanation=f"Average relative strength (RS: {rs_score:.0f})",
            data_point={'rs_score': rs_score}
        ))
    else:
        components.append(RationaleComponent(
            category='relative_strength',
            criterion='Relative Strength',
            status='bearish',
            score=0,
            explanation=f"Weak relative strength - lagging market (RS: {rs_score:.0f})",
            data_point={'rs_score': rs_score}
        ))
        warnings.append("Stock is underperforming the market")

    # 7. WMA ANALYSIS
    wma_slope = scan_result.get('wma_slope', 0)
    if wma_slope > 0:
        components.append(RationaleComponent(
            category='stage',
            criterion='30-Week MA Slope',
            status='bullish',
            score=10,
            explanation=f"30-week MA turning up (slope: {wma_slope:.4f})",
            data_point={'wma_slope': wma_slope}
        ))
    elif wma_slope > -0.001:
        components.append(RationaleComponent(
            category='stage',
            criterion='30-Week MA Slope',
            status='neutral',
            score=5,
            explanation=f"30-week MA flattening (slope: {wma_slope:.4f})",
            data_point={'wma_slope': wma_slope}
        ))
    else:
        components.append(RationaleComponent(
            category='stage',
            criterion='30-Week MA Slope',
            status='bearish',
            score=0,
            explanation=f"30-week MA still declining (slope: {wma_slope:.4f})",
            data_point={'wma_slope': wma_slope}
        ))
        warnings.append("Moving average trend still negative")

    # KEY LEVELS
    support = scan_result.get('support_level', scan_result.get('trough_price', 0))
    resistance = scan_result.get('resistance_level', scan_result.get('peak_price', 0))
    current_price = scan_result.get('current_price', 0)

    key_levels = {
        'current_price': current_price,
        'support': support,
        'resistance': resistance,
    }

    # Calculate targets based on resistance
    if resistance > 0 and current_price > 0:
        key_levels['target_1'] = resistance  # First target = resistance
        key_levels['target_2'] = resistance * 1.15  # 15% above resistance
        key_levels['target_3'] = resistance * 1.30  # 30% above resistance

    # Calculate stop loss
    if support > 0:
        atr = scan_result.get('atr', current_price * 0.03)  # Default 3% if no ATR
        key_levels['stop_loss'] = support - atr

    # DETERMINE SIGNAL STRENGTH
    if confidence >= 80:
        strength = SignalStrength.ELITE
    elif confidence >= 65:
        strength = SignalStrength.STRONG
    elif confidence >= 50:
        strength = SignalStrength.MODERATE
    else:
        strength = SignalStrength.WEAK

    # GENERATE THESIS
    thesis = _generate_thesis(scan_result, components, strength)

    return SignalRationale(
        symbol=symbol,
        signal_date=date.today(),
        overall_confidence=confidence,
        signal_strength=strength,
        thesis=thesis,
        components=components,
        key_levels=key_levels,
        warnings=warnings
    )


def _generate_thesis(scan_result: Dict, components: List[RationaleComponent], strength: SignalStrength) -> str:
    """Generate a one-sentence thesis summarizing the signal."""
    symbol = scan_result.get('symbol', 'Stock')
    decline_pct = scan_result.get('decline_pct', 0)
    base_quality = scan_result.get('base_quality', 0)

    bullish_count = sum(1 for c in components if c.status == 'bullish')

    if strength == SignalStrength.ELITE:
        return f"{symbol} shows textbook Stage 4→1 transition after {decline_pct:.0f}% decline with high-quality base ({base_quality:.0f}) and strong technicals."
    elif strength == SignalStrength.STRONG:
        return f"{symbol} forming potential bottom after {decline_pct:.0f}% decline with {bullish_count} bullish factors supporting Stage 1 transition."
    elif strength == SignalStrength.MODERATE:
        return f"{symbol} showing early signs of bottoming after {decline_pct:.0f}% decline, but base quality ({base_quality:.0f}) needs monitoring."
    else:
        return f"{symbol} has declined {decline_pct:.0f}% but lacks clear Stage 1 transition signals - consider waiting for confirmation."


# =============================================================================
# 2. HISTORICAL PATTERN MATCHING
# =============================================================================

@dataclass
class HistoricalMatch:
    """A historical pattern that matches the current setup."""
    symbol: str
    signal_date: date
    similarity_score: float      # 0-100, higher = more similar
    outcome_label: str           # 'valid_breakout', 'failed_breakout', etc.
    outcome_return_pct: float    # Actual return if traded
    outcome_days: int            # Days held
    matching_features: Dict      # Features that matched
    diverging_features: Dict     # Features that differed

    def to_dict(self) -> Dict:
        return {
            'symbol': self.symbol,
            'signal_date': self.signal_date.isoformat() if self.signal_date else None,
            'similarity_score': self.similarity_score,
            'outcome_label': self.outcome_label,
            'outcome_return_pct': self.outcome_return_pct,
            'outcome_days': self.outcome_days,
            'matching_features': self.matching_features,
            'diverging_features': self.diverging_features
        }


@dataclass
class PatternMatchResult:
    """Result of historical pattern matching."""
    query_symbol: str
    query_date: date
    query_features: Dict
    matches: List[HistoricalMatch]
    historical_win_rate: float       # Win rate of similar patterns
    avg_winner_return: float         # Average return of winners
    avg_loser_return: float          # Average return of losers
    expected_value: float            # Expected value based on historical
    sample_size: int                 # Number of historical matches found

    def to_dict(self) -> Dict:
        return {
            'query_symbol': self.query_symbol,
            'query_date': self.query_date.isoformat() if self.query_date else None,
            'query_features': self.query_features,
            'matches': [m.to_dict() for m in self.matches],
            'historical_win_rate': self.historical_win_rate,
            'avg_winner_return': self.avg_winner_return,
            'avg_loser_return': self.avg_loser_return,
            'expected_value': self.expected_value,
            'sample_size': self.sample_size
        }


def find_similar_patterns(
    symbol: str,
    signal_date: date = None,
    features: Dict = None,
    top_k: int = 10,
    min_similarity: float = 60.0,
    db_path: str = "./screener/weinstein.duckdb"
) -> PatternMatchResult:
    """
    Find historical patterns similar to the current setup.

    Uses labeled feedback data to find past signals with similar characteristics
    and shows their actual outcomes.

    Args:
        symbol: Current symbol being analyzed
        signal_date: Date of current signal (default: today)
        features: Pre-computed features (optional, will compute if not provided)
        top_k: Maximum number of matches to return
        min_similarity: Minimum similarity score (0-100)
        db_path: Path to DuckDB database

    Returns:
        PatternMatchResult with similar historical patterns and statistics
    """
    if signal_date is None:
        signal_date = date.today()

    lake = DuckDBLake(db_path)

    # Get features for current signal
    if features is None:
        features = compute_features_for_date(symbol, signal_date, lake)

    if not features:
        logger.warning(f"Could not compute features for {symbol} at {signal_date}")
        return PatternMatchResult(
            query_symbol=symbol,
            query_date=signal_date,
            query_features={},
            matches=[],
            historical_win_rate=0,
            avg_winner_return=0,
            avg_loser_return=0,
            expected_value=0,
            sample_size=0
        )

    # Get historical labeled data with features
    feedback_store = FeedbackStore(db_path)
    historical_df, labels = feedback_store.get_training_dataset(
        exclude_unlabeled=True,
        recompute_features=True
    )

    if len(historical_df) == 0:
        logger.warning("No historical labeled data for pattern matching")
        return PatternMatchResult(
            query_symbol=symbol,
            query_date=signal_date,
            query_features=features,
            matches=[],
            historical_win_rate=0,
            avg_winner_return=0,
            avg_loser_return=0,
            expected_value=0,
            sample_size=0
        )

    # Calculate similarity scores
    matches = []
    feature_cols = [col for col in historical_df.columns if col in features]

    for idx, row in historical_df.iterrows():
        # Skip same symbol/date
        row_date = row.get('signal_date')
        if row.get('symbol') == symbol and row_date == signal_date:
            continue

        # Calculate similarity
        similarity, matching_features, diverging_features = _calculate_similarity(
            features, row.to_dict(), feature_cols
        )

        if similarity >= min_similarity:
            matches.append(HistoricalMatch(
                symbol=row.get('symbol', 'UNKNOWN'),
                signal_date=row_date if isinstance(row_date, date) else None,
                similarity_score=similarity,
                outcome_label=row.get('label', 'unknown'),
                outcome_return_pct=row.get('outcome_return_pct', 0) or 0,
                outcome_days=row.get('outcome_days', 0) or 0,
                matching_features=matching_features,
                diverging_features=diverging_features
            ))

    # Sort by similarity and take top_k
    matches.sort(key=lambda x: x.similarity_score, reverse=True)
    matches = matches[:top_k]

    # Calculate statistics
    positive_labels = {'valid_breakout', 'valid_base'}
    winners = [m for m in matches if m.outcome_label in positive_labels]
    losers = [m for m in matches if m.outcome_label not in positive_labels]

    win_rate = len(winners) / len(matches) * 100 if matches else 0
    avg_winner = np.mean([m.outcome_return_pct for m in winners]) if winners else 0
    avg_loser = np.mean([m.outcome_return_pct for m in losers]) if losers else 0

    # Expected value = (win_rate * avg_win) + ((1-win_rate) * avg_loss)
    expected_value = (win_rate/100 * avg_winner) + ((1-win_rate/100) * avg_loser)

    return PatternMatchResult(
        query_symbol=symbol,
        query_date=signal_date,
        query_features=features,
        matches=matches,
        historical_win_rate=win_rate,
        avg_winner_return=avg_winner,
        avg_loser_return=avg_loser,
        expected_value=expected_value,
        sample_size=len(matches)
    )


def _calculate_similarity(
    query_features: Dict,
    historical_features: Dict,
    feature_cols: List[str]
) -> Tuple[float, Dict, Dict]:
    """
    Calculate similarity between two feature sets.

    Uses normalized distance with feature weighting.
    Returns: (similarity_score, matching_features, diverging_features)
    """
    # Feature weights (importance for pattern matching)
    weights = {
        'decline_pct': 2.0,
        'base_quality': 2.0,
        'contraction_ratio': 1.5,
        'volume_dryup': 1.5,
        'rs_score': 1.0,
        'wma_slope': 1.0,
        'atr_pct': 0.5,
    }

    matching = {}
    diverging = {}
    total_weight = 0
    weighted_similarity = 0

    for col in feature_cols:
        query_val = query_features.get(col)
        hist_val = historical_features.get(col)

        if query_val is None or hist_val is None:
            continue

        weight = weights.get(col, 1.0)
        total_weight += weight

        # Calculate normalized difference
        if isinstance(query_val, (int, float)) and isinstance(hist_val, (int, float)):
            max_val = max(abs(query_val), abs(hist_val), 1)
            diff = abs(query_val - hist_val) / max_val
            feature_similarity = max(0, 1 - diff) * 100
        else:
            # Categorical comparison
            feature_similarity = 100 if query_val == hist_val else 0

        weighted_similarity += weight * feature_similarity

        if feature_similarity >= 70:
            matching[col] = {'query': query_val, 'historical': hist_val, 'similarity': feature_similarity}
        else:
            diverging[col] = {'query': query_val, 'historical': hist_val, 'similarity': feature_similarity}

    overall_similarity = weighted_similarity / total_weight if total_weight > 0 else 0

    return overall_similarity, matching, diverging


# =============================================================================
# 3. RISK/REWARD VISUALIZATION
# =============================================================================

@dataclass
class RiskRewardProfile:
    """Complete risk/reward analysis for a trade."""
    symbol: str
    entry_price: float
    stop_loss: float
    targets: List[float]

    # Calculated fields
    risk_amount: float           # Entry - Stop (in dollars)
    risk_pct: float              # Risk as % of entry
    r_multiples: List[float]     # R-multiple for each target
    reward_risk_ratios: List[float]  # Reward/Risk for each target

    # Position sizing recommendations
    account_risk_1pct: Dict      # Sizing for 1% account risk
    account_risk_2pct: Dict      # Sizing for 2% account risk

    # Probability-weighted (if historical data available)
    expected_r: float = 0        # Expected R based on historical win rate
    historical_win_rate: float = 0

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_text(self) -> str:
        """Generate ASCII risk/reward visualization."""
        lines = [
            f"{'='*60}",
            f"RISK/REWARD PROFILE: {self.symbol}",
            f"{'='*60}",
            "",
            f"Entry:     ${self.entry_price:.2f}",
            f"Stop Loss: ${self.stop_loss:.2f} ({self.risk_pct:.1f}% risk)",
            "",
            "TARGETS:",
        ]

        for i, (target, r_mult, rr) in enumerate(zip(self.targets, self.r_multiples, self.reward_risk_ratios)):
            reward_pct = ((target - self.entry_price) / self.entry_price) * 100
            lines.append(f"  T{i+1}: ${target:.2f} (+{reward_pct:.1f}%) | {r_mult:.1f}R | {rr:.1f}:1 R/R")

        lines.extend([
            "",
            "POSITION SIZING (per $100,000 account):",
            f"  1% Risk: {self.account_risk_1pct['shares']} shares (${self.account_risk_1pct['position_value']:,.0f})",
            f"  2% Risk: {self.account_risk_2pct['shares']} shares (${self.account_risk_2pct['position_value']:,.0f})",
        ])

        if self.historical_win_rate > 0:
            lines.extend([
                "",
                f"HISTORICAL EDGE (based on similar patterns):",
                f"  Win Rate: {self.historical_win_rate:.0f}%",
                f"  Expected R: {self.expected_r:.2f}R",
            ])

        # ASCII Chart
        lines.extend([
            "",
            "VISUAL:",
            self._generate_ascii_chart()
        ])

        return "\n".join(lines)

    def _generate_ascii_chart(self) -> str:
        """Generate ASCII price ladder visualization."""
        all_levels = [self.stop_loss, self.entry_price] + self.targets
        min_price = min(all_levels) * 0.95
        max_price = max(all_levels) * 1.05

        chart_height = 15
        price_range = max_price - min_price

        def price_to_row(price):
            return int((price - min_price) / price_range * (chart_height - 1))

        # Initialize chart
        chart = [[' ' for _ in range(40)] for _ in range(chart_height)]

        # Draw price axis
        for row in range(chart_height):
            chart[row][0] = '|'

        # Mark levels
        stop_row = price_to_row(self.stop_loss)
        entry_row = price_to_row(self.entry_price)

        if 0 <= stop_row < chart_height:
            for col in range(1, 20):
                chart[stop_row][col] = '-'
            chart[stop_row][20:35] = list(f" STOP ${self.stop_loss:.2f}")[:15]

        if 0 <= entry_row < chart_height:
            for col in range(1, 20):
                chart[entry_row][col] = '='
            chart[entry_row][20:37] = list(f" ENTRY ${self.entry_price:.2f}")[:17]

        for i, target in enumerate(self.targets):
            target_row = price_to_row(target)
            if 0 <= target_row < chart_height:
                for col in range(1, 20):
                    chart[target_row][col] = '+'
                chart[target_row][20:35] = list(f" T{i+1} ${target:.2f}")[:15]

        # Flip vertically (higher prices at top)
        chart = chart[::-1]

        return '\n'.join([''.join(row) for row in chart])


def calculate_risk_reward(
    symbol: str = "STOCK",
    entry_price: float = 100.0,
    stop_loss: float = None,
    targets: List[float] = None,
    atr: float = None,
    support_level: float = None,
    resistance_level: float = None,
    account_size: float = 100000.0,
    historical_win_rate: float = 0
) -> RiskRewardProfile:
    """
    Calculate complete risk/reward profile for a trade.

    Args:
        symbol: Stock ticker
        entry_price: Planned entry price
        stop_loss: Stop loss price (calculated from ATR if not provided)
        targets: List of price targets (calculated from resistance if not provided)
        atr: Average True Range (for stop calculation)
        support_level: Support level (alternative stop reference)
        resistance_level: Resistance level (for target calculation)
        account_size: Account size for position sizing
        historical_win_rate: Win rate from similar historical patterns

    Returns:
        RiskRewardProfile with complete analysis
    """
    # Calculate stop loss if not provided
    if stop_loss is None:
        if atr:
            stop_loss = entry_price - (2 * atr)  # 2 ATR stop
        elif support_level:
            stop_loss = support_level - (entry_price * 0.01)  # Just below support
        else:
            stop_loss = entry_price * 0.95  # Default 5% stop

    # Calculate targets if not provided
    if targets is None:
        targets = []
        if resistance_level:
            targets.append(resistance_level)
            targets.append(resistance_level * 1.15)
            targets.append(resistance_level * 1.30)
        else:
            # Default targets based on R-multiples
            risk = entry_price - stop_loss
            targets = [
                entry_price + (2 * risk),   # 2R
                entry_price + (3 * risk),   # 3R
                entry_price + (5 * risk),   # 5R
            ]

    # Calculate risk metrics
    risk_amount = entry_price - stop_loss
    risk_pct = (risk_amount / entry_price) * 100

    # Calculate R-multiples and reward/risk ratios
    r_multiples = []
    reward_risk_ratios = []

    for target in targets:
        reward = target - entry_price
        r_mult = reward / risk_amount if risk_amount > 0 else 0
        rr_ratio = reward / risk_amount if risk_amount > 0 else 0
        r_multiples.append(r_mult)
        reward_risk_ratios.append(rr_ratio)

    # Position sizing calculations
    def calc_position_size(risk_pct_of_account):
        dollar_risk = account_size * risk_pct_of_account
        shares = int(dollar_risk / risk_amount) if risk_amount > 0 else 0
        position_value = shares * entry_price
        return {
            'shares': shares,
            'position_value': position_value,
            'position_pct': (position_value / account_size) * 100,
            'dollar_risk': dollar_risk
        }

    # Expected R calculation
    expected_r = 0
    if historical_win_rate > 0 and len(r_multiples) > 0:
        avg_r = np.mean(r_multiples[:2])  # Use first 2 targets
        win_prob = historical_win_rate / 100
        loss_r = -1  # Lose 1R on stop
        expected_r = (win_prob * avg_r) + ((1 - win_prob) * loss_r)

    return RiskRewardProfile(
        symbol=symbol,
        entry_price=entry_price,
        stop_loss=stop_loss,
        targets=targets,
        risk_amount=risk_amount,
        risk_pct=risk_pct,
        r_multiples=r_multiples,
        reward_risk_ratios=reward_risk_ratios,
        account_risk_1pct=calc_position_size(0.01),
        account_risk_2pct=calc_position_size(0.02),
        expected_r=expected_r,
        historical_win_rate=historical_win_rate
    )


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def analyze_signal(
    scan_result: Dict,
    db_path: str = "./screener/weinstein.duckdb"
) -> Dict:
    """
    Complete signal analysis combining rationale, historical matching, and risk/reward.

    Args:
        scan_result: Dict from scanner
        db_path: Path to DuckDB database

    Returns:
        Dict with rationale, historical_matches, risk_reward
    """
    symbol = scan_result.get('symbol', 'UNKNOWN')

    # 1. Generate rationale
    rationale = generate_signal_rationale(scan_result)

    # 2. Find similar patterns
    pattern_match = find_similar_patterns(
        symbol=symbol,
        features=scan_result,
        top_k=5,
        db_path=db_path
    )

    # 3. Calculate risk/reward
    risk_reward = calculate_risk_reward(
        symbol=symbol,
        entry_price=scan_result.get('current_price', 100),
        atr=scan_result.get('atr'),
        support_level=scan_result.get('support_level'),
        resistance_level=scan_result.get('resistance_level'),
        historical_win_rate=pattern_match.historical_win_rate
    )

    return {
        'symbol': symbol,
        'rationale': rationale.to_dict(),
        'rationale_text': rationale.to_text(),
        'historical_matches': pattern_match.to_dict(),
        'risk_reward': risk_reward.to_dict(),
        'risk_reward_text': risk_reward.to_text()
    }


# =============================================================================
# CLI INTERFACE
# =============================================================================

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Signal Intelligence Analysis")
    parser.add_argument("--symbol", type=str, required=True, help="Stock symbol")
    parser.add_argument("--rationale", action="store_true", help="Show signal rationale")
    parser.add_argument("--similar", action="store_true", help="Find similar patterns")
    parser.add_argument("--risk-reward", action="store_true", help="Show risk/reward")
    parser.add_argument("--entry", type=float, help="Entry price for R/R calc")
    parser.add_argument("--stop", type=float, help="Stop loss for R/R calc")

    args = parser.parse_args()

    if args.risk_reward:
        entry = args.entry or 100
        stop = args.stop or 95
        rr = calculate_risk_reward(
            symbol=args.symbol,
            entry_price=entry,
            stop_loss=stop
        )
        print(rr.to_text())

    elif args.similar:
        result = find_similar_patterns(args.symbol, top_k=5)
        print(f"\n=== Similar Historical Patterns for {args.symbol} ===")
        print(f"Sample size: {result.sample_size}")
        print(f"Historical win rate: {result.historical_win_rate:.1f}%")
        print(f"Expected value: {result.expected_value:.1f}%")
        print("\nTop Matches:")
        for match in result.matches:
            print(f"  {match.symbol} ({match.signal_date}): "
                  f"{match.similarity_score:.0f}% similar -> {match.outcome_label} ({match.outcome_return_pct:.1f}%)")

    else:
        # Default: show mock rationale
        mock_result = {
            'symbol': args.symbol,
            'confidence': 72,
            'is_transitioning': True,
            'current_stage': 1,
            'decline_pct': 55,
            'base_quality': 68,
            'volatility_contracting': True,
            'contraction_score': 75,
            'volume_drying': True,
            'dryup_score': 70,
            'rs_score': 62,
            'wma_slope': 0.0012,
            'current_price': 45.50,
            'support_level': 42.00,
            'resistance_level': 52.00,
        }
        rationale = generate_signal_rationale(mock_result)
        print(rationale.to_text())
