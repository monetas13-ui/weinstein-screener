"""
Volatility-Based Position Sizing (Risk Parity)

PROBLEM: Equal dollar positions mean volatile stocks dominate portfolio risk.
A $10K position in TSLA (high vol) has 3x the risk of $10K in JNJ (low vol).

SOLUTION: Size positions inversely to volatility so each contributes equal risk.

Formula:
    position_size = (account_equity * risk_per_trade) / (ATR * atr_multiplier)

    Where:
    - risk_per_trade: e.g., 1% of account
    - ATR: Average True Range (14-day default)
    - atr_multiplier: How many ATRs to risk (default 2.0)

Usage:
    from screener.volatility_sizing import (
        calculate_position_size,
        get_atr,
        VolatilitySizer
    )

    # Quick calculation
    shares = calculate_position_size(
        account_equity=100000,
        current_price=150.00,
        atr=5.50,
        risk_pct=0.01,  # 1% risk per trade
        atr_multiplier=2.0
    )

    # Using the sizer class
    sizer = VolatilitySizer(account_equity=100000)
    position = sizer.size_position('AAPL', current_price=150.00, stop_loss=142.50)
"""

import logging
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

# Default position sizing parameters
DEFAULT_RISK_PER_TRADE = 0.01  # 1% of account per trade
DEFAULT_ATR_PERIOD = 14  # Days for ATR calculation
DEFAULT_ATR_MULTIPLIER = 2.0  # Stop loss at 2 ATRs
DEFAULT_MAX_POSITION_PCT = 0.10  # Max 10% of account in one position
DEFAULT_MIN_POSITION_PCT = 0.01  # Min 1% of account (avoid dust positions)


# =============================================================================
# ATR Calculation
# =============================================================================

def calculate_atr(df: pd.DataFrame, period: int = DEFAULT_ATR_PERIOD) -> pd.Series:
    """
    Calculate Average True Range (ATR).

    True Range = max(
        high - low,
        abs(high - prev_close),
        abs(low - prev_close)
    )

    ATR = EMA(True Range, period)

    Args:
        df: DataFrame with High, Low, Close columns
        period: ATR period (default 14)

    Returns:
        Series of ATR values
    """
    high = df['High'] if 'High' in df.columns else df['high']
    low = df['Low'] if 'Low' in df.columns else df['low']
    close = df['Close'] if 'Close' in df.columns else df['close']

    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = abs(high - prev_close)
    tr3 = abs(low - prev_close)

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.ewm(span=period, adjust=False).mean()

    return atr


def get_atr(df: pd.DataFrame, period: int = DEFAULT_ATR_PERIOD) -> float:
    """Get the most recent ATR value."""
    atr_series = calculate_atr(df, period)
    return atr_series.iloc[-1] if len(atr_series) > 0 else 0.0


def get_atr_percent(df: pd.DataFrame, period: int = DEFAULT_ATR_PERIOD) -> float:
    """Get ATR as a percentage of current price."""
    atr = get_atr(df, period)
    close = df['Close'].iloc[-1] if 'Close' in df.columns else df['close'].iloc[-1]
    return (atr / close) * 100 if close > 0 else 0.0


# =============================================================================
# Position Sizing
# =============================================================================

@dataclass
class PositionSize:
    """Result of position sizing calculation."""
    symbol: str
    shares: int
    position_value: float
    position_pct: float  # % of account
    risk_amount: float  # Dollar risk
    stop_loss: float
    atr: float
    atr_pct: float  # ATR as % of price
    notes: str = ""


def calculate_position_size(
    account_equity: float,
    current_price: float,
    atr: float,
    risk_pct: float = DEFAULT_RISK_PER_TRADE,
    atr_multiplier: float = DEFAULT_ATR_MULTIPLIER,
    max_position_pct: float = DEFAULT_MAX_POSITION_PCT,
    min_position_pct: float = DEFAULT_MIN_POSITION_PCT,
    avg_volume_10d: int = None,
    max_volume_pct: float = 0.02
) -> Tuple[int, float, str]:
    """
    Calculate position size based on volatility (Risk Parity) with liquidity constraints.

    The key insight: We want each position to contribute equal RISK,
    not equal DOLLARS. So we size inversely to volatility.

    Liquidity Constraint: Position size never exceeds max_volume_pct of
    average daily volume to prevent slippage on entry/exit.

    Args:
        account_equity: Total account value
        current_price: Current stock price
        atr: Average True Range (in dollars)
        risk_pct: Fraction of account to risk (e.g., 0.01 = 1%)
        atr_multiplier: Number of ATRs for stop loss distance
        max_position_pct: Maximum position as fraction of account
        min_position_pct: Minimum position as fraction of account
        avg_volume_10d: 10-day average daily volume (for liquidity cap)
        max_volume_pct: Max position as % of daily volume (default 2%)

    Returns:
        Tuple of (shares, stop_loss_price, notes)
    """
    notes = []

    if current_price <= 0 or atr <= 0:
        return 0, 0.0, "Invalid price or ATR"

    # Calculate risk per share (stop distance)
    risk_per_share = atr * atr_multiplier
    stop_loss = current_price - risk_per_share

    # Calculate dollar risk budget
    dollar_risk = account_equity * risk_pct

    # Calculate shares based on risk budget
    # shares = dollar_risk / risk_per_share
    raw_shares = dollar_risk / risk_per_share

    # Calculate position value
    position_value = raw_shares * current_price
    position_pct = position_value / account_equity

    # Apply position size limits
    if position_pct > max_position_pct:
        notes.append(f"Capped from {position_pct:.1%} to {max_position_pct:.1%}")
        position_value = account_equity * max_position_pct
        raw_shares = position_value / current_price

    # Apply liquidity constraint (Task 2.2)
    if avg_volume_10d is not None and avg_volume_10d > 0:
        max_shares_liquidity = int(avg_volume_10d * max_volume_pct)
        if raw_shares > max_shares_liquidity:
            notes.append(
                f"Liquidity cap: {int(raw_shares)} -> {max_shares_liquidity} shares "
                f"({max_volume_pct:.0%} of {avg_volume_10d:,} avg vol)"
            )
            raw_shares = max_shares_liquidity

    if position_pct < min_position_pct:
        notes.append("Position too small, skipping")
        return 0, stop_loss, "Position too small"

    shares = int(raw_shares)
    if shares <= 0:
        return 0, stop_loss, "Calculated 0 shares"

    return shares, stop_loss, "; ".join(notes) if notes else ""


def calculate_stop_from_atr(
    current_price: float,
    atr: float,
    atr_multiplier: float = DEFAULT_ATR_MULTIPLIER,
    side: str = 'long'
) -> float:
    """
    Calculate stop loss price based on ATR.

    Args:
        current_price: Entry price
        atr: Average True Range
        atr_multiplier: Number of ATRs for stop distance
        side: 'long' or 'short'

    Returns:
        Stop loss price
    """
    stop_distance = atr * atr_multiplier

    if side == 'long':
        return current_price - stop_distance
    else:  # short
        return current_price + stop_distance


# =============================================================================
# Volatility Sizer Class
# =============================================================================

class VolatilitySizer:
    """
    Position sizer using volatility-based (Risk Parity) methodology.

    Each position is sized so that the dollar risk is equal across positions,
    regardless of the stock's volatility or price.
    """

    def __init__(
        self,
        account_equity: float,
        risk_per_trade: float = DEFAULT_RISK_PER_TRADE,
        atr_period: int = DEFAULT_ATR_PERIOD,
        atr_multiplier: float = DEFAULT_ATR_MULTIPLIER,
        max_position_pct: float = DEFAULT_MAX_POSITION_PCT,
        min_position_pct: float = DEFAULT_MIN_POSITION_PCT,
        max_portfolio_risk: float = 0.06  # Max 6% total portfolio risk
    ):
        self.account_equity = account_equity
        self.risk_per_trade = risk_per_trade
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.max_position_pct = max_position_pct
        self.min_position_pct = min_position_pct
        self.max_portfolio_risk = max_portfolio_risk

        # Track open positions for portfolio risk
        self.open_positions: Dict[str, PositionSize] = {}

    @property
    def current_portfolio_risk(self) -> float:
        """Calculate total portfolio risk from open positions."""
        total_risk = sum(p.risk_amount for p in self.open_positions.values())
        return total_risk / self.account_equity if self.account_equity > 0 else 0

    @property
    def remaining_risk_budget(self) -> float:
        """How much more risk can we take on."""
        return max(0, self.max_portfolio_risk - self.current_portfolio_risk)

    def size_position(
        self,
        symbol: str,
        current_price: float,
        df: pd.DataFrame = None,
        atr: float = None,
        stop_loss: float = None
    ) -> PositionSize:
        """
        Calculate position size for a symbol.

        Args:
            symbol: Stock ticker
            current_price: Current price
            df: Optional DataFrame with OHLC data for ATR calculation
            atr: Pre-calculated ATR (used if df not provided)
            stop_loss: Optional fixed stop loss (overrides ATR-based)

        Returns:
            PositionSize with all sizing details
        """
        # Get ATR
        if df is not None:
            atr = get_atr(df, self.atr_period)
        elif atr is None:
            raise ValueError("Must provide either df or atr")

        atr_pct = (atr / current_price) * 100 if current_price > 0 else 0

        # Check portfolio risk budget
        effective_risk = min(self.risk_per_trade, self.remaining_risk_budget)
        if effective_risk <= 0:
            return PositionSize(
                symbol=symbol,
                shares=0,
                position_value=0,
                position_pct=0,
                risk_amount=0,
                stop_loss=0,
                atr=atr,
                atr_pct=atr_pct,
                notes="Portfolio risk budget exhausted"
            )

        # Calculate position size
        shares, calc_stop, notes = calculate_position_size(
            account_equity=self.account_equity,
            current_price=current_price,
            atr=atr,
            risk_pct=effective_risk,
            atr_multiplier=self.atr_multiplier,
            max_position_pct=self.max_position_pct,
            min_position_pct=self.min_position_pct
        )

        # Use provided stop loss or calculated one
        final_stop = stop_loss if stop_loss is not None else calc_stop

        # Calculate final values
        position_value = shares * current_price
        position_pct = position_value / self.account_equity if self.account_equity > 0 else 0
        risk_amount = shares * (current_price - final_stop)

        return PositionSize(
            symbol=symbol,
            shares=shares,
            position_value=position_value,
            position_pct=position_pct,
            risk_amount=risk_amount,
            stop_loss=final_stop,
            atr=atr,
            atr_pct=atr_pct,
            notes=notes
        )

    def size_multiple(
        self,
        candidates: List[Dict],
        max_positions: int = 10
    ) -> List[PositionSize]:
        """
        Size multiple positions, respecting portfolio limits.

        Args:
            candidates: List of dicts with 'symbol', 'price', 'atr' or 'df'
            max_positions: Maximum number of positions

        Returns:
            List of PositionSize objects
        """
        results = []

        for candidate in candidates[:max_positions]:
            symbol = candidate['symbol']
            price = candidate.get('price', candidate.get('current_price'))
            atr = candidate.get('atr')
            df = candidate.get('df')

            if price is None:
                continue

            position = self.size_position(
                symbol=symbol,
                current_price=price,
                atr=atr,
                df=df
            )

            if position.shares > 0:
                results.append(position)
                # Track for portfolio risk
                self.open_positions[symbol] = position

        return results

    def close_position(self, symbol: str) -> Optional[PositionSize]:
        """Remove a position from tracking."""
        return self.open_positions.pop(symbol, None)

    def check_correlation(
        self,
        candidate_df: pd.DataFrame,
        active_dfs: Dict[str, pd.DataFrame],
        lookback_days: int = 60,
        correlation_threshold: float = 0.7,
        high_correlation_penalty: float = 0.5
    ) -> Tuple[float, List[str]]:
        """
        Check correlation of candidate against active portfolio positions.

        Prevents implicit sector loading by penalizing positions highly
        correlated with existing holdings.

        Args:
            candidate_df: OHLC DataFrame for candidate symbol
            active_dfs: Dict of symbol -> OHLC DataFrame for active positions
            lookback_days: Days to calculate correlation
            correlation_threshold: Correlation above which to apply penalty
            high_correlation_penalty: Size multiplier when correlated (0.5 = half size)

        Returns:
            Tuple of (size_multiplier, list of correlated symbols)
        """
        if not active_dfs or candidate_df is None or len(candidate_df) < lookback_days:
            return 1.0, []

        # Get candidate returns
        candidate_close = candidate_df['Close'] if 'Close' in candidate_df.columns else candidate_df['close']
        candidate_returns = candidate_close.pct_change().tail(lookback_days).dropna()

        if len(candidate_returns) < lookback_days // 2:
            return 1.0, []

        correlated_symbols = []
        max_correlation = 0.0

        for symbol, df in active_dfs.items():
            if df is None or len(df) < lookback_days:
                continue

            # Get position returns
            pos_close = df['Close'] if 'Close' in df.columns else df['close']
            pos_returns = pos_close.pct_change().tail(lookback_days).dropna()

            # Align the series by date
            aligned = pd.concat([candidate_returns, pos_returns], axis=1, join='inner')
            if len(aligned) < lookback_days // 2:
                continue

            aligned.columns = ['candidate', 'position']
            correlation = aligned['candidate'].corr(aligned['position'])

            if correlation > correlation_threshold:
                correlated_symbols.append(f"{symbol}({correlation:.2f})")
                max_correlation = max(max_correlation, correlation)

        if correlated_symbols:
            # Apply penalty based on number and strength of correlations
            penalty = high_correlation_penalty
            if len(correlated_symbols) >= 2:
                penalty = high_correlation_penalty * 0.75  # Stronger penalty for multiple correlations
            return penalty, correlated_symbols

        return 1.0, []

    def size_position_with_correlation(
        self,
        symbol: str,
        current_price: float,
        df: pd.DataFrame = None,
        atr: float = None,
        stop_loss: float = None,
        active_position_dfs: Dict[str, pd.DataFrame] = None,
        correlation_threshold: float = 0.7
    ) -> PositionSize:
        """
        Calculate position size with portfolio correlation adjustment.

        This is the recommended method for sizing new positions as it
        prevents sector loading by reducing size for correlated holdings.

        Args:
            symbol: Stock ticker
            current_price: Current price
            df: OHLC data for ATR calculation and correlation
            atr: Pre-calculated ATR (used if df not provided)
            stop_loss: Optional fixed stop loss
            active_position_dfs: Dict of symbol -> OHLC for correlation check
            correlation_threshold: Correlation threshold for penalty

        Returns:
            PositionSize with correlation-adjusted sizing
        """
        # Get base position size
        base_position = self.size_position(
            symbol=symbol,
            current_price=current_price,
            df=df,
            atr=atr,
            stop_loss=stop_loss
        )

        if base_position.shares == 0:
            return base_position

        # Check correlation if we have data
        if df is not None and active_position_dfs:
            multiplier, correlated = self.check_correlation(
                candidate_df=df,
                active_dfs=active_position_dfs,
                correlation_threshold=correlation_threshold
            )

            if multiplier < 1.0:
                # Apply correlation penalty
                adjusted_shares = int(base_position.shares * multiplier)
                correlation_note = f"Correlation penalty: {correlated}"

                return PositionSize(
                    symbol=symbol,
                    shares=adjusted_shares,
                    position_value=adjusted_shares * current_price,
                    position_pct=adjusted_shares * current_price / self.account_equity,
                    risk_amount=adjusted_shares * (current_price - base_position.stop_loss),
                    stop_loss=base_position.stop_loss,
                    atr=base_position.atr,
                    atr_pct=base_position.atr_pct,
                    notes=f"{base_position.notes}; {correlation_note}" if base_position.notes else correlation_note
                )

        return base_position

    def get_portfolio_summary(self) -> Dict:
        """Get summary of current portfolio risk."""
        return {
            'account_equity': self.account_equity,
            'open_positions': len(self.open_positions),
            'total_invested': sum(p.position_value for p in self.open_positions.values()),
            'total_risk': sum(p.risk_amount for p in self.open_positions.values()),
            'portfolio_risk_pct': self.current_portfolio_risk * 100,
            'remaining_risk_budget': self.remaining_risk_budget * 100,
            'positions': {
                sym: {
                    'shares': p.shares,
                    'value': p.position_value,
                    'risk': p.risk_amount,
                    'stop': p.stop_loss
                }
                for sym, p in self.open_positions.items()
            }
        }


# =============================================================================
# Volatility Ranking
# =============================================================================

def rank_by_volatility(
    symbols_data: Dict[str, pd.DataFrame],
    period: int = DEFAULT_ATR_PERIOD
) -> List[Tuple[str, float]]:
    """
    Rank symbols by absolute volatility (ATR%).

    Lower volatility stocks can have larger positions while
    maintaining equal risk contribution.

    NOTE: For Weinstein Stage 2 breakouts, use rank_by_volatility_contraction()
    instead, which prioritizes stocks entering a squeeze.

    Args:
        symbols_data: Dict mapping symbol to OHLC DataFrame
        period: ATR period

    Returns:
        List of (symbol, atr_pct) sorted by volatility (ascending)
    """
    rankings = []

    for symbol, df in symbols_data.items():
        if len(df) < period + 5:
            continue
        atr_pct = get_atr_percent(df, period)
        if atr_pct > 0:
            rankings.append((symbol, atr_pct))

    # Sort by volatility (lowest first - can take larger positions)
    rankings.sort(key=lambda x: x[1])
    return rankings


def calculate_atr_contraction_ratio(
    df: pd.DataFrame,
    current_period: int = DEFAULT_ATR_PERIOD,
    baseline_period: int = 20
) -> float:
    """
    Calculate ATR Contraction Ratio (VCP metric).

    Ratio = Current_ATR / SMA(ATR, baseline_period)

    A ratio < 1.0 indicates volatility contraction (squeeze forming).
    Lower ratio = tighter squeeze = higher priority for breakout setups.

    This is the key metric for Mark Minervini's VCP (Volatility Contraction Pattern).

    Args:
        df: DataFrame with OHLC data
        current_period: Period for current ATR
        baseline_period: Period for baseline ATR average

    Returns:
        Contraction ratio (< 1.0 = contracting, > 1.0 = expanding)
    """
    atr_series = calculate_atr(df, current_period)

    if len(atr_series) < baseline_period:
        return 1.0  # Neutral if insufficient data

    current_atr = atr_series.iloc[-1]
    baseline_atr = atr_series.tail(baseline_period).mean()

    if baseline_atr <= 0:
        return 1.0

    return current_atr / baseline_atr


def rank_by_volatility_contraction(
    symbols_data: Dict[str, pd.DataFrame],
    atr_period: int = DEFAULT_ATR_PERIOD,
    baseline_period: int = 20
) -> List[Tuple[str, float, float]]:
    """
    Rank symbols by volatility contraction (VCP pattern).

    Prioritizes stocks entering a volatility squeeze - the hallmark of
    quality breakout setups per Minervini and O'Neil methodologies.

    This fixes the "Anti-Weinstein" bug where absolute low-volatility
    stocks (utilities, REITs) were ranked higher than high-momentum
    stocks in consolidation.

    Args:
        symbols_data: Dict mapping symbol to OHLC DataFrame
        atr_period: Period for current ATR calculation
        baseline_period: Period for baseline ATR average

    Returns:
        List of (symbol, contraction_ratio, atr_pct) sorted by contraction (ascending)
        - contraction_ratio < 1.0 means volatility is contracting (good)
        - Lower ratio = tighter squeeze = higher priority
    """
    rankings = []

    for symbol, df in symbols_data.items():
        if len(df) < baseline_period + atr_period + 5:
            continue

        contraction_ratio = calculate_atr_contraction_ratio(df, atr_period, baseline_period)
        atr_pct = get_atr_percent(df, atr_period)

        if atr_pct > 0:
            rankings.append((symbol, contraction_ratio, atr_pct))

    # Sort by contraction ratio (lowest first = tightest squeeze)
    rankings.sort(key=lambda x: x[1])
    return rankings


def get_vcp_score(df: pd.DataFrame, atr_period: int = DEFAULT_ATR_PERIOD) -> Dict[str, float]:
    """
    Calculate comprehensive VCP (Volatility Contraction Pattern) score.

    Combines multiple contraction metrics for a holistic view:
    1. ATR Contraction Ratio (current vs baseline)
    2. Price Range Contraction (recent range vs historical)
    3. Volume Dry-up (current vs average volume)

    Args:
        df: DataFrame with OHLC + volume data
        atr_period: Period for ATR calculation

    Returns:
        Dict with VCP metrics:
        - contraction_ratio: ATR contraction (< 1.0 = contracting)
        - range_contraction: Price range contraction
        - volume_dryup: Volume contraction (< 1.0 = drying up)
        - vcp_score: Combined score (0-100, higher = tighter pattern)
    """
    if len(df) < 50:
        return {
            'contraction_ratio': 1.0,
            'range_contraction': 1.0,
            'volume_dryup': 1.0,
            'vcp_score': 50.0
        }

    # 1. ATR Contraction
    contraction_ratio = calculate_atr_contraction_ratio(df, atr_period, baseline_period=20)

    # 2. Price Range Contraction (10-day range vs 50-day range)
    high = df['High'] if 'High' in df.columns else df['high']
    low = df['Low'] if 'Low' in df.columns else df['low']

    recent_range = (high.tail(10).max() - low.tail(10).min())
    historical_range = (high.tail(50).max() - low.tail(50).min())
    range_contraction = recent_range / historical_range if historical_range > 0 else 1.0

    # 3. Volume Dry-up (10-day avg vs 50-day avg)
    volume = df['Volume'] if 'Volume' in df.columns else df['volume']
    recent_volume = volume.tail(10).mean()
    historical_volume = volume.tail(50).mean()
    volume_dryup = recent_volume / historical_volume if historical_volume > 0 else 1.0

    # Combined VCP Score (0-100)
    # Lower ratios = tighter pattern = higher score
    # Each component contributes 0-33 points when ratio is between 0.3 and 1.0
    def ratio_to_score(ratio: float, weight: float = 33.0) -> float:
        # Ratio of 0.3 = max score, 1.0+ = 0 score
        clamped = max(0.3, min(1.0, ratio))
        return weight * (1.0 - clamped) / 0.7

    vcp_score = (
        ratio_to_score(contraction_ratio, 40) +  # ATR most important
        ratio_to_score(range_contraction, 35) +
        ratio_to_score(volume_dryup, 25)
    )

    return {
        'contraction_ratio': round(contraction_ratio, 3),
        'range_contraction': round(range_contraction, 3),
        'volume_dryup': round(volume_dryup, 3),
        'vcp_score': round(vcp_score, 1)
    }


def normalize_volatility(
    atr_pct: float,
    baseline_vol: float = 2.0  # "Normal" stock volatility
) -> float:
    """
    Normalize volatility relative to baseline.

    Returns multiplier: >1 means more volatile than baseline,
    <1 means less volatile.

    Use for position sizing: size = base_size / normalize_volatility()

    Args:
        atr_pct: Stock's ATR as % of price
        baseline_vol: Baseline volatility (default 2%)

    Returns:
        Volatility multiplier
    """
    if atr_pct <= 0:
        return 1.0
    return atr_pct / baseline_vol


# =============================================================================
# Convenience Functions
# =============================================================================

def quick_size(
    account_equity: float,
    price: float,
    atr_pct: float,
    risk_pct: float = 0.01
) -> int:
    """
    Quick position sizing calculation.

    Args:
        account_equity: Account value
        price: Stock price
        atr_pct: ATR as % of price (e.g., 3.5 for 3.5%)
        risk_pct: Risk per trade as decimal (e.g., 0.01 for 1%)

    Returns:
        Number of shares
    """
    atr = price * (atr_pct / 100)
    shares, _, _ = calculate_position_size(
        account_equity=account_equity,
        current_price=price,
        atr=atr,
        risk_pct=risk_pct
    )
    return shares


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Volatility Position Sizer")
    parser.add_argument("--account", type=float, default=100000, help="Account equity")
    parser.add_argument("--price", type=float, required=True, help="Stock price")
    parser.add_argument("--atr", type=float, help="ATR in dollars")
    parser.add_argument("--atr-pct", type=float, help="ATR as % of price")
    parser.add_argument("--risk", type=float, default=1.0, help="Risk per trade (%)")

    args = parser.parse_args()

    # Get ATR
    if args.atr:
        atr = args.atr
    elif args.atr_pct:
        atr = args.price * (args.atr_pct / 100)
    else:
        print("Error: Must provide --atr or --atr-pct")
        exit(1)

    risk_pct = args.risk / 100

    shares, stop, notes = calculate_position_size(
        account_equity=args.account,
        current_price=args.price,
        atr=atr,
        risk_pct=risk_pct
    )

    position_value = shares * args.price
    risk_amount = shares * (args.price - stop)

    print("\n=== Position Sizing (Risk Parity) ===")
    print(f"Account Equity: ${args.account:,.0f}")
    print(f"Stock Price: ${args.price:.2f}")
    print(f"ATR: ${atr:.2f} ({atr/args.price*100:.1f}%)")
    print(f"Risk per Trade: {args.risk:.1f}%")
    print()
    print(f"Shares: {shares}")
    print(f"Position Value: ${position_value:,.0f} ({position_value/args.account*100:.1f}% of account)")
    print(f"Stop Loss: ${stop:.2f} ({(stop-args.price)/args.price*100:.1f}%)")
    print(f"Dollar Risk: ${risk_amount:,.0f} ({risk_amount/args.account*100:.2f}% of account)")
    if notes:
        print(f"Notes: {notes}")
