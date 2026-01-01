"""
Trade Manager - Exit Strategy Implementation

PROBLEM: The screener identifies entry signals but has ZERO exit logic.
You cannot trade without knowing when to sell.

SOLUTION: Implement Weinstein-based exit rules:
1. Initial Stop Loss - Capital preservation (Low of Base - 1x ATR)
2. Trailing Stop (Chandelier Exit) - Lock in profits during parabolic moves
3. 30-Week MA Exit - Weinstein's classic sell rule
4. Time-Stop (Dead Money Rule) - Exit stagnant positions

Usage:
    from screener.trade_manager import TradeManager, Position, ExitSignal

    # At entry
    manager = TradeManager()
    position = manager.open_position(
        symbol='AAPL',
        entry_price=150.0,
        entry_date=date(2024, 1, 15),
        base_low=145.0,
        atr=3.5
    )

    # Daily check
    exit_signal = manager.check_exits(position, current_data)
    if exit_signal.should_exit:
        print(f"EXIT: {exit_signal.exit_type} at {exit_signal.exit_price}")
"""

import logging
from datetime import date, datetime, timedelta
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np

from .duckdb_lake import DuckDBLake

logger = logging.getLogger(__name__)


class ExitType(Enum):
    """Types of exit signals."""
    NONE = "none"
    INITIAL_STOP = "initial_stop"           # Hit initial stop loss
    TRAILING_STOP = "trailing_stop"         # Chandelier exit triggered
    WMA_BREAKDOWN = "wma_breakdown"          # Closed below 30-week MA
    TIME_STOP = "time_stop"                 # Dead money - no movement
    MANUAL = "manual"                       # Manual exit


@dataclass
class Position:
    """Represents an open trading position."""
    symbol: str
    entry_price: float
    entry_date: date
    shares: int = 0

    # Stop loss levels
    initial_stop: float = 0.0              # Low of base - ATR
    trailing_stop: float = 0.0             # Chandelier exit level
    wma_30: float = 0.0                    # 30-week MA at entry

    # Tracking
    highest_high: float = 0.0              # For trailing stop
    current_price: float = 0.0
    days_held: int = 0

    # Metadata
    base_low: float = 0.0
    entry_atr: float = 0.0
    position_id: str = ""

    def __post_init__(self):
        if not self.position_id:
            self.position_id = f"{self.symbol}_{self.entry_date.isoformat()}"
        if self.highest_high == 0:
            self.highest_high = self.entry_price

    @property
    def unrealized_pnl_pct(self) -> float:
        """Calculate unrealized P&L as percentage."""
        if self.entry_price == 0:
            return 0.0
        return ((self.current_price - self.entry_price) / self.entry_price) * 100

    @property
    def unrealized_pnl(self) -> float:
        """Calculate unrealized P&L in dollars."""
        return (self.current_price - self.entry_price) * self.shares

    @property
    def risk_pct(self) -> float:
        """Calculate initial risk as percentage."""
        if self.entry_price == 0:
            return 0.0
        return ((self.entry_price - self.initial_stop) / self.entry_price) * 100


@dataclass
class ExitSignal:
    """Exit signal with details."""
    should_exit: bool
    exit_type: ExitType
    exit_price: float = 0.0
    reason: str = ""
    triggered_at: date = None

    # Additional context
    stop_distance_pct: float = 0.0         # How far from stop when triggered
    profit_pct: float = 0.0                # P&L at exit


@dataclass
class TradeResult:
    """Completed trade result for analysis."""
    symbol: str
    entry_date: date
    entry_price: float
    exit_date: date
    exit_price: float
    exit_type: ExitType
    shares: int

    # Performance
    pnl_pct: float = 0.0
    pnl_dollars: float = 0.0
    days_held: int = 0
    max_profit_pct: float = 0.0            # Maximum unrealized gain
    max_drawdown_pct: float = 0.0          # Maximum unrealized loss

    @property
    def is_winner(self) -> bool:
        return self.pnl_pct > 0


class TradeManager:
    """
    Manages trade exits with multiple stop strategies.

    Exit Rules (in priority order):
    1. Initial Stop Loss - Hard stop at base_low - ATR
    2. Trailing Stop (Chandelier) - Highest_High - 3x ATR
    3. 30-Week MA Exit - Close below weekly MA
    4. Time-Stop - 14 days with <1% profit = dead money

    Persistence:
    - Position state is persisted to DuckDB on every update
    - Crash recovery: positions are restored from DB on startup
    """

    # Configuration
    INITIAL_STOP_ATR_MULT = 1.0            # Stop = Base_Low - (ATR * 1.0)
    CHANDELIER_ATR_MULT = 3.0              # Trailing = High - (ATR * 3.0)
    CHANDELIER_LOOKBACK = 20               # Days for highest high
    TIME_STOP_DAYS = 14                    # Days before time-stop check
    TIME_STOP_MIN_PROFIT = 1.0             # Minimum % gain to avoid time-stop
    WMA_PERIOD = 30                        # Weeks for moving average

    def __init__(self, db_path: str = "./screener/weinstein.duckdb"):
        self.db_path = db_path
        self.lake = DuckDBLake(db_path)
        self.positions: Dict[str, Position] = {}
        self.closed_trades: List[TradeResult] = []

        # Task 3.3: Crash Recovery - Hydrate positions from DB on startup
        self._hydrate_positions_from_db()

    def _hydrate_positions_from_db(self):
        """
        Task 3.3: Crash Recovery - Load active positions from database.

        Called on startup to restore state after a crash or restart.
        Critical for preserving trailing stops and high watermarks.
        """
        try:
            with self.lake.get_connection(read_only=True) as conn:
                result = conn.execute("""
                    SELECT * FROM active_position_state
                    WHERE status = 'OPEN'
                """).fetchdf()

            if result.empty:
                logger.info("No active positions to recover from database")
                return

            for _, row in result.iterrows():
                position = Position(
                    symbol=row['symbol'],
                    entry_price=row['entry_price'],
                    entry_date=row['entry_date'].date() if hasattr(row['entry_date'], 'date') else row['entry_date'],
                    shares=int(row['shares']),
                    initial_stop=row['initial_stop'],
                    trailing_stop=row['trailing_stop'],
                    wma_30=row['wma_30'] or 0.0,
                    highest_high=row['highest_high'],
                    current_price=row['current_price'] or row['entry_price'],
                    days_held=int(row['days_held'] or 0),
                    base_low=row['base_low'] or 0.0,
                    entry_atr=row['entry_atr'] or 0.0,
                    position_id=row['position_id']
                )
                self.positions[position.position_id] = position

            logger.info(f"Recovered {len(self.positions)} active positions from database")

        except Exception as e:
            logger.warning(f"Could not hydrate positions from DB (table may not exist yet): {e}")

    def _persist_position(self, position: Position):
        """
        Task 3.2: Write-Through - Persist position state to database.

        Called on every position update to ensure state survives crashes.
        Critical for preserving the high watermark (trailing stop).
        """
        try:
            with self.lake.get_connection(read_only=False) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO active_position_state
                    (position_id, symbol, entry_price, entry_date, shares,
                     initial_stop, trailing_stop, wma_30, highest_high,
                     current_price, days_held, base_low, entry_atr, status, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', CURRENT_TIMESTAMP)
                """, [
                    position.position_id,
                    position.symbol,
                    position.entry_price,
                    position.entry_date,
                    position.shares,
                    position.initial_stop,
                    position.trailing_stop,
                    position.wma_30,
                    position.highest_high,
                    position.current_price,
                    position.days_held,
                    position.base_low,
                    position.entry_atr
                ])
            logger.debug(f"Persisted position state: {position.symbol} HH={position.highest_high:.2f}")
        except Exception as e:
            logger.error(f"Failed to persist position {position.symbol}: {e}")

    def _mark_position_closed(self, position: Position, result: 'TradeResult'):
        """Mark a position as closed in the database and record to closed_trades."""
        try:
            with self.lake.get_connection(read_only=False) as conn:
                # Update status to CLOSED
                conn.execute("""
                    UPDATE active_position_state
                    SET status = 'CLOSED', updated_at = CURRENT_TIMESTAMP
                    WHERE position_id = ?
                """, [position.position_id])

                # Record to closed_trades table
                conn.execute("""
                    INSERT INTO closed_trades
                    (position_id, symbol, entry_date, entry_price, exit_date, exit_price,
                     exit_type, shares, pnl_pct, pnl_dollars, days_held, max_profit_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    position.position_id,
                    result.symbol,
                    result.entry_date,
                    result.entry_price,
                    result.exit_date,
                    result.exit_price,
                    result.exit_type.value,
                    result.shares,
                    result.pnl_pct,
                    result.pnl_dollars,
                    result.days_held,
                    result.max_profit_pct
                ])
            logger.info(f"Recorded closed trade: {result.symbol} P&L={result.pnl_pct:.1f}%")
        except Exception as e:
            logger.error(f"Failed to record closed trade {position.symbol}: {e}")

    def calculate_initial_stop(
        self,
        base_low: float,
        atr: float,
        atr_multiplier: float = None
    ) -> float:
        """
        Calculate initial stop loss level.

        Formula: Base_Low - (ATR * multiplier)

        This places the stop just below the base formation,
        accounting for normal volatility.
        """
        mult = atr_multiplier or self.INITIAL_STOP_ATR_MULT
        return base_low - (atr * mult)

    def calculate_chandelier_stop(
        self,
        highest_high: float,
        atr: float,
        atr_multiplier: float = None
    ) -> float:
        """
        Calculate Chandelier Exit (trailing stop).

        Formula: Highest_High_20d - (ATR * 3.0)

        This locks in profits during parabolic moves while
        allowing room for normal volatility.
        """
        mult = atr_multiplier or self.CHANDELIER_ATR_MULT
        return highest_high - (atr * mult)

    def calculate_atr(
        self,
        df: pd.DataFrame,
        period: int = 14
    ) -> float:
        """Calculate Average True Range."""
        high = df['high']
        low = df['low']
        close = df['close'].shift(1)

        tr1 = high - low
        tr2 = abs(high - close)
        tr3 = abs(low - close)

        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()

        return atr.iloc[-1] if not atr.empty else 0.0

    def calculate_weekly_ma(
        self,
        df: pd.DataFrame,
        period: int = None
    ) -> float:
        """Calculate 30-week weighted moving average."""
        period = period or self.WMA_PERIOD

        # Resample to weekly
        df_weekly = df.resample('W').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()

        if len(df_weekly) < period:
            return 0.0

        # Weighted moving average
        weights = np.arange(1, period + 1)
        wma = df_weekly['close'].rolling(window=period).apply(
            lambda x: np.dot(x, weights) / weights.sum(),
            raw=True
        )

        return wma.iloc[-1] if not wma.empty else 0.0

    def open_position(
        self,
        symbol: str,
        entry_price: float,
        entry_date: date,
        base_low: float,
        atr: float,
        shares: int = 100,
        wma_30: float = None
    ) -> Position:
        """
        Open a new position with calculated stops.

        Args:
            symbol: Stock ticker
            entry_price: Entry price
            entry_date: Date of entry
            base_low: Low of the base formation
            atr: ATR at entry
            shares: Number of shares
            wma_30: 30-week MA (calculated if not provided)

        Returns:
            Position object with stops calculated
        """
        # Calculate stops
        initial_stop = self.calculate_initial_stop(base_low, atr)
        trailing_stop = self.calculate_chandelier_stop(entry_price, atr)

        # Get WMA if not provided
        if wma_30 is None:
            df = self.lake.get_symbol(symbol)
            if df is not None:
                wma_30 = self.calculate_weekly_ma(df)
            else:
                wma_30 = entry_price * 0.95  # Fallback

        position = Position(
            symbol=symbol,
            entry_price=entry_price,
            entry_date=entry_date,
            shares=shares,
            initial_stop=initial_stop,
            trailing_stop=trailing_stop,
            wma_30=wma_30,
            highest_high=entry_price,
            current_price=entry_price,
            base_low=base_low,
            entry_atr=atr
        )

        self.positions[position.position_id] = position

        # Task 3.2: Persist to database immediately
        self._persist_position(position)

        logger.info(
            f"Opened position {symbol}: Entry={entry_price:.2f}, "
            f"Stop={initial_stop:.2f} ({position.risk_pct:.1f}% risk), "
            f"WMA={wma_30:.2f}"
        )

        return position

    def update_position(
        self,
        position: Position,
        current_price: float,
        current_high: float,
        current_atr: float,
        current_date: date = None
    ) -> Position:
        """
        Update position with current market data.

        Args:
            position: Position to update
            current_price: Current closing price
            current_high: Highest high in lookback period
            current_atr: Current ATR
            current_date: Current date

        Returns:
            Updated position
        """
        position.current_price = current_price
        state_changed = False

        # Update highest high
        if current_high > position.highest_high:
            position.highest_high = current_high
            state_changed = True

            # Update trailing stop (ratchets up only)
            new_trailing = self.calculate_chandelier_stop(
                position.highest_high,
                current_atr
            )
            if new_trailing > position.trailing_stop:
                position.trailing_stop = new_trailing
                logger.debug(
                    f"{position.symbol}: Trailing stop raised to {new_trailing:.2f}"
                )

        # Update days held
        if current_date:
            position.days_held = (current_date - position.entry_date).days
            state_changed = True

        # Task 3.2: Persist state on every update (critical for crash recovery)
        # This ensures the high watermark survives restarts
        if state_changed:
            self._persist_position(position)

        return position

    def check_exits(
        self,
        position: Position,
        df: pd.DataFrame = None,
        current_date: date = None
    ) -> ExitSignal:
        """
        Check all exit conditions for a position.

        Priority order:
        1. Initial Stop (capital preservation)
        2. Trailing Stop (lock in profits)
        3. 30-Week MA (trend exit)
        4. Time-Stop (dead money)

        Args:
            position: Position to check
            df: Current price data (fetched if None)
            current_date: Date to check (today if None)

        Returns:
            ExitSignal with details if exit triggered
        """
        if df is None:
            df = self.lake.get_symbol(position.symbol)
            if df is None:
                return ExitSignal(should_exit=False, exit_type=ExitType.NONE)

        current_date = current_date or date.today()

        # Get current values
        if df.empty:
            return ExitSignal(should_exit=False, exit_type=ExitType.NONE)

        current_close = df['close'].iloc[-1]
        current_low = df['low'].iloc[-1]
        current_atr = self.calculate_atr(df)

        # Calculate highest high over lookback
        lookback_start = max(0, len(df) - self.CHANDELIER_LOOKBACK)
        highest_high = df['high'].iloc[lookback_start:].max()

        # Update position
        self.update_position(
            position, current_close, highest_high, current_atr, current_date
        )

        # Calculate current WMA
        current_wma = self.calculate_weekly_ma(df)

        # CHECK 1: Initial Stop Loss (intraday trigger)
        if current_low <= position.initial_stop:
            return ExitSignal(
                should_exit=True,
                exit_type=ExitType.INITIAL_STOP,
                exit_price=position.initial_stop,
                reason=f"Hit initial stop at {position.initial_stop:.2f}",
                triggered_at=current_date,
                profit_pct=((position.initial_stop - position.entry_price) /
                           position.entry_price) * 100
            )

        # CHECK 2: Trailing Stop (Chandelier Exit)
        if current_low <= position.trailing_stop:
            return ExitSignal(
                should_exit=True,
                exit_type=ExitType.TRAILING_STOP,
                exit_price=position.trailing_stop,
                reason=f"Chandelier exit triggered at {position.trailing_stop:.2f}",
                triggered_at=current_date,
                profit_pct=((position.trailing_stop - position.entry_price) /
                           position.entry_price) * 100
            )

        # CHECK 3: 30-Week MA Breakdown (weekly close below)
        if current_close < current_wma:
            return ExitSignal(
                should_exit=True,
                exit_type=ExitType.WMA_BREAKDOWN,
                exit_price=current_close,
                reason=f"Closed below 30-week MA ({current_wma:.2f})",
                triggered_at=current_date,
                profit_pct=position.unrealized_pnl_pct
            )

        # CHECK 4: Time-Stop (Dead Money Rule)
        if position.days_held >= self.TIME_STOP_DAYS:
            if position.unrealized_pnl_pct < self.TIME_STOP_MIN_PROFIT:
                return ExitSignal(
                    should_exit=True,
                    exit_type=ExitType.TIME_STOP,
                    exit_price=current_close,
                    reason=(f"Dead money: {position.days_held} days with only "
                           f"{position.unrealized_pnl_pct:.1f}% gain"),
                    triggered_at=current_date,
                    profit_pct=position.unrealized_pnl_pct
                )

        # No exit triggered
        return ExitSignal(
            should_exit=False,
            exit_type=ExitType.NONE,
            reason="Position healthy",
            profit_pct=position.unrealized_pnl_pct
        )

    def close_position(
        self,
        position: Position,
        exit_signal: ExitSignal
    ) -> TradeResult:
        """
        Close a position and record the result.

        Args:
            position: Position to close
            exit_signal: Exit signal that triggered

        Returns:
            TradeResult with full trade details
        """
        pnl_pct = ((exit_signal.exit_price - position.entry_price) /
                  position.entry_price) * 100
        pnl_dollars = (exit_signal.exit_price - position.entry_price) * position.shares

        result = TradeResult(
            symbol=position.symbol,
            entry_date=position.entry_date,
            entry_price=position.entry_price,
            exit_date=exit_signal.triggered_at or date.today(),
            exit_price=exit_signal.exit_price,
            exit_type=exit_signal.exit_type,
            shares=position.shares,
            pnl_pct=pnl_pct,
            pnl_dollars=pnl_dollars,
            days_held=position.days_held,
            max_profit_pct=((position.highest_high - position.entry_price) /
                           position.entry_price) * 100
        )

        # Remove from active positions
        if position.position_id in self.positions:
            del self.positions[position.position_id]

        # Add to closed trades
        self.closed_trades.append(result)

        # Task 3.2: Persist closed trade to database
        self._mark_position_closed(position, result)

        logger.info(
            f"Closed {position.symbol}: {exit_signal.exit_type.value}, "
            f"P&L: {pnl_pct:+.1f}% (${pnl_dollars:+,.0f}), "
            f"Held: {position.days_held} days"
        )

        return result

    def get_position_status(self, position: Position) -> Dict:
        """Get current status of a position."""
        return {
            'symbol': position.symbol,
            'entry_price': position.entry_price,
            'current_price': position.current_price,
            'unrealized_pnl_pct': position.unrealized_pnl_pct,
            'unrealized_pnl': position.unrealized_pnl,
            'days_held': position.days_held,
            'initial_stop': position.initial_stop,
            'trailing_stop': position.trailing_stop,
            'highest_high': position.highest_high,
            'risk_pct': position.risk_pct
        }

    def get_trade_statistics(self) -> Dict:
        """Calculate statistics on closed trades."""
        if not self.closed_trades:
            return {'total_trades': 0}

        trades = self.closed_trades
        winners = [t for t in trades if t.is_winner]
        losers = [t for t in trades if not t.is_winner]

        avg_winner = np.mean([t.pnl_pct for t in winners]) if winners else 0
        avg_loser = np.mean([t.pnl_pct for t in losers]) if losers else 0

        return {
            'total_trades': len(trades),
            'winners': len(winners),
            'losers': len(losers),
            'win_rate': len(winners) / len(trades) * 100,
            'avg_winner_pct': avg_winner,
            'avg_loser_pct': avg_loser,
            'profit_factor': abs(avg_winner / avg_loser) if avg_loser else 0,
            'avg_days_held': np.mean([t.days_held for t in trades]),
            'total_pnl_pct': sum(t.pnl_pct for t in trades),
            'exit_types': {
                exit_type.value: sum(1 for t in trades if t.exit_type == exit_type)
                for exit_type in ExitType if exit_type != ExitType.NONE
            }
        }


# Convenience functions
def calculate_position_size(
    account_value: float,
    risk_per_trade_pct: float,
    entry_price: float,
    stop_price: float
) -> int:
    """
    Calculate position size based on risk.

    Args:
        account_value: Total account value
        risk_per_trade_pct: Max risk per trade (e.g., 1.0 for 1%)
        entry_price: Entry price
        stop_price: Stop loss price

    Returns:
        Number of shares to buy
    """
    risk_amount = account_value * (risk_per_trade_pct / 100)
    risk_per_share = entry_price - stop_price

    if risk_per_share <= 0:
        return 0

    shares = int(risk_amount / risk_per_share)
    return max(0, shares)


def get_entry_parameters(
    df: pd.DataFrame,
    lookback_weeks: int = 12
) -> Dict:
    """
    Calculate entry parameters from price data.

    Args:
        df: Daily OHLCV DataFrame
        lookback_weeks: Weeks to analyze for base

    Returns:
        Dict with base_low, atr, suggested entry, stop
    """
    lookback_days = lookback_weeks * 5
    recent = df.tail(lookback_days)

    # Find base low
    base_low = recent['low'].min()

    # Current ATR
    high = df['high']
    low = df['low']
    close = df['close'].shift(1)

    tr = pd.concat([
        high - low,
        abs(high - close),
        abs(low - close)
    ], axis=1).max(axis=1)

    atr = tr.rolling(14).mean().iloc[-1]

    # Current price
    current_price = df['close'].iloc[-1]

    # Calculate stop
    initial_stop = base_low - atr

    return {
        'base_low': base_low,
        'atr': atr,
        'current_price': current_price,
        'suggested_stop': initial_stop,
        'risk_pct': ((current_price - initial_stop) / current_price) * 100
    }
