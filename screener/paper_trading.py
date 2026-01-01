"""
Paper Trading System - Grey Box Testing

PROBLEM: Testing trading strategies with real money is expensive and risky.

SOLUTION: Paper trading system that:
1. Sends trade alerts to Discord/Telegram instead of a broker
2. Tracks simulated trades with realistic execution (next day's open)
3. Calculates P&L, win rate, and other performance metrics

Usage:
    from screener.paper_trading import (
        PaperPortfolio, send_trade_alert, get_portfolio_summary
    )

    # Send an alert
    send_trade_alert(
        symbol='AAPL',
        action='BUY',
        price=150.00,
        stop_loss=142.50,
        risk_pct=2.0
    )

    # Track a paper trade
    portfolio = PaperPortfolio()
    portfolio.open_position('AAPL', 100, 150.00, 142.50)
"""

import os
import json
import logging
import requests
from abc import ABC, abstractmethod
from datetime import datetime, date, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from enum import Enum

import pandas as pd

from .duckdb_lake import DuckDBLake

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

# Load webhook URLs from environment
DISCORD_WEBHOOK_URL = os.getenv('DISCORD_WEBHOOK_URL', '')
TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN', '')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '')

# Paper trading settings
DEFAULT_STARTING_CAPITAL = 100_000.0
DEFAULT_MAX_POSITION_SIZE = 0.10  # 10% max per position
DEFAULT_SLIPPAGE_PCT = 0.001  # 0.1% slippage simulation


# =============================================================================
# Trade Alert Types
# =============================================================================

class AlertAction(Enum):
    """Trade alert action types."""
    BUY = "BUY"
    SELL = "SELL"
    STOP_HIT = "STOP_HIT"
    TARGET_HIT = "TARGET_HIT"
    TRAILING_STOP = "TRAILING_STOP"
    TIME_STOP = "TIME_STOP"
    WATCHLIST_ADD = "WATCHLIST_ADD"
    SIGNAL = "SIGNAL"


class TradeStatus(Enum):
    """Paper trade status."""
    PENDING = "pending"  # Order placed, waiting for execution
    OPEN = "open"       # Position is open
    CLOSED = "closed"   # Position closed
    CANCELLED = "cancelled"


@dataclass
class TradeAlert:
    """A trade alert to be sent to Discord/Telegram."""
    symbol: str
    action: AlertAction
    price: float
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    risk_pct: Optional[float] = None
    shares: Optional[int] = None
    confidence: Optional[float] = None
    signal_strength: Optional[str] = None
    notes: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)

    def to_message(self) -> str:
        """Format alert as a readable message."""
        emoji_map = {
            AlertAction.BUY: "🟢",
            AlertAction.SELL: "🔴",
            AlertAction.STOP_HIT: "🛑",
            AlertAction.TARGET_HIT: "🎯",
            AlertAction.TRAILING_STOP: "📉",
            AlertAction.TIME_STOP: "⏰",
            AlertAction.WATCHLIST_ADD: "👀",
            AlertAction.SIGNAL: "📊",
        }
        emoji = emoji_map.get(self.action, "📌")

        lines = [
            f"{emoji} **{self.action.value}** {self.symbol} @ ${self.price:.2f}"
        ]

        if self.shares:
            lines.append(f"Shares: {self.shares}")

        if self.stop_loss:
            stop_pct = ((self.stop_loss - self.price) / self.price) * 100
            lines.append(f"Stop Loss: ${self.stop_loss:.2f} ({stop_pct:.1f}%)")

        if self.target:
            target_pct = ((self.target - self.price) / self.price) * 100
            lines.append(f"Target: ${self.target:.2f} (+{target_pct:.1f}%)")

        if self.risk_pct:
            lines.append(f"Risk: {self.risk_pct:.1f}%")

        if self.confidence:
            lines.append(f"Confidence: {self.confidence:.0f}%")

        if self.signal_strength:
            lines.append(f"Signal: {self.signal_strength}")

        if self.notes:
            lines.append(f"Notes: {self.notes}")

        lines.append(f"Time: {self.timestamp.strftime('%Y-%m-%d %H:%M')}")

        return "\n".join(lines)

    def to_message_ascii(self) -> str:
        """Format alert as ASCII-safe message (for Windows console)."""
        action_map = {
            AlertAction.BUY: "[BUY]",
            AlertAction.SELL: "[SELL]",
            AlertAction.STOP_HIT: "[STOP]",
            AlertAction.TARGET_HIT: "[TARGET]",
            AlertAction.TRAILING_STOP: "[TRAIL]",
            AlertAction.TIME_STOP: "[TIME]",
            AlertAction.WATCHLIST_ADD: "[WATCH]",
            AlertAction.SIGNAL: "[SIGNAL]",
        }
        action_str = action_map.get(self.action, "[ALERT]")

        lines = [
            f"{action_str} {self.action.value} {self.symbol} @ ${self.price:.2f}"
        ]

        if self.shares:
            lines.append(f"  Shares: {self.shares}")

        if self.stop_loss:
            stop_pct = ((self.stop_loss - self.price) / self.price) * 100
            lines.append(f"  Stop Loss: ${self.stop_loss:.2f} ({stop_pct:.1f}%)")

        if self.target:
            target_pct = ((self.target - self.price) / self.price) * 100
            lines.append(f"  Target: ${self.target:.2f} (+{target_pct:.1f}%)")

        if self.risk_pct:
            lines.append(f"  Risk: {self.risk_pct:.1f}%")

        if self.confidence:
            lines.append(f"  Confidence: {self.confidence:.0f}%")

        if self.signal_strength:
            lines.append(f"  Signal: {self.signal_strength}")

        if self.notes:
            lines.append(f"  Notes: {self.notes}")

        lines.append(f"  Time: {self.timestamp.strftime('%Y-%m-%d %H:%M')}")

        return "\n".join(lines)


@dataclass
class PaperTrade:
    """A paper (simulated) trade."""
    id: str
    symbol: str
    side: str  # 'long' or 'short'
    shares: int
    entry_price: float
    entry_date: date
    stop_loss: float
    target: Optional[float] = None
    trailing_stop_pct: Optional[float] = None
    status: TradeStatus = TradeStatus.OPEN
    exit_price: Optional[float] = None
    exit_date: Optional[date] = None
    exit_reason: Optional[str] = None
    highest_price: Optional[float] = None  # For trailing stop
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    notes: Optional[str] = None
    signal_confidence: Optional[float] = None
    created_at: datetime = field(default_factory=datetime.now)


# =============================================================================
# Alert Channels
# =============================================================================

class AlertChannel(ABC):
    """Abstract base class for alert channels."""

    @abstractmethod
    def send(self, alert: TradeAlert) -> bool:
        """Send an alert. Returns True if successful."""
        pass


class ConsoleChannel(AlertChannel):
    """Send alerts to console (for testing)."""

    def send(self, alert: TradeAlert) -> bool:
        print("\n" + "=" * 50)
        print("TRADE ALERT")
        print("=" * 50)
        # Use ASCII-safe message for Windows console
        print(alert.to_message_ascii())
        print("=" * 50 + "\n")
        return True


class DiscordWebhook(AlertChannel):
    """Send alerts to Discord via webhook."""

    def __init__(self, webhook_url: str = None):
        self.webhook_url = webhook_url or DISCORD_WEBHOOK_URL

    def send(self, alert: TradeAlert) -> bool:
        if not self.webhook_url:
            logger.warning("Discord webhook URL not configured")
            return False

        try:
            # Format for Discord embed
            color_map = {
                AlertAction.BUY: 0x00FF00,       # Green
                AlertAction.SELL: 0xFF0000,      # Red
                AlertAction.STOP_HIT: 0xFF6B6B,  # Light red
                AlertAction.TARGET_HIT: 0x00FF00,  # Green
                AlertAction.SIGNAL: 0x0099FF,    # Blue
            }

            embed = {
                "title": f"{alert.action.value} {alert.symbol}",
                "description": alert.to_message(),
                "color": color_map.get(alert.action, 0x808080),
                "timestamp": alert.timestamp.isoformat(),
                "footer": {"text": "Weinstein Screener"}
            }

            payload = {"embeds": [embed]}

            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=10
            )
            response.raise_for_status()

            logger.info(f"Discord alert sent: {alert.symbol} {alert.action.value}")
            return True

        except Exception as e:
            logger.error(f"Failed to send Discord alert: {e}")
            return False


class TelegramBot(AlertChannel):
    """Send alerts to Telegram via bot."""

    def __init__(self, bot_token: str = None, chat_id: str = None):
        self.bot_token = bot_token or TELEGRAM_BOT_TOKEN
        self.chat_id = chat_id or TELEGRAM_CHAT_ID

    def send(self, alert: TradeAlert) -> bool:
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram bot token or chat ID not configured")
            return False

        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"

            # Convert markdown to Telegram format
            message = alert.to_message()
            message = message.replace("**", "*")  # Telegram uses single asterisk

            payload = {
                "chat_id": self.chat_id,
                "text": message,
                "parse_mode": "Markdown"
            }

            response = requests.post(url, json=payload, timeout=10)
            response.raise_for_status()

            logger.info(f"Telegram alert sent: {alert.symbol} {alert.action.value}")
            return True

        except Exception as e:
            logger.error(f"Failed to send Telegram alert: {e}")
            return False


class MultiChannel(AlertChannel):
    """Send alerts to multiple channels."""

    def __init__(self, channels: List[AlertChannel]):
        self.channels = channels

    def send(self, alert: TradeAlert) -> bool:
        results = []
        for channel in self.channels:
            try:
                results.append(channel.send(alert))
            except Exception as e:
                logger.error(f"Channel {type(channel).__name__} failed: {e}")
                results.append(False)
        return any(results)  # True if at least one succeeded


# =============================================================================
# Paper Portfolio
# =============================================================================

class PaperPortfolio:
    """
    Paper trading portfolio with simulated execution.

    Tracks positions, calculates P&L, and stores history in DuckDB.
    """

    def __init__(
        self,
        starting_capital: float = DEFAULT_STARTING_CAPITAL,
        db_path: str = "./screener/weinstein.duckdb"
    ):
        self.starting_capital = starting_capital
        self.cash = starting_capital
        self.db_path = db_path
        self.lake = DuckDBLake(db_path)
        self._ensure_tables()

    def _ensure_tables(self):
        """Create paper trading tables if they don't exist."""
        with self.lake.get_connection(read_only=False) as conn:
            # Paper trades table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_trades (
                    id VARCHAR PRIMARY KEY,
                    symbol VARCHAR,
                    side VARCHAR,
                    shares INTEGER,
                    entry_price DOUBLE,
                    entry_date DATE,
                    stop_loss DOUBLE,
                    target DOUBLE,
                    trailing_stop_pct DOUBLE,
                    status VARCHAR,
                    exit_price DOUBLE,
                    exit_date DATE,
                    exit_reason VARCHAR,
                    highest_price DOUBLE,
                    pnl DOUBLE,
                    pnl_pct DOUBLE,
                    notes VARCHAR,
                    signal_confidence DOUBLE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Portfolio snapshots table (daily NAV)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    snapshot_date DATE PRIMARY KEY,
                    cash DOUBLE,
                    positions_value DOUBLE,
                    total_value DOUBLE,
                    open_positions INTEGER,
                    daily_pnl DOUBLE,
                    daily_pnl_pct DOUBLE
                )
            """)

    def _generate_trade_id(self) -> str:
        """Generate unique trade ID."""
        import uuid
        return f"PT-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"

    def open_position(
        self,
        symbol: str,
        shares: int,
        entry_price: float,
        stop_loss: float,
        target: float = None,
        trailing_stop_pct: float = None,
        signal_confidence: float = None,
        notes: str = None,
        slippage: float = DEFAULT_SLIPPAGE_PCT
    ) -> Optional[PaperTrade]:
        """
        Open a new paper position.

        Args:
            symbol: Stock ticker
            shares: Number of shares
            entry_price: Intended entry price
            stop_loss: Stop loss price
            target: Target price (optional)
            trailing_stop_pct: Trailing stop percentage (optional)
            signal_confidence: Signal confidence score
            notes: Trade notes
            slippage: Simulated slippage (0.1% default)

        Returns:
            PaperTrade object or None if failed
        """
        # Apply slippage (buy slightly higher)
        executed_price = entry_price * (1 + slippage)
        cost = shares * executed_price

        if cost > self.cash:
            logger.warning(f"Insufficient cash for {symbol}: need ${cost:.2f}, have ${self.cash:.2f}")
            return None

        # Create trade
        trade = PaperTrade(
            id=self._generate_trade_id(),
            symbol=symbol,
            side='long',
            shares=shares,
            entry_price=executed_price,
            entry_date=date.today(),
            stop_loss=stop_loss,
            target=target,
            trailing_stop_pct=trailing_stop_pct,
            status=TradeStatus.OPEN,
            highest_price=executed_price,
            signal_confidence=signal_confidence,
            notes=notes
        )

        # Deduct cash
        self.cash -= cost

        # Store in database
        self._store_trade(trade)

        logger.info(f"Opened position: {trade.id} - {shares} {symbol} @ ${executed_price:.2f}")
        return trade

    def close_position(
        self,
        trade_id: str,
        exit_price: float,
        exit_reason: str,
        slippage: float = DEFAULT_SLIPPAGE_PCT
    ) -> Optional[PaperTrade]:
        """
        Close an open paper position.

        Args:
            trade_id: Trade ID to close
            exit_price: Exit price
            exit_reason: Reason for exit (stop_hit, target_hit, manual, etc.)
            slippage: Simulated slippage (sell slightly lower)

        Returns:
            Updated PaperTrade or None if not found
        """
        trade = self.get_trade(trade_id)
        if trade is None:
            logger.warning(f"Trade {trade_id} not found")
            return None

        if trade.status != TradeStatus.OPEN:
            logger.warning(f"Trade {trade_id} is not open")
            return None

        # Apply slippage (sell slightly lower)
        executed_price = exit_price * (1 - slippage)

        # Calculate P&L
        if trade.side == 'long':
            pnl = (executed_price - trade.entry_price) * trade.shares
            pnl_pct = ((executed_price / trade.entry_price) - 1) * 100
        else:  # short
            pnl = (trade.entry_price - executed_price) * trade.shares
            pnl_pct = ((trade.entry_price / executed_price) - 1) * 100

        # Update trade
        trade.exit_price = executed_price
        trade.exit_date = date.today()
        trade.exit_reason = exit_reason
        trade.status = TradeStatus.CLOSED
        trade.pnl = pnl
        trade.pnl_pct = pnl_pct

        # Add cash back
        self.cash += trade.shares * executed_price

        # Update in database
        self._update_trade(trade)

        logger.info(f"Closed position: {trade_id} - P&L: ${pnl:.2f} ({pnl_pct:.1f}%)")
        return trade

    def update_trailing_stops(self, price_data: Dict[str, float]) -> List[PaperTrade]:
        """
        Update trailing stops based on current prices.

        Args:
            price_data: Dict mapping symbol to current price

        Returns:
            List of trades that hit their stops
        """
        stopped_trades = []
        open_trades = self.get_open_positions()

        for trade in open_trades:
            if trade.symbol not in price_data:
                continue

            current_price = price_data[trade.symbol]

            # Update highest price
            if current_price > (trade.highest_price or 0):
                trade.highest_price = current_price
                self._update_trade(trade)

            # Check trailing stop
            if trade.trailing_stop_pct:
                trailing_stop = trade.highest_price * (1 - trade.trailing_stop_pct / 100)
                if current_price <= trailing_stop:
                    closed = self.close_position(
                        trade.id,
                        current_price,
                        exit_reason='trailing_stop'
                    )
                    if closed:
                        stopped_trades.append(closed)
                    continue

            # Check fixed stop loss
            if trade.stop_loss and current_price <= trade.stop_loss:
                closed = self.close_position(
                    trade.id,
                    current_price,
                    exit_reason='stop_loss'
                )
                if closed:
                    stopped_trades.append(closed)
                continue

            # Check target
            if trade.target and current_price >= trade.target:
                closed = self.close_position(
                    trade.id,
                    current_price,
                    exit_reason='target_hit'
                )
                if closed:
                    stopped_trades.append(closed)

        return stopped_trades

    def get_trade(self, trade_id: str) -> Optional[PaperTrade]:
        """Get a specific trade by ID."""
        with self.lake.get_connection(read_only=True) as conn:
            result = conn.execute("""
                SELECT * FROM paper_trades WHERE id = ?
            """, [trade_id]).fetchone()

        if result is None:
            return None

        return self._row_to_trade(result)

    def get_open_positions(self) -> List[PaperTrade]:
        """Get all open positions."""
        with self.lake.get_connection(read_only=True) as conn:
            results = conn.execute("""
                SELECT * FROM paper_trades WHERE status = 'open'
                ORDER BY entry_date DESC
            """).fetchall()

        return [self._row_to_trade(r) for r in results]

    def get_closed_trades(
        self,
        start_date: date = None,
        end_date: date = None,
        limit: int = 100
    ) -> List[PaperTrade]:
        """Get closed trades with optional date filter."""
        query = "SELECT * FROM paper_trades WHERE status = 'closed'"
        params = []

        if start_date:
            query += " AND exit_date >= ?"
            params.append(start_date)

        if end_date:
            query += " AND exit_date <= ?"
            params.append(end_date)

        query += f" ORDER BY exit_date DESC LIMIT {limit}"

        with self.lake.get_connection(read_only=True) as conn:
            results = conn.execute(query, params).fetchall()
        return [self._row_to_trade(r) for r in results]

    def get_portfolio_value(self, price_data: Dict[str, float]) -> Dict:
        """
        Calculate current portfolio value.

        Args:
            price_data: Dict mapping symbol to current price

        Returns:
            Dict with cash, positions_value, total_value
        """
        positions_value = 0.0
        open_positions = self.get_open_positions()

        for trade in open_positions:
            if trade.symbol in price_data:
                positions_value += trade.shares * price_data[trade.symbol]
            else:
                # Use entry price if current price not available
                positions_value += trade.shares * trade.entry_price

        total_value = self.cash + positions_value

        return {
            'cash': self.cash,
            'positions_value': positions_value,
            'total_value': total_value,
            'open_positions': len(open_positions),
            'total_return': total_value - self.starting_capital,
            'total_return_pct': ((total_value / self.starting_capital) - 1) * 100
        }

    def get_performance_stats(self) -> Dict:
        """Calculate overall trading performance statistics."""
        closed = self.get_closed_trades(limit=1000)

        if not closed:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'profit_factor': 0,
                'total_pnl': 0,
                'max_drawdown': 0,
            }

        winners = [t for t in closed if (t.pnl or 0) > 0]
        losers = [t for t in closed if (t.pnl or 0) <= 0]

        total_wins = sum(t.pnl or 0 for t in winners)
        total_losses = abs(sum(t.pnl or 0 for t in losers))

        return {
            'total_trades': len(closed),
            'winners': len(winners),
            'losers': len(losers),
            'win_rate': (len(winners) / len(closed) * 100) if closed else 0,
            'avg_win': (total_wins / len(winners)) if winners else 0,
            'avg_loss': (total_losses / len(losers)) if losers else 0,
            'avg_win_pct': sum(t.pnl_pct or 0 for t in winners) / len(winners) if winners else 0,
            'avg_loss_pct': abs(sum(t.pnl_pct or 0 for t in losers) / len(losers)) if losers else 0,
            'profit_factor': (total_wins / total_losses) if total_losses > 0 else float('inf'),
            'total_pnl': sum(t.pnl or 0 for t in closed),
            'expectancy': sum(t.pnl or 0 for t in closed) / len(closed) if closed else 0,
        }

    def _store_trade(self, trade: PaperTrade):
        """Store a trade in the database."""
        with self.lake.get_connection(read_only=False) as conn:
            conn.execute("""
                INSERT INTO paper_trades (
                    id, symbol, side, shares, entry_price, entry_date,
                    stop_loss, target, trailing_stop_pct, status, exit_price,
                    exit_date, exit_reason, highest_price, pnl, pnl_pct,
                    notes, signal_confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                trade.id, trade.symbol, trade.side, trade.shares,
                trade.entry_price, trade.entry_date, trade.stop_loss,
                trade.target, trade.trailing_stop_pct, trade.status.value,
                trade.exit_price, trade.exit_date, trade.exit_reason,
                trade.highest_price, trade.pnl, trade.pnl_pct,
                trade.notes, trade.signal_confidence, trade.created_at
            ])

    def _update_trade(self, trade: PaperTrade):
        """Update an existing trade in the database."""
        with self.lake.get_connection(read_only=False) as conn:
            conn.execute("""
                UPDATE paper_trades SET
                    status = ?, exit_price = ?, exit_date = ?, exit_reason = ?,
                    highest_price = ?, pnl = ?, pnl_pct = ?
                WHERE id = ?
            """, [
                trade.status.value, trade.exit_price, trade.exit_date,
                trade.exit_reason, trade.highest_price, trade.pnl,
                trade.pnl_pct, trade.id
            ])

    def _row_to_trade(self, row) -> PaperTrade:
        """Convert a database row to PaperTrade."""
        return PaperTrade(
            id=row[0],
            symbol=row[1],
            side=row[2],
            shares=row[3],
            entry_price=row[4],
            entry_date=row[5],
            stop_loss=row[6],
            target=row[7],
            trailing_stop_pct=row[8],
            status=TradeStatus(row[9]) if row[9] else TradeStatus.OPEN,
            exit_price=row[10],
            exit_date=row[11],
            exit_reason=row[12],
            highest_price=row[13],
            pnl=row[14],
            pnl_pct=row[15],
            notes=row[16],
            signal_confidence=row[17],
            created_at=row[18] if len(row) > 18 else datetime.now()
        )


# =============================================================================
# Convenience Functions
# =============================================================================

# Module-level instances
_portfolio: Optional[PaperPortfolio] = None
_alert_channel: Optional[AlertChannel] = None


def get_portfolio() -> PaperPortfolio:
    """Get or create the singleton PaperPortfolio instance."""
    global _portfolio
    if _portfolio is None:
        _portfolio = PaperPortfolio()
    return _portfolio


def get_alert_channel() -> AlertChannel:
    """Get or create the alert channel based on configuration."""
    global _alert_channel
    if _alert_channel is None:
        channels = []

        # Always include console for testing
        channels.append(ConsoleChannel())

        # Add Discord if configured
        if DISCORD_WEBHOOK_URL:
            channels.append(DiscordWebhook())

        # Add Telegram if configured
        if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
            channels.append(TelegramBot())

        _alert_channel = MultiChannel(channels) if len(channels) > 1 else channels[0]

    return _alert_channel


def send_trade_alert(
    symbol: str,
    action: str,
    price: float,
    stop_loss: float = None,
    target: float = None,
    risk_pct: float = None,
    shares: int = None,
    confidence: float = None,
    signal_strength: str = None,
    notes: str = None
) -> bool:
    """
    Send a trade alert to configured channels.

    Args:
        symbol: Stock ticker
        action: 'BUY', 'SELL', 'SIGNAL', etc.
        price: Current/target price
        stop_loss: Stop loss level
        target: Target price
        risk_pct: Position risk percentage
        shares: Number of shares
        confidence: Signal confidence (0-100)
        signal_strength: 'ELITE', 'STRONG', 'MODERATE', 'WEAK'
        notes: Additional notes

    Returns:
        True if alert was sent successfully
    """
    try:
        action_enum = AlertAction[action.upper()]
    except KeyError:
        action_enum = AlertAction.SIGNAL

    alert = TradeAlert(
        symbol=symbol,
        action=action_enum,
        price=price,
        stop_loss=stop_loss,
        target=target,
        risk_pct=risk_pct,
        shares=shares,
        confidence=confidence,
        signal_strength=signal_strength,
        notes=notes
    )

    channel = get_alert_channel()
    return channel.send(alert)


def paper_buy(
    symbol: str,
    shares: int,
    entry_price: float,
    stop_loss: float,
    target: float = None,
    trailing_stop_pct: float = None,
    confidence: float = None,
    send_alert: bool = True
) -> Optional[PaperTrade]:
    """
    Open a paper long position and optionally send an alert.

    Args:
        symbol: Stock ticker
        shares: Number of shares
        entry_price: Entry price
        stop_loss: Stop loss price
        target: Target price
        trailing_stop_pct: Trailing stop percentage
        confidence: Signal confidence
        send_alert: Whether to send alert to Discord/Telegram

    Returns:
        PaperTrade if successful
    """
    portfolio = get_portfolio()

    trade = portfolio.open_position(
        symbol=symbol,
        shares=shares,
        entry_price=entry_price,
        stop_loss=stop_loss,
        target=target,
        trailing_stop_pct=trailing_stop_pct,
        signal_confidence=confidence
    )

    if trade and send_alert:
        risk_pct = abs((stop_loss - entry_price) / entry_price) * 100
        send_trade_alert(
            symbol=symbol,
            action='BUY',
            price=trade.entry_price,
            stop_loss=stop_loss,
            target=target,
            risk_pct=risk_pct,
            shares=shares,
            confidence=confidence,
            notes=f"Paper trade: {trade.id}"
        )

    return trade


def paper_sell(
    trade_id: str,
    exit_price: float,
    reason: str = 'manual',
    send_alert: bool = True
) -> Optional[PaperTrade]:
    """
    Close a paper position and optionally send an alert.

    Args:
        trade_id: Trade ID to close
        exit_price: Exit price
        reason: Exit reason
        send_alert: Whether to send alert

    Returns:
        Closed PaperTrade if successful
    """
    portfolio = get_portfolio()
    trade = portfolio.close_position(trade_id, exit_price, reason)

    if trade and send_alert:
        action_map = {
            'stop_loss': AlertAction.STOP_HIT,
            'trailing_stop': AlertAction.TRAILING_STOP,
            'target_hit': AlertAction.TARGET_HIT,
            'time_stop': AlertAction.TIME_STOP,
        }
        action = action_map.get(reason, AlertAction.SELL)

        pnl_str = f"+${trade.pnl:.2f}" if trade.pnl >= 0 else f"-${abs(trade.pnl):.2f}"
        pnl_pct_str = f"+{trade.pnl_pct:.1f}%" if trade.pnl_pct >= 0 else f"{trade.pnl_pct:.1f}%"

        send_trade_alert(
            symbol=trade.symbol,
            action=action.value,
            price=trade.exit_price,
            shares=trade.shares,
            notes=f"P&L: {pnl_str} ({pnl_pct_str}) | Reason: {reason}"
        )

    return trade


def get_portfolio_summary() -> Dict:
    """Get current portfolio summary with performance stats."""
    portfolio = get_portfolio()

    # Get current prices for open positions
    open_positions = portfolio.get_open_positions()
    price_data = {}

    if open_positions:
        # Try to get current prices from DuckDB (latest close)
        for trade in open_positions:
            try:
                df = portfolio.lake.get_symbol(trade.symbol)
                if df is not None and len(df) > 0:
                    price_data[trade.symbol] = df['close'].iloc[-1]
            except Exception:
                pass

    value = portfolio.get_portfolio_value(price_data)
    stats = portfolio.get_performance_stats()

    return {
        **value,
        **stats,
        'starting_capital': portfolio.starting_capital,
    }


# =============================================================================
# CLI Interface
# =============================================================================

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Paper Trading System")
    parser.add_argument("--test-alert", action="store_true", help="Send test alert")
    parser.add_argument("--status", action="store_true", help="Show portfolio status")
    parser.add_argument("--trades", action="store_true", help="Show recent trades")

    args = parser.parse_args()

    if args.test_alert:
        print("Sending test alert...")
        success = send_trade_alert(
            symbol='TEST',
            action='SIGNAL',
            price=100.00,
            stop_loss=95.00,
            target=120.00,
            risk_pct=5.0,
            confidence=85,
            signal_strength='STRONG',
            notes='This is a test alert from the paper trading system'
        )
        print(f"Alert sent: {success}")

    elif args.status:
        summary = get_portfolio_summary()
        print("\n=== Portfolio Summary ===")
        print(f"Starting Capital: ${summary['starting_capital']:,.2f}")
        print(f"Cash: ${summary['cash']:,.2f}")
        print(f"Positions Value: ${summary['positions_value']:,.2f}")
        print(f"Total Value: ${summary['total_value']:,.2f}")
        print(f"Total Return: ${summary['total_return']:,.2f} ({summary['total_return_pct']:.1f}%)")
        print(f"\n=== Performance ===")
        print(f"Total Trades: {summary['total_trades']}")
        print(f"Win Rate: {summary['win_rate']:.1f}%")
        print(f"Avg Win: ${summary.get('avg_win', 0):,.2f}")
        print(f"Avg Loss: ${summary.get('avg_loss', 0):,.2f}")
        print(f"Profit Factor: {summary.get('profit_factor', 0):.2f}")
        print(f"Total P&L: ${summary.get('total_pnl', 0):,.2f}")

    elif args.trades:
        portfolio = get_portfolio()
        print("\n=== Open Positions ===")
        for trade in portfolio.get_open_positions():
            print(f"  {trade.id}: {trade.shares} {trade.symbol} @ ${trade.entry_price:.2f}")

        print("\n=== Recent Closed Trades ===")
        for trade in portfolio.get_closed_trades(limit=10):
            pnl_str = f"+${trade.pnl:.2f}" if trade.pnl >= 0 else f"-${abs(trade.pnl):.2f}"
            print(f"  {trade.id}: {trade.symbol} | {pnl_str} | {trade.exit_reason}")

    else:
        parser.print_help()
