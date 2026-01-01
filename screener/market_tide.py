"""
Market Tide - Risk On/Off Regime Filter

PROBLEM: Weinstein explicitly states "Never buy a stock in a Stage 4 Market."
The current screener checks the stock and sector, but ignores the overall market.

SOLUTION: Automate the Risk On/Risk Off decision using:
1. Net New Highs (NNH) - Market breadth indicator
2. SPY Trend Alignment - Price vs 200 SMA
3. Global TRADING_MODE flag that penalizes confidence scores

Usage:
    from screener.market_tide import MarketTide, get_trading_mode

    tide = MarketTide()
    mode = tide.get_current_mode()  # RISK_ON or RISK_OFF

    # Apply penalty to confidence scores
    adjusted_confidence = tide.adjust_confidence(raw_confidence)

Rules:
    - NNH negative for 5 consecutive days -> RISK_OFF
    - SPY < 200 SMA -> RISK_OFF
    - RISK_OFF penalizes all breakout confidence by -50%
"""

import logging
from datetime import date, datetime, timedelta
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np

from .duckdb_lake import DuckDBLake
from . import config

logger = logging.getLogger(__name__)


class TradingMode(Enum):
    """Global trading mode based on market conditions."""
    RISK_ON = "risk_on"      # Normal trading - take breakout signals
    RISK_OFF = "risk_off"    # Defensive - reduce/avoid new longs
    CAUTION = "caution"      # Mixed signals - proceed carefully


@dataclass
class MarketBreadth:
    """Daily market breadth snapshot."""
    date: date
    stocks_at_52w_high: int = 0
    stocks_at_52w_low: int = 0
    net_new_highs: int = 0            # highs - lows
    advancing_stocks: int = 0
    declining_stocks: int = 0
    advance_decline_ratio: float = 1.0
    percent_above_200sma: float = 50.0


@dataclass
class TrendAnalysis:
    """SPY/Market trend analysis."""
    symbol: str = "SPY"
    current_price: float = 0.0
    sma_200: float = 0.0
    sma_50: float = 0.0
    price_vs_200sma_pct: float = 0.0   # +5% means 5% above 200 SMA
    is_above_200sma: bool = True
    is_above_50sma: bool = True
    sma_50_above_200: bool = True      # Golden/Death cross
    trend_strength: str = "bullish"    # bullish, bearish, neutral


@dataclass
class MarketTideStatus:
    """Complete market tide status."""
    trading_mode: TradingMode
    confidence_penalty: float = 0.0    # Penalty to apply (0-100)
    breadth: Optional[MarketBreadth] = None
    trend: Optional[TrendAnalysis] = None

    # Trigger reasons
    nnh_consecutive_negative: int = 0
    spy_below_200sma: bool = False

    # Summary
    risk_factors: List[str] = field(default_factory=list)
    message: str = ""
    as_of_date: date = None

    @property
    def is_risk_off(self) -> bool:
        return self.trading_mode == TradingMode.RISK_OFF

    @property
    def is_risk_on(self) -> bool:
        return self.trading_mode == TradingMode.RISK_ON


class MarketTide:
    """
    Market Tide - Risk On/Off Decision Engine

    Implements Weinstein's market awareness:
    - Never buy in a Stage 4 market
    - Watch market breadth (net new highs)
    - Respect the primary trend (200 SMA)
    """

    # Configuration
    NNH_CONSECUTIVE_DAYS = 5           # Days of negative NNH to trigger RISK_OFF
    RISK_OFF_PENALTY = 50.0            # Confidence penalty when RISK_OFF
    CAUTION_PENALTY = 25.0             # Confidence penalty when CAUTION
    SMA_200_PERIOD = 200               # Days for long-term trend
    SMA_50_PERIOD = 50                 # Days for medium-term trend
    BENCHMARK_SYMBOL = "SPY"           # Market proxy

    # 52-week high/low lookback
    WEEKS_52 = 252                     # Trading days in a year

    def __init__(self, db_path: str = "./screener/weinstein.duckdb"):
        self.db_path = db_path
        self.lake = DuckDBLake(db_path)
        self._breadth_history: List[MarketBreadth] = []

    def calculate_net_new_highs(
        self,
        symbols: List[str] = None,
        as_of_date: date = None
    ) -> MarketBreadth:
        """
        Calculate Net New Highs (NNH) for the market using vectorized SQL.

        NNH = (Stocks at 52-week High) - (Stocks at 52-week Low)

        Positive NNH = healthy market breadth
        Negative NNH = deteriorating breadth

        This method uses DuckDB window functions to calculate breadth
        for the entire universe in a single query (~2 seconds vs ~15 minutes).

        Args:
            symbols: List of symbols to analyze (all if None)
            as_of_date: Date to calculate for (today if None)

        Returns:
            MarketBreadth with NNH and related metrics
        """
        if as_of_date is None:
            as_of_date = date.today()

        # Build symbol filter clause if specific symbols requested
        symbol_filter = ""
        if symbols:
            # Use a CTE for symbol filtering
            symbol_list = ",".join([f"'{s}'" for s in symbols])
            symbol_filter = f"AND symbol IN ({symbol_list})"

        # Vectorized SQL query using window functions
        # Calculates all breadth metrics in a single pass
        query = f"""
        WITH latest_dates AS (
            -- Get the latest available date for each symbol up to as_of_date
            SELECT symbol, MAX(date) as max_date
            FROM ohlcv
            WHERE date <= ?
            {symbol_filter}
            GROUP BY symbol
        ),
        symbol_stats AS (
            -- Calculate 52-week highs/lows using window functions
            SELECT
                o.symbol,
                o.date,
                o.close,
                o.high,
                o.low,
                -- 52-week (252 trading days) high - exclude current day
                MAX(o.high) OVER (
                    PARTITION BY o.symbol
                    ORDER BY o.date
                    ROWS BETWEEN 252 PRECEDING AND 1 PRECEDING
                ) as high_52w,
                -- 52-week low - exclude current day
                MIN(o.low) OVER (
                    PARTITION BY o.symbol
                    ORDER BY o.date
                    ROWS BETWEEN 252 PRECEDING AND 1 PRECEDING
                ) as low_52w,
                -- Previous day close for advancing/declining
                LAG(o.close) OVER (
                    PARTITION BY o.symbol
                    ORDER BY o.date
                ) as prev_close,
                -- 200-day SMA
                AVG(o.close) OVER (
                    PARTITION BY o.symbol
                    ORDER BY o.date
                    ROWS BETWEEN 200 PRECEDING AND 1 PRECEDING
                ) as sma_200,
                -- Count rows to ensure sufficient history
                COUNT(*) OVER (
                    PARTITION BY o.symbol
                    ORDER BY o.date
                    ROWS BETWEEN 252 PRECEDING AND CURRENT ROW
                ) as row_count
            FROM ohlcv o
            INNER JOIN latest_dates ld ON o.symbol = ld.symbol AND o.date = ld.max_date
        )
        SELECT
            -- Stocks at 52-week high (within 1%)
            SUM(CASE WHEN close >= high_52w * 0.99 AND high_52w IS NOT NULL THEN 1 ELSE 0 END)::INTEGER as stocks_at_52w_high,
            -- Stocks at 52-week low (within 1%)
            SUM(CASE WHEN close <= low_52w * 1.01 AND low_52w IS NOT NULL THEN 1 ELSE 0 END)::INTEGER as stocks_at_52w_low,
            -- Advancing stocks
            SUM(CASE WHEN close > prev_close AND prev_close IS NOT NULL THEN 1 ELSE 0 END)::INTEGER as advancing,
            -- Declining stocks
            SUM(CASE WHEN close < prev_close AND prev_close IS NOT NULL THEN 1 ELSE 0 END)::INTEGER as declining,
            -- Stocks above 200 SMA
            SUM(CASE WHEN close > sma_200 AND sma_200 IS NOT NULL THEN 1 ELSE 0 END)::INTEGER as above_200sma,
            -- Total analyzed (with sufficient history)
            SUM(CASE WHEN row_count >= 252 THEN 1 ELSE 0 END)::INTEGER as total_analyzed
        FROM symbol_stats
        WHERE row_count >= 252  -- Only include symbols with at least 1 year of data
        """

        try:
            with self.lake.get_connection(read_only=True) as conn:
                result = conn.execute(query, [as_of_date]).fetchdf()

            if result.empty or result.iloc[0]['total_analyzed'] == 0:
                logger.warning("No symbols with sufficient history for breadth calculation")
                return MarketBreadth(date=as_of_date)

            row = result.iloc[0]
            highs = int(row['stocks_at_52w_high'])
            lows = int(row['stocks_at_52w_low'])
            advancing = int(row['advancing'])
            declining = int(row['declining'])
            above_200sma = int(row['above_200sma'])
            total_analyzed = int(row['total_analyzed'])

            net_new_highs = highs - lows
            ad_ratio = advancing / declining if declining > 0 else float('inf')
            pct_above_200 = (above_200sma / total_analyzed * 100) if total_analyzed > 0 else 50.0

            breadth = MarketBreadth(
                date=as_of_date,
                stocks_at_52w_high=highs,
                stocks_at_52w_low=lows,
                net_new_highs=net_new_highs,
                advancing_stocks=advancing,
                declining_stocks=declining,
                advance_decline_ratio=round(ad_ratio, 2),
                percent_above_200sma=round(pct_above_200, 1)
            )

            logger.info(
                f"Market breadth {as_of_date}: NNH={net_new_highs} "
                f"(H:{highs} L:{lows}), A/D={ad_ratio:.2f}, "
                f">{200}SMA: {pct_above_200:.1f}%"
            )

            return breadth

        except Exception as e:
            logger.error(f"Error in vectorized breadth calculation: {e}")
            # Return empty breadth on error
            return MarketBreadth(date=as_of_date)

    def analyze_spy_trend(self, as_of_date: date = None) -> TrendAnalysis:
        """
        Analyze SPY trend vs 200 SMA.

        Rule: If SPY < 200 SMA, disable all long entries.

        Args:
            as_of_date: Date to analyze (today if None)

        Returns:
            TrendAnalysis with trend status
        """
        if as_of_date is None:
            as_of_date = date.today()

        symbol = self.BENCHMARK_SYMBOL
        df = self.lake.get_symbol(symbol)

        if df is None or len(df) < self.SMA_200_PERIOD:
            logger.warning(f"Insufficient data for {symbol} trend analysis")
            return TrendAnalysis(symbol=symbol)

        # Filter to as_of_date
        if isinstance(df.index, pd.DatetimeIndex):
            df = df[df.index.date <= as_of_date]

        if len(df) < self.SMA_200_PERIOD:
            return TrendAnalysis(symbol=symbol)

        current_price = df['close'].iloc[-1]
        sma_200 = df['close'].tail(self.SMA_200_PERIOD).mean()
        sma_50 = df['close'].tail(self.SMA_50_PERIOD).mean()

        price_vs_200 = ((current_price - sma_200) / sma_200) * 100
        is_above_200 = current_price > sma_200
        is_above_50 = current_price > sma_50
        golden_cross = sma_50 > sma_200

        # Determine trend strength
        if is_above_200 and golden_cross and price_vs_200 > 3:
            trend_strength = "strongly_bullish"
        elif is_above_200:
            trend_strength = "bullish"
        elif not is_above_200 and not golden_cross and price_vs_200 < -3:
            trend_strength = "strongly_bearish"
        elif not is_above_200:
            trend_strength = "bearish"
        else:
            trend_strength = "neutral"

        analysis = TrendAnalysis(
            symbol=symbol,
            current_price=round(current_price, 2),
            sma_200=round(sma_200, 2),
            sma_50=round(sma_50, 2),
            price_vs_200sma_pct=round(price_vs_200, 2),
            is_above_200sma=is_above_200,
            is_above_50sma=is_above_50,
            sma_50_above_200=golden_cross,
            trend_strength=trend_strength
        )

        logger.info(
            f"{symbol} trend: {current_price:.2f} vs 200SMA {sma_200:.2f} "
            f"({price_vs_200:+.1f}%) - {trend_strength}"
        )

        return analysis

    def get_nnh_streak(
        self,
        lookback_days: int = 10,
        as_of_date: date = None
    ) -> int:
        """
        Count consecutive days of negative Net New Highs using vectorized SQL.

        Args:
            lookback_days: Days to look back
            as_of_date: End date (today if None)

        Returns:
            Number of consecutive negative NNH days (0 if positive streak)
        """
        if as_of_date is None:
            as_of_date = date.today()

        # Vectorized query to calculate NNH for multiple dates at once
        query = """
        WITH date_range AS (
            -- Get distinct trading dates in range
            SELECT DISTINCT date
            FROM ohlcv
            WHERE date <= ? AND date >= ? - INTERVAL ? DAY
            ORDER BY date DESC
            LIMIT ?
        ),
        daily_stats AS (
            -- For each date, calculate the 52-week high/low status
            SELECT
                o.date,
                o.symbol,
                o.close,
                MAX(o.high) OVER (
                    PARTITION BY o.symbol
                    ORDER BY o.date
                    ROWS BETWEEN 252 PRECEDING AND 1 PRECEDING
                ) as high_52w,
                MIN(o.low) OVER (
                    PARTITION BY o.symbol
                    ORDER BY o.date
                    ROWS BETWEEN 252 PRECEDING AND 1 PRECEDING
                ) as low_52w,
                COUNT(*) OVER (
                    PARTITION BY o.symbol
                    ORDER BY o.date
                    ROWS BETWEEN 252 PRECEDING AND CURRENT ROW
                ) as row_count
            FROM ohlcv o
            WHERE o.date IN (SELECT date FROM date_range)
        ),
        daily_breadth AS (
            -- Aggregate to daily NNH
            SELECT
                date,
                SUM(CASE WHEN close >= high_52w * 0.99 AND high_52w IS NOT NULL AND row_count >= 252 THEN 1 ELSE 0 END) as highs,
                SUM(CASE WHEN close <= low_52w * 1.01 AND low_52w IS NOT NULL AND row_count >= 252 THEN 1 ELSE 0 END) as lows
            FROM daily_stats
            WHERE row_count >= 252
            GROUP BY date
        )
        SELECT
            date,
            (highs - lows) as net_new_highs
        FROM daily_breadth
        ORDER BY date DESC
        """

        try:
            start_date = as_of_date - timedelta(days=lookback_days * 2)  # Extra buffer for weekends
            with self.lake.get_connection(read_only=True) as conn:
                result = conn.execute(query, [as_of_date, start_date, lookback_days * 2, lookback_days]).fetchdf()

            if result.empty:
                return 0

            consecutive_negative = 0
            for _, row in result.iterrows():
                if row['net_new_highs'] < 0:
                    consecutive_negative += 1
                else:
                    break  # Streak broken

            return consecutive_negative

        except Exception as e:
            logger.error(f"Error calculating NNH streak: {e}")
            return 0

    def get_current_mode(
        self,
        symbols: List[str] = None,
        as_of_date: date = None
    ) -> MarketTideStatus:
        """
        Determine current trading mode based on market conditions.

        Rules:
        1. NNH negative for 5+ consecutive days -> RISK_OFF
        2. SPY < 200 SMA -> RISK_OFF
        3. Both conditions -> RISK_OFF with higher penalty
        4. One warning sign -> CAUTION
        5. All clear -> RISK_ON

        Args:
            symbols: Symbols to analyze for breadth
            as_of_date: Date to analyze

        Returns:
            MarketTideStatus with mode and details
        """
        if as_of_date is None:
            as_of_date = date.today()

        # Calculate breadth (now vectorized - single SQL query)
        breadth = self.calculate_net_new_highs(symbols, as_of_date)

        # Analyze SPY trend
        trend = self.analyze_spy_trend(as_of_date)

        # Get NNH streak using vectorized method (single SQL query for all days)
        negative_days = self.get_nnh_streak(
            lookback_days=self.NNH_CONSECUTIVE_DAYS,
            as_of_date=as_of_date
        )

        # Determine mode
        risk_factors = []
        trading_mode = TradingMode.RISK_ON
        penalty = 0.0

        # Check NNH condition
        nnh_triggered = negative_days >= self.NNH_CONSECUTIVE_DAYS
        if nnh_triggered:
            risk_factors.append(
                f"NNH negative for {negative_days} consecutive days"
            )

        # Check SPY trend condition
        spy_below_200 = not trend.is_above_200sma
        if spy_below_200:
            risk_factors.append(
                f"SPY below 200 SMA ({trend.current_price:.2f} vs {trend.sma_200:.2f})"
            )

        # Determine final mode
        if nnh_triggered and spy_below_200:
            # Both conditions - maximum caution
            trading_mode = TradingMode.RISK_OFF
            penalty = self.RISK_OFF_PENALTY * 1.5  # Extra penalty
            message = "RISK OFF: Both breadth and trend negative"
        elif nnh_triggered or spy_below_200:
            # One condition - risk off
            trading_mode = TradingMode.RISK_OFF
            penalty = self.RISK_OFF_PENALTY
            message = "RISK OFF: Market conditions unfavorable"
        elif breadth.net_new_highs < 0 or trend.price_vs_200sma_pct < 3:
            # Warning signs but not triggered
            trading_mode = TradingMode.CAUTION
            penalty = self.CAUTION_PENALTY
            message = "CAUTION: Early warning signs present"
        else:
            # All clear
            trading_mode = TradingMode.RISK_ON
            penalty = 0.0
            message = "RISK ON: Market conditions favorable"

        status = MarketTideStatus(
            trading_mode=trading_mode,
            confidence_penalty=penalty,
            breadth=breadth,
            trend=trend,
            nnh_consecutive_negative=negative_days,
            spy_below_200sma=spy_below_200,
            risk_factors=risk_factors,
            message=message,
            as_of_date=as_of_date
        )

        logger.info(f"Market Tide: {trading_mode.value} - {message}")

        return status

    def adjust_confidence(
        self,
        raw_confidence: float,
        status: MarketTideStatus = None
    ) -> float:
        """
        Adjust confidence score based on market conditions.

        In RISK_OFF mode, penalize confidence by configured percentage.

        Args:
            raw_confidence: Original confidence score (0-100)
            status: MarketTideStatus (fetched if None)

        Returns:
            Adjusted confidence score
        """
        if status is None:
            status = self.get_current_mode()

        penalty = status.confidence_penalty

        if penalty <= 0:
            return raw_confidence

        # Apply penalty
        adjusted = raw_confidence - penalty

        # Don't go below 0
        adjusted = max(0, adjusted)

        logger.debug(
            f"Confidence adjusted: {raw_confidence:.1f} -> {adjusted:.1f} "
            f"(penalty: -{penalty:.1f})"
        )

        return adjusted

    def should_take_long(self, status: MarketTideStatus = None) -> Tuple[bool, str]:
        """
        Check if long entries should be taken.

        Args:
            status: MarketTideStatus (fetched if None)

        Returns:
            Tuple of (should_take_long, reason)
        """
        if status is None:
            status = self.get_current_mode()

        if status.trading_mode == TradingMode.RISK_OFF:
            return False, f"RISK_OFF: {status.message}"
        elif status.trading_mode == TradingMode.CAUTION:
            return True, f"CAUTION: Proceed with reduced size - {status.message}"
        else:
            return True, "RISK_ON: Full position size allowed"

    def get_status_summary(self, status: MarketTideStatus = None) -> Dict:
        """
        Get summary dict for API/dashboard use.

        Returns:
            Dict with market tide status
        """
        if status is None:
            status = self.get_current_mode()

        summary = {
            'trading_mode': status.trading_mode.value,
            'is_risk_on': status.is_risk_on,
            'is_risk_off': status.is_risk_off,
            'confidence_penalty': status.confidence_penalty,
            'message': status.message,
            'risk_factors': status.risk_factors,
            'as_of_date': status.as_of_date.isoformat() if status.as_of_date else None,
        }

        if status.breadth:
            summary['breadth'] = {
                'net_new_highs': status.breadth.net_new_highs,
                'stocks_at_52w_high': status.breadth.stocks_at_52w_high,
                'stocks_at_52w_low': status.breadth.stocks_at_52w_low,
                'advance_decline_ratio': status.breadth.advance_decline_ratio,
                'percent_above_200sma': status.breadth.percent_above_200sma,
            }

        if status.trend:
            summary['trend'] = {
                'symbol': status.trend.symbol,
                'current_price': status.trend.current_price,
                'sma_200': status.trend.sma_200,
                'price_vs_200sma_pct': status.trend.price_vs_200sma_pct,
                'is_above_200sma': status.trend.is_above_200sma,
                'trend_strength': status.trend.trend_strength,
            }

        return summary


# Module-level singleton
_tide_instance: Optional[MarketTide] = None


def get_tide() -> MarketTide:
    """Get or create the singleton MarketTide instance."""
    global _tide_instance
    if _tide_instance is None:
        _tide_instance = MarketTide()
    return _tide_instance


def get_trading_mode(as_of_date: date = None) -> MarketTideStatus:
    """
    Convenience function to get current trading mode.

    Returns:
        MarketTideStatus with mode and details
    """
    tide = get_tide()
    return tide.get_current_mode(as_of_date=as_of_date)


def adjust_confidence_for_market(
    raw_confidence: float,
    as_of_date: date = None
) -> float:
    """
    Convenience function to adjust confidence for market conditions.

    Args:
        raw_confidence: Original confidence score
        as_of_date: Date to check

    Returns:
        Adjusted confidence score
    """
    tide = get_tide()
    status = tide.get_current_mode(as_of_date=as_of_date)
    return tide.adjust_confidence(raw_confidence, status)


def should_take_long_position(as_of_date: date = None) -> Tuple[bool, str]:
    """
    Convenience function to check if longs are allowed.

    Returns:
        Tuple of (should_take_long, reason)
    """
    tide = get_tide()
    status = tide.get_current_mode(as_of_date=as_of_date)
    return tide.should_take_long(status)


def get_market_tide_summary(as_of_date: date = None) -> Dict:
    """
    Convenience function to get market tide summary.

    Returns:
        Dict with full market tide status
    """
    tide = get_tide()
    status = tide.get_current_mode(as_of_date=as_of_date)
    return tide.get_status_summary(status)


# DuckDB table for storing breadth history
BREADTH_HISTORY_TABLE = "market_breadth_history"


def store_breadth_snapshot(breadth: MarketBreadth) -> bool:
    """Store breadth snapshot to DuckDB for historical tracking."""
    tide = get_tide()

    try:
        # Ensure table exists
        tide.lake.conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {BREADTH_HISTORY_TABLE} (
                date DATE PRIMARY KEY,
                stocks_at_52w_high INTEGER,
                stocks_at_52w_low INTEGER,
                net_new_highs INTEGER,
                advancing_stocks INTEGER,
                declining_stocks INTEGER,
                advance_decline_ratio DOUBLE,
                percent_above_200sma DOUBLE,
                stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Insert or replace
        tide.lake.conn.execute(f"""
            INSERT OR REPLACE INTO {BREADTH_HISTORY_TABLE}
            (date, stocks_at_52w_high, stocks_at_52w_low, net_new_highs,
             advancing_stocks, declining_stocks, advance_decline_ratio,
             percent_above_200sma)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            breadth.date,
            breadth.stocks_at_52w_high,
            breadth.stocks_at_52w_low,
            breadth.net_new_highs,
            breadth.advancing_stocks,
            breadth.declining_stocks,
            breadth.advance_decline_ratio,
            breadth.percent_above_200sma
        ])

        return True
    except Exception as e:
        logger.error(f"Error storing breadth snapshot: {e}")
        return False


def get_nnh_history(lookback_days: int = 30) -> pd.DataFrame:
    """Get historical NNH data from DuckDB."""
    tide = get_tide()

    try:
        df = tide.lake.conn.execute(f"""
            SELECT * FROM {BREADTH_HISTORY_TABLE}
            ORDER BY date DESC
            LIMIT ?
        """, [lookback_days]).fetchdf()

        return df
    except Exception as e:
        logger.error(f"Error fetching NNH history: {e}")
        return pd.DataFrame()


# CLI interface
if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Market Tide Analysis")
    parser.add_argument("--status", action="store_true", help="Show current market tide status")
    parser.add_argument("--breadth", action="store_true", help="Calculate breadth for today")
    parser.add_argument("--trend", action="store_true", help="Show SPY trend analysis")
    parser.add_argument("--store", action="store_true", help="Store today's breadth snapshot")

    args = parser.parse_args()

    tide = MarketTide()

    if args.breadth:
        breadth = tide.calculate_net_new_highs()
        print("\n=== Market Breadth ===")
        print(f"  Net New Highs: {breadth.net_new_highs}")
        print(f"  52W Highs: {breadth.stocks_at_52w_high}")
        print(f"  52W Lows: {breadth.stocks_at_52w_low}")
        print(f"  A/D Ratio: {breadth.advance_decline_ratio}")
        print(f"  % Above 200 SMA: {breadth.percent_above_200sma}%")

        if args.store:
            store_breadth_snapshot(breadth)
            print("\n  [Stored to DuckDB]")

    elif args.trend:
        trend = tide.analyze_spy_trend()
        print("\n=== SPY Trend Analysis ===")
        print(f"  Current: ${trend.current_price}")
        print(f"  200 SMA: ${trend.sma_200}")
        print(f"  50 SMA: ${trend.sma_50}")
        print(f"  vs 200 SMA: {trend.price_vs_200sma_pct:+.1f}%")
        print(f"  Above 200 SMA: {trend.is_above_200sma}")
        print(f"  Golden Cross: {trend.sma_50_above_200}")
        print(f"  Trend: {trend.trend_strength}")

    elif args.status or not any([args.breadth, args.trend]):
        summary = get_market_tide_summary()
        print("\n=== Market Tide Status ===")
        print(f"  Mode: {summary['trading_mode'].upper()}")
        print(f"  Penalty: -{summary['confidence_penalty']}%")
        print(f"  Message: {summary['message']}")

        if summary.get('risk_factors'):
            print("\n  Risk Factors:")
            for factor in summary['risk_factors']:
                print(f"    - {factor}")

        if summary.get('breadth'):
            b = summary['breadth']
            print(f"\n  Breadth: NNH={b['net_new_highs']}, "
                  f"H:{b['stocks_at_52w_high']} L:{b['stocks_at_52w_low']}")

        if summary.get('trend'):
            t = summary['trend']
            print(f"  Trend: {t['symbol']} ${t['current_price']} "
                  f"({t['price_vs_200sma_pct']:+.1f}% vs 200 SMA) - {t['trend_strength']}")
