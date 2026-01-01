"""
Point-in-Time Fundamentals Store

PROBLEM: Using today's market cap to filter historical signals is look-ahead bias.
When backtesting a 2020 signal, we shouldn't use 2024 market cap data.

SOLUTION: Store fundamentals with timestamps in DuckDB.
PERFORMANCE FIX: Uses Pandas Bulk Insert for O(1) transaction overhead.
"""

import logging
from datetime import datetime, date
from typing import Dict, Optional, List, Any
import pandas as pd

from .duckdb_lake import DuckDBLake
from . import config

logger = logging.getLogger(__name__)

PIT_FUNDAMENTALS_TABLE = "fundamentals_history"


class PITFundamentals:
    """
    Point-in-time fundamentals store using DuckDB.
    Optimized for batch operations via Pandas integration and Vectorized SQL.
    """

    def __init__(self, db_path: str = "./screener/weinstein.duckdb"):
        self.db_path = db_path
        self.lake = DuckDBLake(db_path)
        self._ensure_table()

    def _ensure_table(self):
        """Create table and optimized index."""
        with self.lake.get_connection(read_only=False) as conn:
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {PIT_FUNDAMENTALS_TABLE} (
                    symbol VARCHAR,
                    snapshot_date DATE,
                    market_cap DOUBLE,
                    shares_outstanding DOUBLE,
                    avg_volume DOUBLE,
                    avg_volume_10d DOUBLE,
                    sector VARCHAR,
                    industry VARCHAR,
                    country VARCHAR,
                    exchange VARCHAR,
                    short_name VARCHAR,
                    currency VARCHAR,
                    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (symbol, snapshot_date)
                )
            """)

            # PERFORMANCE INDEX: Critical for Point-in-Time 'As-Of' Lookups
            conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_pit_lookup
                ON {PIT_FUNDAMENTALS_TABLE} (symbol, snapshot_date DESC)
            """)

    def store_snapshot(self, symbol: str, fundamentals: Dict, snapshot_date: date = None) -> bool:
        """Wrapper for single store (uses batch logic for consistency)."""
        return self.store_batch_snapshots({symbol: fundamentals}, snapshot_date) == 1

    def store_batch_snapshots(self, fundamentals_dict: Dict[str, Dict], snapshot_date: date = None) -> int:
        """
        Store fundamentals for multiple symbols efficiently (Bulk Insert).

        CRITICAL FIX: Uses a SINGLE transaction for all symbols.
        Avoids the "Thundering Herd" problem of acquiring 8000 file locks.
        """
        if not fundamentals_dict:
            return 0
        if snapshot_date is None:
            snapshot_date = date.today()

        # 1. Prepare Data for Pandas DataFrame
        rows = []
        for symbol, fund in fundamentals_dict.items():
            rows.append({
                'symbol': symbol,
                'snapshot_date': snapshot_date,
                'market_cap': fund.get('market_cap'),
                'shares_outstanding': fund.get('shares_outstanding'),
                'avg_volume': fund.get('avg_volume'),
                'avg_volume_10d': fund.get('avg_volume_10d'),
                'sector': str(fund.get('sector', 'Unknown')),
                'industry': str(fund.get('industry', 'Unknown')),
                'country': str(fund.get('country', 'Unknown')),
                'exchange': str(fund.get('exchange', 'Unknown')),
                'short_name': str(fund.get('short_name', symbol)),
                'currency': str(fund.get('currency', 'USD'))
            })

        if not rows:
            return 0

        df = pd.DataFrame(rows)

        try:
            # 2. Bulk Write using DuckDB's Pandas integration (Fastest Method)
            with self.lake.get_connection(read_only=False) as conn:
                conn.execute("BEGIN TRANSACTION")

                # Register DataFrame as a temporary view
                conn.register('source_df', df)

                # Perform bulk Insert/Replace
                conn.execute(f"""
                    INSERT OR REPLACE INTO {PIT_FUNDAMENTALS_TABLE}
                    (symbol, snapshot_date, market_cap, shares_outstanding, avg_volume,
                     avg_volume_10d, sector, industry, country, exchange, short_name, currency)
                    SELECT
                        symbol, snapshot_date, market_cap, shares_outstanding, avg_volume,
                        avg_volume_10d, sector, industry, country, exchange, short_name, currency
                    FROM source_df
                """)

                conn.unregister('source_df')
                conn.execute("COMMIT")

            logger.info(f"Bulk stored {len(df)} fundamentals snapshots for {snapshot_date}")
            return len(df)

        except Exception as e:
            logger.error(f"Error in batch fundamentals store: {e}")
            return 0

    def get_at_date(self, symbol: str, as_of_date: date = None) -> Optional[Dict]:
        """Get fundamentals for a single symbol (Point-in-Time)."""
        if as_of_date is None:
            as_of_date = date.today()

        try:
            with self.lake.get_connection(read_only=True) as conn:
                # Optimized 'As-Of' Query
                result = conn.execute(f"""
                    SELECT
                        symbol, snapshot_date, market_cap, shares_outstanding,
                        avg_volume, avg_volume_10d, sector, industry, country,
                        exchange, short_name, currency
                    FROM {PIT_FUNDAMENTALS_TABLE}
                    WHERE symbol = ? AND snapshot_date <= ?
                    ORDER BY snapshot_date DESC
                    LIMIT 1
                """, [symbol, as_of_date]).fetchone()

            if result:
                return self._row_to_dict(result)
            return None
        except Exception as e:
            logger.error(f"Error fetching fundamentals: {e}")
            return None

    def get_batch_at_date(self, symbols: List[str], as_of_date: date = None) -> Dict[str, Dict]:
        """
        Get fundamentals for MULTIPLE symbols efficiently.

        Solves N+1 Query problem using Window Functions (QUALIFY).
        Returns: Dict[symbol, fundamentals_dict]
        """
        if as_of_date is None:
            as_of_date = date.today()
        if not symbols:
            return {}

        # Safe parameter handling
        placeholders = ','.join(['?'] * len(symbols))
        params = list(symbols) + [as_of_date]

        try:
            with self.lake.get_connection(read_only=True) as conn:
                # QUALIFY selects the latest snapshot per symbol in one pass
                query = f"""
                    SELECT
                        symbol, snapshot_date, market_cap, shares_outstanding,
                        avg_volume, avg_volume_10d, sector, industry, country,
                        exchange, short_name, currency
                    FROM {PIT_FUNDAMENTALS_TABLE}
                    WHERE symbol IN ({placeholders}) AND snapshot_date <= ?
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY symbol
                        ORDER BY snapshot_date DESC
                    ) = 1
                """
                rows = conn.execute(query, params).fetchall()

            results = {}
            for row in rows:
                data = self._row_to_dict(row)
                results[data['symbol']] = data
            return results

        except Exception as e:
            logger.error(f"Error in batch fetch: {e}")
            return {}

    def get_snapshot_dates(self, symbol: str = None) -> List[date]:
        """Get list of dates with snapshots available."""
        with self.lake.get_connection(read_only=True) as conn:
            if symbol:
                result = conn.execute(f"""
                    SELECT DISTINCT snapshot_date
                    FROM {PIT_FUNDAMENTALS_TABLE}
                    WHERE symbol = ?
                    ORDER BY snapshot_date DESC
                """, [symbol]).fetchall()
            else:
                result = conn.execute(f"""
                    SELECT DISTINCT snapshot_date
                    FROM {PIT_FUNDAMENTALS_TABLE}
                    ORDER BY snapshot_date DESC
                """).fetchall()

        return [row[0] for row in result]

    def get_symbols_count(self, snapshot_date: date = None) -> int:
        """Get count of symbols with snapshots."""
        with self.lake.get_connection(read_only=True) as conn:
            if snapshot_date is None:
                result = conn.execute(
                    f"SELECT COUNT(DISTINCT symbol) FROM {PIT_FUNDAMENTALS_TABLE}"
                ).fetchone()
            else:
                result = conn.execute(f"""
                    SELECT COUNT(*) FROM {PIT_FUNDAMENTALS_TABLE}
                    WHERE snapshot_date = ?
                """, [snapshot_date]).fetchone()

        return result[0] if result else 0

    def migrate_from_cache(self, cache_data: Dict[str, Dict], snapshot_date: date = None) -> int:
        """Migrate existing fundamentals cache to point-in-time table."""
        return self.store_batch_snapshots(cache_data, snapshot_date)

    def _row_to_dict(self, row) -> Dict:
        """Helper to convert SQL tuple to dictionary."""
        return {
            'symbol': row[0],
            'snapshot_date': row[1].isoformat() if row[1] else None,
            'market_cap': row[2],
            'shares_outstanding': row[3],
            'avg_volume': row[4],
            'avg_volume_10d': row[5],
            'sector': row[6],
            'industry': row[7],
            'country': row[8],
            'exchange': row[9],
            'short_name': row[10],
            'currency': row[11]
        }


# Module-level singleton
_pit_instance: Optional[PITFundamentals] = None


def get_pit_store() -> PITFundamentals:
    """Get or create the singleton PITFundamentals instance."""
    global _pit_instance
    if _pit_instance is None:
        _pit_instance = PITFundamentals()
    return _pit_instance


def get_fundamentals_at_date(symbol: str, as_of_date: date = None) -> Optional[Dict]:
    """Convenience function to get fundamentals at a specific date."""
    pit = get_pit_store()
    return pit.get_at_date(symbol, as_of_date)


def get_fundamentals_batch_at_date(symbols: List[str], as_of_date: date = None) -> Dict[str, Dict]:
    """Convenience function to get fundamentals for multiple symbols."""
    pit = get_pit_store()
    return pit.get_batch_at_date(symbols, as_of_date)


def store_fundamentals_snapshot(fundamentals_dict: Dict[str, Dict], snapshot_date: date = None) -> int:
    """Convenience function to store fundamentals snapshots."""
    pit = get_pit_store()
    return pit.store_batch_snapshots(fundamentals_dict, snapshot_date)


def migrate_cache_to_pit(cache_path: str = None) -> int:
    """Migrate existing JSON cache to point-in-time DuckDB table."""
    from .fundamentals import load_fundamentals_cache

    cache_data = load_fundamentals_cache(cache_path)
    if not cache_data:
        logger.warning("No cache data to migrate")
        return 0

    pit = get_pit_store()
    count = pit.migrate_from_cache(cache_data)
    logger.info(f"Migrated {count} fundamentals records to PIT store")
    return count
