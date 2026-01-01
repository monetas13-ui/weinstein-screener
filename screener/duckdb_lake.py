"""
DuckDB Data Lake

Provides ACID transactions and time-travel queries for stock data.
Replaces manual parquet/CSV file management with DuckDB for:
- Fast SQL queries across all symbols
- Point-in-time queries (time travel)
- Efficient batch operations
- Automatic schema evolution
"""

import os
import logging
import threading
import pandas as pd
import duckdb
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from pathlib import Path
from contextlib import contextmanager

from dotenv import load_dotenv
load_dotenv()

from . import config

logger = logging.getLogger(__name__)

# Task 1.3: File-based locking for database concurrency
try:
    import filelock
    FILELOCK_AVAILABLE = True
except ImportError:
    FILELOCK_AVAILABLE = False
    logger.warning("filelock not installed. Install with: pip install filelock")

# Common stock split ratios to detect
SPLIT_RATIOS = [2, 3, 4, 5, 10, 20, 25, 50, 100]
SPLIT_TOLERANCE = 0.15  # Allow 15% tolerance for ratio matching

# Default database path
DEFAULT_DB_PATH = "./screener/market_data.duckdb"


class DuckDBLake:
    """
    DuckDB-based data lake for stock market data.

    Features:
    - ACID transactions for data integrity
    - Time-travel queries via versioned snapshots
    - Fast analytical queries across all symbols
    - Efficient bulk loading from GCS/CSV sources
    - Concurrency-safe with transient connections and file locking

    Concurrency Model:
    - Uses TRANSIENT connections (open -> execute -> close)
    - FileLock synchronizes multi-process access
    - DuckDB file is only locked during actual operations
    """

    # Class-level lock for thread safety within a single process
    _thread_lock = threading.RLock()

    def __init__(self, db_path: str = None, use_file_lock: bool = True):
        """
        Initialize DuckDB lake with transient connection pattern.

        Args:
            db_path: Path to DuckDB file. None = in-memory database.
            use_file_lock: Enable file-based locking for multi-process safety
        """
        self.db_path = db_path or DEFAULT_DB_PATH
        self._use_file_lock = use_file_lock and FILELOCK_AVAILABLE
        self._file_lock = None

        # IMPORTANT: No persistent connection - use get_connection() instead
        # self.conn removed - caused property conflict, use get_connection() instead

        # Ensure directory exists
        if self.db_path and self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

            # File lock with longer timeout for batch operations
            if self._use_file_lock:
                lock_path = f"{self.db_path}.lock"
                self._file_lock = filelock.FileLock(lock_path, timeout=60)

        # Initialize schema using transient connection
        with self.get_connection(read_only=False) as conn:
            self._init_schema(conn)

    @contextmanager
    def get_connection(self, read_only: bool = False):
        """
        Transient connection pattern - opens connection only for operation duration.

        Sequence: FileLock acquire -> Connect -> Yield -> Close -> FileLock release

        Args:
            read_only: If True, opens in READ_ONLY mode for better concurrency

        Yields:
            DuckDB connection object

        Usage:
            with lake.get_connection(read_only=True) as conn:
                result = conn.execute("SELECT ...").fetchdf()
        """
        import contextlib

        # Use file lock if available, otherwise null context
        lock = self._file_lock if self._file_lock else contextlib.nullcontext()

        with self._thread_lock:
            with lock:
                # READ_ONLY mode prevents WAL conflicts for readers
                config = {'access_mode': 'READ_ONLY'} if read_only else {}
                conn = duckdb.connect(self.db_path, config=config)
                try:
                    yield conn
                finally:
                    # CRITICAL: Close immediately to release file lock
                    conn.close()

    # Backward compatibility: property that creates a temporary connection
    # WARNING: This is deprecated - use get_connection() context manager instead
    @property
    def connection(self):
        """DEPRECATED: Use get_connection() context manager instead."""
        logger.warning("Direct connection access is deprecated. Use get_connection() context manager.")
        return duckdb.connect(self.db_path)

    @property
    def conn(self):
        """
        BACKWARD COMPATIBILITY: Returns a transient connection.

        WARNING: This creates a NEW connection each time - the old pattern of
        reusing self.conn is no longer supported. For proper concurrency, use:

            with lake.get_connection() as conn:
                conn.execute(...)

        This property exists to prevent immediate breakage of existing code,
        but callers should migrate to get_connection() context manager.
        """
        return duckdb.connect(self.db_path)

    def _init_schema(self, conn):
        """Initialize database schema using provided connection."""
        # Main OHLCV table - partitioned by symbol for fast per-symbol queries
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ohlcv (
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume BIGINT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (symbol, date)
            )
        """)

        # Snapshots table for time-travel
        conn.execute("""
            CREATE TABLE IF NOT EXISTS snapshots (
                snapshot_id INTEGER PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                description VARCHAR,
                row_count INTEGER
            )
        """)

        # Snapshot data - stores point-in-time copies
        conn.execute("""
            CREATE TABLE IF NOT EXISTS snapshot_data (
                snapshot_id INTEGER,
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume BIGINT,
                PRIMARY KEY (snapshot_id, symbol, date)
            )
        """)

        # Symbol metadata table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS symbol_meta (
                symbol VARCHAR PRIMARY KEY,
                first_date DATE,
                last_date DATE,
                row_count INTEGER,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Scan results cache table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scan_results (
                scan_id INTEGER PRIMARY KEY,
                scan_date DATE NOT NULL,
                symbol VARCHAR NOT NULL,
                confidence DOUBLE,
                current_stage INTEGER,
                base_quality DOUBLE,
                decline_pct DOUBLE,
                rs_score DOUBLE,
                metrics JSON,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Active position state table (Task 3.1)
        # Persists critical trade state for crash recovery
        conn.execute("""
            CREATE TABLE IF NOT EXISTS active_position_state (
                position_id VARCHAR PRIMARY KEY,
                symbol VARCHAR NOT NULL,
                entry_price DOUBLE NOT NULL,
                entry_date DATE NOT NULL,
                shares INTEGER NOT NULL,
                initial_stop DOUBLE NOT NULL,
                trailing_stop DOUBLE NOT NULL,
                wma_30 DOUBLE,
                highest_high DOUBLE NOT NULL,
                current_price DOUBLE,
                days_held INTEGER DEFAULT 0,
                base_low DOUBLE,
                entry_atr DOUBLE,
                status VARCHAR DEFAULT 'OPEN',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Closed trades history table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS closed_trades (
                trade_id INTEGER PRIMARY KEY,
                position_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                entry_date DATE NOT NULL,
                entry_price DOUBLE NOT NULL,
                exit_date DATE NOT NULL,
                exit_price DOUBLE NOT NULL,
                exit_type VARCHAR NOT NULL,
                shares INTEGER NOT NULL,
                pnl_pct DOUBLE,
                pnl_dollars DOUBLE,
                days_held INTEGER,
                max_profit_pct DOUBLE,
                max_drawdown_pct DOUBLE,
                closed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Delisted symbols metadata table (Phase 1: Survivorship Bias)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS delisted_symbols (
                symbol VARCHAR PRIMARY KEY,
                name VARCHAR,
                exchange VARCHAR,
                delisting_date DATE,
                delisting_reason VARCHAR,
                last_price DOUBLE,
                history_start_date DATE,
                history_end_date DATE,
                row_count INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create indexes for fast queries
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol ON ohlcv(symbol)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_ohlcv_date ON ohlcv(date)
        """)

    def close(self):
        """Close database connection (no-op for transient connections)."""
        # With transient connection pattern, nothing to close
        # Connections are closed immediately after each operation
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # =========================================================================
    # Split Detection
    # =========================================================================

    def detect_split(self, symbol: str, new_df: pd.DataFrame) -> Optional[float]:
        """
        Detect if a stock split occurred by comparing existing data with new data.

        Compares the last close in DuckDB with the first close in new data.
        If the ratio matches a common split factor (2, 3, 4, 5, 10, 20, etc.),
        returns the detected split ratio.

        Args:
            symbol: Stock ticker symbol
            new_df: New DataFrame being ingested

        Returns:
            Split ratio if detected (e.g., 10.0 for 10:1 split), None otherwise
        """
        if new_df is None or new_df.empty:
            return None

        # Get the last close from existing data
        try:
            with self.get_connection(read_only=True) as conn:
                result = conn.execute("""
                    SELECT close, date
                    FROM ohlcv
                    WHERE symbol = ?
                    ORDER BY date DESC
                    LIMIT 1
                """, [symbol]).fetchdf()

            if result.empty:
                return None

            last_close = result.iloc[0]['close']
            last_date = result.iloc[0]['date']

            # Normalize new_df for comparison
            df = new_df.copy()
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df.rename(columns={df.columns[0]: 'date'}, inplace=True)
            df.columns = [c.lower() for c in df.columns]

            if 'close' not in df.columns or 'date' not in df.columns:
                return None

            # Sort by date and get first row that's after our last date
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')

            # Find the first new data point after our existing data
            new_data = df[df['date'] > pd.to_datetime(last_date)]
            if new_data.empty:
                return None

            first_new_close = new_data.iloc[0]['close']

            if first_new_close <= 0 or last_close <= 0:
                return None

            # Calculate ratio (old / new)
            ratio = last_close / first_new_close

            # Check if ratio matches a common split factor
            for split_factor in SPLIT_RATIOS:
                if abs(ratio - split_factor) < SPLIT_TOLERANCE:
                    logger.warning(
                        f"Split detected for {symbol}: ratio={ratio:.2f} "
                        f"(matched {split_factor}:1 split). "
                        f"Last close={last_close:.2f}, First new close={first_new_close:.2f}"
                    )
                    return split_factor

                # Also check for reverse splits (e.g., 1:10)
                reverse_ratio = 1.0 / split_factor
                if abs(ratio - reverse_ratio) < SPLIT_TOLERANCE * reverse_ratio:
                    logger.warning(
                        f"Reverse split detected for {symbol}: ratio={ratio:.2f} "
                        f"(matched 1:{split_factor} reverse split). "
                        f"Last close={last_close:.2f}, First new close={first_new_close:.2f}"
                    )
                    return reverse_ratio

        except Exception as e:
            logger.debug(f"Error checking split for {symbol}: {e}")

        return None

    # =========================================================================
    # Data Loading
    # =========================================================================

    def load_symbol(self, symbol: str, df: pd.DataFrame, replace: bool = True):
        """
        Load OHLCV data for a symbol.

        Args:
            symbol: Stock ticker symbol
            df: DataFrame with OHLCV columns (index or column can be date)
            replace: If True, replace existing data. If False, upsert.
        """
        if df is None or df.empty:
            return

        # Normalize DataFrame
        df = df.copy()

        # Handle date as index or column
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df.rename(columns={df.columns[0]: 'date'}, inplace=True)

        # Normalize column names
        df.columns = [c.lower() for c in df.columns]

        # Ensure date column exists and is properly typed
        if 'date' not in df.columns:
            logger.warning(f"No date column found for {symbol}")
            return

        df['date'] = pd.to_datetime(df['date']).dt.date
        df['symbol'] = symbol

        # Select only needed columns
        cols = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume']
        df = df[[c for c in cols if c in df.columns]]

        # Use transient connection for write operation
        with self.get_connection(read_only=False) as conn:
            conn.execute("BEGIN TRANSACTION")

            try:
                if replace:
                    # Delete existing data for symbol
                    conn.execute(
                        "DELETE FROM ohlcv WHERE symbol = ?",
                        [symbol]
                    )

                # Register DataFrame and insert
                conn.register('df_view', df)
                conn.execute("""
                    INSERT OR REPLACE INTO ohlcv (symbol, date, open, high, low, close, volume)
                    SELECT symbol, date, open, high, low, close, volume
                    FROM df_view
                """)
                conn.unregister('df_view')

                # Update metadata
                conn.execute("""
                    INSERT OR REPLACE INTO symbol_meta (symbol, first_date, last_date, row_count, updated_at)
                    SELECT
                        symbol,
                        MIN(date) as first_date,
                        MAX(date) as last_date,
                        COUNT(*) as row_count,
                        CURRENT_TIMESTAMP as updated_at
                    FROM ohlcv
                    WHERE symbol = ?
                    GROUP BY symbol
                """, [symbol])

                conn.execute("COMMIT")
                logger.debug(f"Loaded {len(df)} rows for {symbol}")

            except Exception as e:
                conn.execute("ROLLBACK")
                logger.error(f"Failed to load {symbol}: {e}")
                raise

    def load_symbol_with_split_check(
        self,
        symbol: str,
        df: pd.DataFrame,
        years: int = 10
    ) -> Dict[str, Any]:
        """
        Load OHLCV data with automatic split detection and correction.

        If a split is detected:
        1. Fetches fresh split-adjusted data from yfinance
        2. Replaces all existing data for the symbol
        3. Logs the split detection for auditing

        Args:
            symbol: Stock ticker symbol
            df: New DataFrame to ingest
            years: Years of history to fetch if refresh needed

        Returns:
            Dict with status info: {'loaded': bool, 'split_detected': bool, 'rows': int}
        """
        result = {
            'symbol': symbol,
            'loaded': False,
            'split_detected': False,
            'split_ratio': None,
            'rows': 0,
            'refresh_triggered': False
        }

        if df is None or df.empty:
            return result

        # Check for split
        split_ratio = self.detect_split(symbol, df)

        if split_ratio is not None:
            result['split_detected'] = True
            result['split_ratio'] = split_ratio
            result['refresh_triggered'] = True

            logger.info(
                f"Split detected for {symbol} (ratio: {split_ratio}). "
                f"Triggering full refresh from yfinance..."
            )

            # Fetch fresh split-adjusted data from yfinance
            try:
                import yfinance as yf
                from datetime import datetime, timedelta

                ticker = yf.Ticker(symbol)
                end_date = datetime.now()
                start_date = end_date - timedelta(days=years * 365)

                fresh_df = ticker.history(
                    start=start_date.strftime('%Y-%m-%d'),
                    end=end_date.strftime('%Y-%m-%d'),
                    auto_adjust=True  # This applies split adjustments
                )

                if fresh_df is not None and len(fresh_df) >= 200:
                    # Replace all data with fresh split-adjusted data
                    self.load_symbol(symbol, fresh_df, replace=True)
                    result['loaded'] = True
                    result['rows'] = len(fresh_df)
                    logger.info(
                        f"Successfully refreshed {symbol} with {len(fresh_df)} rows "
                        f"of split-adjusted data"
                    )
                else:
                    logger.warning(
                        f"Failed to fetch sufficient fresh data for {symbol} "
                        f"after split detection"
                    )

            except Exception as e:
                logger.error(f"Error fetching fresh data for {symbol}: {e}")

        else:
            # No split detected - normal load
            self.load_symbol(symbol, df, replace=True)
            result['loaded'] = True
            result['rows'] = len(df)

        return result

    def bulk_load_from_gcs(
        self,
        symbols: List[str] = None,
        max_symbols: int = None,
        show_progress: bool = True,
        check_splits: bool = True
    ):
        """
        Bulk load data from GCS bucket into DuckDB.

        Args:
            symbols: Specific symbols to load. None = all available.
            max_symbols: Maximum symbols to load.
            show_progress: Show progress bar.
            check_splits: If True, check for stock splits and refresh if detected.
        """
        from . import data_loader
        from tqdm import tqdm

        # Get available symbols from GCS
        if symbols is None:
            symbols = data_loader.get_gcs_available_symbols()

        if max_symbols:
            symbols = symbols[:max_symbols]

        logger.info(f"Bulk loading {len(symbols)} symbols from GCS (split_check={check_splits})...")

        loaded = 0
        failed = 0
        splits_detected = 0
        splits_refreshed = []

        iterator = tqdm(symbols, desc="Loading") if show_progress else symbols

        for symbol in iterator:
            try:
                df = data_loader.load_from_gcs(symbol)
                if df is not None and len(df) >= 200:
                    if check_splits:
                        result = self.load_symbol_with_split_check(symbol, df)
                        if result['loaded']:
                            loaded += 1
                        else:
                            failed += 1
                        if result['split_detected']:
                            splits_detected += 1
                            splits_refreshed.append({
                                'symbol': symbol,
                                'ratio': result['split_ratio']
                            })
                    else:
                        self.load_symbol(symbol, df)
                        loaded += 1
                else:
                    failed += 1
            except Exception as e:
                logger.debug(f"Failed to load {symbol}: {e}")
                failed += 1

        if splits_detected > 0:
            logger.warning(
                f"Split detection: {splits_detected} splits detected and refreshed. "
                f"Symbols: {[s['symbol'] for s in splits_refreshed]}"
            )

        logger.info(f"Bulk load complete: {loaded} loaded, {failed} failed, {splits_detected} splits detected")
        return {
            'loaded': loaded,
            'failed': failed,
            'splits_detected': splits_detected,
            'splits_refreshed': splits_refreshed
        }

    # =========================================================================
    # Querying
    # =========================================================================

    def get_symbol(
        self,
        symbol: str,
        start_date: str = None,
        end_date: str = None,
        snapshot_id: int = None
    ) -> Optional[pd.DataFrame]:
        """
        Get OHLCV data for a symbol.

        Args:
            symbol: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD format)
            end_date: End date (YYYY-MM-DD format)
            snapshot_id: Query from specific snapshot (time travel)

        Returns:
            DataFrame with OHLCV data, or None if not found
        """
        table = "snapshot_data" if snapshot_id else "ohlcv"

        query = f"""
            SELECT date, open, high, low, close, volume
            FROM {table}
            WHERE symbol = ?
        """
        params = [symbol]

        if snapshot_id:
            query += " AND snapshot_id = ?"
            params.append(snapshot_id)

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)

        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date"

        # Use transient connection for read
        with self.get_connection(read_only=True) as conn:
            result = conn.execute(query, params).fetchdf()

        if result.empty:
            return None

        result['date'] = pd.to_datetime(result['date'])
        result.set_index('date', inplace=True)

        return result

    def get_symbols(self) -> List[str]:
        """Get list of all symbols in database."""
        with self.get_connection(read_only=True) as conn:
            result = conn.execute("""
                SELECT DISTINCT symbol FROM ohlcv ORDER BY symbol
            """).fetchall()
        return [row[0] for row in result]

    def get_symbol_meta(self, symbol: str = None) -> pd.DataFrame:
        """Get metadata for symbols."""
        with self.get_connection(read_only=True) as conn:
            if symbol:
                return conn.execute("""
                    SELECT * FROM symbol_meta WHERE symbol = ?
                """, [symbol]).fetchdf()
            else:
                return conn.execute("""
                    SELECT * FROM symbol_meta ORDER BY symbol
                """).fetchdf()

    def query(self, sql: str, params: List = None, read_only: bool = True) -> pd.DataFrame:
        """
        Execute arbitrary SQL query.

        Args:
            sql: SQL query string
            params: Query parameters
            read_only: Whether this is a read-only query (default True)

        Returns:
            DataFrame with results
        """
        with self.get_connection(read_only=read_only) as conn:
            if params:
                return conn.execute(sql, params).fetchdf()
            return conn.execute(sql).fetchdf()

    # =========================================================================
    # Time Travel / Snapshots
    # =========================================================================

    def create_snapshot(self, description: str = None) -> int:
        """
        Create a point-in-time snapshot of all data.

        Args:
            description: Optional description of snapshot

        Returns:
            Snapshot ID
        """
        with self.get_connection(read_only=False) as conn:
            # Get next snapshot ID
            result = conn.execute("""
                SELECT COALESCE(MAX(snapshot_id), 0) + 1 FROM snapshots
            """).fetchone()
            snapshot_id = result[0]

            conn.execute("BEGIN TRANSACTION")

            try:
                # Copy all data to snapshot
                conn.execute("""
                    INSERT INTO snapshot_data (snapshot_id, symbol, date, open, high, low, close, volume)
                    SELECT ?, symbol, date, open, high, low, close, volume
                    FROM ohlcv
                """, [snapshot_id])

                # Record snapshot metadata
                row_count = conn.execute("SELECT COUNT(*) FROM ohlcv").fetchone()[0]

                conn.execute("""
                    INSERT INTO snapshots (snapshot_id, description, row_count)
                    VALUES (?, ?, ?)
                """, [snapshot_id, description, row_count])

                conn.execute("COMMIT")

                logger.info(f"Created snapshot {snapshot_id}: {row_count} rows")
                return snapshot_id

            except Exception as e:
                conn.execute("ROLLBACK")
                logger.error(f"Failed to create snapshot: {e}")
                raise

    def list_snapshots(self) -> pd.DataFrame:
        """List all available snapshots."""
        with self.get_connection(read_only=True) as conn:
            return conn.execute("""
                SELECT snapshot_id, created_at, description, row_count
                FROM snapshots
                ORDER BY snapshot_id DESC
            """).fetchdf()

    def delete_snapshot(self, snapshot_id: int):
        """Delete a snapshot."""
        with self.get_connection(read_only=False) as conn:
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute("DELETE FROM snapshot_data WHERE snapshot_id = ?", [snapshot_id])
                conn.execute("DELETE FROM snapshots WHERE snapshot_id = ?", [snapshot_id])
                conn.execute("COMMIT")
                logger.info(f"Deleted snapshot {snapshot_id}")
            except Exception as e:
                conn.execute("ROLLBACK")
                raise

    # =========================================================================
    # Analytical Queries
    # =========================================================================

    def get_latest_prices(self, symbols: List[str] = None) -> pd.DataFrame:
        """
        Get latest prices for all (or specified) symbols.

        Returns DataFrame with: symbol, date, close, volume
        """
        query = """
            WITH latest AS (
                SELECT symbol, MAX(date) as max_date
                FROM ohlcv
                GROUP BY symbol
            )
            SELECT o.symbol, o.date, o.close, o.volume
            FROM ohlcv o
            JOIN latest l ON o.symbol = l.symbol AND o.date = l.max_date
        """

        with self.get_connection(read_only=True) as conn:
            if symbols:
                placeholders = ','.join(['?' for _ in symbols])
                query += f" WHERE o.symbol IN ({placeholders})"
                return conn.execute(query, symbols).fetchdf()
            return conn.execute(query).fetchdf()

    def get_price_history_batch(
        self,
        symbols: List[str],
        start_date: str = None,
        end_date: str = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Get price history for multiple symbols in one query.

        Much more efficient than querying each symbol separately.

        Returns:
            Dict mapping symbol -> DataFrame
        """
        query = """
            SELECT symbol, date, open, high, low, close, volume
            FROM ohlcv
            WHERE symbol IN (SELECT UNNEST(?))
        """
        params = [symbols]

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)

        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY symbol, date"

        with self.get_connection(read_only=True) as conn:
            df = conn.execute(query, params).fetchdf()

        if df.empty:
            return {}

        df['date'] = pd.to_datetime(df['date'])

        # Split into per-symbol DataFrames
        result = {}
        for symbol in symbols:
            symbol_df = df[df['symbol'] == symbol].copy()
            if not symbol_df.empty:
                symbol_df.set_index('date', inplace=True)
                symbol_df.drop('symbol', axis=1, inplace=True)
                result[symbol] = symbol_df

        return result

    def calculate_weekly_ohlcv(
        self,
        symbol: str,
        weeks: int = 52
    ) -> pd.DataFrame:
        """
        Calculate weekly OHLCV using SQL aggregation.

        Much faster than pandas resampling for large datasets.
        """
        query = """
            SELECT
                DATE_TRUNC('week', date) as week,
                FIRST(open ORDER BY date) as open,
                MAX(high) as high,
                MIN(low) as low,
                LAST(close ORDER BY date) as close,
                SUM(volume) as volume
            FROM ohlcv
            WHERE symbol = ?
                AND date >= CURRENT_DATE - INTERVAL ? WEEK
            GROUP BY DATE_TRUNC('week', date)
            ORDER BY week
        """

        with self.get_connection(read_only=True) as conn:
            df = conn.execute(query, [symbol, weeks]).fetchdf()

        if df.empty:
            return df

        df['week'] = pd.to_datetime(df['week'])
        df.set_index('week', inplace=True)

        return df

    def get_volume_stats(
        self,
        symbol: str,
        lookback_days: int = 60
    ) -> Dict[str, float]:
        """
        Calculate volume statistics for a symbol.

        Returns:
            Dict with avg_volume, up_volume, down_volume, up_down_ratio
        """
        query = """
            WITH daily_changes AS (
                SELECT
                    date,
                    close,
                    volume,
                    close - LAG(close) OVER (ORDER BY date) as price_change
                FROM ohlcv
                WHERE symbol = ?
                    AND date >= CURRENT_DATE - INTERVAL ? DAY
            )
            SELECT
                AVG(volume) as avg_volume,
                SUM(CASE WHEN price_change > 0 THEN volume ELSE 0 END) as up_volume,
                SUM(CASE WHEN price_change < 0 THEN volume ELSE 0 END) as down_volume
            FROM daily_changes
            WHERE price_change IS NOT NULL
        """

        with self.get_connection(read_only=True) as conn:
            result = conn.execute(query, [symbol, lookback_days]).fetchdf()

        if result.empty:
            return {'avg_volume': 0, 'up_volume': 0, 'down_volume': 0, 'up_down_ratio': 1.0}

        row = result.iloc[0]
        up_down_ratio = row['up_volume'] / row['down_volume'] if row['down_volume'] > 0 else 2.0

        return {
            'avg_volume': row['avg_volume'],
            'up_volume': row['up_volume'],
            'down_volume': row['down_volume'],
            'up_down_ratio': up_down_ratio
        }

    # =========================================================================
    # Scan Results
    # =========================================================================

    def save_scan_results(
        self,
        results: List[Dict],
        scan_date: str = None
    ):
        """
        Save scan results to database.

        Args:
            results: List of scan result dicts
            scan_date: Date of scan (default: today)
        """
        import json

        if not results:
            return

        if scan_date is None:
            scan_date = datetime.now().strftime('%Y-%m-%d')

        with self.get_connection(read_only=False) as conn:
            # Get next scan ID
            result = conn.execute("""
                SELECT COALESCE(MAX(scan_id), 0) + 1 FROM scan_results
            """).fetchone()
            scan_id = result[0]

            conn.execute("BEGIN TRANSACTION")

            try:
                for r in results:
                    conn.execute("""
                        INSERT INTO scan_results
                        (scan_id, scan_date, symbol, confidence, current_stage,
                         base_quality, decline_pct, rs_score, metrics)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, [
                        scan_id,
                        scan_date,
                        r.get('symbol'),
                        r.get('confidence'),
                        r.get('current_stage'),
                        r.get('base_quality'),
                        r.get('decline_pct'),
                        r.get('rs_score'),
                        json.dumps(r.get('metrics', {}))
                    ])

                conn.execute("COMMIT")
                logger.info(f"Saved {len(results)} scan results (scan_id={scan_id})")

            except Exception as e:
                conn.execute("ROLLBACK")
                logger.error(f"Failed to save scan results: {e}")
                raise

    def get_scan_history(self, symbol: str = None, days: int = 30) -> pd.DataFrame:
        """Get historical scan results."""
        query = """
            SELECT scan_date, symbol, confidence, current_stage, base_quality, decline_pct, rs_score
            FROM scan_results
            WHERE scan_date >= CURRENT_DATE - INTERVAL ? DAY
        """
        params = [days]

        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)

        query += " ORDER BY scan_date DESC, confidence DESC"

        with self.get_connection(read_only=True) as conn:
            return conn.execute(query, params).fetchdf()

    # =========================================================================
    # Delisted Symbol Management (Phase 1: Survivorship Bias)
    # =========================================================================

    def upsert_delisted(
        self,
        symbol: str,
        name: str = None,
        exchange: str = None,
        delisting_date=None,
        delisting_reason: str = None,
        last_price: float = None,
        history_start_date=None,
        history_end_date=None,
        row_count: int = None
    ):
        """Add or update a delisted symbol record."""
        with self.get_connection() as conn:
            conn.execute("""
                INSERT INTO delisted_symbols 
                (symbol, name, exchange, delisting_date, delisting_reason, 
                 last_price, history_start_date, history_end_date, row_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (symbol) DO UPDATE SET
                    name = COALESCE(EXCLUDED.name, delisted_symbols.name),
                    exchange = COALESCE(EXCLUDED.exchange, delisted_symbols.exchange),
                    delisting_date = COALESCE(EXCLUDED.delisting_date, delisted_symbols.delisting_date),
                    delisting_reason = COALESCE(EXCLUDED.delisting_reason, delisted_symbols.delisting_reason),
                    last_price = COALESCE(EXCLUDED.last_price, delisted_symbols.last_price),
                    history_start_date = COALESCE(EXCLUDED.history_start_date, delisted_symbols.history_start_date),
                    history_end_date = COALESCE(EXCLUDED.history_end_date, delisted_symbols.history_end_date),
                    row_count = COALESCE(EXCLUDED.row_count, delisted_symbols.row_count)
            """, [symbol, name, exchange, delisting_date, delisting_reason,
                  last_price, history_start_date, history_end_date, row_count])

    def get_delisted_symbols(self) -> pd.DataFrame:
        """Get all delisted symbols with metadata."""
        with self.get_connection(read_only=True) as conn:
            return conn.execute("""
                SELECT symbol, name, exchange, delisting_date, delisting_reason,
                       last_price, history_start_date, history_end_date, row_count
                FROM delisted_symbols
                ORDER BY symbol
            """).fetchdf()

    def is_delisted(self, symbol: str) -> bool:
        """Check if a symbol is marked as delisted."""
        with self.get_connection(read_only=True) as conn:
            result = conn.execute(
                "SELECT 1 FROM delisted_symbols WHERE symbol = ?", [symbol]
            ).fetchone()
            return result is not None

    def get_all_symbols_with_delisted(self) -> pd.DataFrame:
        """Get all symbols (active and delisted) for survivorship-bias-free backtesting."""
        with self.get_connection(read_only=True) as conn:
            # Get active symbols
            active = conn.execute("""
                SELECT DISTINCT symbol, FALSE as is_delisted
                FROM ohlcv
                WHERE symbol NOT IN (SELECT symbol FROM delisted_symbols)
            """).fetchdf()
            
            # Get delisted symbols
            delisted = conn.execute("""
                SELECT symbol, TRUE as is_delisted
                FROM delisted_symbols
            """).fetchdf()
            
            return pd.concat([active, delisted], ignore_index=True)


# Singleton instance
_lake_instance = None


def get_lake(db_path: str = None) -> DuckDBLake:
    """Get singleton DuckDB lake instance."""
    global _lake_instance

    if _lake_instance is None:
        _lake_instance = DuckDBLake(db_path)

    return _lake_instance


def reset_lake():
    """Reset singleton instance (for testing)."""
    global _lake_instance

    if _lake_instance is not None:
        _lake_instance.close()
        _lake_instance = None
