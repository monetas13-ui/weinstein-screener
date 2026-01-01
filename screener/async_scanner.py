"""
Async Cron Scanner for Weinstein Stage Analysis

PROBLEM: Scanning 1000+ symbols on-demand blocks the dashboard for minutes.

SOLUTION: Run scans in background, store results in DuckDB, dashboard reads from cache.

Usage:
    # Run as cron job (daily/hourly)
    python -m screener.async_scanner --run

    # From dashboard code
    from screener.async_scanner import get_cached_results, get_scan_status

Architecture:
    1. Cron runs `run_background_scan()` at scheduled intervals
    2. Results stored in DuckDB `scan_results` table with timestamp
    3. Dashboard calls `get_cached_results()` - instant response
    4. Stale cache (>24h) triggers warning, not blocking scan
"""

import os
import json
import logging
import asyncio
import threading
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from . import config
from .scanner import ScreenResult, scan_symbol
from .duckdb_lake import DuckDBLake
from .market_regime import get_market_regime, get_regime_summary, apply_regime_filter

logger = logging.getLogger(__name__)

# Scan result cache table schema
SCAN_RESULTS_TABLE = "scan_results"
SCAN_META_TABLE = "scan_metadata"

# Default cache TTL (24 hours)
DEFAULT_CACHE_TTL_HOURS = 24


class AsyncScanner:
    """
    Background scanner that stores results in DuckDB.

    Prevents dashboard blocking by pre-computing scan results.
    """

    def __init__(self, db_path: str = "./screener/weinstein.duckdb"):
        self.db_path = db_path
        self.lake = DuckDBLake(db_path)
        self._ensure_tables()
        self._is_scanning = False
        self._scan_lock = threading.Lock()

    def _ensure_tables(self):
        """Create scan results tables if they don't exist."""
        with self.lake.get_connection(read_only=False) as conn:
            # Scan results table
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {SCAN_RESULTS_TABLE} (
                    symbol VARCHAR PRIMARY KEY,
                    is_transitioning BOOLEAN,
                    confidence DOUBLE,
                    current_stage INTEGER,
                    current_price DOUBLE,
                    wma_30 DOUBLE,
                    wma_slope DOUBLE,
                    decline_pct DOUBLE,
                    decline_duration_weeks INTEGER,
                    peak_price DOUBLE,
                    peak_date VARCHAR,
                    trough_price DOUBLE,
                    trough_date VARCHAR,
                    volume_pattern VARCHAR,
                    base_score DOUBLE,
                    rs_score DOUBLE,
                    stage4_weeks_recent INTEGER,
                    base_quality DOUBLE,
                    is_bottoming BOOLEAN,
                    volatility_contracting BOOLEAN,
                    volume_drying BOOLEAN,
                    box_height_pct DOUBLE,
                    atr_change_pct DOUBLE,
                    up_down_vol_ratio DOUBLE,
                    support_level DOUBLE,
                    resistance_level DOUBLE,
                    contraction_score DOUBLE,
                    dryup_score DOUBLE,
                    box_score DOUBLE,
                    slope_score DOUBLE,
                    decline_score DOUBLE,
                    market_cap DOUBLE,
                    sector VARCHAR,
                    industry VARCHAR,
                    avg_volume DOUBLE,
                    short_name VARCHAR,
                    scan_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Create sequence for meta table (must be before table that uses it)
            try:
                conn.execute("""
                    CREATE SEQUENCE IF NOT EXISTS scan_meta_seq START 1
                """)
            except:
                pass

            # Scan metadata table (tracks scan runs)
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {SCAN_META_TABLE} (
                    id INTEGER DEFAULT nextval('scan_meta_seq'),
                    scan_start TIMESTAMP,
                    scan_end TIMESTAMP,
                    symbols_scanned INTEGER,
                    symbols_transitioning INTEGER,
                    status VARCHAR,
                    error_message VARCHAR
                )
            """)

    def get_scan_status(self) -> Dict:
        """
        Get current scan status and cache freshness.

        Returns:
            Dict with is_scanning, last_scan_time, cache_age_hours, is_stale
        """
        # Check if scanning
        is_scanning = self._is_scanning

        # Get last scan metadata
        with self.lake.get_connection(read_only=True) as conn:
            result = conn.execute(f"""
                SELECT scan_end, symbols_scanned, symbols_transitioning, status
                FROM {SCAN_META_TABLE}
                ORDER BY scan_end DESC
                LIMIT 1
            """).fetchone()

        if result is None:
            return {
                'is_scanning': is_scanning,
                'last_scan_time': None,
                'cache_age_hours': float('inf'),
                'is_stale': True,
                'symbols_scanned': 0,
                'symbols_transitioning': 0,
                'status': 'no_data'
            }

        last_scan_time = result[0]
        cache_age = datetime.now() - last_scan_time
        cache_age_hours = cache_age.total_seconds() / 3600

        return {
            'is_scanning': is_scanning,
            'last_scan_time': last_scan_time.isoformat(),
            'cache_age_hours': round(cache_age_hours, 1),
            'is_stale': cache_age_hours > DEFAULT_CACHE_TTL_HOURS,
            'symbols_scanned': result[1],
            'symbols_transitioning': result[2],
            'status': result[3]
        }

    def get_cached_results(
        self,
        min_confidence: float = 0,
        only_transitioning: bool = False,
        sectors: List[str] = None,
        limit: int = 100,
        order_by: str = "confidence DESC"
    ) -> Tuple[List[Dict], Dict]:
        """
        Get cached scan results from DuckDB.

        FAST: Returns in milliseconds, no live scanning.

        Args:
            min_confidence: Minimum confidence score filter
            only_transitioning: Only return Stage 4→1 candidates
            sectors: Filter by sector list
            limit: Max results to return
            order_by: SQL order by clause

        Returns:
            Tuple of (results_list, scan_status_dict)
        """
        # Build query
        conditions = []
        params = []

        if min_confidence > 0:
            conditions.append("confidence >= ?")
            params.append(min_confidence)

        if only_transitioning:
            conditions.append("is_transitioning = true")

        if sectors and len(sectors) > 0:
            placeholders = ",".join(["?" for _ in sectors])
            conditions.append(f"sector IN ({placeholders})")
            params.extend(sectors)

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = f"""
            SELECT * FROM {SCAN_RESULTS_TABLE}
            {where_clause}
            ORDER BY {order_by}
            LIMIT {limit}
        """

        try:
            with self.lake.get_connection(read_only=True) as conn:
                df = conn.execute(query, params).fetchdf()
            results = df.to_dict('records')
        except Exception as e:
            logger.error(f"Error fetching cached results: {e}")
            results = []

        status = self.get_scan_status()

        return results, status

    def run_scan(
        self,
        symbols: List[str] = None,
        max_workers: int = 10,
        show_progress: bool = True
    ) -> Dict:
        """
        Run a full scan and store results in DuckDB.

        This is the main scan function - call from cron or manually.

        Args:
            symbols: List of symbols to scan (None = all from GCS)
            max_workers: Parallel workers for scanning
            show_progress: Show progress bar

        Returns:
            Dict with scan statistics
        """
        # Acquire lock to prevent concurrent scans
        if not self._scan_lock.acquire(blocking=False):
            logger.warning("Scan already in progress, skipping")
            return {'status': 'skipped', 'reason': 'scan_in_progress'}

        try:
            self._is_scanning = True
            scan_start = datetime.now()

            logger.info(f"Starting background scan at {scan_start}")

            # Get symbols from DuckDB if not provided
            if symbols is None:
                symbols = self.lake.get_symbols()

            logger.info(f"Scanning {len(symbols)} symbols...")

            # Load benchmark data
            benchmark_df = self._load_benchmark()

            # Analyze market regime
            regime = None
            regime_summary = {}
            if benchmark_df is not None and config.ENABLE_MARKET_REGIME_FILTER:
                regime = get_market_regime(benchmark_df)
                regime_summary = get_regime_summary(regime)
                logger.info(f"Market regime: {regime.regime_label} (Stage {regime.stage}), "
                           f"Bullish: {regime.is_bullish}")
                if regime.warning_message:
                    logger.warning(regime.warning_message)

            # Load fundamentals cache
            from .fundamentals import load_fundamentals_cache
            fundamentals_cache = load_fundamentals_cache()

            # Scan all symbols
            results = []
            errors = []

            if show_progress:
                from tqdm import tqdm
                symbol_iter = tqdm(symbols, desc="Scanning")
            else:
                symbol_iter = symbols

            for symbol in symbol_iter:
                try:
                    # Load data from DuckDB
                    stock_df = self.lake.get_symbol(symbol)
                    if stock_df is None or len(stock_df) < 200:
                        continue

                    fundamentals = fundamentals_cache.get(symbol, {})
                    result = scan_symbol(symbol, stock_df, benchmark_df, fundamentals)

                    if result is not None:
                        results.append(result)

                except Exception as e:
                    errors.append((symbol, str(e)))

            # Store results in DuckDB
            self._store_results(results)

            scan_end = datetime.now()
            transitioning_count = sum(1 for r in results if r.is_transitioning)

            # Store scan metadata
            self._store_scan_metadata(
                scan_start=scan_start,
                scan_end=scan_end,
                symbols_scanned=len(results),
                symbols_transitioning=transitioning_count,
                status='success'
            )

            scan_stats = {
                'status': 'success',
                'scan_start': scan_start.isoformat(),
                'scan_end': scan_end.isoformat(),
                'duration_seconds': (scan_end - scan_start).total_seconds(),
                'symbols_scanned': len(results),
                'symbols_transitioning': transitioning_count,
                'errors': len(errors),
                'market_regime': regime_summary
            }

            logger.info(f"Scan complete: {scan_stats}")
            return scan_stats

        except Exception as e:
            logger.error(f"Scan failed: {e}")
            self._store_scan_metadata(
                scan_start=scan_start,
                scan_end=datetime.now(),
                symbols_scanned=0,
                symbols_transitioning=0,
                status='error',
                error_message=str(e)
            )
            return {'status': 'error', 'error': str(e)}

        finally:
            self._is_scanning = False
            self._scan_lock.release()

    def _load_benchmark(self) -> Optional[pd.DataFrame]:
        """Load benchmark (SPY) data from DuckDB."""
        benchmark_symbol = config.BENCHMARK_SYMBOL
        df = self.lake.get_symbol(benchmark_symbol)
        if df is None:
            logger.warning(f"Benchmark {benchmark_symbol} not found in DuckDB")
        return df

    def _store_results(self, results: List[ScreenResult]):
        """Store scan results in DuckDB (replace existing)."""
        if not results:
            return

        # Convert to DataFrame
        data = [asdict(r) for r in results]
        df = pd.DataFrame(data)
        df['scan_timestamp'] = datetime.now()

        # Delete existing results and insert new ones (transient connection)
        with self.lake.get_connection(read_only=False) as conn:
            conn.execute(f"DELETE FROM {SCAN_RESULTS_TABLE}")
            conn.execute(f"""
                INSERT INTO {SCAN_RESULTS_TABLE}
                SELECT * FROM df
            """)

        logger.info(f"Stored {len(results)} scan results")

    def _store_scan_metadata(
        self,
        scan_start: datetime,
        scan_end: datetime,
        symbols_scanned: int,
        symbols_transitioning: int,
        status: str,
        error_message: str = None
    ):
        """Store scan run metadata."""
        with self.lake.get_connection(read_only=False) as conn:
            conn.execute(f"""
                INSERT INTO {SCAN_META_TABLE}
                (scan_start, scan_end, symbols_scanned, symbols_transitioning, status, error_message)
                VALUES (?, ?, ?, ?, ?, ?)
            """, [scan_start, scan_end, symbols_scanned, symbols_transitioning, status, error_message])


# Module-level singleton for easy access
_scanner_instance: Optional[AsyncScanner] = None


def get_scanner() -> AsyncScanner:
    """Get or create the singleton AsyncScanner instance."""
    global _scanner_instance
    if _scanner_instance is None:
        _scanner_instance = AsyncScanner()
    return _scanner_instance


def get_cached_results(
    min_confidence: float = 0,
    only_transitioning: bool = False,
    sectors: List[str] = None,
    limit: int = 100
) -> Tuple[List[Dict], Dict]:
    """
    Convenience function to get cached results.

    Use this from the dashboard for instant results.
    """
    scanner = get_scanner()
    return scanner.get_cached_results(
        min_confidence=min_confidence,
        only_transitioning=only_transitioning,
        sectors=sectors,
        limit=limit
    )


def get_scan_status() -> Dict:
    """Get current scan status and cache freshness."""
    scanner = get_scanner()
    return scanner.get_scan_status()


def run_background_scan(
    symbols: List[str] = None,
    max_workers: int = 10
) -> Dict:
    """
    Run a background scan.

    Call this from cron job or manually to refresh cache.
    """
    scanner = get_scanner()
    return scanner.run_scan(symbols=symbols, max_workers=max_workers)


def trigger_scan_if_stale(max_age_hours: float = 24) -> Optional[Dict]:
    """
    Trigger a scan only if cache is stale.

    Returns scan result if triggered, None if cache is fresh.
    """
    status = get_scan_status()

    if status['is_scanning']:
        logger.info("Scan already in progress")
        return None

    if status['cache_age_hours'] < max_age_hours:
        logger.info(f"Cache is fresh ({status['cache_age_hours']:.1f}h old)")
        return None

    logger.info(f"Cache is stale ({status['cache_age_hours']:.1f}h old), triggering scan")
    return run_background_scan()


def get_current_market_regime() -> Dict:
    """
    Get current market regime analysis.

    Loads benchmark data and analyzes market regime on-demand.
    Use this from dashboard to display current market conditions.

    Returns:
        Dict with regime summary (or empty dict if benchmark not available)
    """
    scanner = get_scanner()
    benchmark_df = scanner._load_benchmark()

    if benchmark_df is None:
        logger.warning("Benchmark data not available for regime analysis")
        return {
            'symbol': config.BENCHMARK_SYMBOL,
            'stage': 0,
            'stage_label': 'unknown',
            'is_bullish': True,  # Default to bullish if no data
            'is_bearish': False,
            'warning': None,
            'filter_enabled': config.ENABLE_MARKET_REGIME_FILTER
        }

    regime = get_market_regime(benchmark_df)
    return get_regime_summary(regime)


# CLI interface
if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Async Weinstein Scanner")
    parser.add_argument("--run", action="store_true", help="Run a full scan")
    parser.add_argument("--status", action="store_true", help="Show scan status")
    parser.add_argument("--results", action="store_true", help="Show cached results")
    parser.add_argument("--min-confidence", type=float, default=50, help="Min confidence filter")
    parser.add_argument("--limit", type=int, default=20, help="Max results to show")

    args = parser.parse_args()

    if args.status:
        status = get_scan_status()
        print("\n=== Scan Status ===")
        for k, v in status.items():
            print(f"  {k}: {v}")

    elif args.results:
        results, status = get_cached_results(
            min_confidence=args.min_confidence,
            only_transitioning=True,
            limit=args.limit
        )

        print(f"\n=== Cached Results ({len(results)} found) ===")
        print(f"Cache age: {status['cache_age_hours']:.1f} hours")
        print()

        if results:
            print(f"{'Symbol':<8} {'Conf':<8} {'Stage':<8} {'Decline':<10} {'Base Q':<8}")
            print("-" * 50)
            for r in results:
                print(f"{r['symbol']:<8} {r['confidence']:<8.1f} {r['current_stage']:<8} "
                      f"{r['decline_pct']:<10.1f} {r['base_quality']:<8.1f}")

    elif args.run:
        print("Starting background scan...")
        result = run_background_scan()
        print(f"\nScan result: {result}")

    else:
        parser.print_help()
