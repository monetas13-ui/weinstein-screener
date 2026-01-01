"""
Scanner Daemon - Background Process for Stock Scanning

Task 1.2: Decouple scanner execution from Dashboard UI thread.

This daemon runs as a background process that:
1. Executes full market scans on a schedule (or on-demand)
2. Writes results to the scan_results table in DuckDB
3. Updates scan_status table with progress and timestamps
4. Allows the dashboard to read results without freezing

Usage:
    # Run a single scan
    python -m screener.scanner_daemon --scan

    # Run as a daemon (continuous background process)
    python -m screener.scanner_daemon --daemon --interval 3600

    # Check status
    python -m screener.scanner_daemon --status

    # Docker deployment
    docker-compose --profile cron up -d
"""

import os
import sys
import time
import signal
import logging
import argparse
from datetime import datetime, date, timedelta
from typing import Optional, Dict, List
from dataclasses import dataclass
import json

from .duckdb_lake import DuckDBLake
from .scanner import scan_symbols, ScreenResult
from .market_tide import get_trading_mode

logger = logging.getLogger(__name__)

# Scan status table
SCAN_STATUS_TABLE = "scan_daemon_status"


@dataclass
class ScanStatus:
    """Current scan status."""
    is_running: bool = False
    last_scan_start: Optional[datetime] = None
    last_scan_end: Optional[datetime] = None
    last_scan_symbols: int = 0
    last_scan_results: int = 0
    last_scan_error: Optional[str] = None
    next_scheduled_scan: Optional[datetime] = None


class ScannerDaemon:
    """
    Background scanner daemon for Weinstein stage analysis.

    Runs independently of the Streamlit UI to prevent freezing.
    Results are written to DuckDB for the dashboard to read.
    """

    def __init__(self, db_path: str = "./screener/weinstein.duckdb"):
        self.db_path = db_path
        self.lake = DuckDBLake(db_path)
        self._running = False
        self._current_scan_id = None
        self._ensure_status_table()

    def _ensure_status_table(self):
        """Create status tracking table if needed."""
        with self.lake.get_connection(read_only=False) as conn:
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {SCAN_STATUS_TABLE} (
                    id INTEGER PRIMARY KEY,
                    status VARCHAR DEFAULT 'IDLE',
                    scan_start TIMESTAMP,
                    scan_end TIMESTAMP,
                    symbols_scanned INTEGER DEFAULT 0,
                    results_found INTEGER DEFAULT 0,
                    error_message VARCHAR,
                    market_mode VARCHAR,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Ensure at least one row exists
            result = conn.execute(f"SELECT COUNT(*) FROM {SCAN_STATUS_TABLE}").fetchone()
            if result[0] == 0:
                conn.execute(f"INSERT INTO {SCAN_STATUS_TABLE} (id) VALUES (1)")

    def _update_status(
        self,
        status: str,
        scan_start: datetime = None,
        scan_end: datetime = None,
        symbols_scanned: int = None,
        results_found: int = None,
        error_message: str = None,
        market_mode: str = None
    ):
        """Update scan status in database."""
        updates = ["status = ?", "updated_at = CURRENT_TIMESTAMP"]
        params = [status]

        if scan_start:
            updates.append("scan_start = ?")
            params.append(scan_start)
        if scan_end:
            updates.append("scan_end = ?")
            params.append(scan_end)
        if symbols_scanned is not None:
            updates.append("symbols_scanned = ?")
            params.append(symbols_scanned)
        if results_found is not None:
            updates.append("results_found = ?")
            params.append(results_found)
        if error_message is not None:
            updates.append("error_message = ?")
            params.append(error_message)
        if market_mode:
            updates.append("market_mode = ?")
            params.append(market_mode)

        with self.lake.get_connection(read_only=False) as conn:
            conn.execute(
                f"UPDATE {SCAN_STATUS_TABLE} SET {', '.join(updates)} WHERE id = 1",
                params
            )

    def get_status(self) -> Dict:
        """Get current scan status."""
        with self.lake.get_connection(read_only=True) as conn:
            result = conn.execute(f"""
                SELECT status, scan_start, scan_end, symbols_scanned,
                       results_found, error_message, market_mode, updated_at
                FROM {SCAN_STATUS_TABLE}
                WHERE id = 1
            """).fetchdf()

        if result.empty:
            return {'status': 'UNKNOWN'}

        row = result.iloc[0]
        return {
            'status': row['status'],
            'scan_start': row['scan_start'],
            'scan_end': row['scan_end'],
            'symbols_scanned': int(row['symbols_scanned'] or 0),
            'results_found': int(row['results_found'] or 0),
            'error_message': row['error_message'],
            'market_mode': row['market_mode'],
            'updated_at': row['updated_at']
        }

    def run_scan(
        self,
        symbols: List[str] = None,
        min_confidence: float = 50.0,
        apply_market_filter: bool = True
    ) -> List[Dict]:
        """
        Run a full market scan.

        Args:
            symbols: Specific symbols to scan (all if None)
            min_confidence: Minimum confidence threshold
            apply_market_filter: Whether to apply market tide filter

        Returns:
            List of scan results
        """
        scan_start = datetime.now()
        self._update_status('RUNNING', scan_start=scan_start)

        try:
            # Get symbols to scan
            if symbols is None:
                symbols = self.lake.get_symbols()

            if not symbols:
                self._update_status(
                    'ERROR',
                    error_message='No symbols available to scan'
                )
                return []

            logger.info(f"Starting scan of {len(symbols)} symbols...")

            # Get market mode
            market_status = get_trading_mode()
            market_mode = market_status.trading_mode.value

            # Run the scan
            results = scan_symbols(
                symbols=symbols,
                min_confidence=min_confidence,
                db_path=self.db_path
            )

            # Apply market tide filter if enabled
            if apply_market_filter and market_status.is_risk_off:
                logger.info(f"Market is RISK_OFF - applying {market_status.confidence_penalty}% penalty")
                for r in results:
                    if hasattr(r, 'confidence'):
                        r.confidence = max(0, r.confidence - market_status.confidence_penalty)

            # Filter by confidence after adjustment
            results = [r for r in results if hasattr(r, 'confidence') and r.confidence >= min_confidence]

            # Save results to database
            self._save_results(results, scan_start)

            scan_end = datetime.now()
            self._update_status(
                'COMPLETE',
                scan_end=scan_end,
                symbols_scanned=len(symbols),
                results_found=len(results),
                market_mode=market_mode,
                error_message=None
            )

            duration = (scan_end - scan_start).total_seconds()
            logger.info(
                f"Scan complete: {len(results)} results from {len(symbols)} symbols "
                f"in {duration:.1f}s ({market_mode})"
            )

            return [self._result_to_dict(r) for r in results]

        except Exception as e:
            logger.error(f"Scan failed: {e}")
            self._update_status('ERROR', error_message=str(e))
            return []

    def _save_results(self, results: List[ScreenResult], scan_time: datetime):
        """Save scan results to database."""
        if not results:
            return

        scan_date = scan_time.date().isoformat()

        with self.lake.get_connection(read_only=False) as conn:
            # Clear old results for today (replace)
            conn.execute("""
                DELETE FROM scan_results WHERE scan_date = ?
            """, [scan_date])

            # Get next scan_id
            result = conn.execute("""
                SELECT COALESCE(MAX(scan_id), 0) + 1 FROM scan_results
            """).fetchone()
            scan_id = result[0]

            # Insert new results
            for r in results:
                try:
                    metrics = {
                        'wma_slope': getattr(r, 'wma_slope', None),
                        'volume_pattern': getattr(r, 'volume_pattern', None),
                        'support_level': getattr(r, 'support_level', None),
                        'resistance_level': getattr(r, 'resistance_level', None),
                    }

                    conn.execute("""
                        INSERT INTO scan_results
                        (scan_id, scan_date, symbol, confidence, current_stage,
                         base_quality, decline_pct, rs_score, metrics)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, [
                        scan_id,
                        scan_date,
                        r.symbol,
                        r.confidence,
                        getattr(r, 'current_stage', None),
                        getattr(r, 'base_quality', None),
                        getattr(r, 'decline_pct', None),
                        getattr(r, 'rs_score', None),
                        json.dumps(metrics)
                    ])
                except Exception as e:
                    logger.warning(f"Failed to save result for {r.symbol}: {e}")

        logger.info(f"Saved {len(results)} results to database (scan_id={scan_id})")

    def _result_to_dict(self, r: ScreenResult) -> Dict:
        """Convert ScreenResult to dictionary."""
        return {
            'symbol': r.symbol,
            'confidence': r.confidence,
            'current_stage': getattr(r, 'current_stage', None),
            'base_quality': getattr(r, 'base_quality', None),
            'decline_pct': getattr(r, 'decline_pct', None),
            'rs_score': getattr(r, 'rs_score', None),
            'wma_slope': getattr(r, 'wma_slope', None),
        }

    def get_latest_results(
        self,
        min_confidence: float = 50.0,
        limit: int = 100
    ) -> List[Dict]:
        """
        Get latest scan results from database.

        This is what the dashboard should call instead of running scans directly.
        """
        with self.lake.get_connection(read_only=True) as conn:
            result = conn.execute("""
                SELECT symbol, confidence, current_stage, base_quality,
                       decline_pct, rs_score, metrics, scan_date
                FROM scan_results
                WHERE scan_date = (SELECT MAX(scan_date) FROM scan_results)
                  AND confidence >= ?
                ORDER BY confidence DESC
                LIMIT ?
            """, [min_confidence, limit]).fetchdf()

        return result.to_dict('records')

    def run_daemon(self, interval_seconds: int = 3600):
        """
        Run as a continuous background daemon.

        Args:
            interval_seconds: Seconds between scans (default 1 hour)
        """
        self._running = True

        def signal_handler(signum, frame):
            logger.info("Received shutdown signal")
            self._running = False

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        logger.info(f"Scanner daemon started (interval: {interval_seconds}s)")

        while self._running:
            try:
                # Check if market is open (rough check)
                now = datetime.now()
                hour = now.hour

                # Only scan during/after market hours (9 AM - 10 PM ET roughly)
                if 9 <= hour <= 22:
                    self.run_scan()
                else:
                    logger.info(f"Outside market hours ({hour}:00), skipping scan")

                # Wait for next interval
                for _ in range(interval_seconds):
                    if not self._running:
                        break
                    time.sleep(1)

            except Exception as e:
                logger.error(f"Daemon error: {e}")
                time.sleep(60)  # Wait a minute on error

        logger.info("Scanner daemon stopped")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Weinstein Scanner Daemon")
    parser.add_argument("--scan", action="store_true", help="Run a single scan")
    parser.add_argument("--daemon", action="store_true", help="Run as background daemon")
    parser.add_argument("--interval", type=int, default=3600, help="Scan interval in seconds")
    parser.add_argument("--status", action="store_true", help="Show current scan status")
    parser.add_argument("--results", action="store_true", help="Show latest results")
    parser.add_argument("--min-confidence", type=float, default=50.0, help="Minimum confidence")
    parser.add_argument("--db-path", type=str, default="./screener/weinstein.duckdb")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    daemon = ScannerDaemon(db_path=args.db_path)

    if args.status:
        status = daemon.get_status()
        print("\n=== Scanner Status ===")
        print(f"  Status: {status['status']}")
        print(f"  Last scan: {status['scan_start']}")
        print(f"  Symbols: {status['symbols_scanned']}")
        print(f"  Results: {status['results_found']}")
        print(f"  Market: {status['market_mode']}")
        if status['error_message']:
            print(f"  Error: {status['error_message']}")

    elif args.results:
        results = daemon.get_latest_results(min_confidence=args.min_confidence)
        print(f"\n=== Latest Results ({len(results)}) ===")
        print(f"{'Symbol':<8} {'Conf':<8} {'Stage':<6} {'Decline':<10} {'RS':<8}")
        print("-" * 50)
        for r in results[:20]:
            print(f"{r['symbol']:<8} {r['confidence']:<8.1f} {r['current_stage'] or 'N/A':<6} "
                  f"{r['decline_pct'] or 0:<10.1f} {r['rs_score'] or 0:<8.1f}")

    elif args.daemon:
        daemon.run_daemon(interval_seconds=args.interval)

    elif args.scan:
        results = daemon.run_scan(min_confidence=args.min_confidence)
        print(f"\nScan complete: {len(results)} results found")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
