"""
Delisted Stock Data Fetcher

Collects historical data for delisted stocks to eliminate survivorship bias:
- Fetches delisted ticker list from EODHD/SEC
- Downloads OHLCV history for delisted stocks
- Stores in DuckDB for backtest integration

Sources:
- EODHD: /api/exchange-symbol-list/US?delisted=1
- SEC EDGAR: company_tickers.json (for cross-reference)
"""

import os
import time
import json
import logging
import requests
import pandas as pd
from datetime import datetime, date
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class DelistedStock:
    """Information about a delisted stock."""
    symbol: str
    name: str
    exchange: str
    delisting_date: Optional[date]
    delisting_reason: Optional[str]
    last_price: Optional[float]
    has_history: bool = False


class DelistedDataFetcher:
    """
    Fetches and manages delisted stock data.
    
    Uses EODHD as primary source (you have API key).
    Rate limit: 20 calls/day on free tier.
    """
    
    EODHD_BASE = "https://eodhd.com/api"
    CHECKPOINT_FILE = "delisted_checkpoint.json"
    
    def __init__(
        self,
        api_key: str = None,
        data_dir: str = "data/delisted",
        rate_limit_per_day: int = 20
    ):
        """
        Initialize fetcher.
        
        Args:
            api_key: EODHD API key (or from env EODHD_API_KEY)
            data_dir: Directory to store delisted data
            rate_limit_per_day: Max API calls per day
        """
        self.api_key = api_key or os.getenv("EODHD_API_KEY")
        if not self.api_key:
            raise ValueError("EODHD API key required")
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.rate_limit = rate_limit_per_day
        self.calls_today = 0
        self.last_call_date = date.today()
        
        # Load checkpoint
        self._load_checkpoint()
    
    def _load_checkpoint(self):
        """Load progress checkpoint."""
        checkpoint_path = self.data_dir / self.CHECKPOINT_FILE
        if checkpoint_path.exists():
            with open(checkpoint_path, 'r') as f:
                self.checkpoint = json.load(f)
        else:
            self.checkpoint = {
                'completed_symbols': [],
                'failed_symbols': [],
                'last_run': None,
                'calls_today': 0,
                'call_date': str(date.today())
            }
        
        # Reset daily counter if new day
        if self.checkpoint.get('call_date') != str(date.today()):
            self.checkpoint['calls_today'] = 0
            self.checkpoint['call_date'] = str(date.today())
        
        self.calls_today = self.checkpoint.get('calls_today', 0)
    
    def _save_checkpoint(self):
        """Save progress checkpoint."""
        self.checkpoint['calls_today'] = self.calls_today
        self.checkpoint['call_date'] = str(date.today())
        self.checkpoint['last_run'] = datetime.now().isoformat()
        
        checkpoint_path = self.data_dir / self.CHECKPOINT_FILE
        with open(checkpoint_path, 'w') as f:
            json.dump(self.checkpoint, f, indent=2)
    
    def _check_rate_limit(self) -> bool:
        """Check if we can make another API call."""
        if date.today() != self.last_call_date:
            # Reset on new day
            self.calls_today = 0
            self.last_call_date = date.today()
        
        if self.calls_today >= self.rate_limit:
            logger.warning(f"Rate limit reached ({self.rate_limit}/day). Resume tomorrow.")
            return False
        return True
    
    def _make_request(self, endpoint: str, params: dict = None) -> Optional[dict]:
        """Make API request with rate limiting."""
        if not self._check_rate_limit():
            return None
        
        params = params or {}
        params['api_token'] = self.api_key
        params['fmt'] = 'json'
        
        url = f"{self.EODHD_BASE}/{endpoint}"
        
        try:
            response = requests.get(url, params=params, timeout=30)
            self.calls_today += 1
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                logger.warning("Rate limited by EODHD")
                return None
            else:
                logger.error(f"API error: {response.status_code} - {response.text[:200]}")
                return None
                
        except Exception as e:
            logger.error(f"Request failed: {e}")
            return None
    
    def fetch_delisted_list(self) -> List[DelistedStock]:
        """
        Fetch list of delisted US stocks from EODHD.
        
        Returns:
            List of DelistedStock objects
        """
        logger.info("Fetching delisted stock list from EODHD...")
        
        # Check if we have cached list
        cache_path = self.data_dir / "delisted_list.json"
        if cache_path.exists():
            # Use cache if less than 7 days old
            cache_age = (datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)).days
            if cache_age < 7:
                logger.info(f"Using cached delisted list ({cache_age} days old)")
                with open(cache_path, 'r') as f:
                    data = json.load(f)
                return [DelistedStock(**d) for d in data]
        
        # Fetch from API
        data = self._make_request("exchange-symbol-list/US", {'delisted': '1'})
        
        if not data:
            logger.error("Failed to fetch delisted list")
            return []
        
        stocks = []
        for item in data:
            try:
                stocks.append(DelistedStock(
                    symbol=item.get('Code', ''),
                    name=item.get('Name', ''),
                    exchange=item.get('Exchange', 'US'),
                    delisting_date=None,  # EODHD doesn't provide this directly
                    delisting_reason=None,
                    last_price=None,
                    has_history=False
                ))
            except Exception as e:
                logger.debug(f"Failed to parse: {item} - {e}")
        
        logger.info(f"Found {len(stocks)} delisted stocks")
        
        # Cache the list
        with open(cache_path, 'w') as f:
            json.dump([{
                'symbol': s.symbol,
                'name': s.name,
                'exchange': s.exchange,
                'delisting_date': s.delisting_date.isoformat() if s.delisting_date else None,
                'delisting_reason': s.delisting_reason,
                'last_price': s.last_price,
                'has_history': s.has_history
            } for s in stocks], f, indent=2)
        
        return stocks
    
    def fetch_stock_history(
        self,
        symbol: str,
        start_date: str = "2000-01-01",
        end_date: str = None
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical OHLCV for a delisted stock.
        
        Args:
            symbol: Ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (default: today)
            
        Returns:
            DataFrame with OHLCV or None
        """
        if not self._check_rate_limit():
            return None
        
        end_date = end_date or date.today().isoformat()
        
        logger.info(f"Fetching history for {symbol}...")
        
        data = self._make_request(
            f"eod/{symbol}.US",
            {'from': start_date, 'to': end_date}
        )
        
        if not data or len(data) == 0:
            logger.warning(f"No data for {symbol}")
            return None
        
        # Handle error responses (API returns dict with error key)
        if isinstance(data, dict):
            if 'error' in data or 'message' in data:
                logger.warning(f"API error for {symbol}: {data}")
                return None
            # Single-row response or other format
            data = [data]
        
        try:
            df = pd.DataFrame(data)
            
            # Handle different column names
            date_col = None
            for col in ['date', 'Date', 'DATE', 'timestamp']:
                if col in df.columns:
                    date_col = col
                    break
            
            if date_col is None:
                logger.error(f"No date column found for {symbol}. Columns: {df.columns.tolist()}")
                return None
            
            df['date'] = pd.to_datetime(df[date_col])
            
            # Rename columns to standard format
            column_map = {
                'open': 'Open', 'Open': 'Open',
                'high': 'High', 'High': 'High',
                'low': 'Low', 'Low': 'Low',
                'close': 'Close', 'Close': 'Close',
                'adjusted_close': 'Adj Close', 'Adj Close': 'Adj Close',
                'volume': 'Volume', 'Volume': 'Volume'
            }
            df = df.rename(columns=column_map)
            
            df = df.set_index('date')
            df = df.sort_index()
            
            # Keep only OHLCV columns
            keep_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
            df = df[[c for c in keep_cols if c in df.columns]]
            
            logger.info(f"  {symbol}: {len(df)} days ({df.index.min().date()} to {df.index.max().date()})")
            return df
            
        except Exception as e:
            logger.error(f"Failed to parse data for {symbol}: {e}")
            return None
    
    def collect_batch(
        self,
        symbols: List[str] = None,
        max_symbols: int = None,
        min_history_days: int = 252
    ) -> Dict[str, pd.DataFrame]:
        """
        Collect historical data for batch of delisted stocks.
        
        Uses checkpointing to resume on rate limit.
        
        Args:
            symbols: List of symbols (None = fetch delisted list)
            max_symbols: Max to process per run
            min_history_days: Minimum days of history required
            
        Returns:
            Dict of symbol -> DataFrame
        """
        if symbols is None:
            delisted = self.fetch_delisted_list()
            symbols = [s.symbol for s in delisted]
        
        # Filter already completed
        completed = set(self.checkpoint.get('completed_symbols', []))
        failed = set(self.checkpoint.get('failed_symbols', []))
        pending = [s for s in symbols if s not in completed and s not in failed]
        
        if max_symbols:
            pending = pending[:max_symbols]
        
        logger.info(f"Processing {len(pending)} symbols (completed: {len(completed)}, failed: {len(failed)})")
        
        results = {}
        
        for symbol in pending:
            if not self._check_rate_limit():
                logger.info("Rate limit reached. Run again tomorrow to continue.")
                break
            
            df = self.fetch_stock_history(symbol)
            
            if df is not None and len(df) >= min_history_days:
                # Save to disk
                parquet_path = self.data_dir / f"{symbol}.parquet"
                df.to_parquet(parquet_path)
                
                self.checkpoint['completed_symbols'].append(symbol)
                results[symbol] = df
            else:
                self.checkpoint['failed_symbols'].append(symbol)
            
            self._save_checkpoint()
            
            # Small delay to be nice to API
            time.sleep(0.5)
        
        logger.info(f"Collected {len(results)} stocks with sufficient history")
        return results
    
    def get_collection_status(self) -> Dict:
        """Get status of data collection."""
        return {
            'completed': len(self.checkpoint.get('completed_symbols', [])),
            'failed': len(self.checkpoint.get('failed_symbols', [])),
            'calls_today': self.calls_today,
            'rate_limit': self.rate_limit,
            'can_continue': self._check_rate_limit(),
            'last_run': self.checkpoint.get('last_run'),
            'data_dir': str(self.data_dir)
        }
    
    def load_collected_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load previously collected data for a symbol."""
        parquet_path = self.data_dir / f"{symbol}.parquet"
        if parquet_path.exists():
            return pd.read_parquet(parquet_path)
        return None
    
    def load_all_collected(self) -> Dict[str, pd.DataFrame]:
        """Load all collected delisted stock data."""
        results = {}
        for parquet_file in self.data_dir.glob("*.parquet"):
            symbol = parquet_file.stem
            try:
                results[symbol] = pd.read_parquet(parquet_file)
            except Exception as e:
                logger.warning(f"Failed to load {symbol}: {e}")
        return results


def integrate_delisted_to_lake(
    fetcher: DelistedDataFetcher,
    lake  # DuckDBLake instance
) -> int:
    """
    Integrate collected delisted data into DuckDB lake.
    
    Args:
        fetcher: DelistedDataFetcher with collected data
        lake: DuckDBLake instance
        
    Returns:
        Number of symbols added
    """
    data = fetcher.load_all_collected()
    count = 0
    
    for symbol, df in data.items():
        try:
            # Reset index for DuckDB
            df = df.reset_index()
            df = df.rename(columns={'index': 'date'})
            df['symbol'] = symbol
            df['is_delisted'] = True
            
            # Upsert to ohlcv table
            lake.upsert_ohlcv(symbol, df)
            count += 1
            
        except Exception as e:
            logger.warning(f"Failed to integrate {symbol}: {e}")
    
    logger.info(f"Integrated {count} delisted stocks into lake")
    return count


if __name__ == "__main__":
    """CLI for delisted data collection."""
    import argparse
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    parser = argparse.ArgumentParser(description="Collect delisted stock data")
    parser.add_argument("--list", action="store_true", help="Fetch delisted stock list only")
    parser.add_argument("--collect", type=int, default=0, help="Collect N stocks (respects rate limit)")
    parser.add_argument("--status", action="store_true", help="Show collection status")
    
    args = parser.parse_args()
    
    try:
        fetcher = DelistedDataFetcher()
    except ValueError as e:
        print(f"Error: {e}")
        print("Set EODHD_API_KEY environment variable")
        exit(1)
    
    if args.status:
        status = fetcher.get_collection_status()
        print("\n=== Delisted Data Collection Status ===")
        print(f"  Completed: {status['completed']}")
        print(f"  Failed: {status['failed']}")
        print(f"  API calls today: {status['calls_today']}/{status['rate_limit']}")
        print(f"  Can continue: {'Yes' if status['can_continue'] else 'No (rate limited)'}")
        print(f"  Last run: {status['last_run']}")
        print(f"  Data dir: {status['data_dir']}")
    
    elif args.list:
        stocks = fetcher.fetch_delisted_list()
        print(f"\nFound {len(stocks)} delisted stocks")
        print("\nSample (first 10):")
        for stock in stocks[:10]:
            print(f"  {stock.symbol}: {stock.name}")
    
    elif args.collect > 0:
        results = fetcher.collect_batch(max_symbols=args.collect)
        print(f"\nCollected {len(results)} stocks")
        status = fetcher.get_collection_status()
        print(f"API calls used: {status['calls_today']}/{status['rate_limit']}")
    
    else:
        parser.print_help()
