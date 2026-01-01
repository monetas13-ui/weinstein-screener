"""
Hybrid Data Loader

Loads stock data from either:
1. GCS bucket with full history CSV files
2. Local data lake (parquet files)
3. Live yfinance fetch
"""

import os
import logging
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from tqdm import tqdm

# Load .env before importing config
from dotenv import load_dotenv
load_dotenv()

from . import config

logger = logging.getLogger(__name__)

# GCS client (lazy loaded)
_gcs_client = None
_gcs_bucket = None


def _get_gcs_bucket():
    """Get GCS bucket (lazy initialization)."""
    global _gcs_client, _gcs_bucket

    if _gcs_bucket is not None:
        return _gcs_bucket

    try:
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = config.GCS_CREDENTIALS_PATH
        from google.cloud import storage
        _gcs_client = storage.Client()
        _gcs_bucket = _gcs_client.bucket(config.GCS_BUCKET_NAME)
        return _gcs_bucket
    except Exception as e:
        logger.warning(f"Could not initialize GCS: {e}")
        return None


def load_from_gcs(symbol: str) -> Optional[pd.DataFrame]:
    """
    Load data from GCS bucket. Tries multiple sources:
    1. {symbol}_full_history.csv (longest history)
    2. market_data/{symbol}/twelvedata_*.csv
    3. market_data/{symbol}/fmp_*.csv
    4. eod_data/{symbol}.csv
    5. eod/stooq/daily/{symbol}/ (parquet files)

    Args:
        symbol: Stock ticker symbol

    Returns:
        DataFrame with OHLCV data or None if not found
    """
    bucket = _get_gcs_bucket()
    if bucket is None:
        return None

    # Try different data sources in priority order
    sources = [
        f"{symbol}{config.GCS_FILE_SUFFIX}",  # Full history
    ]

    # Check market_data folder for this symbol
    try:
        market_blobs = list(bucket.list_blobs(prefix=f"market_data/{symbol}/"))
        for blob in market_blobs:
            if blob.name.endswith('.csv'):
                sources.append(blob.name)
    except Exception as e:
        logger.debug(f"Could not list market_data blobs for {symbol}: {e}")

    # Also check eod_data
    sources.append(f"eod_data/{symbol}.csv")

    for source in sources:
        try:
            blob = bucket.blob(source)
            if not blob.exists():
                continue

            content = blob.download_as_text()
            df = pd.read_csv(StringIO(content))

            # Handle different date column names
            date_col = None
            for col in ['Date', 'date', 'datetime', 'Datetime']:
                if col in df.columns:
                    date_col = col
                    break

            if date_col is None:
                continue

            # Parse date - use utc=True to handle mixed timezones
            df[date_col] = pd.to_datetime(df[date_col], utc=True)
            df[date_col] = df[date_col].dt.tz_localize(None)
            df.set_index(date_col, inplace=True)

            # Normalize column names to lowercase
            df.columns = [c.lower() for c in df.columns]

            df.sort_index(inplace=True)

            # Need at least 200 rows for meaningful analysis
            if len(df) >= 200:
                return df

        except Exception as e:
            logger.debug(f"Failed to load {source} for {symbol}: {e}")
            continue

    # Try parquet files as fallback
    parquet_df = load_from_gcs_parquet(symbol)
    if parquet_df is not None:
        return parquet_df

    # Try tickers/historical_data as final fallback
    tickers_df = load_from_gcs_tickers(symbol)
    if tickers_df is not None:
        return tickers_df

    return None


def load_from_gcs_parquet(symbol: str, years: int = 10) -> Optional[pd.DataFrame]:
    """
    Load data from GCS parquet files in eod/stooq/daily/{symbol}/year=XXXX/data.parquet

    Args:
        symbol: Stock ticker symbol
        years: Number of years of history to load

    Returns:
        DataFrame with OHLCV data or None if not found
    """
    bucket = _get_gcs_bucket()
    if bucket is None:
        return None

    try:
        import io

        # Find all year partitions for this symbol
        prefix = f"eod/stooq/daily/{symbol}/"
        blobs = list(bucket.list_blobs(prefix=prefix))

        if not blobs:
            return None

        # Filter to recent years
        current_year = datetime.now().year
        min_year = current_year - years

        dfs = []
        for blob in blobs:
            if not blob.name.endswith('data.parquet'):
                continue

            # Extract year from path: eod/stooq/daily/SYMBOL/year=XXXX/data.parquet
            parts = blob.name.split('/')
            year_part = [p for p in parts if p.startswith('year=')]
            if not year_part:
                continue

            year = int(year_part[0].split('=')[1])
            if year < min_year:
                continue

            # Download and read parquet
            content = blob.download_as_bytes()
            df = pd.read_parquet(io.BytesIO(content))
            dfs.append(df)

        if not dfs:
            return None

        # Combine all years
        combined = pd.concat(dfs, ignore_index=True)

        # Handle date column
        date_col = None
        for col in ['date', 'Date', 'datetime', 'Datetime', 'timestamp']:
            if col in combined.columns:
                date_col = col
                break

        if date_col:
            combined[date_col] = pd.to_datetime(combined[date_col])
            if combined[date_col].dt.tz is not None:
                combined[date_col] = combined[date_col].dt.tz_localize(None)
            combined.set_index(date_col, inplace=True)

        # Normalize column names
        combined.columns = [c.lower() for c in combined.columns]

        # Remove duplicates and sort
        combined = combined[~combined.index.duplicated(keep='last')]
        combined.sort_index(inplace=True)

        if len(combined) >= 200:
            return combined

    except Exception as e:
        logger.debug(f"Failed to load parquet for {symbol}: {e}")

    return None


def get_gcs_available_symbols(include_parquet: bool = True) -> List[str]:
    """Get list of all unique symbols available in GCS bucket."""
    bucket = _get_gcs_bucket()
    if bucket is None:
        return []

    symbols = set()

    try:
        for blob in bucket.list_blobs():
            name = blob.name

            # Full history files: SYMBOL_full_history.csv
            if name.endswith(config.GCS_FILE_SUFFIX):
                symbol = name.replace(config.GCS_FILE_SUFFIX, '')
                symbols.add(symbol)

            # market_data/SYMBOL/*.csv
            elif name.startswith('market_data/') and '/' in name[12:]:
                parts = name.split('/')
                if len(parts) >= 2:
                    symbol = parts[1]
                    if not symbol.endswith('.parquet'):
                        symbols.add(symbol)

            # eod_data/SYMBOL.csv
            elif name.startswith('eod_data/') and name.endswith('.csv'):
                symbol = name.replace('eod_data/', '').replace('.csv', '')
                if ',' not in symbol:
                    symbols.add(symbol)

            # tickers/SYMBOL.csv (US stocks only - no dots in name)
            elif name.startswith('tickers/') and name.endswith('.csv'):
                symbol = name.replace('tickers/', '').replace('.csv', '')
                if '.' not in symbol and symbol.isalpha() and len(symbol) <= 5:
                    symbols.add(symbol)

            # historical_data/SYMBOL.parquet
            elif include_parquet and name.startswith('historical_data/') and name.endswith('.parquet'):
                symbol = name.replace('historical_data/', '').replace('.parquet', '')
                if symbol.isalpha() and len(symbol) <= 5:
                    symbols.add(symbol)

            # eod/stooq/daily/SYMBOL/year=XXXX/data.parquet
            elif include_parquet and name.startswith('eod/stooq/daily/') and 'year=' in name:
                parts = name.split('/')
                if len(parts) >= 4:
                    symbol = parts[3]
                    if symbol and len(symbol) <= 5:
                        symbols.add(symbol)

        return sorted(list(symbols))
    except Exception as e:
        logger.warning(f"Error listing GCS symbols: {e}")
        return []


def load_from_gcs_tickers(symbol: str) -> Optional[pd.DataFrame]:
    """Load from tickers/SYMBOL.csv or historical_data/SYMBOL.parquet"""
    bucket = _get_gcs_bucket()
    if bucket is None:
        return None

    # Try tickers CSV first
    try:
        blob = bucket.blob(f"tickers/{symbol}.csv")
        if blob.exists():
            content = blob.download_as_text()
            df = pd.read_csv(StringIO(content))

            # Handle date column
            date_col = None
            for col in ['Date', 'date', 'datetime', 'Datetime', 'timestamp']:
                if col in df.columns:
                    date_col = col
                    break

            if date_col:
                df[date_col] = pd.to_datetime(df[date_col], utc=True)
                df[date_col] = df[date_col].dt.tz_localize(None)
                df.set_index(date_col, inplace=True)

            df.columns = [c.lower() for c in df.columns]
            df.sort_index(inplace=True)

            if len(df) >= 200:
                return df
    except Exception as e:
        logger.debug(f"Failed to load tickers/{symbol}.csv: {e}")

    # Try historical_data parquet
    try:
        import io
        blob = bucket.blob(f"historical_data/{symbol}.parquet")
        if blob.exists():
            content = blob.download_as_bytes()
            df = pd.read_parquet(io.BytesIO(content))

            # Handle date column
            date_col = None
            for col in ['date', 'Date', 'datetime', 'timestamp']:
                if col in df.columns:
                    date_col = col
                    break

            if date_col:
                df[date_col] = pd.to_datetime(df[date_col])
                if df[date_col].dt.tz is not None:
                    df[date_col] = df[date_col].dt.tz_localize(None)
                df.set_index(date_col, inplace=True)

            df.columns = [c.lower() for c in df.columns]
            df.sort_index(inplace=True)

            if len(df) >= 200:
                return df
    except Exception as e:
        logger.debug(f"Failed to load historical_data/{symbol}.parquet: {e}")

    return None


def load_from_datalake(
    symbol: str,
    years: int = None,
    data_lake_path: str = None
) -> Optional[pd.DataFrame]:
    """
    Load EOD data from the local data lake.

    Args:
        symbol: Stock ticker symbol
        years: Number of years of history to load (None = all available)
        data_lake_path: Path to data lake (default: config.DATA_LAKE_PATH)

    Returns:
        DataFrame with OHLCV data or None if not found
    """
    if years is None:
        years = config.DEFAULT_HISTORY_YEARS
    if data_lake_path is None:
        data_lake_path = config.DATA_LAKE_PATH

    # Try different provider paths (yahoo is most common)
    providers = ['yahoo_adjusted', 'tiingo_eod', 'alpha_eod', 'stooq']

    for provider in providers:
        base_path = os.path.join(data_lake_path, 'eod', provider, 'daily', symbol)

        if not os.path.exists(base_path):
            continue

        # Find all year partitions
        dfs = []
        current_year = datetime.now().year
        min_year = current_year - years

        for year_dir in os.listdir(base_path):
            if not year_dir.startswith('year='):
                continue

            year = int(year_dir.split('=')[1])
            if year < min_year:
                continue

            parquet_path = os.path.join(base_path, year_dir, 'data.parquet')
            if os.path.exists(parquet_path):
                try:
                    df = pd.read_parquet(parquet_path)
                    dfs.append(df)
                except Exception as e:
                    logger.warning(f"Error reading {parquet_path}: {e}")

        if dfs:
            combined = pd.concat(dfs)
            combined = combined[~combined.index.duplicated(keep='last')]
            combined.sort_index(inplace=True)
            return combined

    return None


def fetch_live(
    symbol: str,
    years: int = None
) -> Optional[pd.DataFrame]:
    """
    Fetch fresh EOD data from yfinance.

    Args:
        symbol: Stock ticker symbol
        years: Number of years of history to fetch

    Returns:
        DataFrame with OHLCV data or None if error
    """
    if years is None:
        years = config.DEFAULT_HISTORY_YEARS

    try:
        ticker = yf.Ticker(symbol)

        # Calculate start date
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years * 365)

        df = ticker.history(
            start=start_date.strftime('%Y-%m-%d'),
            end=end_date.strftime('%Y-%m-%d'),
            auto_adjust=True
        )

        if df.empty:
            return None

        # Standardize column names
        df.columns = [c.lower() for c in df.columns]

        return df

    except Exception as e:
        logger.debug(f"Error fetching {symbol} from yfinance: {e}")
        return None


def load_symbol(
    symbol: str,
    prefer_cached: bool = True,
    refresh: bool = False,
    years: int = None,
    use_gcs: bool = True
) -> Optional[pd.DataFrame]:
    """
    Load stock data with fallback logic.

    Priority:
    1. GCS full history (if use_gcs=True and available)
    2. Local data lake
    3. Live yfinance fetch

    Args:
        symbol: Stock ticker symbol
        prefer_cached: If True, try cached sources first
        refresh: If True, always fetch from yfinance
        years: Number of years of history
        use_gcs: If True, try GCS bucket first for full history

    Returns:
        DataFrame with OHLCV data or None if unavailable
    """
    if years is None:
        years = config.DEFAULT_HISTORY_YEARS

    if refresh:
        return fetch_live(symbol, years)

    if prefer_cached:
        # Try GCS full history first (has longest history)
        if use_gcs:
            df = load_from_gcs(symbol)
            if df is not None and len(df) > 0:
                return df

        # Try local data lake
        df = load_from_datalake(symbol, years)
        if df is not None and len(df) > 0:
            # Check if data is reasonably recent (within last week)
            # Handle timezone-aware/naive comparison
            max_date = df.index.max()
            now = pd.Timestamp.now()
            if max_date.tzinfo is not None:
                now = now.tz_localize(max_date.tzinfo)
            elif now.tzinfo is not None:
                now = now.tz_localize(None)
            if max_date >= now - pd.Timedelta(days=7):
                return df

        # Fallback to live fetch
        return fetch_live(symbol, years)

    else:
        # Try live first
        df = fetch_live(symbol, years)
        if df is not None:
            return df

        # Fallback to data lake
        return load_from_datalake(symbol, years)


def load_benchmark(years: int = None) -> Optional[pd.DataFrame]:
    """
    Load benchmark (S&P 500) data for relative strength calculation.

    Args:
        years: Number of years of history

    Returns:
        DataFrame with benchmark OHLCV data
    """
    return load_symbol(
        config.BENCHMARK_SYMBOL,
        prefer_cached=True,
        years=years
    )


def batch_load(
    symbols: List[str],
    prefer_cached: bool = True,
    max_workers: int = 10,
    show_progress: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Load data for multiple symbols in parallel.

    Args:
        symbols: List of ticker symbols
        prefer_cached: If True, try data lake first
        max_workers: Number of parallel workers
        show_progress: If True, show progress bar

    Returns:
        Dict mapping symbol to DataFrame (excludes failures)
    """
    results = {}

    def load_one(symbol):
        df = load_symbol(symbol, prefer_cached=prefer_cached)
        return symbol, df

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(load_one, sym): sym for sym in symbols}

        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(iterator, total=len(symbols), desc="Loading data")

        for future in iterator:
            try:
                symbol, df = future.result()
                if df is not None and len(df) > 0:
                    results[symbol] = df
            except Exception as e:
                symbol = futures[future]
                logger.warning(f"Error loading {symbol}: {e}")

    return results


def get_tickers_from_csv(csv_path: str = 'tickers.csv') -> List[str]:
    """
    Load ticker symbols from CSV file.

    Args:
        csv_path: Path to CSV file with 'symbol' column

    Returns:
        List of ticker symbols
    """
    try:
        df = pd.read_csv(csv_path)
        if 'symbol' in df.columns:
            return df['symbol'].tolist()
        elif 'Symbol' in df.columns:
            return df['Symbol'].tolist()
        else:
            # Assume first column is symbols
            return df.iloc[:, 0].tolist()
    except Exception as e:
        logger.warning(f"Error reading tickers CSV: {e}")
        return []
