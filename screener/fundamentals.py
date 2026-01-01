"""
Fundamentals Data Fetcher

Fetches and caches fundamental data (market cap, sector, etc.) from yfinance.
"""

import json
import logging
import os
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from . import config

logger = logging.getLogger(__name__)


def fetch_fundamentals(symbol: str) -> Optional[Dict]:
    """
    Fetch fundamental data for a single symbol from yfinance.

    Args:
        symbol: Stock ticker symbol

    Returns:
        Dict with market_cap, sector, industry, avg_volume, country
        or None if error
    """
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info

        # Extract relevant fields with fallbacks
        fundamentals = {
            'symbol': symbol,
            'market_cap': info.get('marketCap'),
            'sector': info.get('sector', 'Unknown'),
            'industry': info.get('industry', 'Unknown'),
            'avg_volume': info.get('averageVolume'),
            'avg_volume_10d': info.get('averageVolume10days'),
            'country': info.get('country', 'Unknown'),
            'exchange': info.get('exchange', 'Unknown'),
            'short_name': info.get('shortName', symbol),
            'currency': info.get('currency', 'USD'),
            'fetched_at': datetime.now().isoformat()
        }

        return fundamentals

    except Exception as e:
        logger.debug(f"Error fetching fundamentals for {symbol}: {e}")
        return None


def batch_fetch_fundamentals(
    symbols: List[str],
    max_workers: int = 5,
    show_progress: bool = True,
    delay_between_batches: float = 0.5
) -> Dict[str, Dict]:
    """
    Fetch fundamentals for multiple symbols in parallel.

    Note: Using fewer workers to avoid rate limiting from yfinance.

    Args:
        symbols: List of ticker symbols
        max_workers: Number of parallel workers (keep low to avoid rate limits)
        show_progress: If True, show progress bar
        delay_between_batches: Seconds to wait between batches

    Returns:
        Dict mapping symbol to fundamentals dict
    """
    results = {}

    def fetch_one(symbol):
        return symbol, fetch_fundamentals(symbol)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_one, sym): sym for sym in symbols}

        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(iterator, total=len(symbols), desc="Fetching fundamentals")

        for future in iterator:
            try:
                symbol, data = future.result()
                if data is not None:
                    results[symbol] = data
            except Exception as e:
                symbol = futures[future]
                logger.warning(f"Error fetching fundamentals for {symbol}: {e}")

    return results


def save_fundamentals_cache(
    data: Dict[str, Dict],
    cache_path: str = None
) -> None:
    """
    Save fundamentals data to cache file.

    Args:
        data: Dict mapping symbol to fundamentals
        cache_path: Path to cache file
    """
    if cache_path is None:
        cache_path = config.FUNDAMENTALS_CACHE_PATH

    # Ensure directory exists
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    cache = {
        'last_updated': datetime.now().isoformat(),
        'data': data
    }

    with open(cache_path, 'w') as f:
        json.dump(cache, f, indent=2, default=str)

    logger.info(f"Saved fundamentals cache with {len(data)} symbols to {cache_path}")


def load_fundamentals_cache(cache_path: str = None) -> Dict[str, Dict]:
    """
    Load fundamentals data from cache file.

    Args:
        cache_path: Path to cache file

    Returns:
        Dict mapping symbol to fundamentals, or empty dict if cache missing/invalid
    """
    if cache_path is None:
        cache_path = config.FUNDAMENTALS_CACHE_PATH

    if not os.path.exists(cache_path):
        return {}

    try:
        with open(cache_path, 'r') as f:
            cache = json.load(f)

        return cache.get('data', {})

    except Exception as e:
        logger.warning(f"Error loading fundamentals cache: {e}")
        return {}


def get_cache_age_days(cache_path: str = None) -> Optional[float]:
    """
    Get the age of the cache file in days.

    Args:
        cache_path: Path to cache file

    Returns:
        Age in days, or None if cache doesn't exist
    """
    if cache_path is None:
        cache_path = config.FUNDAMENTALS_CACHE_PATH

    if not os.path.exists(cache_path):
        return None

    try:
        with open(cache_path, 'r') as f:
            cache = json.load(f)

        last_updated = datetime.fromisoformat(cache.get('last_updated', '1900-01-01'))
        age = datetime.now() - last_updated
        return age.days + age.seconds / 86400

    except Exception as e:
        logger.debug(f"Error getting cache age: {e}")
        return None


def update_fundamentals_cache(
    symbols: List[str],
    max_age_days: float = 7.0,
    force_refresh: bool = False,
    cache_path: str = None
) -> Dict[str, Dict]:
    """
    Update the fundamentals cache, only fetching for missing or stale data.

    Args:
        symbols: List of symbols to ensure are in cache
        max_age_days: Maximum age of cache before refresh
        force_refresh: If True, refresh all symbols regardless of cache
        cache_path: Path to cache file

    Returns:
        Updated fundamentals dict
    """
    if cache_path is None:
        cache_path = config.FUNDAMENTALS_CACHE_PATH

    # Load existing cache
    existing = load_fundamentals_cache(cache_path)

    # Check cache age
    cache_age = get_cache_age_days(cache_path)
    if cache_age is not None and cache_age > max_age_days:
        logger.info(f"Cache is {cache_age:.1f} days old, will refresh")
        force_refresh = True

    if force_refresh:
        # Fetch all symbols
        symbols_to_fetch = symbols
    else:
        # Only fetch missing symbols
        symbols_to_fetch = [s for s in symbols if s not in existing]

    if symbols_to_fetch:
        logger.info(f"Fetching fundamentals for {len(symbols_to_fetch)} symbols...")
        new_data = batch_fetch_fundamentals(symbols_to_fetch)
        existing.update(new_data)

        # Save updated cache
        save_fundamentals_cache(existing, cache_path)

    return existing


def filter_by_fundamentals(
    symbols: List[str],
    fundamentals: Dict[str, Dict],
    min_market_cap: float = None,
    max_market_cap: float = None,
    min_avg_volume: float = None,
    sectors: List[str] = None,
    exclude_sectors: List[str] = None,
    countries: List[str] = None
) -> List[str]:
    """
    Filter symbols based on fundamental criteria.

    Args:
        symbols: List of symbols to filter
        fundamentals: Fundamentals data dict
        min_market_cap: Minimum market cap
        max_market_cap: Maximum market cap
        min_avg_volume: Minimum average daily volume
        sectors: List of sectors to include (None = all)
        exclude_sectors: List of sectors to exclude
        countries: List of countries to include (None = all)

    Returns:
        Filtered list of symbols
    """
    if min_market_cap is None:
        min_market_cap = 0
    if max_market_cap is None:
        max_market_cap = float('inf')
    if min_avg_volume is None:
        min_avg_volume = 0

    filtered = []

    for symbol in symbols:
        if symbol not in fundamentals:
            continue

        fund = fundamentals[symbol]

        # Market cap filter
        mkt_cap = fund.get('market_cap')
        if mkt_cap is not None:
            if mkt_cap < min_market_cap or mkt_cap > max_market_cap:
                continue

        # Volume filter
        avg_vol = fund.get('avg_volume') or fund.get('avg_volume_10d')
        if avg_vol is not None:
            if avg_vol < min_avg_volume:
                continue

        # Sector filter
        sector = fund.get('sector', 'Unknown')
        if sectors is not None and sector not in sectors:
            continue
        if exclude_sectors is not None and sector in exclude_sectors:
            continue

        # Country filter
        country = fund.get('country', 'Unknown')
        if countries is not None and country not in countries:
            continue

        filtered.append(symbol)

    return filtered


def get_unique_sectors(fundamentals: Dict[str, Dict]) -> List[str]:
    """
    Get list of unique sectors from fundamentals data.

    Args:
        fundamentals: Fundamentals data dict

    Returns:
        Sorted list of unique sector names
    """
    sectors = set()
    for data in fundamentals.values():
        sector = data.get('sector')
        if sector:
            sectors.add(sector)
    return sorted(sectors)


def get_unique_countries(fundamentals: Dict[str, Dict]) -> List[str]:
    """
    Get list of unique countries from fundamentals data.

    Args:
        fundamentals: Fundamentals data dict

    Returns:
        Sorted list of unique country names
    """
    countries = set()
    for data in fundamentals.values():
        country = data.get('country')
        if country:
            countries.add(country)
    return sorted(countries)


# Sector ETF mapping for momentum calculation
SECTOR_ETFS = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financial Services": "XLF",
    "Financials": "XLF",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Industrials": "XLI",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Basic Materials": "XLB",
    "Materials": "XLB",
    "Communication Services": "XLC",
    "Communications": "XLC",
}


def calculate_sector_momentum(
    sector: str,
    lookback_weeks: int = 12
) -> float:
    """
    Calculate sector momentum using sector ETF performance.

    Args:
        sector: Sector name (e.g., "Technology")
        lookback_weeks: Number of weeks to calculate momentum

    Returns:
        Sector momentum as percentage return, or 0 if unavailable
    """
    import yfinance as yf
    from datetime import datetime, timedelta

    etf_symbol = SECTOR_ETFS.get(sector)
    if not etf_symbol:
        logger.debug(f"No ETF mapping for sector: {sector}")
        return 0.0

    try:
        ticker = yf.Ticker(etf_symbol)
        end_date = datetime.now()
        start_date = end_date - timedelta(weeks=lookback_weeks)

        hist = ticker.history(
            start=start_date.strftime('%Y-%m-%d'),
            end=end_date.strftime('%Y-%m-%d')
        )

        if hist.empty or len(hist) < 10:
            return 0.0

        # Calculate return over the period
        start_price = hist['Close'].iloc[0]
        end_price = hist['Close'].iloc[-1]

        if start_price > 0:
            return ((end_price / start_price) - 1) * 100

    except Exception as e:
        logger.debug(f"Failed to calculate sector momentum for {sector}: {e}")

    return 0.0


# Cache for sector momentum (refreshes daily)
_sector_momentum_cache: Dict[str, Dict] = {}
_sector_momentum_date: str = None


def get_sector_momentum(sector: str, use_cache: bool = True) -> float:
    """
    Get sector momentum with caching.

    Args:
        sector: Sector name
        use_cache: Whether to use cached values

    Returns:
        Sector momentum percentage
    """
    global _sector_momentum_cache, _sector_momentum_date

    today = datetime.now().strftime("%Y-%m-%d")

    # Invalidate cache if date changed
    if _sector_momentum_date != today:
        _sector_momentum_cache = {}
        _sector_momentum_date = today

    if use_cache and sector in _sector_momentum_cache:
        return _sector_momentum_cache[sector]

    momentum = calculate_sector_momentum(sector)
    _sector_momentum_cache[sector] = momentum

    return momentum


def get_symbol_sector_momentum(
    symbol: str,
    fundamentals: Dict[str, Dict] = None
) -> float:
    """
    Get sector momentum for a specific symbol.

    Args:
        symbol: Stock ticker symbol
        fundamentals: Fundamentals cache (optional, will load if not provided)

    Returns:
        Sector momentum percentage, or 0 if sector unknown
    """
    if fundamentals is None:
        fundamentals = load_fundamentals_cache()

    fund_data = fundamentals.get(symbol, {})
    sector = fund_data.get('sector')

    if not sector or sector == 'Unknown':
        return 0.0

    return get_sector_momentum(sector)
