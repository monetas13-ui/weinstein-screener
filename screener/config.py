# Weinstein Screener Configuration

import os
from dotenv import load_dotenv

# Load .env file for environment variables
load_dotenv()

# Moving Average Settings
WMA_PERIOD = 30  # 30-week weighted moving average
SLOPE_LOOKBACK = 4  # Weeks to calculate slope

# Stage 4→1 Transition Criteria
MIN_DECLINE_PCT = 50  # Minimum decline from peak to qualify
MIN_STAGE4_DURATION_WEEKS = 26  # Minimum 6 months in Stage 4
SLOPE_FLAT_THRESHOLD = 0.002  # Slope considered "flat" when abs(slope) < this

# Stage 1 Proximity Detection (Fix for Power Plays)
# Price within this % of WMA is considered "at" the WMA for Stage 1 detection
# This catches stocks that have just moved slightly above a flat WMA
WMA_PROXIMITY_THRESHOLD = 0.05  # 5% from WMA considered "near" WMA

# ATR-Normalized Slope (Fix for High Beta Bias)
# When enabled, slope threshold is adjusted by stock's volatility (ATR)
# This prevents high-beta stocks from appearing "flat" when their normal volatility
# is much higher than low-beta stocks
USE_ATR_NORMALIZED_SLOPE = True  # Enable ATR-based slope normalization
ATR_PERIOD = 14  # ATR calculation period (weeks)
NORMALIZED_SLOPE_FLAT_THRESHOLD = 1.0  # Z-score threshold for "flat" slope

# Volume Analysis
VOLUME_MA_PERIOD = 10  # Weeks for volume moving average
ACCUMULATION_VOLUME_RATIO = 1.2  # Up-day volume / down-day volume threshold

# Relative Strength
BENCHMARK_SYMBOL = "SPY"  # S&P 500 ETF for relative strength calculation
RS_LOOKBACK_WEEKS = 52  # 1 year for RS calculation

# Confidence Score Weights (must sum to 1.0)
CONFIDENCE_WEIGHTS = {
    "wma_slope_flattening": 0.25,
    "price_base_formation": 0.20,
    "decline_depth": 0.15,
    "stage4_duration": 0.15,
    "volume_pattern": 0.15,
    "relative_strength": 0.10,
}

# Data Loading
DEFAULT_HISTORY_YEARS = 5
DATA_LAKE_PATH = "./data_lake"
FUNDAMENTALS_CACHE_PATH = "./screener/fundamentals_cache.json"

# GCS Full History Data
GCS_CREDENTIALS_PATH = os.getenv("GCS_CREDENTIALS_PATH", "./gcs_credentials.json")
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "ignition-ki-csv-data-2025-user123")
GCS_FILE_SUFFIX = "_full_history.csv"

# Fundamental Filters (defaults for dashboard)
DEFAULT_MIN_MARKET_CAP = 100_000_000  # $100M
DEFAULT_MIN_AVG_VOLUME = 500_000  # 500K shares/day

# Dashboard Settings
RESULTS_PER_PAGE = 50

# Market Regime Filter (Fix for Bear Market Signals)
# Circuit breaker that suppresses/warns on signals when market is in Stage 4
# This prevents issuing buy signals during bear markets when most transitions fail
ENABLE_MARKET_REGIME_FILTER = True  # Enable market regime checking
REGIME_BEARISH_STAGES = [3, 4]  # Stages considered bearish for SPY
REGIME_SUPPRESS_ON_BEARISH = False  # If True, suppress signals entirely; if False, just warn
REGIME_MIN_WMA_DISTANCE_PCT = -5.0  # SPY below WMA by this % triggers caution
REGIME_LOOKBACK_WEEKS = 12  # Weeks to analyze for regime determination

# Market Tide Settings (Risk On/Off Decision Engine)
# Automates the "Never buy in a Stage 4 market" rule
ENABLE_MARKET_TIDE = True  # Enable market tide Risk On/Off filtering
TIDE_NNH_CONSECUTIVE_DAYS = 5  # Days of negative NNH to trigger RISK_OFF
TIDE_RISK_OFF_PENALTY = 50.0  # Confidence penalty when RISK_OFF (-50%)
TIDE_CAUTION_PENALTY = 25.0  # Confidence penalty when CAUTION (-25%)
TIDE_SMA_200_PERIOD = 200  # Days for long-term SPY trend
TIDE_SMA_50_PERIOD = 50  # Days for medium-term SPY trend


def validate_config():
    """Validate configuration values at startup."""
    weight_sum = sum(CONFIDENCE_WEIGHTS.values())
    if abs(weight_sum - 1.0) > 0.001:
        raise ValueError(f"CONFIDENCE_WEIGHTS must sum to 1.0, got {weight_sum}")

    if WMA_PERIOD < 10 or WMA_PERIOD > 52:
        raise ValueError(f"WMA_PERIOD must be 10-52 weeks, got {WMA_PERIOD}")

    if MIN_DECLINE_PCT < 0 or MIN_DECLINE_PCT > 100:
        raise ValueError(f"MIN_DECLINE_PCT must be 0-100, got {MIN_DECLINE_PCT}")


# Validate on module load
validate_config()
