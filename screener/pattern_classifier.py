"""
Pattern Classifier - ML Model for Stage 4->1 Breakout Prediction

This module trains a machine learning classifier to distinguish between:
1. TRUE BREAKOUTS: Patterns that lead to significant upward moves (Stage 2)
2. FALSE ALERTS: Patterns that fail and return to decline (Stage 4)

Uses a balanced dataset and extracts features that predict success/failure.
"""

import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, f1_score
)

from .backtest import scan_historical_patterns, HistoricalPattern
from .data_loader import get_gcs_available_symbols, load_from_gcs
from .weinstein import (
    resample_to_weekly, calculate_30wma, calculate_wma_slope,
    detect_stage, calculate_volume_pattern, is_true_bottoming_pattern,
    get_decline_metrics
)
from .fundamentals import get_symbol_sector_momentum, load_fundamentals_cache
from . import config


@dataclass
class PatternFeatures:
    """Extended features for ML classification."""
    symbol: str
    pattern_date: str

    # Target variable
    outcome: str  # 'breakout' or 'failed'
    is_breakout: int  # 1 = breakout, 0 = failed

    # Base quality features
    base_quality: float
    box_height_pct: float
    volatility_contracting: bool
    volume_drying: bool

    # Decline features
    decline_pct: float
    decline_duration_weeks: int

    # Technical features
    wma_slope: float
    wma_slope_change: float  # How much slope changed recently
    price_vs_wma_pct: float  # Price position relative to WMA

    # Volume features
    volume_ratio: float  # Recent vs average volume
    up_down_volume_ratio: float
    volume_trend: float  # Volume change over time

    # Pattern features
    higher_lows: int  # Count of higher lows in base
    support_tests: int  # How many times support was tested
    resistance_distance_pct: float  # Distance to resistance

    # Market context
    rs_score: float  # Relative strength
    sector_momentum: float  # Sector performance (if available)

    # Momentum features
    roc_5: float  # Rate of change 5 weeks
    roc_10: float  # Rate of change 10 weeks
    rsi_14: float  # RSI

    def to_dict(self) -> dict:
        return {
            'symbol': self.symbol,
            'pattern_date': self.pattern_date,
            'outcome': self.outcome,
            'is_breakout': self.is_breakout,
            'base_quality': self.base_quality,
            'box_height_pct': self.box_height_pct,
            'volatility_contracting': int(self.volatility_contracting),
            'volume_drying': int(self.volume_drying),
            'decline_pct': self.decline_pct,
            'decline_duration_weeks': self.decline_duration_weeks,
            'wma_slope': self.wma_slope,
            'wma_slope_change': self.wma_slope_change,
            'price_vs_wma_pct': self.price_vs_wma_pct,
            'volume_ratio': self.volume_ratio,
            'up_down_volume_ratio': self.up_down_volume_ratio,
            'volume_trend': self.volume_trend,
            'higher_lows': self.higher_lows,
            'support_tests': self.support_tests,
            'resistance_distance_pct': self.resistance_distance_pct,
            'rs_score': self.rs_score,
            'sector_momentum': self.sector_momentum,
            'roc_5': self.roc_5,
            'roc_10': self.roc_10,
            'rsi_14': self.rsi_14,
        }


def calculate_rsi(prices: pd.Series, period: int = 14) -> float:
    """Calculate RSI."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))

    return rsi.iloc[-1] if len(rsi) > 0 and not pd.isna(rsi.iloc[-1]) else 50


def calculate_roc(prices: pd.Series, period: int) -> float:
    """Calculate Rate of Change."""
    if len(prices) < period + 1:
        return 0
    return (prices.iloc[-1] / prices.iloc[-period - 1] - 1) * 100


def count_higher_lows(prices: pd.Series, lookback: int = 12) -> int:
    """Count higher lows in the base formation."""
    if len(prices) < lookback:
        return 0

    recent = prices.tail(lookback)
    lows = recent.rolling(3).min()

    higher_low_count = 0
    prev_low = None
    for low in lows.dropna():
        if prev_low is not None and low > prev_low:
            higher_low_count += 1
        prev_low = low

    return higher_low_count


def count_support_tests(prices: pd.Series, support_level: float, tolerance: float = 0.03) -> int:
    """Count how many times price tested support."""
    if support_level <= 0:
        return 0

    lower_bound = support_level * (1 - tolerance)
    upper_bound = support_level * (1 + tolerance)

    touches = ((prices >= lower_bound) & (prices <= upper_bound)).sum()
    return int(touches)


def extract_pattern_features(
    df: pd.DataFrame,
    pattern: HistoricalPattern,
    benchmark_df: pd.DataFrame = None,
    fundamentals: Dict = None
) -> Optional[PatternFeatures]:
    """
    Extract comprehensive features from a historical pattern.

    Args:
        df: Daily OHLCV DataFrame
        pattern: HistoricalPattern object
        benchmark_df: Optional benchmark data for RS calculation
        fundamentals: Optional fundamentals cache for sector momentum

    Returns:
        PatternFeatures object or None if extraction fails
    """
    try:
        # Convert to weekly
        weekly = resample_to_weekly(df)

        # Normalize timezone
        if weekly.index.tz is not None:
            weekly.index = weekly.index.tz_localize(None)

        pattern_date = pd.Timestamp(pattern.pattern_date)

        # Get data up to pattern date
        pattern_data = weekly[weekly.index <= pattern_date]

        if len(pattern_data) < config.WMA_PERIOD + 20:
            return None

        # Calculate indicators
        wma = calculate_30wma(pattern_data)
        slope = calculate_wma_slope(wma)

        close = pattern_data['close'] if 'close' in pattern_data.columns else pattern_data['Close']
        volume = pattern_data['volume'] if 'volume' in pattern_data.columns else pattern_data['Volume']

        current_price = close.iloc[-1]
        current_wma = wma.iloc[-1]
        current_slope = slope.iloc[-1]

        # Calculate slope change
        if len(slope) >= 4:
            slope_change = slope.iloc[-1] - slope.iloc[-4]
        else:
            slope_change = 0

        # Price vs WMA
        price_vs_wma = (current_price / current_wma - 1) * 100 if current_wma > 0 else 0

        # Volume features
        avg_volume = volume.tail(20).mean()
        recent_volume = volume.tail(5).mean()
        volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1

        # Volume trend (recent vs older)
        if len(volume) >= 20:
            older_volume = volume.iloc[-20:-10].mean()
            newer_volume = volume.tail(10).mean()
            volume_trend = (newer_volume / older_volume - 1) * 100 if older_volume > 0 else 0
        else:
            volume_trend = 0

        # Up/down volume ratio
        up_days = volume[close > close.shift(1)].tail(20)
        down_days = volume[close < close.shift(1)].tail(20)
        up_down_ratio = up_days.sum() / down_days.sum() if down_days.sum() > 0 else 1

        # Pattern features
        higher_lows = count_higher_lows(close, lookback=12)

        # Support level (recent low)
        support_level = close.tail(20).min()
        support_tests = count_support_tests(close.tail(30), support_level)

        # Resistance distance
        resistance_level = close.tail(20).max()
        resistance_distance = (resistance_level / current_price - 1) * 100 if current_price > 0 else 0

        # Momentum features
        rsi = calculate_rsi(close)
        roc_5 = calculate_roc(close, 5)
        roc_10 = calculate_roc(close, 10)

        # Relative strength (simplified)
        rs_score = 50  # Default
        if benchmark_df is not None:
            try:
                benchmark_weekly = resample_to_weekly(benchmark_df)
                if benchmark_weekly.index.tz is not None:
                    benchmark_weekly.index = benchmark_weekly.index.tz_localize(None)

                benchmark_close = benchmark_weekly['close'] if 'close' in benchmark_weekly.columns else benchmark_weekly['Close']
                benchmark_filtered = benchmark_close[benchmark_close.index <= pattern_date]

                if len(benchmark_filtered) >= 52 and len(close) >= 52:
                    stock_return = close.iloc[-1] / close.iloc[-52] - 1
                    bench_return = benchmark_filtered.iloc[-1] / benchmark_filtered.iloc[-52] - 1
                    rs_score = 50 + (stock_return - bench_return) * 100
                    rs_score = max(0, min(100, rs_score))
            except Exception as e:
                logger.debug(f"Failed to calculate RS score: {e}")

        # Decline metrics from pattern
        decline_pct = pattern.decline_pct

        # Estimate decline duration
        decline_duration = 26  # Default
        try:
            peak_idx = close.idxmax()
            if peak_idx < pattern_date:
                decline_duration = (pattern_date - peak_idx).days // 7
        except Exception as e:
            logger.debug(f"Failed to calculate decline duration: {e}")

        # Calculate sector momentum
        sector_momentum = 0.0
        if fundamentals is not None:
            sector_momentum = get_symbol_sector_momentum(pattern.symbol, fundamentals)

        return PatternFeatures(
            symbol=pattern.symbol,
            pattern_date=pattern.pattern_date,
            outcome=pattern.outcome,
            is_breakout=1 if pattern.outcome == 'breakout' else 0,
            base_quality=pattern.base_quality,
            box_height_pct=pattern.box_height_pct,
            volatility_contracting=pattern.volatility_contracting,
            volume_drying=pattern.volume_drying,
            decline_pct=decline_pct,
            decline_duration_weeks=decline_duration,
            wma_slope=current_slope,
            wma_slope_change=slope_change,
            price_vs_wma_pct=price_vs_wma,
            volume_ratio=volume_ratio,
            up_down_volume_ratio=up_down_ratio,
            volume_trend=volume_trend,
            higher_lows=higher_lows,
            support_tests=support_tests,
            resistance_distance_pct=resistance_distance,
            rs_score=rs_score,
            sector_momentum=sector_momentum,
            roc_5=roc_5,
            roc_10=roc_10,
            rsi_14=rsi,
        )

    except Exception as e:
        logger.debug(f"Failed to extract features for {pattern.symbol}: {e}")
        return None


def build_training_dataset(
    symbols: List[str] = None,
    max_symbols: int = 500,
    balance: bool = False,
    min_samples: int = 30,
    include_sector_momentum: bool = True
) -> pd.DataFrame:
    """
    Build training dataset from historical patterns.

    Args:
        symbols: List of symbols to scan (None = use all GCS symbols)
        max_symbols: Maximum symbols to process
        balance: If True, balance dataset (may reduce size). If False, use all data with class weights
        min_samples: Minimum total samples required
        include_sector_momentum: If True, load fundamentals for sector momentum calculation

    Returns:
        DataFrame with features and labels
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tqdm import tqdm

    if symbols is None:
        symbols = get_gcs_available_symbols()[:max_symbols]

    logger.info(f"Scanning {len(symbols)} symbols for training data...")

    # Load fundamentals cache for sector momentum
    fundamentals = None
    if include_sector_momentum:
        logger.info("Loading fundamentals cache for sector momentum...")
        fundamentals = load_fundamentals_cache()
        if not fundamentals:
            logger.warning("No fundamentals cache found. Sector momentum will be 0.")

    all_features = []

    def process_symbol(symbol):
        try:
            df = load_from_gcs(symbol)
            if df is None or len(df) < 500:
                return []

            patterns = scan_historical_patterns(df, symbol, min_base_quality=30, lookback_years=10)

            # Filter to breakout and failed only
            patterns = [p for p in patterns if p.outcome in ['breakout', 'failed']]

            features = []
            for pattern in patterns:
                feat = extract_pattern_features(df, pattern, fundamentals=fundamentals)
                if feat is not None:
                    features.append(feat.to_dict())

            return features
        except Exception as e:
            logger.debug(f"Failed to process {symbol}: {e}")
            return []

    # Parallel processing
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_symbol, sym): sym for sym in symbols}

        for future in tqdm(as_completed(futures), total=len(symbols), desc="Building dataset"):
            features = future.result()
            all_features.extend(features)

    if not all_features:
        logger.warning("No features extracted!")
        return pd.DataFrame()

    df = pd.DataFrame(all_features)

    logger.info(f"Raw dataset: {len(df)} samples")
    logger.info(f"  Breakouts: {(df['is_breakout'] == 1).sum()}")
    logger.info(f"  Failed: {(df['is_breakout'] == 0).sum()}")

    if balance and len(df) > 0:
        # Balance the dataset by undersampling majority class
        breakouts = df[df['is_breakout'] == 1]
        failed = df[df['is_breakout'] == 0]

        min_class_size = min(len(breakouts), len(failed))

        if min_class_size >= min_samples // 2:
            breakouts = breakouts.sample(n=min_class_size, random_state=42)
            failed = failed.sample(n=min_class_size, random_state=42)

            df = pd.concat([breakouts, failed], ignore_index=True)
            df = df.sample(frac=1, random_state=42).reset_index(drop=True)

            logger.info(f"Balanced dataset: {len(df)} samples")
            logger.info(f"  Breakouts: {(df['is_breakout'] == 1).sum()}")
            logger.info(f"  Failed: {(df['is_breakout'] == 0).sum()}")
        else:
            logger.info("Keeping imbalanced (minority class too small for balancing)")
    else:
        logger.info("Using full imbalanced dataset (will use class weights)")

    return df


class PatternClassifier:
    """
    Machine Learning classifier for Stage 4->1 pattern prediction.

    Predicts probability of breakout vs false alert.
    """

    FEATURE_COLUMNS = [
        'base_quality', 'box_height_pct', 'volatility_contracting', 'volume_drying',
        'decline_pct', 'decline_duration_weeks', 'wma_slope', 'wma_slope_change',
        'price_vs_wma_pct', 'volume_ratio', 'up_down_volume_ratio', 'volume_trend',
        'higher_lows', 'support_tests', 'resistance_distance_pct', 'rs_score',
        'sector_momentum', 'roc_5', 'roc_10', 'rsi_14'
    ]

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance = None
        self.metrics = {}

    def train(self, df: pd.DataFrame, test_size: float = 0.2) -> Dict:
        """
        Train the classifier on the dataset.

        IMPORTANT: Uses time-series aware train/test split to avoid look-ahead bias.
        Data is sorted by date and split chronologically - we train on older data
        and test on newer data, simulating real-world usage.

        Args:
            df: Training DataFrame with features and 'is_breakout' label
            test_size: Fraction for test set

        Returns:
            Dict with training metrics
        """
        # Prepare features
        X = df[self.FEATURE_COLUMNS].fillna(0)
        y = df['is_breakout']

        # CRITICAL FIX: Time-series aware split (NO SHUFFLE)
        # Sort by pattern_date to ensure chronological order
        if 'pattern_date' in df.columns:
            sort_idx = pd.to_datetime(df['pattern_date']).argsort()
            X = X.iloc[sort_idx].reset_index(drop=True)
            y = y.iloc[sort_idx].reset_index(drop=True)

        # Split chronologically: train on past, test on future
        # This prevents look-ahead bias where model trains on 2023 to predict 2021
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        logger.info(f"Time-series split: Train up to index {split_idx}, Test from {split_idx} to {len(X)}")

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Calculate class weights for imbalanced data
        n_samples = len(y_train)
        n_breakouts = y_train.sum()
        n_failed = n_samples - n_breakouts

        # Use RandomForest with class_weight='balanced' for imbalanced data
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X_train_scaled, y_train)
        logger.info(f"Training samples: {n_samples} (breakouts: {n_breakouts}, failed: {n_failed})")

        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_prob = self.model.predict_proba(X_test_scaled)[:, 1]

        # Calculate metrics
        self.metrics = {
            'accuracy': (y_pred == y_test).mean(),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
        }

        # Feature importance
        self.feature_importance = dict(zip(
            self.FEATURE_COLUMNS,
            self.model.feature_importances_
        ))

        # Cross-validation score
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
        self.metrics['cv_mean'] = cv_scores.mean()
        self.metrics['cv_std'] = cv_scores.std()

        logger.info("=== Model Training Results ===")
        logger.info(f"Accuracy: {self.metrics['accuracy']:.3f}")
        logger.info(f"F1 Score: {self.metrics['f1_score']:.3f}")
        logger.info(f"ROC AUC: {self.metrics['roc_auc']:.3f}")
        logger.info(f"CV Score: {self.metrics['cv_mean']:.3f} (+/- {self.metrics['cv_std']:.3f})")

        logger.info("Top 10 Important Features:")
        sorted_importance = sorted(self.feature_importance.items(), key=lambda x: -x[1])
        for feat, imp in sorted_importance[:10]:
            logger.info(f"  {feat}: {imp:.4f}")

        return self.metrics

    def predict(self, features: Dict) -> Tuple[str, float, Dict]:
        """
        Predict breakout probability for a single pattern.

        Args:
            features: Dict with feature values

        Returns:
            Tuple of (prediction, probability, risk_factors)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        # Prepare features
        X = pd.DataFrame([features])[self.FEATURE_COLUMNS].fillna(0)
        X_scaled = self.scaler.transform(X)

        # Predict
        pred = self.model.predict(X_scaled)[0]
        prob = self.model.predict_proba(X_scaled)[0]

        breakout_prob = prob[1]
        prediction = 'BREAKOUT' if pred == 1 else 'FALSE_ALERT'

        # Identify risk factors (features that suggest failure)
        risk_factors = {}

        # Check each feature against typical values
        if features.get('box_height_pct', 0) > 35:
            risk_factors['wide_base'] = f"Box height {features['box_height_pct']:.1f}% > 35% (loose base)"

        if features.get('volume_ratio', 1) > 1.5:
            risk_factors['high_volume'] = f"Volume ratio {features['volume_ratio']:.2f} (distribution possible)"

        if features.get('up_down_volume_ratio', 1) < 0.8:
            risk_factors['weak_accumulation'] = f"Up/Down volume {features['up_down_volume_ratio']:.2f} < 0.8"

        if features.get('wma_slope', 0) < -0.005:
            risk_factors['steep_decline'] = f"WMA slope {features['wma_slope']:.4f} still declining"

        if features.get('higher_lows', 0) == 0:
            risk_factors['no_higher_lows'] = "No higher lows detected in base"

        if features.get('rsi_14', 50) > 70:
            risk_factors['overbought'] = f"RSI {features['rsi_14']:.0f} > 70 (overbought)"

        if features.get('decline_pct', 0) > -30:
            risk_factors['shallow_decline'] = f"Only {features['decline_pct']:.0f}% decline (not washed out)"

        return prediction, breakout_prob, risk_factors

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict for multiple patterns."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        X = df[self.FEATURE_COLUMNS].fillna(0)
        X_scaled = self.scaler.transform(X)

        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)[:, 1]

        result = df.copy()
        result['ml_prediction'] = ['BREAKOUT' if p == 1 else 'FALSE_ALERT' for p in predictions]
        result['ml_breakout_prob'] = probabilities

        return result

    def save(self, path: str = 'screener/pattern_classifier.pkl'):
        """Save trained model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Train first.")

        data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_importance': self.feature_importance,
            'metrics': self.metrics,
        }

        with open(path, 'wb') as f:
            pickle.dump(data, f)

        logger.info(f"Model saved to {path}")

    def load(self, path: str = 'screener/pattern_classifier.pkl'):
        """Load trained model from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")

        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_importance = data['feature_importance']
        self.metrics = data['metrics']

        logger.info(f"Model loaded from {path}")
        logger.info(f"  ROC AUC: {self.metrics['roc_auc']:.3f}")


def generate_prediction_report(
    features: Dict,
    prediction: str,
    probability: float,
    risk_factors: Dict
) -> str:
    """Generate a human-readable prediction report."""

    report = f"""
================================================================================
                    PATTERN CLASSIFICATION REPORT
================================================================================

PREDICTION: {prediction}
BREAKOUT PROBABILITY: {probability*100:.1f}%
CONFIDENCE: {'HIGH' if probability > 0.7 or probability < 0.3 else 'MEDIUM' if probability > 0.6 or probability < 0.4 else 'LOW'}

--------------------------------------------------------------------------------
KEY METRICS
--------------------------------------------------------------------------------
  Base Quality:        {features.get('base_quality', 0):.0f}/100
  Box Height:          {features.get('box_height_pct', 0):.1f}%
  Decline from Peak:   {features.get('decline_pct', 0):.0f}%
  WMA Slope:           {features.get('wma_slope', 0):.5f}
  Volume Ratio:        {features.get('volume_ratio', 1):.2f}x
  RSI:                 {features.get('rsi_14', 50):.0f}
  Higher Lows:         {features.get('higher_lows', 0)}
  Support Tests:       {features.get('support_tests', 0)}

--------------------------------------------------------------------------------
RISK FACTORS
--------------------------------------------------------------------------------
"""

    if risk_factors:
        for factor, description in risk_factors.items():
            report += f"  [!] {description}\n"
    else:
        report += "  None identified - setup looks clean\n"

    report += """
--------------------------------------------------------------------------------
RECOMMENDATION
--------------------------------------------------------------------------------
"""

    if prediction == 'BREAKOUT' and probability > 0.7:
        report += """  STRONG BUY CANDIDATE
  - High probability of successful breakout
  - Consider starter position with stop below support
"""
    elif prediction == 'BREAKOUT' and probability > 0.5:
        report += """  MODERATE BUY CANDIDATE
  - Reasonable probability of breakout
  - Wait for volume confirmation before full entry
  - Tight stop loss recommended
"""
    elif prediction == 'FALSE_ALERT':
        if probability < 0.3:
            report += """  AVOID / DO NOT BUY
  - High probability of pattern failure
  - Multiple risk factors present
  - Wait for better setup
"""
        else:
            report += """  CAUTION / WAIT
  - Pattern shows weakness
  - Need more confirmation before entry
  - Consider smaller position size if entering
"""

    report += "================================================================================"

    return report


# CLI interface for training
if __name__ == "__main__":
    import argparse
    from screener.logging_config import setup_logging

    setup_logging()

    parser = argparse.ArgumentParser(description="Train Pattern Classifier")
    parser.add_argument("--symbols", type=int, default=200, help="Number of symbols to scan")
    parser.add_argument("--output", default="screener/pattern_classifier.pkl", help="Model output path")
    parser.add_argument("--no-sector-momentum", action="store_true", help="Disable sector momentum calculation")

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Pattern Classifier Training")
    logger.info("=" * 60)

    # Build dataset
    df = build_training_dataset(
        max_symbols=args.symbols,
        include_sector_momentum=not args.no_sector_momentum
    )

    if len(df) > 0:
        # Train model
        classifier = PatternClassifier()
        metrics = classifier.train(df)

        # Save model
        classifier.save(args.output)

        logger.info("Training complete!")
    else:
        logger.error("Not enough data to train model")
