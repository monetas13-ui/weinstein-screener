"""
Active Learning Feedback Loop for Weinstein Screener

PROBLEM: The model's definition of "Quality Base" may not match your trading style.
Machine learning without human feedback leads to generic, suboptimal predictions.

SOLUTION: Human-in-the-loop learning where you tag model errors, and the model
retrains weekly using your "Gold Standard" labeled dataset.

Usage:
    # Store feedback from dashboard
    from screener.feedback_loop import FeedbackStore, FeedbackLabel

    store = FeedbackStore()
    store.record_feedback(
        symbol='AAPL',
        signal_date='2024-01-15',
        label=FeedbackLabel.VALID_BREAKOUT,
        notes='Clean Stage 1 breakout on volume'
    )

    # Get training data for model retraining
    training_data = store.get_training_dataset()

    # Retrain model with feedback
    from screener.feedback_loop import retrain_with_feedback
    retrain_with_feedback()
"""

import logging
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, asdict
import json

import pandas as pd
import numpy as np

from .duckdb_lake import DuckDBLake

logger = logging.getLogger(__name__)

# Feedback labels table
FEEDBACK_TABLE = "feedback_labels"
MODEL_METRICS_TABLE = "model_metrics"


class FeedbackLabel(Enum):
    """User feedback labels for screener signals."""

    # Positive labels (signal was correct)
    VALID_BREAKOUT = "valid_breakout"           # Clean Stage 4→1 transition, successful trade
    VALID_BASE = "valid_base"                   # Proper base formation, even if trade timing was off

    # Negative labels (signal was wrong)
    LOOSE_BASE = "loose_base"                   # Base too wide/sloppy, not a quality setup
    FALSE_SIGNAL = "false_signal"               # Not actually transitioning, bad detection
    FAILED_BREAKOUT = "failed_breakout"         # Was transitioning but failed quickly
    BEAR_MARKET_TRAP = "bear_market_trap"       # Signal during bear market, doomed to fail

    # Data quality labels
    DATA_ERROR = "data_error"                   # Bad data (splits, gaps, wrong prices)
    INSUFFICIENT_HISTORY = "insufficient_history"  # Not enough data to judge

    # Neutral/skip
    UNLABELED = "unlabeled"                     # Not yet reviewed
    SKIPPED = "skipped"                         # Intentionally skipped (penny stock, etc.)


@dataclass
class FeedbackRecord:
    """A single feedback record for a screener signal."""

    symbol: str
    signal_date: str                    # Date the signal was generated
    label: str                          # FeedbackLabel value
    confidence_score: float             # Model's confidence when signal was generated
    notes: Optional[str] = None         # User's notes/reasoning
    outcome_return_pct: Optional[float] = None  # Actual return if traded
    outcome_days: Optional[int] = None  # Days held if traded
    created_at: str = None              # When feedback was recorded

    # Features at time of signal (for retraining)
    wma_slope: Optional[float] = None
    decline_pct: Optional[float] = None
    base_quality: Optional[float] = None
    volume_pattern: Optional[str] = None
    market_regime: Optional[str] = None


class FeedbackStore:
    """
    Stores and retrieves user feedback on screener signals.

    Uses DuckDB for persistence, enabling fast queries and
    integration with the rest of the screener pipeline.
    """

    def __init__(self, db_path: str = "./screener/weinstein.duckdb"):
        self.db_path = db_path
        self.lake = DuckDBLake(db_path)
        self._ensure_tables()

    def _ensure_tables(self):
        """Create feedback tables if they don't exist."""
        with self.lake.get_connection(read_only=False) as conn:
            # Main feedback labels table
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {FEEDBACK_TABLE} (
                    id INTEGER PRIMARY KEY,
                    symbol VARCHAR NOT NULL,
                    signal_date DATE NOT NULL,
                    label VARCHAR NOT NULL,
                    confidence_score DOUBLE,
                    notes VARCHAR,
                    outcome_return_pct DOUBLE,
                    outcome_days INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    -- Features at signal time (for retraining)
                    wma_slope DOUBLE,
                    decline_pct DOUBLE,
                    base_quality DOUBLE,
                    volume_pattern VARCHAR,
                    market_regime VARCHAR,
                    contraction_score DOUBLE,
                    dryup_score DOUBLE,
                    rs_score DOUBLE,

                    UNIQUE(symbol, signal_date)
                )
            """)

            # Model metrics tracking table
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {MODEL_METRICS_TABLE} (
                    id INTEGER PRIMARY KEY,
                    trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    training_samples INTEGER,
                    positive_samples INTEGER,
                    negative_samples INTEGER,
                    accuracy DOUBLE,
                    precision_score DOUBLE,
                    recall DOUBLE,
                    f1_score DOUBLE,
                    auc_roc DOUBLE,
                    notes VARCHAR
                )
            """)

            # Create sequence for feedback table
            try:
                conn.execute("""
                    CREATE SEQUENCE IF NOT EXISTS feedback_seq START 1
                """)
            except:
                pass

    def record_feedback(
        self,
        symbol: str,
        signal_date: date,
        label: FeedbackLabel,
        confidence_score: float = None,
        notes: str = None,
        outcome_return_pct: float = None,
        outcome_days: int = None,
        features: Dict = None
    ) -> bool:
        """
        Record user feedback for a screener signal.

        Args:
            symbol: Stock ticker
            signal_date: Date the signal was generated
            label: FeedbackLabel enum value
            confidence_score: Model's confidence when signal was generated
            notes: User's notes/reasoning
            outcome_return_pct: Actual % return if traded
            outcome_days: Number of days held if traded
            features: Dict of features at signal time (for retraining)

        Returns:
            True if recorded successfully
        """
        if isinstance(signal_date, str):
            signal_date = datetime.strptime(signal_date, '%Y-%m-%d').date()

        features = features or {}

        try:
            # Use INSERT OR REPLACE to update existing feedback
            with self.lake.get_connection(read_only=False) as conn:
                conn.execute(f"""
                    INSERT OR REPLACE INTO {FEEDBACK_TABLE}
                    (symbol, signal_date, label, confidence_score, notes,
                     outcome_return_pct, outcome_days, updated_at,
                     wma_slope, decline_pct, base_quality, volume_pattern,
                     market_regime, contraction_score, dryup_score, rs_score)
                    VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    symbol,
                    signal_date,
                    label.value if isinstance(label, FeedbackLabel) else label,
                    confidence_score,
                    notes,
                    outcome_return_pct,
                    outcome_days,
                    features.get('wma_slope'),
                    features.get('decline_pct'),
                    features.get('base_quality'),
                    features.get('volume_pattern'),
                    features.get('market_regime'),
                    features.get('contraction_score'),
                    features.get('dryup_score'),
                    features.get('rs_score')
                ])

            logger.info(f"Recorded feedback for {symbol} on {signal_date}: {label}")
            return True

        except Exception as e:
            logger.error(f"Error recording feedback for {symbol}: {e}")
            return False

    def get_feedback(
        self,
        symbol: str = None,
        label: FeedbackLabel = None,
        start_date: date = None,
        end_date: date = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        Query feedback records with optional filters.

        Args:
            symbol: Filter by ticker
            label: Filter by label type
            start_date: Filter signals after this date
            end_date: Filter signals before this date
            limit: Max records to return

        Returns:
            List of feedback records as dicts
        """
        conditions = []
        params = []

        if symbol:
            conditions.append("symbol = ?")
            params.append(symbol)

        if label:
            label_value = label.value if isinstance(label, FeedbackLabel) else label
            conditions.append("label = ?")
            params.append(label_value)

        if start_date:
            conditions.append("signal_date >= ?")
            params.append(start_date)

        if end_date:
            conditions.append("signal_date <= ?")
            params.append(end_date)

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = f"""
            SELECT * FROM {FEEDBACK_TABLE}
            {where_clause}
            ORDER BY signal_date DESC
            LIMIT {limit}
        """

        try:
            with self.lake.get_connection(read_only=True) as conn:
                df = conn.execute(query, params).fetchdf()
            return df.to_dict('records')
        except Exception as e:
            logger.error(f"Error querying feedback: {e}")
            return []

    def get_training_dataset(
        self,
        min_date: date = None,
        exclude_unlabeled: bool = True,
        recompute_features: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Get labeled dataset for model retraining.

        Task 4.2: Dynamic Feature Reconstruction
        Instead of using stale features stored at signal time, recompute
        features dynamically from price data. This allows the model to be
        retrained with newly invented features using old feedback labels.

        Args:
            min_date: Only include signals after this date
            exclude_unlabeled: Skip unlabeled and skipped records
            recompute_features: If True, dynamically recompute features from price data

        Returns:
            Tuple of (features_df, labels_series)
        """
        conditions = []
        params = []

        if min_date:
            conditions.append("signal_date >= ?")
            params.append(min_date)

        if exclude_unlabeled:
            conditions.append("label NOT IN ('unlabeled', 'skipped')")

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        # Only fetch symbol, date, and label - features will be recomputed
        query = f"""
            SELECT
                symbol,
                signal_date,
                label,
                outcome_return_pct
            FROM {FEEDBACK_TABLE}
            {where_clause}
            ORDER BY signal_date
        """

        try:
            with self.lake.get_connection(read_only=True) as conn:
                df = conn.execute(query, params).fetchdf()

            if len(df) == 0:
                return pd.DataFrame(), pd.Series(dtype=float)

            # Convert labels to binary: positive = 1, negative = 0
            positive_labels = {'valid_breakout', 'valid_base'}
            df['is_positive'] = df['label'].isin(positive_labels).astype(int)

            if recompute_features:
                # Task 4.2: Dynamic feature reconstruction
                df = self._recompute_features_for_dataset(df)

            # Feature columns - now includes all features from the registry
            feature_cols = [
                'wma_slope', 'price_vs_wma', 'decline_pct', 'base_quality',
                'volume_dryup', 'up_down_volume_ratio', 'rs_score', 'rs_rating',
                'atr_pct', 'contraction_ratio'
            ]

            # Filter to rows with features present
            available_cols = [c for c in feature_cols if c in df.columns]
            features_df = df[available_cols].dropna()
            labels = df.loc[features_df.index, 'is_positive']

            return features_df, labels

        except Exception as e:
            logger.error(f"Error getting training dataset: {e}")
            return pd.DataFrame(), pd.Series(dtype=float)

    def _recompute_features_for_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Task 4.2: Dynamically recompute features from price data.

        For each (symbol, signal_date) pair, fetch historical price data
        and compute current features using the Feature Registry.

        This allows:
        1. Training on newly invented features
        2. Consistent feature calculation between scanner and model
        3. Point-in-time correct features (no look-ahead bias)
        """
        from .features import compute_features_for_date

        logger.info(f"Recomputing features for {len(df)} feedback records...")

        feature_rows = []

        for idx, row in df.iterrows():
            try:
                signal_date = row['signal_date']
                if hasattr(signal_date, 'date'):
                    signal_date = signal_date.date()
                elif isinstance(signal_date, str):
                    signal_date = datetime.strptime(signal_date, '%Y-%m-%d').date()

                features = compute_features_for_date(
                    symbol=row['symbol'],
                    as_of_date=signal_date,
                    lake=self.lake
                )

                if features:
                    # Merge with original row
                    row_dict = row.to_dict()
                    row_dict.update(features)
                    feature_rows.append(row_dict)
                else:
                    # Keep original row without new features
                    feature_rows.append(row.to_dict())

            except Exception as e:
                logger.debug(f"Error recomputing features for {row['symbol']}: {e}")
                feature_rows.append(row.to_dict())

        logger.info(f"Feature recomputation complete for {len(feature_rows)} records")
        return pd.DataFrame(feature_rows)

    def get_label_stats(self) -> Dict:
        """Get statistics on feedback labels."""
        query = f"""
            SELECT
                label,
                COUNT(*) as count,
                AVG(confidence_score) as avg_confidence,
                AVG(outcome_return_pct) as avg_return
            FROM {FEEDBACK_TABLE}
            GROUP BY label
            ORDER BY count DESC
        """

        try:
            with self.lake.get_connection(read_only=True) as conn:
                df = conn.execute(query).fetchdf()

            total = df['count'].sum()

            return {
                'total_labeled': int(total),
                'by_label': df.to_dict('records'),
                'positive_rate': float(
                    df[df['label'].isin(['valid_breakout', 'valid_base'])]['count'].sum() / total
                ) if total > 0 else 0
            }
        except Exception as e:
            logger.error(f"Error getting label stats: {e}")
            return {'total_labeled': 0, 'by_label': [], 'positive_rate': 0}

    def get_signals_needing_review(
        self,
        days_back: int = 30,
        min_confidence: float = 50,
        limit: int = 50
    ) -> List[Dict]:
        """
        Get recent signals that haven't been labeled yet.

        Pulls from scan_results and filters out already-labeled signals.

        Args:
            days_back: Look at signals from last N days
            min_confidence: Minimum confidence score to show
            limit: Max signals to return

        Returns:
            List of signals needing review
        """
        query = f"""
            SELECT
                sr.symbol,
                sr.scan_timestamp::DATE as signal_date,
                sr.confidence,
                sr.current_stage,
                sr.wma_slope,
                sr.decline_pct,
                sr.base_quality,
                sr.volume_pattern,
                sr.sector
            FROM scan_results sr
            LEFT JOIN {FEEDBACK_TABLE} fl
                ON sr.symbol = fl.symbol
                AND sr.scan_timestamp::DATE = fl.signal_date
            WHERE sr.is_transitioning = true
                AND sr.confidence >= ?
                AND sr.scan_timestamp >= CURRENT_DATE - INTERVAL '{days_back} days'
                AND fl.symbol IS NULL
            ORDER BY sr.confidence DESC
            LIMIT {limit}
        """

        try:
            with self.lake.get_connection(read_only=True) as conn:
                df = conn.execute(query, [min_confidence]).fetchdf()
            return df.to_dict('records')
        except Exception as e:
            logger.error(f"Error getting signals for review: {e}")
            return []

    def record_model_metrics(
        self,
        training_samples: int,
        positive_samples: int,
        negative_samples: int,
        accuracy: float,
        precision: float,
        recall: float,
        f1: float,
        auc_roc: float = None,
        notes: str = None
    ) -> bool:
        """Record model training metrics for tracking improvement over time."""
        try:
            with self.lake.get_connection(read_only=False) as conn:
                conn.execute(f"""
                    INSERT INTO {MODEL_METRICS_TABLE}
                    (training_samples, positive_samples, negative_samples,
                     accuracy, precision_score, recall, f1_score, auc_roc, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    training_samples, positive_samples, negative_samples,
                    accuracy, precision, recall, f1, auc_roc, notes
                ])
            return True
        except Exception as e:
            logger.error(f"Error recording model metrics: {e}")
            return False

    def get_model_metrics_history(self, limit: int = 20) -> List[Dict]:
        """Get history of model training metrics."""
        query = f"""
            SELECT * FROM {MODEL_METRICS_TABLE}
            ORDER BY trained_at DESC
            LIMIT {limit}
        """
        try:
            with self.lake.get_connection(read_only=True) as conn:
                df = conn.execute(query).fetchdf()
            return df.to_dict('records')
        except:
            return []


def retrain_with_feedback(
    min_samples: int = 50,
    test_size: float = 0.2
) -> Dict:
    """
    Retrain the confidence scoring model using labeled feedback.

    This is the "Active Learning" step - uses human labels to improve
    the model's definition of a "quality base."

    Args:
        min_samples: Minimum labeled samples required to retrain
        test_size: Fraction of data to hold out for validation

    Returns:
        Dict with training results and metrics
    """
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score
    )
    import joblib

    store = FeedbackStore()

    # Get training data
    X, y = store.get_training_dataset()

    if len(X) < min_samples:
        logger.warning(
            f"Only {len(X)} labeled samples, need {min_samples} to retrain"
        )
        return {
            'status': 'insufficient_data',
            'samples': len(X),
            'required': min_samples
        }

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # Train model
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42
    )

    # Fill NaN with median for training
    X_train_filled = X_train.fillna(X_train.median())
    X_test_filled = X_test.fillna(X_train.median())

    model.fit(X_train_filled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_filled)
    y_proba = model.predict_proba(X_test_filled)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'auc_roc': roc_auc_score(y_test, y_proba) if len(set(y_test)) > 1 else 0
    }

    # Feature importance
    feature_importance = dict(zip(X.columns, model.feature_importances_))

    # Save model
    model_path = "./screener/feedback_model.joblib"
    joblib.dump({
        'model': model,
        'feature_columns': list(X.columns),
        'trained_at': datetime.now().isoformat(),
        'metrics': metrics,
        'feature_importance': feature_importance
    }, model_path)

    # Record metrics
    store.record_model_metrics(
        training_samples=len(X),
        positive_samples=int(y.sum()),
        negative_samples=int(len(y) - y.sum()),
        accuracy=metrics['accuracy'],
        precision=metrics['precision'],
        recall=metrics['recall'],
        f1=metrics['f1'],
        auc_roc=metrics['auc_roc'],
        notes=f"Retrained with {len(X)} samples"
    )

    logger.info(f"Model retrained with {len(X)} samples. F1: {metrics['f1']:.3f}")

    return {
        'status': 'success',
        'samples': len(X),
        'metrics': metrics,
        'feature_importance': feature_importance,
        'model_path': model_path
    }


def adjust_confidence_with_feedback(
    symbol: str,
    base_confidence: float,
    features: Dict
) -> float:
    """
    Adjust confidence score using the feedback-trained model.

    If a feedback model exists, use it to adjust the base confidence.
    This allows the model to learn your specific trading style.

    Args:
        symbol: Stock ticker
        base_confidence: Original confidence from scanner
        features: Feature dict from scanner

    Returns:
        Adjusted confidence score (0-100)
    """
    import joblib
    import os

    model_path = "./screener/feedback_model.joblib"

    if not os.path.exists(model_path):
        return base_confidence  # No feedback model yet

    try:
        model_data = joblib.load(model_path)
        model = model_data['model']
        feature_cols = model_data['feature_columns']

        # Build feature vector
        X = pd.DataFrame([{col: features.get(col) for col in feature_cols}])
        X = X.fillna(X.median())

        # Get probability of being a valid signal
        proba = model.predict_proba(X)[0, 1]

        # Blend base confidence with model prediction
        # Weight: 60% base, 40% feedback model
        adjusted = 0.6 * base_confidence + 0.4 * (proba * 100)

        return max(0, min(100, adjusted))

    except Exception as e:
        logger.warning(f"Error applying feedback model: {e}")
        return base_confidence


# Module-level singleton
_store_instance: Optional[FeedbackStore] = None


def get_feedback_store() -> FeedbackStore:
    """Get or create singleton FeedbackStore instance."""
    global _store_instance
    if _store_instance is None:
        _store_instance = FeedbackStore()
    return _store_instance


# Convenience functions for dashboard integration
def record_signal_feedback(
    symbol: str,
    signal_date: str,
    label: str,
    notes: str = None,
    features: Dict = None
) -> bool:
    """Convenience function for recording feedback from dashboard."""
    store = get_feedback_store()

    try:
        label_enum = FeedbackLabel(label)
    except ValueError:
        label_enum = FeedbackLabel.UNLABELED

    return store.record_feedback(
        symbol=symbol,
        signal_date=signal_date,
        label=label_enum,
        notes=notes,
        features=features
    )


def get_review_queue(limit: int = 50) -> List[Dict]:
    """Get signals that need human review."""
    store = get_feedback_store()
    return store.get_signals_needing_review(limit=limit)


def get_feedback_summary() -> Dict:
    """Get summary of feedback labels for dashboard display."""
    store = get_feedback_store()
    return store.get_label_stats()


# CLI interface
if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Feedback Loop Management")
    parser.add_argument("--stats", action="store_true", help="Show label statistics")
    parser.add_argument("--review", action="store_true", help="Show signals needing review")
    parser.add_argument("--retrain", action="store_true", help="Retrain model with feedback")
    parser.add_argument("--history", action="store_true", help="Show model metrics history")

    args = parser.parse_args()

    if args.stats:
        store = FeedbackStore()
        stats = store.get_label_stats()

        print("\n=== Feedback Statistics ===")
        print(f"Total labeled: {stats['total_labeled']}")
        print(f"Positive rate: {stats['positive_rate']:.1%}")
        print("\nBy label:")
        for item in stats['by_label']:
            print(f"  {item['label']}: {item['count']} "
                  f"(avg conf: {item['avg_confidence']:.1f}, "
                  f"avg return: {item['avg_return']:.1f}%)")

    elif args.review:
        signals = get_review_queue()

        print(f"\n=== Signals Needing Review ({len(signals)}) ===")
        print(f"{'Symbol':<8} {'Date':<12} {'Conf':<8} {'Stage':<6} {'Sector':<15}")
        print("-" * 60)

        for s in signals:
            print(f"{s['symbol']:<8} {str(s['signal_date']):<12} "
                  f"{s['confidence']:<8.1f} {s['current_stage']:<6} "
                  f"{s.get('sector', 'N/A'):<15}")

    elif args.retrain:
        print("Retraining model with feedback...")
        result = retrain_with_feedback()

        if result['status'] == 'success':
            print(f"\nModel retrained successfully!")
            print(f"Samples: {result['samples']}")
            print(f"Metrics:")
            for k, v in result['metrics'].items():
                print(f"  {k}: {v:.3f}")
            print(f"\nFeature importance:")
            for k, v in sorted(result['feature_importance'].items(),
                              key=lambda x: -x[1]):
                print(f"  {k}: {v:.3f}")
        else:
            print(f"\nCould not retrain: {result['status']}")
            print(f"Have {result['samples']} samples, need {result['required']}")

    elif args.history:
        store = FeedbackStore()
        history = store.get_model_metrics_history()

        print("\n=== Model Metrics History ===")
        for h in history:
            print(f"\n{h['trained_at']}")
            print(f"  Samples: {h['training_samples']} "
                  f"(+{h['positive_samples']}/-{h['negative_samples']})")
            print(f"  Accuracy: {h['accuracy']:.3f}, F1: {h['f1_score']:.3f}")

    else:
        parser.print_help()
