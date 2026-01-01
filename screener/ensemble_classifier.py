"""
Ensemble Classifier - Decoupled Feature Mismatch & Rarity Handling

This module implements a proper ensemble architecture that separates:
1. Common Features (high sample count) - well-calibrated probabilities
2. Rare Features (low sample count) - Bayesian regularization
3. Rule-based signals - domain expertise

The ensemble combines these with dynamic weighting based on sample confidence.

Architecture:
┌─────────────────────────────────────────────────────────────┐
│                    STAGE 1: DETECTION                        │
│  weinstein.py - Identifies Stage 4→1 candidates             │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              STAGE 2: PARALLEL SCORING                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │ Common      │  │ Rare        │  │ Rule-based  │         │
│  │ Features    │  │ Features    │  │ Signals     │         │
│  │ Model       │  │ Model       │  │             │         │
│  └─────────────┘  └─────────────┘  └─────────────┘         │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              STAGE 3: ENSEMBLE DECISION                      │
│  Weighted combination based on sample confidence            │
└─────────────────────────────────────────────────────────────┘
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
import pickle
import os

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss

logger = logging.getLogger(__name__)


# =============================================================================
# Feature Definitions - Explicitly separated by sample availability
# =============================================================================

# Common features: Well-represented in training data (>100 samples per bucket)
COMMON_FEATURES = [
    'base_quality',           # Always available, continuous
    'decline_pct',            # Always available, continuous
    'box_height_pct',         # Always available, continuous
    'wma_slope',              # Always available, continuous
    'volume_ratio',           # Always available, continuous
    'rsi_14',                 # Always available, continuous
]

# Rare features: Sparse in training data, need regularization
RARE_FEATURES = [
    'volatility_contracting', # Boolean, ~30% are True
    'volume_drying',          # Boolean, ~25% are True
    'higher_lows',            # Count, most are 0-1
    'support_tests',          # Count, varies widely
    'sector_momentum',        # Often missing/zero
    'up_down_volume_ratio',   # Can be extreme outliers
]

# Context features: Market regime dependent
CONTEXT_FEATURES = [
    'rs_score',               # Relative strength vs benchmark
    'decline_duration_weeks', # Time in decline
    'price_vs_wma_pct',       # Distance from WMA
]

# All features for the full model
ALL_FEATURES = COMMON_FEATURES + RARE_FEATURES + CONTEXT_FEATURES


class ConfidenceLevel(Enum):
    """Confidence level based on sample support."""
    HIGH = "high"         # >50 similar samples in training
    MEDIUM = "medium"     # 20-50 similar samples
    LOW = "low"           # <20 similar samples
    UNKNOWN = "unknown"   # Can't determine


@dataclass
class EnsemblePrediction:
    """Prediction result from ensemble classifier."""
    symbol: str

    # Final ensemble prediction
    prediction: str           # 'BREAKOUT' or 'FALSE_ALERT'
    probability: float        # 0-1 probability of breakout
    confidence: ConfidenceLevel

    # Component scores
    common_model_prob: float  # Probability from common features model
    rare_model_prob: float    # Probability from rare features model
    rule_based_score: float   # Score from rule-based system

    # Weights used
    common_weight: float
    rare_weight: float
    rule_weight: float

    # Sample support
    similar_samples: int      # How many training samples were similar

    # Risk factors
    risk_factors: Dict = field(default_factory=dict)

    # Calibration info
    is_calibrated: bool = False

    def to_dict(self) -> dict:
        return {
            'symbol': self.symbol,
            'prediction': self.prediction,
            'probability': round(self.probability, 3),
            'confidence': self.confidence.value,
            'common_model_prob': round(self.common_model_prob, 3),
            'rare_model_prob': round(self.rare_model_prob, 3),
            'rule_based_score': round(self.rule_based_score, 3),
            'common_weight': round(self.common_weight, 3),
            'rare_weight': round(self.rare_weight, 3),
            'rule_weight': round(self.rule_weight, 3),
            'similar_samples': self.similar_samples,
            'risk_factors': self.risk_factors,
        }


# =============================================================================
# Common Features Model - Well-calibrated, high sample count
# =============================================================================

class CommonFeaturesModel:
    """
    Model trained on common features with high sample support.

    Uses probability calibration to ensure well-calibrated outputs.
    """

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_calibrated = False
        self.feature_columns = COMMON_FEATURES
        self.sample_stats = {}  # Track feature distributions

    def train(self, df: pd.DataFrame, calibrate: bool = True) -> Dict:
        """
        Train on common features with optional calibration.

        Args:
            df: Training data with features and 'is_breakout' label
            calibrate: If True, use Platt scaling for calibration
        """
        X = df[self.feature_columns].fillna(0)
        y = df['is_breakout']

        # Store feature statistics for sample similarity calculation
        for col in self.feature_columns:
            self.sample_stats[col] = {
                'mean': X[col].mean(),
                'std': X[col].std(),
                'min': X[col].min(),
                'max': X[col].max(),
            }

        # Time-series split (no shuffle!)
        if 'pattern_date' in df.columns:
            sort_idx = pd.to_datetime(df['pattern_date']).argsort()
            X = X.iloc[sort_idx].reset_index(drop=True)
            y = y.iloc[sort_idx].reset_index(drop=True)

        split_idx = int(len(X) * 0.8)
        X_train, X_cal = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_cal = y.iloc[:split_idx], y.iloc[split_idx:]

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_cal_scaled = self.scaler.transform(X_cal)

        # Train base model
        base_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,          # Shallower for common features
            min_samples_leaf=10,  # More conservative
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )

        if calibrate and len(X_cal) >= 50:
            # Train and calibrate
            base_model.fit(X_train_scaled, y_train)
            self.model = CalibratedClassifierCV(
                base_model,
                method='sigmoid',  # Platt scaling
                cv='prefit'
            )
            self.model.fit(X_cal_scaled, y_cal)
            self.is_calibrated = True

            # Calculate Brier score (lower = better calibration)
            y_prob = self.model.predict_proba(X_cal_scaled)[:, 1]
            brier = brier_score_loss(y_cal, y_prob)
            logger.info(f"CommonFeaturesModel Brier score: {brier:.4f}")
        else:
            # No calibration
            base_model.fit(X_train_scaled, y_train)
            self.model = base_model
            self.is_calibrated = False

        # Calculate metrics
        X_test_scaled = self.scaler.transform(X_cal)
        y_pred = self.model.predict(X_test_scaled)
        accuracy = (y_pred == y_cal).mean()

        return {
            'accuracy': accuracy,
            'is_calibrated': self.is_calibrated,
            'n_train': len(X_train),
            'n_cal': len(X_cal),
        }

    def predict_proba(self, features: Dict) -> Tuple[float, int]:
        """
        Predict probability and return sample support estimate.

        Returns:
            Tuple of (probability, similar_sample_count)
        """
        if self.model is None:
            return 0.5, 0

        X = pd.DataFrame([features])[self.feature_columns].fillna(0)
        X_scaled = self.scaler.transform(X)

        prob = self.model.predict_proba(X_scaled)[0][1]

        # Estimate similar samples based on feature proximity
        similar_samples = self._estimate_sample_support(features)

        return prob, similar_samples

    def _estimate_sample_support(self, features: Dict) -> int:
        """
        Estimate how many training samples were similar to this input.

        Uses Mahalanobis-like distance to feature means.
        """
        if not self.sample_stats:
            return 50  # Default

        # Calculate how "typical" this sample is
        z_scores = []
        for col in self.feature_columns:
            if col in features and col in self.sample_stats:
                stats = self.sample_stats[col]
                if stats['std'] > 0:
                    z = abs(features[col] - stats['mean']) / stats['std']
                    z_scores.append(z)

        if not z_scores:
            return 50

        avg_z = np.mean(z_scores)

        # Map z-score to sample support estimate
        # z < 1: very typical -> ~100 similar samples
        # z > 2: unusual -> ~10 similar samples
        if avg_z < 0.5:
            return 100
        elif avg_z < 1.0:
            return 75
        elif avg_z < 1.5:
            return 50
        elif avg_z < 2.0:
            return 25
        else:
            return 10


# =============================================================================
# Rare Features Model - Bayesian regularization for sparse data
# =============================================================================

class RareFeaturesModel:
    """
    Model for rare features with Bayesian regularization.

    Uses informative priors to handle sparse feature combinations.
    Falls back to base rate when sample support is low.
    """

    def __init__(self, prior_strength: float = 0.3):
        """
        Args:
            prior_strength: How much to weight the prior (0-1)
                           Higher = more regularization toward base rate
        """
        self.model = None
        self.scaler = StandardScaler()
        self.prior_strength = prior_strength
        self.base_rate = 0.5  # Prior probability (updated during training)
        self.feature_columns = RARE_FEATURES
        self.feature_counts = {}  # Track feature occurrence counts

    def train(self, df: pd.DataFrame) -> Dict:
        """Train with Bayesian regularization."""
        X = df[self.feature_columns].fillna(0)
        y = df['is_breakout']

        # Calculate base rate (prior)
        self.base_rate = y.mean()

        # Track feature counts for uncertainty estimation
        for col in self.feature_columns:
            if X[col].dtype == bool or X[col].nunique() <= 2:
                self.feature_counts[col] = {
                    'true_count': (X[col] > 0).sum(),
                    'false_count': (X[col] <= 0).sum(),
                }
            else:
                # For continuous, track non-zero
                self.feature_counts[col] = {
                    'nonzero_count': (X[col] != 0).sum(),
                    'zero_count': (X[col] == 0).sum(),
                }

        # Time-series split
        if 'pattern_date' in df.columns:
            sort_idx = pd.to_datetime(df['pattern_date']).argsort()
            X = X.iloc[sort_idx].reset_index(drop=True)
            y = y.iloc[sort_idx].reset_index(drop=True)

        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Use GradientBoosting with regularization
        self.model = GradientBoostingClassifier(
            n_estimators=50,       # Fewer trees
            max_depth=3,           # Very shallow
            min_samples_leaf=20,   # Conservative
            subsample=0.8,         # Bagging for variance reduction
            random_state=42
        )
        self.model.fit(X_train_scaled, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = (y_pred == y_test).mean()

        return {
            'accuracy': accuracy,
            'base_rate': self.base_rate,
            'n_train': len(X_train),
        }

    def predict_proba(self, features: Dict) -> Tuple[float, float]:
        """
        Predict with Bayesian regularization toward base rate.

        Returns:
            Tuple of (regularized_probability, confidence_weight)
        """
        if self.model is None:
            return self.base_rate, 0.0

        X = pd.DataFrame([features])[self.feature_columns].fillna(0)
        X_scaled = self.scaler.transform(X)

        # Raw model prediction
        raw_prob = self.model.predict_proba(X_scaled)[0][1]

        # Calculate confidence based on feature support
        confidence = self._calculate_feature_confidence(features)

        # Bayesian regularization: blend with prior based on confidence
        # Low confidence -> weight prior more
        # High confidence -> weight model more
        effective_prior_weight = self.prior_strength * (1 - confidence)

        regularized_prob = (
            raw_prob * (1 - effective_prior_weight) +
            self.base_rate * effective_prior_weight
        )

        return regularized_prob, confidence

    def _calculate_feature_confidence(self, features: Dict) -> float:
        """
        Calculate confidence based on how well-supported the features are.

        Features that are rare in training data get lower confidence.
        """
        if not self.feature_counts:
            return 0.5

        confidences = []

        for col in self.feature_columns:
            if col not in features or col not in self.feature_counts:
                continue

            val = features[col]
            counts = self.feature_counts[col]

            if 'true_count' in counts:
                # Boolean feature
                if val > 0:
                    support = counts['true_count']
                else:
                    support = counts['false_count']
            else:
                # Continuous feature
                if val != 0:
                    support = counts['nonzero_count']
                else:
                    support = counts['zero_count']

            # Map support to confidence (0-1)
            # <10 samples: low confidence
            # >100 samples: high confidence
            conf = min(1.0, support / 100)
            confidences.append(conf)

        return np.mean(confidences) if confidences else 0.5


# =============================================================================
# Rule-Based Scorer - Domain expertise codified
# =============================================================================

class RuleBasedScorer:
    """
    Rule-based scoring using domain expertise.

    These rules are based on Weinstein's methodology and backtested patterns.
    They serve as a stable baseline when ML models are uncertain.
    """

    # Backtested rule weights (from edge_optimizer analysis)
    RULES = {
        'base_quality_elite': {
            'condition': lambda f: f.get('base_quality', 0) >= 70,
            'score': 0.90,
            'weight': 3.0,
        },
        'base_quality_good': {
            'condition': lambda f: 60 <= f.get('base_quality', 0) < 70,
            'score': 0.76,
            'weight': 2.0,
        },
        'tight_base': {
            'condition': lambda f: 0 < f.get('box_height_pct', 100) <= 15,
            'score': 0.87,
            'weight': 2.5,
        },
        'moderate_base': {
            'condition': lambda f: 15 < f.get('box_height_pct', 100) <= 25,
            'score': 0.78,
            'weight': 1.5,
        },
        'sweet_spot_decline': {
            'condition': lambda f: -70 <= f.get('decline_pct', 0) < -50,
            'score': 0.85,
            'weight': 2.0,
        },
        'volatility_contracting': {
            'condition': lambda f: f.get('volatility_contracting', False),
            'score': 0.80,
            'weight': 1.5,
        },
        'volume_drying': {
            'condition': lambda f: f.get('volume_drying', False),
            'score': 0.78,
            'weight': 1.5,
        },
        'wma_flattening': {
            'condition': lambda f: abs(f.get('wma_slope', 1)) < 0.003,
            'score': 0.75,
            'weight': 1.0,
        },
        'higher_lows_present': {
            'condition': lambda f: f.get('higher_lows', 0) >= 2,
            'score': 0.82,
            'weight': 1.5,
        },
        'strong_rs': {
            'condition': lambda f: f.get('rs_score', 50) >= 60,
            'score': 0.78,
            'weight': 1.0,
        },
    }

    # Negative rules (reduce probability)
    NEGATIVE_RULES = {
        'loose_base': {
            'condition': lambda f: f.get('box_height_pct', 0) > 40,
            'penalty': 0.15,
            'weight': 2.0,
        },
        'shallow_decline': {
            'condition': lambda f: f.get('decline_pct', -100) > -25,
            'penalty': 0.10,
            'weight': 1.5,
        },
        'still_declining': {
            'condition': lambda f: f.get('wma_slope', 0) < -0.008,
            'penalty': 0.20,
            'weight': 2.5,
        },
        'weak_rs': {
            'condition': lambda f: f.get('rs_score', 50) < 35,
            'penalty': 0.10,
            'weight': 1.0,
        },
    }

    def score(self, features: Dict) -> Tuple[float, Dict]:
        """
        Calculate rule-based score.

        Returns:
            Tuple of (score 0-1, triggered_rules dict)
        """
        scores = []
        weights = []
        triggered = {}

        # Apply positive rules
        for rule_name, rule in self.RULES.items():
            if rule['condition'](features):
                scores.append(rule['score'])
                weights.append(rule['weight'])
                triggered[rule_name] = rule['score']

        # Calculate base score
        if scores:
            base_score = np.average(scores, weights=weights)
        else:
            base_score = 0.75  # Default baseline

        # Apply negative rules as penalties
        total_penalty = 0
        for rule_name, rule in self.NEGATIVE_RULES.items():
            if rule['condition'](features):
                total_penalty += rule['penalty'] * rule['weight']
                triggered[f"neg_{rule_name}"] = -rule['penalty']

        # Apply penalties (capped)
        final_score = max(0.3, base_score - total_penalty / 5)

        return final_score, triggered


# =============================================================================
# Ensemble Classifier - Combines all models
# =============================================================================

class EnsembleClassifier:
    """
    Main ensemble classifier that combines:
    1. Common Features Model (well-calibrated)
    2. Rare Features Model (Bayesian regularization)
    3. Rule-based Scorer (domain expertise)

    Weights are dynamically adjusted based on sample support and confidence.
    """

    def __init__(self):
        self.common_model = CommonFeaturesModel()
        self.rare_model = RareFeaturesModel(prior_strength=0.3)
        self.rule_scorer = RuleBasedScorer()

        # Default weights (adjusted dynamically)
        self.base_weights = {
            'common': 0.45,  # Most weight to well-calibrated model
            'rare': 0.25,    # Less weight to sparse features
            'rules': 0.30,   # Stable baseline
        }

        self.is_trained = False
        self.training_stats = {}

    def train(self, df: pd.DataFrame) -> Dict:
        """
        Train all component models.

        Args:
            df: Training data with features and 'is_breakout' label
        """
        logger.info("Training EnsembleClassifier...")

        # Train common features model
        logger.info("Training CommonFeaturesModel...")
        common_stats = self.common_model.train(df, calibrate=True)

        # Train rare features model
        logger.info("Training RareFeaturesModel...")
        rare_stats = self.rare_model.train(df)

        self.is_trained = True

        self.training_stats = {
            'common_model': common_stats,
            'rare_model': rare_stats,
            'n_samples': len(df),
            'breakout_rate': df['is_breakout'].mean(),
        }

        logger.info(f"Training complete. Stats: {self.training_stats}")

        return self.training_stats

    def predict(self, symbol: str, features: Dict) -> EnsemblePrediction:
        """
        Make ensemble prediction for a single pattern.

        Args:
            symbol: Stock ticker
            features: Dict with all feature values

        Returns:
            EnsemblePrediction with full analysis
        """
        # Get predictions from each model
        common_prob, similar_samples = self.common_model.predict_proba(features)
        rare_prob, rare_confidence = self.rare_model.predict_proba(features)
        rule_score, triggered_rules = self.rule_scorer.score(features)

        # Calculate dynamic weights based on confidence
        weights = self._calculate_dynamic_weights(
            similar_samples, rare_confidence, features
        )

        # Ensemble combination
        final_prob = (
            weights['common'] * common_prob +
            weights['rare'] * rare_prob +
            weights['rules'] * rule_score
        )

        # Determine confidence level
        confidence = self._determine_confidence(similar_samples, rare_confidence)

        # Identify risk factors
        risk_factors = self._identify_risks(features, triggered_rules)

        # Final prediction
        prediction = 'BREAKOUT' if final_prob >= 0.5 else 'FALSE_ALERT'

        return EnsemblePrediction(
            symbol=symbol,
            prediction=prediction,
            probability=final_prob,
            confidence=confidence,
            common_model_prob=common_prob,
            rare_model_prob=rare_prob,
            rule_based_score=rule_score,
            common_weight=weights['common'],
            rare_weight=weights['rare'],
            rule_weight=weights['rules'],
            similar_samples=similar_samples,
            risk_factors=risk_factors,
            is_calibrated=self.common_model.is_calibrated,
        )

    def _calculate_dynamic_weights(
        self,
        similar_samples: int,
        rare_confidence: float,
        features: Dict
    ) -> Dict[str, float]:
        """
        Calculate dynamic weights based on sample support.

        When sample support is low:
        - Reduce weight on ML models
        - Increase weight on rules (stable baseline)
        """
        weights = self.base_weights.copy()

        # Adjust common model weight based on sample support
        if similar_samples < 20:
            # Low support: reduce common model weight
            reduction = 0.15
            weights['common'] -= reduction
            weights['rules'] += reduction
        elif similar_samples > 75:
            # High support: increase common model weight
            boost = 0.10
            weights['common'] += boost
            weights['rare'] -= boost

        # Adjust rare model weight based on confidence
        if rare_confidence < 0.3:
            # Low confidence: reduce rare model weight
            reduction = 0.10
            weights['rare'] -= reduction
            weights['rules'] += reduction

        # Normalize weights
        total = sum(weights.values())
        return {k: v/total for k, v in weights.items()}

    def _determine_confidence(
        self,
        similar_samples: int,
        rare_confidence: float
    ) -> ConfidenceLevel:
        """Determine overall confidence level."""
        if similar_samples >= 50 and rare_confidence >= 0.5:
            return ConfidenceLevel.HIGH
        elif similar_samples >= 20 or rare_confidence >= 0.3:
            return ConfidenceLevel.MEDIUM
        elif similar_samples >= 10:
            return ConfidenceLevel.LOW
        else:
            return ConfidenceLevel.UNKNOWN

    def _identify_risks(self, features: Dict, triggered_rules: Dict) -> Dict:
        """Identify risk factors based on features and rules."""
        risks = {}

        # Check for negative rules that triggered
        for rule, value in triggered_rules.items():
            if rule.startswith('neg_') and value < 0:
                risks[rule.replace('neg_', '')] = f"Penalty: {value:.0%}"

        # Additional feature-based risks
        if features.get('box_height_pct', 0) > 35:
            risks['wide_base'] = f"Box height {features['box_height_pct']:.0f}% > 35%"

        if features.get('wma_slope', 0) < -0.005:
            risks['still_declining'] = f"WMA slope {features['wma_slope']:.4f} negative"

        if features.get('volume_ratio', 1) > 2.0:
            risks['high_volume'] = f"Volume ratio {features['volume_ratio']:.1f}x (distribution?)"

        if features.get('higher_lows', 0) == 0:
            risks['no_higher_lows'] = "No higher lows in base"

        return risks

    def predict_batch(self, symbols: List[str], features_list: List[Dict]) -> List[EnsemblePrediction]:
        """Predict for multiple patterns."""
        return [
            self.predict(sym, feat)
            for sym, feat in zip(symbols, features_list)
        ]

    def save(self, path: str = 'screener/ensemble_classifier.pkl'):
        """Save trained ensemble to disk."""
        if not self.is_trained:
            raise ValueError("Ensemble not trained. Call train() first.")

        data = {
            'common_model': {
                'model': self.common_model.model,
                'scaler': self.common_model.scaler,
                'sample_stats': self.common_model.sample_stats,
                'is_calibrated': self.common_model.is_calibrated,
            },
            'rare_model': {
                'model': self.rare_model.model,
                'scaler': self.rare_model.scaler,
                'base_rate': self.rare_model.base_rate,
                'feature_counts': self.rare_model.feature_counts,
            },
            'base_weights': self.base_weights,
            'training_stats': self.training_stats,
        }

        with open(path, 'wb') as f:
            pickle.dump(data, f)

        logger.info(f"EnsembleClassifier saved to {path}")

    def load(self, path: str = 'screener/ensemble_classifier.pkl'):
        """Load trained ensemble from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")

        with open(path, 'rb') as f:
            data = pickle.load(f)

        # Restore common model
        self.common_model.model = data['common_model']['model']
        self.common_model.scaler = data['common_model']['scaler']
        self.common_model.sample_stats = data['common_model']['sample_stats']
        self.common_model.is_calibrated = data['common_model']['is_calibrated']

        # Restore rare model
        self.rare_model.model = data['rare_model']['model']
        self.rare_model.scaler = data['rare_model']['scaler']
        self.rare_model.base_rate = data['rare_model']['base_rate']
        self.rare_model.feature_counts = data['rare_model']['feature_counts']

        # Restore weights and stats
        self.base_weights = data['base_weights']
        self.training_stats = data['training_stats']
        self.is_trained = True

        logger.info(f"EnsembleClassifier loaded from {path}")
        logger.info(f"Training stats: {self.training_stats}")


# =============================================================================
# Utility functions
# =============================================================================

def build_feature_dict(screen_result, edge_score=None) -> Dict:
    """
    Build feature dictionary from ScreenResult and/or EdgeScore.

    Combines all available features into the format expected by EnsembleClassifier.
    """
    features = {}

    # From ScreenResult
    if screen_result:
        features.update({
            'base_quality': getattr(screen_result, 'base_quality', 50),
            'decline_pct': getattr(screen_result, 'decline_pct', -50),
            'box_height_pct': getattr(screen_result, 'box_height_pct', 25),
            'wma_slope': getattr(screen_result, 'wma_slope', 0),
            'volatility_contracting': getattr(screen_result, 'volatility_contracting', False),
            'volume_drying': getattr(screen_result, 'volume_drying', False),
            'rs_score': getattr(screen_result, 'rs_score', 50),
            'decline_duration_weeks': getattr(screen_result, 'decline_duration_weeks', 26),
            'support_level': getattr(screen_result, 'support_level', 0),
            'resistance_level': getattr(screen_result, 'resistance_level', 0),
        })

    # From EdgeScore (additional features)
    if edge_score:
        features.update({
            'volume_ratio': getattr(edge_score, 'volume_ratio', 1.0),
            'higher_lows': getattr(edge_score, 'higher_lows', 0),
            'support_tests': getattr(edge_score, 'support_tests', 0),
            'breakout_proximity': getattr(edge_score, 'breakout_proximity', 50),
        })

    # Default values for missing features
    defaults = {
        'volume_ratio': 1.0,
        'up_down_volume_ratio': 1.0,
        'volume_trend': 0,
        'higher_lows': 0,
        'support_tests': 0,
        'sector_momentum': 0,
        'price_vs_wma_pct': 0,
        'rsi_14': 50,
        'roc_5': 0,
        'roc_10': 0,
    }

    for key, default in defaults.items():
        if key not in features:
            features[key] = default

    return features


def compare_predictions(
    ensemble_pred: EnsemblePrediction,
    old_classifier_pred: Tuple[str, float]
) -> Dict:
    """
    Compare ensemble prediction with old classifier for debugging.
    """
    old_pred, old_prob = old_classifier_pred

    return {
        'ensemble_prediction': ensemble_pred.prediction,
        'ensemble_probability': ensemble_pred.probability,
        'ensemble_confidence': ensemble_pred.confidence.value,
        'old_prediction': old_pred,
        'old_probability': old_prob,
        'agreement': ensemble_pred.prediction == old_pred,
        'prob_difference': abs(ensemble_pred.probability - old_prob),
    }
