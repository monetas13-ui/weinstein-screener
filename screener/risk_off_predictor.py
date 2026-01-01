"""
Risk-Off Predictor for Market Tide

LightGBM-based model to predict Risk-Off conditions before they occur:
- Uses breadth, trend, and momentum indicators
- Outputs 5-day forward probability of Risk-Off
- Trained with PurgedTimeSeriesSplit to avoid look-ahead bias
"""

import logging
import os
import pickle
from datetime import date, timedelta
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Any
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RiskOffPrediction:
    """Prediction result from Risk-Off model."""
    probability: float  # 0-1 probability of Risk-Off in next 5 days
    confidence: str     # 'low', 'medium', 'high'
    contributing_factors: List[str]
    prediction_date: date
    model_version: str
    
    @property
    def is_risk_off_likely(self) -> bool:
        return self.probability >= 0.6


class RiskOffPredictor:
    """
    Predicts Risk-Off market conditions 5 days forward.
    
    Features used:
    - Net New Highs (NNH) streak
    - SPY vs 200 MA
    - SPY vs 50 MA
    - VIX level
    - % stocks above 200d MA
    - Market breadth momentum (rate of change)
    - SPY 30-week slope
    - VIX term structure (if available)
    """
    
    MODEL_VERSION = "1.0.0"
    PREDICTION_HORIZON = 5  # Days forward
    DEFAULT_MODEL_PATH = "models/risk_off_predictor.pkl"
    
    def __init__(self, model_path: str = None):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to saved model (optional)
        """
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self.model = None
        self.feature_names = [
            'nnh_streak',
            'spy_vs_200ma_pct',
            'spy_vs_50ma_pct',
            'vix_level',
            'vix_vs_20ma',
            'pct_above_200ma',
            'pct_above_200ma_5d_roc',
            'spy_30w_slope',
            'spy_5d_return',
            'spy_20d_return',
            'spy_volatility_20d'
        ]
        
        # Try to load existing model
        self._load_model()
    
    def _load_model(self):
        """Load model from disk if exists."""
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'rb') as f:
                    saved = pickle.load(f)
                    self.model = saved['model']
                    self.feature_names = saved.get('feature_names', self.feature_names)
                logger.info(f"Loaded Risk-Off predictor from {self.model_path}")
            except Exception as e:
                logger.warning(f"Failed to load model: {e}")
                self.model = None
    
    def _save_model(self):
        """Save model to disk."""
        if self.model is None:
            return
        
        os.makedirs(os.path.dirname(self.model_path) or '.', exist_ok=True)
        
        with open(self.model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_names': self.feature_names,
                'version': self.MODEL_VERSION
            }, f)
        logger.info(f"Saved Risk-Off predictor to {self.model_path}")
    
    def prepare_features(
        self,
        spy_df: pd.DataFrame,
        nnh_streak: int = 0,
        vix: Optional[float] = None,
        pct_above_200ma: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Prepare feature dict for prediction.
        
        Args:
            spy_df: SPY OHLCV DataFrame
            nnh_streak: Current NNH negative streak
            vix: Current VIX level
            pct_above_200ma: % stocks above 200d MA
            
        Returns:
            Dict of feature name -> value
        """
        features = {}
        
        if spy_df is None or len(spy_df) < 200:
            logger.warning("Insufficient SPY data for features")
            return {name: 0.0 for name in self.feature_names}
        
        close = spy_df['Close'] if 'Close' in spy_df.columns else spy_df['close']
        
        # NNH streak
        features['nnh_streak'] = float(nnh_streak)
        
        # SPY vs MAs
        ma_200 = close.rolling(200).mean().iloc[-1]
        ma_50 = close.rolling(50).mean().iloc[-1]
        current = close.iloc[-1]
        
        features['spy_vs_200ma_pct'] = ((current - ma_200) / ma_200 * 100) if ma_200 > 0 else 0.0
        features['spy_vs_50ma_pct'] = ((current - ma_50) / ma_50 * 100) if ma_50 > 0 else 0.0
        
        # VIX features
        features['vix_level'] = vix if vix is not None else 20.0
        vix_ma_20 = 20.0  # Assume if not provided
        features['vix_vs_20ma'] = (vix - vix_ma_20) if vix is not None else 0.0
        
        # Breadth
        features['pct_above_200ma'] = pct_above_200ma if pct_above_200ma is not None else 50.0
        features['pct_above_200ma_5d_roc'] = 0.0  # Would need historical breadth data
        
        # SPY slope (30-week)
        try:
            weekly = close.resample('W').last().dropna()
            if len(weekly) >= 35:
                weights = np.arange(1, 31)
                wma = weekly.rolling(30).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)
                if len(wma.dropna()) >= 5:
                    features['spy_30w_slope'] = ((wma.iloc[-1] - wma.iloc[-5]) / wma.iloc[-5] * 100)
                else:
                    features['spy_30w_slope'] = 0.0
            else:
                features['spy_30w_slope'] = 0.0
        except Exception:
            features['spy_30w_slope'] = 0.0
        
        # SPY returns
        features['spy_5d_return'] = ((current / close.iloc[-6]) - 1) * 100 if len(close) > 6 else 0.0
        features['spy_20d_return'] = ((current / close.iloc[-21]) - 1) * 100 if len(close) > 21 else 0.0
        
        # SPY volatility
        features['spy_volatility_20d'] = close.pct_change().tail(20).std() * np.sqrt(252) * 100
        
        return features
    
    def predict(
        self,
        spy_df: pd.DataFrame,
        nnh_streak: int = 0,
        vix: Optional[float] = None,
        pct_above_200ma: Optional[float] = None
    ) -> RiskOffPrediction:
        """
        Predict Risk-Off probability for next 5 days.
        
        Args:
            spy_df: SPY OHLCV DataFrame
            nnh_streak: Current NNH negative streak
            vix: Current VIX level
            pct_above_200ma: % stocks above 200d MA
            
        Returns:
            RiskOffPrediction
        """
        features = self.prepare_features(spy_df, nnh_streak, vix, pct_above_200ma)
        
        if self.model is None:
            # Fallback: rule-based prediction
            return self._rule_based_predict(features)
        
        # ML prediction
        try:
            X = pd.DataFrame([features])[self.feature_names]
            proba = self.model.predict_proba(X)[0, 1]
            
            # Get feature importance for explanation
            contributing = self._get_contributing_factors(features)
            
            return RiskOffPrediction(
                probability=proba,
                confidence=self._get_confidence(proba),
                contributing_factors=contributing,
                prediction_date=date.today(),
                model_version=self.MODEL_VERSION
            )
        except Exception as e:
            logger.warning(f"ML prediction failed, using rules: {e}")
            return self._rule_based_predict(features)
    
    def _rule_based_predict(self, features: Dict[str, float]) -> RiskOffPrediction:
        """Fallback rule-based prediction when model unavailable."""
        risk_score = 0.0
        factors = []
        
        # NNH streak
        if features.get('nnh_streak', 0) >= 5:
            risk_score += 0.25
            factors.append("NNH negative 5+ days")
        elif features.get('nnh_streak', 0) >= 3:
            risk_score += 0.15
            factors.append("NNH negative 3+ days")
        
        # SPY below 200 MA
        spy_200 = features.get('spy_vs_200ma_pct', 0)
        if spy_200 < -5:
            risk_score += 0.25
            factors.append(f"SPY {spy_200:.1f}% below 200 MA")
        elif spy_200 < 0:
            risk_score += 0.15
            factors.append(f"SPY below 200 MA")
        
        # SPY below 50 MA
        spy_50 = features.get('spy_vs_50ma_pct', 0)
        if spy_50 < -3:
            risk_score += 0.15
            factors.append(f"SPY below 50 MA")
        
        # VIX elevated
        vix = features.get('vix_level', 20)
        if vix >= 30:
            risk_score += 0.20
            factors.append(f"VIX at {vix:.0f}")
        elif vix >= 25:
            risk_score += 0.10
            factors.append(f"VIX elevated ({vix:.0f})")
        
        # Poor recent returns
        ret_20 = features.get('spy_20d_return', 0)
        if ret_20 < -5:
            risk_score += 0.15
            factors.append(f"SPY 20d return: {ret_20:.1f}%")
        
        probability = min(0.95, max(0.05, risk_score))
        
        return RiskOffPrediction(
            probability=probability,
            confidence=self._get_confidence(probability),
            contributing_factors=factors if factors else ["No major risk factors"],
            prediction_date=date.today(),
            model_version=f"{self.MODEL_VERSION}-rules"
        )
    
    def _get_contributing_factors(self, features: Dict[str, float]) -> List[str]:
        """Get top contributing factors from features."""
        factors = []
        
        if features.get('nnh_streak', 0) >= 3:
            factors.append(f"NNH streak: {features['nnh_streak']:.0f} days")
        
        if features.get('spy_vs_200ma_pct', 0) < 0:
            factors.append(f"SPY {features['spy_vs_200ma_pct']:.1f}% vs 200 MA")
        
        if features.get('vix_level', 20) > 25:
            factors.append(f"VIX: {features['vix_level']:.0f}")
        
        if features.get('spy_20d_return', 0) < -3:
            factors.append(f"SPY 20d: {features['spy_20d_return']:.1f}%")
        
        return factors[:4] if factors else ["No major risk factors"]
    
    def _get_confidence(self, probability: float) -> str:
        """Convert probability to confidence level."""
        if probability < 0.25 or probability > 0.75:
            return "high"
        elif probability < 0.35 or probability > 0.65:
            return "medium"
        else:
            return "low"
    
    def train(
        self,
        training_data: pd.DataFrame,
        target_col: str = 'risk_off_5d',
        save: bool = True
    ) -> Dict[str, Any]:
        """
        Train the Risk-Off prediction model.
        
        Args:
            training_data: DataFrame with features and target
            target_col: Name of target column (1 = Risk-Off, 0 = Not)
            save: Whether to save model after training
            
        Returns:
            Dict with training metrics
        """
        try:
            import lightgbm as lgb
        except ImportError:
            logger.error("LightGBM not installed. Run: pip install lightgbm")
            return {'error': 'LightGBM not installed'}
        
        from screener.ml_validation import PurgedTimeSeriesSplit
        from sklearn.metrics import accuracy_score, roc_auc_score
        
        # Prepare data
        X = training_data[self.feature_names].copy()
        y = training_data[target_col].values
        
        # Cross-validation with purging
        cv = PurgedTimeSeriesSplit(n_splits=5, purge_gap=10)
        
        scores = []
        aucs = []
        
        for train_idx, test_idx in cv.split(X.values, y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Create LightGBM datasets
            train_data = lgb.Dataset(X_train, label=y_train)
            
            # Parameters
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1
            }
            
            # Train
            model = lgb.train(
                params,
                train_data,
                num_boost_round=100,
                valid_sets=[train_data]
            )
            
            # Evaluate
            y_pred = model.predict(X_test)
            y_pred_binary = (y_pred >= 0.5).astype(int)
            
            acc = accuracy_score(y_test, y_pred_binary)
            auc = roc_auc_score(y_test, y_pred)
            
            scores.append(acc)
            aucs.append(auc)
        
        # Train final model on all data
        train_data = lgb.Dataset(X, label=y)
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=100
        )
        
        if save:
            self._save_model()
        
        return {
            'cv_accuracy_mean': np.mean(scores),
            'cv_accuracy_std': np.std(scores),
            'cv_auc_mean': np.mean(aucs),
            'cv_auc_std': np.std(aucs),
            'n_folds': len(scores),
            'feature_importance': dict(zip(
                self.feature_names,
                self.model.feature_importance().tolist()
            ))
        }


def enhance_market_tide_with_prediction(
    market_tide_status,
    spy_df: pd.DataFrame,
    nnh_streak: int = 0,
    vix: Optional[float] = None
):
    """
    Enhance MarketTideStatus with predictive Risk-Off signal.
    
    Args:
        market_tide_status: Existing MarketTideStatus
        spy_df: SPY OHLCV DataFrame
        nnh_streak: Current NNH streak
        vix: Current VIX level
        
    Returns:
        Enhanced status with prediction
    """
    predictor = RiskOffPredictor()
    prediction = predictor.predict(spy_df, nnh_streak, vix)
    
    # Add prediction to status
    market_tide_status.risk_off_prediction = prediction
    market_tide_status.predicted_risk_off_probability = prediction.probability
    
    # Adjust confidence penalty if high Risk-Off probability predicted
    if prediction.is_risk_off_likely:
        additional_penalty = (prediction.probability - 0.5) * 0.3
        market_tide_status.confidence_penalty = min(
            1.0,
            market_tide_status.confidence_penalty + additional_penalty
        )
        market_tide_status.risk_factors.append(
            f"Predicted Risk-Off: {prediction.probability:.0%}"
        )
    
    return market_tide_status
