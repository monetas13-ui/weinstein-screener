"""
ML Accuracy Comparison Backtest

Compares classifier accuracy:
1. OLD: Existing features with simple chronological split
2. NEW: Enhanced features with PurgedTimeSeriesSplit

Run: python -m screener.ml_comparison_backtest
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

logger = logging.getLogger(__name__)

# Old feature set (from PatternClassifier)
OLD_FEATURES = [
    'base_quality', 'box_height_pct', 'volatility_contracting', 'volume_drying',
    'decline_pct', 'decline_duration_weeks', 'wma_slope', 'wma_slope_change',
    'price_vs_wma_pct', 'volume_ratio', 'up_down_volume_ratio', 'volume_trend',
    'higher_lows', 'support_tests', 'resistance_distance_pct', 'rs_score',
    'sector_momentum', 'roc_5', 'roc_10', 'rsi_14'
]

# New enhanced feature set (adds 8 new features)
NEW_FEATURES = OLD_FEATURES + [
    'relative_volume_zscore',
    'proximity_52w_high',
    'dollar_volume_zscore',
    'range_contraction_5_20',
    'accumulation_distribution_slope',
    'higher_lows_count',
    'price_momentum_score',
    'market_cap_bucket'
]


def add_enhanced_features(df: pd.DataFrame, ohlcv_cache: dict = None) -> pd.DataFrame:
    """
    Add the 8 new enhanced features to existing dataset.
    
    If ohlcv_cache not provided, uses heuristics based on existing features.
    """
    df = df.copy()
    
    # Approximate new features from existing ones when raw OHLCV not available
    
    # relative_volume_zscore: approximate from volume_ratio
    df['relative_volume_zscore'] = (df['volume_ratio'] - 1) / 0.3
    
    # proximity_52w_high: approximate from decline_pct
    df['proximity_52w_high'] = df['decline_pct'].abs()
    
    # dollar_volume_zscore: combine volume_ratio and volume_trend
    df['dollar_volume_zscore'] = (df['volume_ratio'] - 1 + df['volume_trend'] / 50) / 0.5
    
    # range_contraction_5_20: approximate from box_height_pct (smaller = tighter)
    df['range_contraction_5_20'] = 1.0 - (df['box_height_pct'] - 15) / 40
    df['range_contraction_5_20'] = df['range_contraction_5_20'].clip(0.3, 1.5)
    
    # accumulation_distribution_slope: from up_down_volume_ratio
    df['accumulation_distribution_slope'] = (df['up_down_volume_ratio'] - 1) * 0.1
    
    # higher_lows_count: already exists as higher_lows
    df['higher_lows_count'] = df['higher_lows']
    
    # price_momentum_score: from ROCs
    df['price_momentum_score'] = 50 + (df['roc_5'] + df['roc_10']) * 2
    df['price_momentum_score'] = df['price_momentum_score'].clip(0, 100)
    
    # market_cap_bucket: approximate from volume_ratio
    df['market_cap_bucket'] = np.where(df['volume_ratio'] < 0.7, 1,
                                       np.where(df['volume_ratio'] < 1.3, 2, 3))
    
    return df


def run_comparison(df: pd.DataFrame) -> dict:
    """
    Run comparison between old and new feature sets.
    
    Returns dict with metrics for both approaches.
    """
    from screener.ml_validation import PurgedTimeSeriesSplit
    
    # Ensure we have pattern_date for sorting
    if 'pattern_date' not in df.columns:
        logger.warning("No pattern_date column, using index order")
        df['pattern_date'] = pd.date_range(start='2015-01-01', periods=len(df), freq='D')
    
    # Sort by date
    df = df.sort_values('pattern_date').reset_index(drop=True)
    
    # Add enhanced features
    df_enhanced = add_enhanced_features(df)
    
    y = df['is_breakout'].values
    
    results = {}
    
    # ========================================
    # BASELINE: Old features, simple split
    # ========================================
    logger.info("=" * 60)
    logger.info("BASELINE: Old features with simple chronological split")
    logger.info("=" * 60)
    
    X_old = df[OLD_FEATURES].fillna(0).values
    
    # Simple chronological split (80/20)
    split_idx = int(len(X_old) * 0.8)
    X_train_old, X_test_old = X_old[:split_idx], X_old[split_idx:]
    y_train_old, y_test_old = y[:split_idx], y[split_idx:]
    
    model_old = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model_old.fit(X_train_old, y_train_old)
    
    y_pred_old = model_old.predict(X_test_old)
    y_prob_old = model_old.predict_proba(X_test_old)[:, 1]
    
    results['old'] = {
        'accuracy': accuracy_score(y_test_old, y_pred_old),
        'f1': f1_score(y_test_old, y_pred_old),
        'roc_auc': roc_auc_score(y_test_old, y_prob_old),
        'train_size': len(X_train_old),
        'test_size': len(X_test_old),
        'method': 'simple_split'
    }
    
    logger.info(f"  Accuracy: {results['old']['accuracy']:.3f}")
    logger.info(f"  F1 Score: {results['old']['f1']:.3f}")
    logger.info(f"  ROC AUC:  {results['old']['roc_auc']:.3f}")
    
    # ========================================
    # NEW: Enhanced features with PurgedTimeSeriesSplit
    # ========================================
    logger.info("=" * 60)
    logger.info("NEW: Enhanced features with PurgedTimeSeriesSplit")
    logger.info("=" * 60)
    
    # Filter to available new features (some may be missing)
    available_new = [f for f in NEW_FEATURES if f in df_enhanced.columns]
    X_new = df_enhanced[available_new].fillna(0).values
    
    # Use PurgedTimeSeriesSplit
    cv = PurgedTimeSeriesSplit(n_splits=5, purge_gap=10)
    
    fold_scores = []
    
    for fold_num, (train_idx, test_idx) in enumerate(cv.split(X_new, y)):
        X_train_new = X_new[train_idx]
        X_test_new = X_new[test_idx]
        y_train_new = y[train_idx]
        y_test_new = y[test_idx]
        
        model_new = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        model_new.fit(X_train_new, y_train_new)
        
        y_pred_new = model_new.predict(X_test_new)
        y_prob_new = model_new.predict_proba(X_test_new)[:, 1]
        
        acc = accuracy_score(y_test_new, y_pred_new)
        f1 = f1_score(y_test_new, y_pred_new)
        auc = roc_auc_score(y_test_new, y_prob_new)
        
        fold_scores.append({
            'fold': fold_num,
            'accuracy': acc,
            'f1': f1,
            'roc_auc': auc,
            'train_size': len(train_idx),
            'test_size': len(test_idx)
        })
        
        logger.info(f"  Fold {fold_num}: Acc={acc:.3f}, F1={f1:.3f}, AUC={auc:.3f}")
    
    results['new'] = {
        'accuracy': np.mean([s['accuracy'] for s in fold_scores]),
        'accuracy_std': np.std([s['accuracy'] for s in fold_scores]),
        'f1': np.mean([s['f1'] for s in fold_scores]),
        'f1_std': np.std([s['f1'] for s in fold_scores]),
        'roc_auc': np.mean([s['roc_auc'] for s in fold_scores]),
        'roc_auc_std': np.std([s['roc_auc'] for s in fold_scores]),
        'n_folds': len(fold_scores),
        'method': 'PurgedTimeSeriesSplit',
        'n_features': len(available_new)
    }
    
    logger.info("-" * 60)
    logger.info(f"  Mean Accuracy: {results['new']['accuracy']:.3f} (+/- {results['new']['accuracy_std']:.3f})")
    logger.info(f"  Mean F1 Score: {results['new']['f1']:.3f} (+/- {results['new']['f1_std']:.3f})")
    logger.info(f"  Mean ROC AUC:  {results['new']['roc_auc']:.3f} (+/- {results['new']['roc_auc_std']:.3f})")
    
    # ========================================
    # COMPARISON
    # ========================================
    logger.info("=" * 60)
    logger.info("COMPARISON RESULTS")
    logger.info("=" * 60)
    
    acc_diff = results['new']['accuracy'] - results['old']['accuracy']
    f1_diff = results['new']['f1'] - results['old']['f1']
    auc_diff = results['new']['roc_auc'] - results['old']['roc_auc']
    
    results['improvement'] = {
        'accuracy_diff_pct': acc_diff * 100,
        'f1_diff_pct': f1_diff * 100,
        'roc_auc_diff_pct': auc_diff * 100,
    }
    
    logger.info(f"  Accuracy: {results['old']['accuracy']:.3f} -> {results['new']['accuracy']:.3f} ({acc_diff*100:+.1f}%)")
    logger.info(f"  F1 Score: {results['old']['f1']:.3f} -> {results['new']['f1']:.3f} ({f1_diff*100:+.1f}%)")
    logger.info(f"  ROC AUC:  {results['old']['roc_auc']:.3f} -> {results['new']['roc_auc']:.3f} ({auc_diff*100:+.1f}%)")
    
    if acc_diff >= 0.08:
        logger.info("✅ TARGET MET: Accuracy improvement >= 8 percentage points!")
    else:
        logger.info(f"❌ Target not met: Need {8 - acc_diff*100:.1f}% more improvement")
    
    return results


def generate_synthetic_data(n_samples: int = 500) -> pd.DataFrame:
    """
    Generate synthetic training data for testing when GCS data unavailable.
    """
    np.random.seed(42)
    
    # Generate features with some correlation to outcome
    data = {
        'pattern_date': pd.date_range(start='2015-01-01', periods=n_samples, freq='D'),
        'symbol': [f'SYM{i}' for i in range(n_samples)],
    }
    
    # Base outcome with some randomness
    base_score = np.random.randn(n_samples)
    
    # Features that correlate with breakout
    data['base_quality'] = 50 + base_score * 15 + np.random.randn(n_samples) * 10
    data['box_height_pct'] = 25 - base_score * 5 + np.random.randn(n_samples) * 5
    data['volatility_contracting'] = (base_score + np.random.randn(n_samples) * 0.5 > 0).astype(int)
    data['volume_drying'] = (base_score + np.random.randn(n_samples) * 0.5 > 0).astype(int)
    data['decline_pct'] = -50 - base_score * 10 + np.random.randn(n_samples) * 10
    data['decline_duration_weeks'] = 30 + np.random.randint(-10, 10, n_samples)
    data['wma_slope'] = 0.01 + base_score * 0.01 + np.random.randn(n_samples) * 0.005
    data['wma_slope_change'] = base_score * 0.005 + np.random.randn(n_samples) * 0.002
    data['price_vs_wma_pct'] = 2 + base_score * 3 + np.random.randn(n_samples) * 2
    data['volume_ratio'] = 0.8 + base_score * 0.1 + np.random.rand(n_samples) * 0.2
    data['up_down_volume_ratio'] = 1.0 + base_score * 0.3 + np.random.randn(n_samples) * 0.2
    data['volume_trend'] = base_score * 5 + np.random.randn(n_samples) * 3
    data['higher_lows'] = np.clip(3 + base_score * 2 + np.random.randint(-1, 2, n_samples), 0, 8)
    data['support_tests'] = np.clip(2 + np.random.randint(0, 3, n_samples), 0, 5)
    data['resistance_distance_pct'] = 5 - base_score * 2 + np.random.rand(n_samples) * 3
    data['rs_score'] = 50 + base_score * 15 + np.random.randn(n_samples) * 10
    data['sector_momentum'] = base_score * 5 + np.random.randn(n_samples) * 3
    data['roc_5'] = base_score * 3 + np.random.randn(n_samples) * 2
    data['roc_10'] = base_score * 5 + np.random.randn(n_samples) * 3
    data['rsi_14'] = 50 + base_score * 10 + np.random.randn(n_samples) * 5
    
    # Outcome based on score
    noise = np.random.randn(n_samples) * 0.8
    data['is_breakout'] = (base_score + noise > 0.2).astype(int)
    
    df = pd.DataFrame(data)
    
    # Clip values to realistic ranges
    df['base_quality'] = df['base_quality'].clip(0, 100)
    df['box_height_pct'] = df['box_height_pct'].clip(5, 50)
    df['decline_pct'] = df['decline_pct'].clip(-90, -20)
    df['rs_score'] = df['rs_score'].clip(0, 100)
    df['rsi_14'] = df['rsi_14'].clip(20, 80)
    
    return df


if __name__ == "__main__":
    import argparse
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    parser = argparse.ArgumentParser(description="ML Accuracy Comparison Backtest")
    parser.add_argument("--use-gcs", action="store_true", help="Use GCS data (default: synthetic)")
    parser.add_argument("--symbols", type=int, default=100, help="Number of symbols if using GCS")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("  ML ACCURACY COMPARISON BACKTEST")
    print("  Comparing old vs new feature sets with proper CV")
    print("=" * 70)
    print()
    
    if args.use_gcs:
        logger.info("Loading data from GCS...")
        try:
            from screener.pattern_classifier import build_training_dataset
            df = build_training_dataset(max_symbols=args.symbols)
        except Exception as e:
            logger.error(f"Failed to load GCS data: {e}")
            logger.info("Falling back to synthetic data")
            df = generate_synthetic_data(500)
    else:
        logger.info("Using synthetic data for quick test...")
        df = generate_synthetic_data(500)
    
    if len(df) < 50:
        logger.error("Not enough data for comparison. Need at least 100 samples.")
    else:
        logger.info(f"Dataset: {len(df)} samples")
        logger.info(f"  Breakouts: {(df['is_breakout'] == 1).sum()}")
        logger.info(f"  Failed: {(df['is_breakout'] == 0).sum()}")
        print()
        
        results = run_comparison(df)
        
        print()
        print("=" * 70)
        print("  FINAL SUMMARY")
        print("=" * 70)
        print(f"  Old Method: Accuracy={results['old']['accuracy']:.1%}, F1={results['old']['f1']:.1%}")
        print(f"  New Method: Accuracy={results['new']['accuracy']:.1%}, F1={results['new']['f1']:.1%}")
        print(f"  Improvement: {results['improvement']['accuracy_diff_pct']:+.1f}% accuracy")
        print("=" * 70)
