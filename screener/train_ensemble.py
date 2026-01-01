"""
Train Ensemble Classifier

This script trains the new EnsembleClassifier using historical pattern data.
It should be run after building the training dataset with pattern_classifier.py.

Usage:
    python -m screener.train_ensemble --symbols 300 --output screener/ensemble_classifier.pkl
"""

import argparse
import logging
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from screener.logging_config import setup_logging
from screener.ensemble_classifier import EnsembleClassifier, ALL_FEATURES
from screener.pattern_classifier import build_training_dataset

logger = logging.getLogger(__name__)


def main():
    setup_logging()

    parser = argparse.ArgumentParser(description="Train Ensemble Classifier")
    parser.add_argument("--symbols", type=int, default=200,
                        help="Number of symbols to scan for training data")
    parser.add_argument("--output", default="screener/ensemble_classifier.pkl",
                        help="Model output path")
    parser.add_argument("--min-samples", type=int, default=50,
                        help="Minimum training samples required")

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Ensemble Classifier Training")
    logger.info("=" * 60)

    # Build training dataset (reuse from pattern_classifier)
    logger.info(f"Building training dataset from {args.symbols} symbols...")

    df = build_training_dataset(
        max_symbols=args.symbols,
        balance=False,  # Keep imbalanced, use class weights
        min_samples=args.min_samples,
        include_sector_momentum=True
    )

    if len(df) < args.min_samples:
        logger.error(f"Not enough training data: {len(df)} < {args.min_samples}")
        return 1

    logger.info(f"Training dataset: {len(df)} samples")
    logger.info(f"  Breakouts: {(df['is_breakout'] == 1).sum()}")
    logger.info(f"  Failed: {(df['is_breakout'] == 0).sum()}")

    # Verify required features exist
    missing_features = [f for f in ALL_FEATURES if f not in df.columns]
    if missing_features:
        logger.warning(f"Missing features (will use defaults): {missing_features}")
        for feat in missing_features:
            df[feat] = 0

    # Train ensemble classifier
    logger.info("")
    logger.info("Training EnsembleClassifier...")
    logger.info("-" * 40)

    ensemble = EnsembleClassifier()
    stats = ensemble.train(df)

    logger.info("")
    logger.info("Training Results:")
    logger.info(f"  Common Model Accuracy: {stats['common_model']['accuracy']:.3f}")
    logger.info(f"  Common Model Calibrated: {stats['common_model']['is_calibrated']}")
    logger.info(f"  Rare Model Accuracy: {stats['rare_model']['accuracy']:.3f}")
    logger.info(f"  Base Rate: {stats['rare_model']['base_rate']:.3f}")

    # Save model
    ensemble.save(args.output)

    logger.info("")
    logger.info("=" * 60)
    logger.info("Training Complete!")
    logger.info(f"Model saved to: {args.output}")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
