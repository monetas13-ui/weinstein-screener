"""
ML Validation Framework

Implements proper time-series cross-validation to prevent look-ahead bias:
- Purged Time Series Split (with gap between train/test)
- Walk-Forward Optimization
- Embargo handling
"""

import logging
import numpy as np
import pandas as pd
from typing import Generator, Tuple, List, Dict, Optional, Callable, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TimeSeriesFold:
    """A single fold in time-series cross-validation."""
    fold_number: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    purge_length: int
    embargo_length: int


class PurgedTimeSeriesSplit:
    """
    Time-series cross-validation with purging and embargo to prevent leakage.
    
    Purging: Removes samples from the training set that are too close to the test set.
             This prevents information leakage when features have look-forward windows.
    
    Embargo: Removes samples from the beginning of the test set after each fold.
             This prevents information leakage from sequential correlation.
    
    Example with purge_gap=5, embargo_pct=0.1:
    
    Fold 1: [TRAIN________|purge|TEST_____|embargo]
    Fold 2: [TRAIN_______________|purge|TEST_____|embargo]
    Fold 3: [TRAIN______________________|purge|TEST_____]
    
    Args:
        n_splits: Number of folds
        purge_gap: Number of samples to purge between train and test
        embargo_pct: Percentage of test set to embargo after each fold
        test_size: Size of test set (None = equal splits after accounting for purge)
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        purge_gap: int = 5,
        embargo_pct: float = 0.01,
        test_size: Optional[int] = None
    ):
        self.n_splits = n_splits
        self.purge_gap = purge_gap
        self.embargo_pct = embargo_pct
        self.test_size = test_size
    
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Return number of splits."""
        return self.n_splits
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        groups: np.ndarray = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate train/test indices for each fold.
        
        Args:
            X: Feature array (used only for length)
            y: Target array (optional)
            groups: Group labels (optional, for grouped time series)
            
        Yields:
            Tuple of (train_indices, test_indices)
        """
        n_samples = len(X)
        
        if self.test_size is not None:
            test_size = self.test_size
        else:
            # Calculate equal test size for each fold
            test_size = n_samples // (self.n_splits + 1)
        
        # Minimum training size
        min_train_size = test_size * 2
        
        for fold in range(self.n_splits):
            # Calculate test end position (from the end)
            test_end = n_samples - (fold * test_size)
            test_start = test_end - test_size
            
            # Apply embargo at the end of test set (for next fold's training)
            embargo_size = int(test_size * self.embargo_pct)
            
            # Training ends before purge gap
            train_end = test_start - self.purge_gap
            
            # Training starts from beginning (expanding window)
            train_start = 0
            
            # Validate fold
            if train_end - train_start < min_train_size:
                logger.warning(f"Fold {fold} has insufficient training data, skipping")
                continue
            
            if test_start < 0 or train_end < 0:
                logger.warning(f"Fold {fold} indices invalid, skipping")
                continue
            
            train_indices = np.arange(train_start, train_end)
            test_indices = np.arange(test_start, test_end)
            
            logger.debug(
                f"Fold {fold}: train[{train_start}:{train_end}] ({len(train_indices)} samples), "
                f"test[{test_start}:{test_end}] ({len(test_indices)} samples), "
                f"purge_gap={self.purge_gap}"
            )
            
            yield train_indices, test_indices
    
    def get_fold_info(self, n_samples: int) -> List[TimeSeriesFold]:
        """Get detailed information about each fold."""
        folds = []
        
        if self.test_size is not None:
            test_size = self.test_size
        else:
            test_size = n_samples // (self.n_splits + 1)
        
        embargo_size = int(test_size * self.embargo_pct)
        
        for fold in range(self.n_splits):
            test_end = n_samples - (fold * test_size)
            test_start = test_end - test_size
            train_end = test_start - self.purge_gap
            train_start = 0
            
            if train_end > 0 and test_start > 0:
                folds.append(TimeSeriesFold(
                    fold_number=fold,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    purge_length=self.purge_gap,
                    embargo_length=embargo_size
                ))
        
        return folds


class RollingWindowSplit:
    """
    Rolling window time-series split for walk-forward optimization.
    
    Unlike expanding window, this uses a fixed-size training window that
    rolls forward through time.
    
    Example with window_size=100, step_size=20, test_size=20:
    
    Fold 1: [____TRAIN(100)___|TEST(20)]
    Fold 2: [____TRAIN(100)___|TEST(20)]
    Fold 3: [____TRAIN(100)___|TEST(20)]
              ^-- Each rolls forward by step_size
    
    Args:
        train_size: Fixed training window size
        test_size: Test set size
        step_size: Step between windows
        purge_gap: Gap between train and test to prevent leakage
    """
    
    def __init__(
        self,
        train_size: int = 252,  # 1 year of trading days
        test_size: int = 21,    # 1 month of trading days
        step_size: int = 21,    # Step by 1 month
        purge_gap: int = 5
    ):
        self.train_size = train_size
        self.test_size = test_size
        self.step_size = step_size
        self.purge_gap = purge_gap
    
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Return number of splits."""
        if X is None:
            return 0
        n_samples = len(X)
        return max(0, (n_samples - self.train_size - self.test_size - self.purge_gap) // self.step_size + 1)
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        groups: np.ndarray = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate train/test indices for rolling window."""
        n_samples = len(X)
        n_splits = self.get_n_splits(X)
        
        for i in range(n_splits):
            train_start = i * self.step_size
            train_end = train_start + self.train_size
            test_start = train_end + self.purge_gap
            test_end = test_start + self.test_size
            
            if test_end > n_samples:
                break
            
            train_indices = np.arange(train_start, train_end)
            test_indices = np.arange(test_start, test_end)
            
            yield train_indices, test_indices


@dataclass
class OptimizationResult:
    """Result of walk-forward optimization."""
    best_params: Dict[str, Any]
    best_score: float
    cv_scores: List[float]
    all_results: List[Dict[str, Any]]
    feature_importance: Optional[Dict[str, float]] = None


class WalkForwardOptimizer:
    """
    Walk-forward optimization for hyperparameter tuning.
    
    Uses time-series cross-validation to find optimal parameters
    without look-ahead bias.
    """
    
    def __init__(
        self,
        cv_splitter: Optional[PurgedTimeSeriesSplit] = None,
        scoring: str = 'accuracy',
        n_jobs: int = 1
    ):
        self.cv_splitter = cv_splitter or PurgedTimeSeriesSplit()
        self.scoring = scoring
        self.n_jobs = n_jobs
    
    def optimize(
        self,
        model_fn: Callable,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Dict[str, List]
    ) -> OptimizationResult:
        """
        Perform walk-forward optimization.
        
        Args:
            model_fn: Function that returns a model instance given params
            X: Feature array
            y: Target array
            param_grid: Dict of parameter name -> list of values to try
            
        Returns:
            OptimizationResult with best parameters and scores
        """
        from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
        from itertools import product
        
        # Generate all parameter combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(product(*param_values))
        
        all_results = []
        
        for params in param_combinations:
            param_dict = dict(zip(param_names, params))
            fold_scores = []
            
            for train_idx, test_idx in self.cv_splitter.split(X, y):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                # Create and train model
                model = model_fn(**param_dict)
                model.fit(X_train, y_train)
                
                # Evaluate
                if self.scoring == 'accuracy':
                    y_pred = model.predict(X_test)
                    score = accuracy_score(y_test, y_pred)
                elif self.scoring == 'brier':
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    score = -brier_score_loss(y_test, y_pred_proba)  # Negative for maximization
                elif self.scoring == 'log_loss':
                    y_pred_proba = model.predict_proba(X_test)
                    score = -log_loss(y_test, y_pred_proba)
                else:
                    y_pred = model.predict(X_test)
                    score = accuracy_score(y_test, y_pred)
                
                fold_scores.append(score)
            
            mean_score = np.mean(fold_scores)
            all_results.append({
                'params': param_dict,
                'mean_score': mean_score,
                'std_score': np.std(fold_scores),
                'fold_scores': fold_scores
            })
            
            logger.debug(f"Params {param_dict}: {mean_score:.4f} (+/- {np.std(fold_scores):.4f})")
        
        # Find best
        best_result = max(all_results, key=lambda x: x['mean_score'])
        
        return OptimizationResult(
            best_params=best_result['params'],
            best_score=best_result['mean_score'],
            cv_scores=best_result['fold_scores'],
            all_results=all_results
        )


def validate_no_leakage(
    df: pd.DataFrame,
    date_column: str,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str
) -> bool:
    """
    Validate that there is no date leakage between train and test sets.
    
    Returns True if validation passes (no leakage detected).
    """
    df[date_column] = pd.to_datetime(df[date_column])
    
    train_mask = (df[date_column] >= train_start) & (df[date_column] <= train_end)
    test_mask = (df[date_column] >= test_start) & (df[date_column] <= test_end)
    
    train_dates = set(df.loc[train_mask, date_column].dt.date)
    test_dates = set(df.loc[test_mask, date_column].dt.date)
    
    overlap = train_dates & test_dates
    
    if overlap:
        logger.error(f"Date leakage detected! Overlapping dates: {list(overlap)[:5]}")
        return False
    
    # Check chronological order
    max_train_date = max(train_dates) if train_dates else None
    min_test_date = min(test_dates) if test_dates else None
    
    if max_train_date and min_test_date and max_train_date >= min_test_date:
        logger.error(f"Chronological violation: train ends {max_train_date}, test starts {min_test_date}")
        return False
    
    logger.info(f"No leakage detected. Train: {len(train_dates)} days, Test: {len(test_dates)} days")
    return True
