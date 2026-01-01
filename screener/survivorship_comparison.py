"""
Survivorship Bias Comparison Backtest

Compares backtest results:
1. WITH delisted stocks (survivorship-bias-free)
2. WITHOUT delisted stocks (standard, biased)

Measures difference in:
- Win rate
- Average gain
- Sharpe ratio
- Max drawdown

Run: python -m screener.survivorship_comparison
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Results from a single backtest run."""
    name: str
    total_trades: int
    win_rate: float
    avg_gain_pct: float
    avg_loss_pct: float
    total_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    symbols_used: int
    delisted_included: bool
    period_start: date
    period_end: date


class SurvivorshipBiasComparison:
    """
    Compare backtest results with and without survivorship bias.
    
    Survivorship bias occurs when backtests only use stocks that
    survived to the present day, excluding bankrupt/delisted stocks.
    This typically overstates historical returns.
    """
    
    def __init__(self, lake=None):
        """
        Initialize comparison.
        
        Args:
            lake: DuckDBLake instance (optional, will use singleton if None)
        """
        if lake is None:
            from screener.duckdb_lake import get_lake
            self.lake = get_lake()
        else:
            self.lake = lake
    
    def get_active_symbols(self) -> List[str]:
        """Get list of currently active (non-delisted) symbols."""
        symbols = self.lake.get_symbols()
        if not symbols:
            return []
        
        # Filter out delisted
        active = []
        for symbol in symbols:
            if not self.lake.is_delisted(symbol):
                active.append(symbol)
        
        return active
    
    def get_all_symbols_including_delisted(self) -> Tuple[List[str], List[str]]:
        """Get all symbols, returning (active, delisted) tuple."""
        active = self.get_active_symbols()
        
        delisted_df = self.lake.get_delisted_symbols()
        delisted = delisted_df['symbol'].tolist() if len(delisted_df) > 0 else []
        
        return active, delisted
    
    def run_pattern_backtest(
        self,
        symbols: List[str],
        start_date: str = "2015-01-01",
        end_date: str = None,
        include_delisted: bool = False
    ) -> BacktestResult:
        """
        Run backtest on pattern classifier.
        
        Args:
            symbols: List of symbols to include
            start_date: Backtest start date
            end_date: Backtest end date (default: today)
            include_delisted: Whether delisted stocks are included
            
        Returns:
            BacktestResult
        """
        from screener.backtest import scan_historical_patterns, calculate_backtest_stats
        from screener.data_loader import load_from_gcs
        
        end_date = end_date or date.today().isoformat()
        
        all_patterns = []
        symbols_processed = 0
        
        logger.info(f"Running backtest on {len(symbols)} symbols...")
        
        for symbol in symbols:
            try:
                # Load data
                df = load_from_gcs(symbol)
                if df is None or len(df) < 500:
                    continue
                
                # Filter to date range
                df = df[(df.index >= start_date) & (df.index <= end_date)]
                if len(df) < 252:
                    continue
                
                # Scan for patterns
                patterns = scan_historical_patterns(
                    df, symbol, 
                    min_base_quality=40,
                    lookback_years=10
                )
                
                # Filter to date range
                for p in patterns:
                    if start_date <= p.pattern_date <= end_date:
                        all_patterns.append(p)
                
                symbols_processed += 1
                
            except Exception as e:
                logger.debug(f"Failed to process {symbol}: {e}")
        
        if not all_patterns:
            return BacktestResult(
                name="No patterns found",
                total_trades=0,
                win_rate=0.0,
                avg_gain_pct=0.0,
                avg_loss_pct=0.0,
                total_return_pct=0.0,
                sharpe_ratio=0.0,
                max_drawdown_pct=0.0,
                symbols_used=symbols_processed,
                delisted_included=include_delisted,
                period_start=date.fromisoformat(start_date),
                period_end=date.fromisoformat(end_date)
            )
        
        # Calculate stats
        stats = calculate_backtest_stats(all_patterns)
        
        # Calculate Sharpe ratio from individual trades
        returns = []
        for p in all_patterns:
            if p.outcome == 'breakout' and p.max_gain_pct:
                returns.append(p.max_gain_pct)
            elif p.outcome == 'failed' and p.max_loss_pct:
                returns.append(-abs(p.max_loss_pct))
        
        if returns:
            returns = np.array(returns)
            sharpe = (returns.mean() / returns.std()) * np.sqrt(12) if returns.std() > 0 else 0
        else:
            sharpe = 0.0
        
        return BacktestResult(
            name="With Delisted" if include_delisted else "Active Only",
            total_trades=stats.get('total_patterns', 0),
            win_rate=stats.get('win_rate', 0),
            avg_gain_pct=stats.get('avg_gain', 0),
            avg_loss_pct=stats.get('avg_loss', 0),
            total_return_pct=stats.get('total_gain', 0),
            sharpe_ratio=sharpe,
            max_drawdown_pct=stats.get('max_drawdown', 0),
            symbols_used=symbols_processed,
            delisted_included=include_delisted,
            period_start=date.fromisoformat(start_date),
            period_end=date.fromisoformat(end_date) if end_date else date.today()
        )
    
    def compare(
        self,
        start_date: str = "2015-01-01",
        end_date: str = None,
        max_symbols: int = 500
    ) -> Dict:
        """
        Run comparison backtest with and without delisted stocks.
        
        Args:
            start_date: Backtest start
            end_date: Backtest end
            max_symbols: Max symbols to process per category
            
        Returns:
            Dict with comparison results
        """
        active, delisted = self.get_all_symbols_including_delisted()
        
        logger.info(f"Found {len(active)} active symbols, {len(delisted)} delisted")
        
        if len(delisted) == 0:
            logger.warning("No delisted symbols in database! Run delisted_data.py --collect first.")
            logger.info("Running backtest with active symbols only for baseline...")
        
        # Limit symbols
        active_sample = active[:max_symbols]
        delisted_sample = delisted[:max_symbols]
        
        # Run backtest WITHOUT delisted (biased)
        logger.info("=" * 60)
        logger.info("BACKTEST 1: Active symbols only (survivorship bias)")
        logger.info("=" * 60)
        
        result_biased = self.run_pattern_backtest(
            symbols=active_sample,
            start_date=start_date,
            end_date=end_date,
            include_delisted=False
        )
        
        # Run backtest WITH delisted (unbiased)
        logger.info("=" * 60)
        logger.info("BACKTEST 2: Including delisted (survivorship-bias-free)")
        logger.info("=" * 60)
        
        all_symbols = active_sample + delisted_sample
        result_unbiased = self.run_pattern_backtest(
            symbols=all_symbols,
            start_date=start_date,
            end_date=end_date,
            include_delisted=True
        )
        
        # Calculate differences
        win_rate_diff = result_unbiased.win_rate - result_biased.win_rate
        sharpe_diff = result_unbiased.sharpe_ratio - result_biased.sharpe_ratio
        
        return {
            'biased': result_biased,
            'unbiased': result_unbiased,
            'differences': {
                'win_rate_pct_points': win_rate_diff,
                'sharpe_diff': sharpe_diff,
                'avg_gain_diff': result_unbiased.avg_gain_pct - result_biased.avg_gain_pct,
            },
            'summary': self._generate_summary(result_biased, result_unbiased)
        }
    
    def _generate_summary(self, biased: BacktestResult, unbiased: BacktestResult) -> str:
        """Generate human-readable summary."""
        summary = f"""
================================================================================
                    SURVIVORSHIP BIAS COMPARISON RESULTS
================================================================================

BACKTEST WITHOUT DELISTED (Survivorship Bias Present)
------------------------------------------------------
  Symbols:        {biased.symbols_used}
  Total Trades:   {biased.total_trades}
  Win Rate:       {biased.win_rate:.1f}%
  Avg Gain:       {biased.avg_gain_pct:.1f}%
  Sharpe Ratio:   {biased.sharpe_ratio:.2f}

BACKTEST WITH DELISTED (Survivorship Bias Eliminated)
------------------------------------------------------
  Symbols:        {unbiased.symbols_used} (incl. delisted)
  Total Trades:   {unbiased.total_trades}
  Win Rate:       {unbiased.win_rate:.1f}%
  Avg Gain:       {unbiased.avg_gain_pct:.1f}%
  Sharpe Ratio:   {unbiased.sharpe_ratio:.2f}

IMPACT OF SURVIVORSHIP BIAS
------------------------------------------------------
  Win Rate Overstatement:  {biased.win_rate - unbiased.win_rate:+.1f} percentage points
  Sharpe Overstatement:    {biased.sharpe_ratio - unbiased.sharpe_ratio:+.2f}
  Avg Gain Overstatement:  {biased.avg_gain_pct - unbiased.avg_gain_pct:+.1f}%

================================================================================
"""
        return summary


def run_comparison():
    """Run the survivorship bias comparison."""
    comparison = SurvivorshipBiasComparison()
    
    # Check if we have delisted data
    delisted_df = comparison.lake.get_delisted_symbols()
    
    if len(delisted_df) == 0:
        print("\n" + "=" * 60)
        print("  NO DELISTED DATA AVAILABLE")
        print("=" * 60)
        print("\nTo run a proper survivorship bias comparison, you need delisted stock data.")
        print("\nCollect delisted data first:")
        print("  python -m screener.delisted_data --collect 19")
        print("\n(Rate limit: 20 calls/day on EODHD free tier)")
        print("\nRunning baseline backtest with active symbols only...\n")
    
    results = comparison.compare(
        start_date="2015-01-01",
        max_symbols=200
    )
    
    print(results['summary'])
    
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    run_comparison()
