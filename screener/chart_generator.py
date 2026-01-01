"""
Chart Generator for Visual Verification

Generates static PNG charts for scan hits with:
- Price and 30-Week WMA overlay
- Mansfield RS line
- Volume bars with accumulation/distribution coloring
- Stage annotations
- Support/resistance levels

Allows rapid visual verification of 50+ setups in under 60 seconds.
"""

import os
import logging
from typing import Optional, Dict, List
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Chart output directory
DEFAULT_CHART_DIR = "./charts"


def generate_chart(
    symbol: str,
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame = None,
    metrics: Dict = None,
    output_dir: str = None,
    weeks_to_show: int = 104,
    show_rs: bool = True,
    show_volume: bool = True,
    show_levels: bool = True
) -> Optional[str]:
    """
    Generate a Weinstein analysis chart for a symbol.

    Args:
        symbol: Stock ticker symbol
        df: Daily OHLCV DataFrame
        benchmark_df: Benchmark OHLCV for RS calculation
        metrics: Scan metrics dict (confidence, stage, etc.)
        output_dir: Output directory for charts
        weeks_to_show: Number of weeks of history to display
        show_rs: Show Mansfield RS line
        show_volume: Show volume bars
        show_levels: Show support/resistance levels

    Returns:
        Path to generated chart, or None on failure
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from matplotlib.patches import Rectangle
    except ImportError:
        logger.error("matplotlib not installed. Install with: pip install matplotlib")
        return None

    from . import weinstein

    if output_dir is None:
        output_dir = DEFAULT_CHART_DIR

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Convert to weekly
    weekly = weinstein.resample_to_weekly(df)

    if len(weekly) < 40:
        logger.warning(f"Insufficient data for {symbol}: {len(weekly)} weeks")
        return None

    # Limit to display period
    weekly = weekly.tail(weeks_to_show)

    # Calculate indicators
    wma = weinstein.calculate_30wma(weekly)
    slope = weinstein.calculate_wma_slope(wma)
    stages = weinstein.detect_stage(weekly, wma, slope)

    # Get close and volume
    close = weekly['close'] if 'close' in weekly.columns else weekly['Close']
    volume = weekly['volume'] if 'volume' in weekly.columns else weekly['Volume']

    # Calculate Mansfield RS if benchmark provided
    mansfield_rs = None
    if benchmark_df is not None and show_rs:
        bench_weekly = weinstein.resample_to_weekly(benchmark_df)
        mansfield_rs = weinstein.calculate_mansfield_rs(weekly, bench_weekly)

    # Create figure
    fig_height = 8 if show_volume else 6
    if show_rs and mansfield_rs is not None:
        fig_height += 2

    fig = plt.figure(figsize=(14, fig_height))

    # Determine subplot layout
    n_plots = 1  # Price always
    if show_volume:
        n_plots += 1
    if show_rs and mansfield_rs is not None:
        n_plots += 1

    height_ratios = [3]
    if show_rs and mansfield_rs is not None:
        height_ratios.append(1)
    if show_volume:
        height_ratios.append(1)

    gs = fig.add_gridspec(n_plots, 1, height_ratios=height_ratios, hspace=0.1)

    plot_idx = 0

    # =========================================================================
    # Price Chart
    # =========================================================================
    ax_price = fig.add_subplot(gs[plot_idx])
    plot_idx += 1

    # Plot price
    ax_price.plot(close.index, close.values, 'k-', linewidth=1.2, label='Price')

    # Plot 30-week WMA
    wma_aligned = wma.reindex(close.index)
    ax_price.plot(wma_aligned.index, wma_aligned.values, 'b-', linewidth=1.5,
                  label='30-Week WMA', alpha=0.8)

    # Color background by stage
    _add_stage_background(ax_price, stages, close)

    # Add support/resistance levels if available
    if show_levels and metrics:
        support = metrics.get('support_level', 0)
        resistance = metrics.get('resistance_level', 0)
        if support > 0:
            ax_price.axhline(y=support, color='green', linestyle='--',
                           linewidth=1, alpha=0.7, label=f'Support: ${support:.2f}')
        if resistance > 0:
            ax_price.axhline(y=resistance, color='red', linestyle='--',
                           linewidth=1, alpha=0.7, label=f'Resistance: ${resistance:.2f}')

    # Format price axis
    ax_price.set_ylabel('Price ($)', fontsize=10)
    ax_price.legend(loc='upper left', fontsize=8)
    ax_price.grid(True, alpha=0.3)
    ax_price.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax_price.xaxis.set_major_locator(mdates.MonthLocator(interval=3))

    # Title with metrics
    title = f"{symbol}"
    if metrics:
        stage = metrics.get('current_stage', '?')
        conf = metrics.get('confidence', 0)
        decline = metrics.get('decline_pct', 0)
        title += f" | Stage {stage} | Confidence: {conf:.0f}% | Decline: {decline:.0f}%"
    ax_price.set_title(title, fontsize=12, fontweight='bold')

    # =========================================================================
    # RS Chart (if enabled)
    # =========================================================================
    if show_rs and mansfield_rs is not None and not mansfield_rs.empty:
        ax_rs = fig.add_subplot(gs[plot_idx], sharex=ax_price)
        plot_idx += 1

        rs_aligned = mansfield_rs.reindex(close.index)

        # Plot RS line
        ax_rs.plot(rs_aligned.index, rs_aligned.values, 'purple', linewidth=1.2)

        # Zero line
        ax_rs.axhline(y=0, color='gray', linestyle='-', linewidth=1)

        # Fill above/below zero
        ax_rs.fill_between(rs_aligned.index, 0, rs_aligned.values,
                          where=rs_aligned.values >= 0, color='green', alpha=0.2)
        ax_rs.fill_between(rs_aligned.index, 0, rs_aligned.values,
                          where=rs_aligned.values < 0, color='red', alpha=0.2)

        ax_rs.set_ylabel('Mansfield RS', fontsize=10)
        ax_rs.grid(True, alpha=0.3)

        # Mark RS crossover if detected
        if metrics and metrics.get('rs_crossover', {}).get('has_crossover'):
            ax_rs.annotate('RS Crossover', xy=(0.95, 0.9), xycoords='axes fraction',
                          fontsize=9, color='green', fontweight='bold',
                          ha='right')

    # =========================================================================
    # Volume Chart (if enabled)
    # =========================================================================
    if show_volume:
        ax_vol = fig.add_subplot(gs[plot_idx], sharex=ax_price)

        # Color volume bars by price change
        price_change = close.diff()
        colors = ['green' if pc > 0 else 'red' for pc in price_change]

        ax_vol.bar(volume.index, volume.values, color=colors, alpha=0.7, width=5)

        # Volume MA
        vol_ma = volume.rolling(10).mean()
        ax_vol.plot(vol_ma.index, vol_ma.values, 'blue', linewidth=1, alpha=0.8)

        ax_vol.set_ylabel('Volume', fontsize=10)
        ax_vol.grid(True, alpha=0.3)

        # Format y-axis in millions
        ax_vol.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M' if x >= 1e6 else f'{x/1e3:.0f}K')
        )

    # Format x-axis
    plt.setp(ax_price.get_xticklabels(), visible=False)
    if show_rs and mansfield_rs is not None:
        plt.setp(fig.axes[1].get_xticklabels(), visible=False)

    fig.axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)

    # Add timestamp
    fig.text(0.99, 0.01, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}',
             fontsize=8, ha='right', va='bottom', alpha=0.5)

    # Save chart
    filename = f"{symbol}_{datetime.now().strftime('%Y%m%d')}.png"
    filepath = os.path.join(output_dir, filename)

    plt.tight_layout()
    plt.savefig(filepath, dpi=100, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    logger.debug(f"Generated chart: {filepath}")
    return filepath


def _add_stage_background(ax, stages: pd.Series, close: pd.Series):
    """Add colored background to indicate Weinstein stages."""
    stage_colors = {
        1: '#90EE90',  # Light green - accumulation
        2: '#98FB98',  # Pale green - advancing
        3: '#FFB6C1',  # Light pink - distribution
        4: '#FA8072',  # Salmon - declining
    }

    # Group consecutive stages
    current_stage = None
    start_idx = None

    for i, (idx, stage) in enumerate(stages.items()):
        if stage != current_stage:
            # Draw previous stage region
            if current_stage is not None and start_idx is not None:
                color = stage_colors.get(current_stage, 'white')
                ax.axvspan(start_idx, idx, alpha=0.15, color=color, zorder=0)

            current_stage = stage
            start_idx = idx

    # Draw final stage region
    if current_stage is not None and start_idx is not None:
        color = stage_colors.get(current_stage, 'white')
        ax.axvspan(start_idx, stages.index[-1], alpha=0.15, color=color, zorder=0)


def generate_batch_charts(
    scan_results: List[Dict],
    output_dir: str = None,
    max_charts: int = 50,
    show_progress: bool = True
) -> List[str]:
    """
    Generate charts for a batch of scan results.

    Args:
        scan_results: List of scan result dicts with symbol, df, benchmark_df, metrics
        output_dir: Output directory
        max_charts: Maximum charts to generate
        show_progress: Show progress bar

    Returns:
        List of generated chart paths
    """
    from tqdm import tqdm

    if output_dir is None:
        output_dir = DEFAULT_CHART_DIR

    # Create dated subdirectory
    date_dir = os.path.join(output_dir, datetime.now().strftime('%Y%m%d'))
    Path(date_dir).mkdir(parents=True, exist_ok=True)

    results = scan_results[:max_charts]
    chart_paths = []

    iterator = tqdm(results, desc="Generating charts") if show_progress else results

    for result in iterator:
        try:
            path = generate_chart(
                symbol=result.get('symbol'),
                df=result.get('df'),
                benchmark_df=result.get('benchmark_df'),
                metrics=result.get('metrics'),
                output_dir=date_dir
            )
            if path:
                chart_paths.append(path)
        except Exception as e:
            logger.warning(f"Failed to generate chart for {result.get('symbol')}: {e}")

    logger.info(f"Generated {len(chart_paths)} charts in {date_dir}")
    return chart_paths


def create_chart_grid(
    chart_paths: List[str],
    output_path: str = None,
    cols: int = 5,
    thumbnail_size: tuple = (400, 300)
) -> Optional[str]:
    """
    Create a grid image of multiple charts for quick review.

    Args:
        chart_paths: List of chart image paths
        output_path: Output path for grid image
        cols: Number of columns in grid
        thumbnail_size: Size of each thumbnail (width, height)

    Returns:
        Path to grid image, or None on failure
    """
    try:
        from PIL import Image
    except ImportError:
        logger.error("Pillow not installed. Install with: pip install Pillow")
        return None

    if not chart_paths:
        return None

    if output_path is None:
        output_path = os.path.join(DEFAULT_CHART_DIR, f"grid_{datetime.now().strftime('%Y%m%d_%H%M')}.png")

    # Calculate grid dimensions
    n_charts = len(chart_paths)
    rows = (n_charts + cols - 1) // cols

    grid_width = cols * thumbnail_size[0]
    grid_height = rows * thumbnail_size[1]

    # Create grid image
    grid = Image.new('RGB', (grid_width, grid_height), 'white')

    for i, path in enumerate(chart_paths):
        try:
            img = Image.open(path)
            img.thumbnail(thumbnail_size, Image.Resampling.LANCZOS)

            row = i // cols
            col = i % cols

            x = col * thumbnail_size[0]
            y = row * thumbnail_size[1]

            # Center the thumbnail in its cell
            x_offset = (thumbnail_size[0] - img.width) // 2
            y_offset = (thumbnail_size[1] - img.height) // 2

            grid.paste(img, (x + x_offset, y + y_offset))

        except Exception as e:
            logger.warning(f"Failed to add {path} to grid: {e}")

    grid.save(output_path, 'PNG', quality=90)
    logger.info(f"Created chart grid: {output_path}")

    return output_path


def quick_review_scan(
    scan_results: List[Dict],
    output_dir: str = None,
    create_grid: bool = True
) -> Dict:
    """
    Complete workflow for visual verification of scan results.

    1. Generates individual charts for each hit
    2. Creates a grid overview for rapid scanning
    3. Returns paths to all generated files

    Args:
        scan_results: List of scan result dicts
        output_dir: Output directory
        create_grid: Whether to create grid overview

    Returns:
        Dict with chart_paths and grid_path
    """
    chart_paths = generate_batch_charts(
        scan_results=scan_results,
        output_dir=output_dir,
        show_progress=True
    )

    result = {
        'chart_paths': chart_paths,
        'chart_count': len(chart_paths)
    }

    if create_grid and chart_paths:
        grid_path = create_chart_grid(chart_paths)
        result['grid_path'] = grid_path

    return result
