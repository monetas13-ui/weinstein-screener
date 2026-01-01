"""
Weinstein Stage 4→1 Screener Dashboard

Streamlit application for screening and analyzing stocks
transitioning from Stage 4 (decline) to Stage 1 (accumulation).
"""

import logging
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import sys

logger = logging.getLogger(__name__)

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from screener import config
from screener.scanner import (
    scan_all_tickers, filter_stage4_to_stage1, rank_by_confidence,
    filter_results, results_to_dataframe, ScreenResult, scan_symbol
)
from screener.data_loader import load_symbol, load_benchmark, get_tickers_from_csv
from screener.fundamentals import (
    load_fundamentals_cache, update_fundamentals_cache,
    get_unique_sectors
)
from screener.weinstein import (
    resample_to_weekly, calculate_30wma, calculate_wma_slope,
    detect_stage
)
from screener.backtest import (
    scan_historical_patterns, calculate_backtest_stats,
    patterns_to_dataframe, HistoricalPattern
)
from screener.edge_optimizer import (
    analyze_edge, EdgeScore, SignalStrength, EntryTrigger,
    generate_trade_plan, rank_by_edge, filter_actionable,
    check_breakout_confirmation, calculate_portfolio_risk
)
from screener.weinstein import detect_stage4_to_stage1_transition
from screener.pattern_classifier import PatternClassifier, extract_pattern_features
from screener.ensemble_classifier import (
    EnsembleClassifier, EnsemblePrediction, ConfidenceLevel,
    build_feature_dict, ALL_FEATURES
)
from screener.feedback_loop import (
    FeedbackStore, FeedbackLabel, get_feedback_store,
    record_signal_feedback, get_review_queue, get_feedback_summary,
    retrain_with_feedback
)

# Load ML classifiers if available
_classifier = None  # Old classifier (for comparison)
_ensemble = None    # New ensemble classifier

try:
    _classifier = PatternClassifier()
    _classifier.load('screener/pattern_classifier.pkl')
except Exception as e:
    logger.debug(f"Old ML classifier not loaded: {e}")

try:
    _ensemble = EnsembleClassifier()
    _ensemble.load('screener/ensemble_classifier.pkl')
    logger.info("Ensemble classifier loaded successfully")
except Exception as e:
    logger.debug(f"Ensemble classifier not loaded: {e}")


# Page config
st.set_page_config(
    page_title="Weinstein Stage 4→1 Screener",
    page_icon="📉",
    layout="wide"
)


@st.cache_data(ttl=3600)
def run_full_scan():
    """Run full scan with caching (1 hour TTL)."""
    results = scan_all_tickers(show_progress=False)
    return results


@st.cache_data(ttl=7200)
def scan_symbol_history(symbol: str):
    """Scan a single symbol's history for patterns."""
    df = load_symbol(symbol, prefer_cached=True)
    if df is None:
        return []
    return scan_historical_patterns(df, symbol, min_base_quality=35)


@st.cache_data(ttl=300)
def get_fundamentals_data():
    """Load fundamentals with caching."""
    return load_fundamentals_cache()


def create_stock_chart(symbol: str, df: pd.DataFrame) -> go.Figure:
    """
    Create an interactive chart showing price, 30 WMA, volume, and stages.

    Args:
        symbol: Stock ticker symbol
        df: Daily OHLCV DataFrame

    Returns:
        Plotly figure
    """
    # Convert to weekly
    weekly = resample_to_weekly(df)

    if len(weekly) < config.WMA_PERIOD:
        st.warning(f"Insufficient data for {symbol}")
        return None

    # Calculate indicators
    wma = calculate_30wma(weekly)
    slope = calculate_wma_slope(wma)
    stages = detect_stage(weekly, wma, slope)

    # Get close and volume
    close = weekly['close'] if 'close' in weekly.columns else weekly['Close']
    volume = weekly['volume'] if 'volume' in weekly.columns else weekly['Volume']

    # Create subplots: price on top, volume on bottom
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f'{symbol} Weekly Chart with 30 WMA', 'Volume')
    )

    # Stage colors for background
    stage_colors = {
        1: 'rgba(255, 255, 0, 0.1)',   # Yellow - Accumulation
        2: 'rgba(0, 255, 0, 0.1)',     # Green - Advancing
        3: 'rgba(255, 165, 0, 0.1)',   # Orange - Distribution
        4: 'rgba(255, 0, 0, 0.1)',     # Red - Declining
        0: 'rgba(128, 128, 128, 0.1)'  # Gray - Unknown
    }

    # Add stage shading
    prev_stage = None
    prev_date = None
    for i, (date, stage) in enumerate(stages.items()):
        if prev_stage is not None and stage != prev_stage:
            # Add shape for previous stage zone
            fig.add_vrect(
                x0=prev_date, x1=date,
                fillcolor=stage_colors.get(prev_stage, stage_colors[0]),
                layer="below", line_width=0,
                row=1, col=1
            )
        if stage != prev_stage:
            prev_date = date
            prev_stage = stage

    # Add final stage zone
    if prev_stage is not None:
        fig.add_vrect(
            x0=prev_date, x1=stages.index[-1],
            fillcolor=stage_colors.get(prev_stage, stage_colors[0]),
            layer="below", line_width=0,
            row=1, col=1
        )

    # Price candlestick
    fig.add_trace(
        go.Candlestick(
            x=weekly.index,
            open=weekly['open'] if 'open' in weekly.columns else weekly['Open'],
            high=weekly['high'] if 'high' in weekly.columns else weekly['High'],
            low=weekly['low'] if 'low' in weekly.columns else weekly['Low'],
            close=close,
            name='Price'
        ),
        row=1, col=1
    )

    # 30 WMA line
    fig.add_trace(
        go.Scatter(
            x=wma.index,
            y=wma,
            mode='lines',
            name='30 WMA',
            line=dict(color='blue', width=2)
        ),
        row=1, col=1
    )

    # Volume bars
    colors = ['red' if close.iloc[i] < close.iloc[i-1] else 'green'
              for i in range(1, len(close))]
    colors.insert(0, 'green')

    fig.add_trace(
        go.Bar(
            x=weekly.index,
            y=volume,
            marker_color=colors,
            name='Volume',
            opacity=0.7
        ),
        row=2, col=1
    )

    # Volume MA
    vol_ma = volume.rolling(window=10).mean()
    fig.add_trace(
        go.Scatter(
            x=vol_ma.index,
            y=vol_ma,
            mode='lines',
            name='Volume MA',
            line=dict(color='orange', width=1.5)
        ),
        row=2, col=1
    )

    # Update layout
    fig.update_layout(
        height=700,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=50, t=50, b=50)
    )

    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig


def format_number(value, prefix="", suffix=""):
    """Format number with K/M/B suffix."""
    if value is None or pd.isna(value):
        return "N/A"
    if value >= 1e12:
        return f"{prefix}{value/1e12:.1f}T{suffix}"
    if value >= 1e9:
        return f"{prefix}{value/1e9:.1f}B{suffix}"
    if value >= 1e6:
        return f"{prefix}{value/1e6:.1f}M{suffix}"
    if value >= 1e3:
        return f"{prefix}{value/1e3:.1f}K{suffix}"
    return f"{prefix}{value:,.0f}{suffix}"


def main():
    st.title("📉 Weinstein Stage 4→1 Screener")
    st.markdown("*Identify stocks forming quality bases after significant declines*")

    # Create tabs
    tab_current, tab_edge, tab_historical, tab_feedback = st.tabs([
        "📊 Current Candidates",
        "🎯 Edge Analysis",
        "📜 Historical Examples",
        "🏷️ Signal Feedback"
    ])

    # Sidebar filters
    st.sidebar.header("Filters")

    # Base Quality filters (NEW - primary)
    st.sidebar.subheader("Base Quality")

    min_base_quality = st.sidebar.slider(
        "Min Base Quality Score",
        min_value=0, max_value=100, value=50, step=5,
        help="Overall base quality (volatility contraction + volume dryup + box formation)"
    )

    require_vol_contraction = st.sidebar.checkbox(
        "Volatility Contracting",
        value=False,
        help="ATR/Bollinger bands narrowing"
    )

    require_volume_dryup = st.sidebar.checkbox(
        "Volume Drying Up",
        value=False,
        help="Volume declining during base"
    )

    max_box_height = st.sidebar.slider(
        "Max Box Height (%)",
        min_value=10, max_value=60, value=35, step=5,
        help="Maximum trading range width (tighter = better base)"
    )

    # Technical filters (secondary)
    st.sidebar.subheader("Technical")

    min_decline = st.sidebar.slider(
        "Min Decline from Peak (%)",
        min_value=20, max_value=90, value=30, step=5,
        help="Minimum % decline from all-time high"
    )

    min_duration = st.sidebar.slider(
        "Min Stage 4 Duration (weeks)",
        min_value=12, max_value=104, value=16, step=4,
        help="Minimum weeks in decline stage"
    )

    volume_filter = st.sidebar.multiselect(
        "Volume Pattern",
        options=['accumulation', 'neutral', 'distribution'],
        default=['accumulation', 'neutral'],
        help="Filter by volume pattern"
    )

    min_confidence = st.sidebar.slider(
        "Min Confidence Score",
        min_value=0, max_value=100, value=40, step=5,
        help="Minimum confidence score for Stage 4→1 transition"
    )

    # Fundamental filters
    st.sidebar.subheader("Fundamentals")

    fundamentals = get_fundamentals_data()
    sectors = get_unique_sectors(fundamentals) if fundamentals else []

    selected_sectors = st.sidebar.multiselect(
        "Sectors",
        options=['All'] + sectors,
        default=['All'],
        help="Filter by sector"
    )
    if 'All' in selected_sectors:
        selected_sectors = None

    min_mkt_cap = st.sidebar.selectbox(
        "Min Market Cap",
        options=[0, 100_000_000, 500_000_000, 1_000_000_000, 10_000_000_000],
        format_func=lambda x: format_number(x, prefix="$") if x > 0 else "Any",
        index=1,
        help="Minimum market capitalization"
    )

    min_avg_vol = st.sidebar.selectbox(
        "Min Avg Volume",
        options=[0, 100_000, 500_000, 1_000_000, 5_000_000],
        format_func=lambda x: format_number(x) if x > 0 else "Any",
        index=2,
        help="Minimum average daily volume"
    )

    # Action buttons
    st.sidebar.divider()

    col1, col2 = st.sidebar.columns(2)
    with col1:
        run_scan = st.button("🔍 Run Scan", type="primary", use_container_width=True)
    with col2:
        clear_cache = st.button("🗑️ Clear Cache", use_container_width=True)

    if clear_cache:
        st.cache_data.clear()
        st.success("Cache cleared!")
        st.rerun()

    # =====================================================================
    # TAB 1: Current Candidates
    # =====================================================================
    with tab_current:
        # Main content area
        if run_scan or 'results' not in st.session_state:
            with st.spinner("Scanning stocks... This may take a few minutes."):
                results = run_full_scan()
                st.session_state['results'] = results
                st.session_state['last_scan'] = datetime.now()

        if 'results' in st.session_state:
            results = st.session_state['results']

            # Apply filters - NEW: Include base quality filters
            candidates = filter_stage4_to_stage1(results, min_confidence=min_confidence)
            candidates = filter_results(
                candidates,
                min_decline_pct=-min_decline,
                min_duration_weeks=min_duration,
                volume_patterns=volume_filter if volume_filter else None,
                min_market_cap=min_mkt_cap if min_mkt_cap > 0 else None,
                min_avg_volume=min_avg_vol if min_avg_vol > 0 else None,
                sectors=selected_sectors
            )

            # NEW: Apply base quality filters
            if min_base_quality > 0:
                candidates = [c for c in candidates if c.base_quality >= min_base_quality]
            if require_vol_contraction:
                candidates = [c for c in candidates if c.volatility_contracting]
            if require_volume_dryup:
                candidates = [c for c in candidates if c.volume_drying]
            if max_box_height < 60:
                candidates = [c for c in candidates if c.box_height_pct <= max_box_height or c.box_height_pct == 0]

            candidates = rank_by_confidence(candidates)

            # Stats row - Updated with base quality metrics
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Total Scanned", len(results))
            with col2:
                st.metric("Quality Bases", len(candidates))
            with col3:
                if candidates:
                    avg_base = sum(c.base_quality for c in candidates) / len(candidates)
                    st.metric("Avg Base Quality", f"{avg_base:.0f}")
                else:
                    st.metric("Avg Base Quality", "N/A")
            with col4:
                if candidates:
                    avg_conf = sum(c.confidence for c in candidates) / len(candidates)
                    st.metric("Avg Confidence", f"{avg_conf:.1f}%")
                else:
                    st.metric("Avg Confidence", "N/A")
            with col5:
                if 'last_scan' in st.session_state:
                    st.metric("Last Scan", st.session_state['last_scan'].strftime("%H:%M"))

            st.divider()

            if not candidates:
                st.warning("No candidates found matching your criteria. Try adjusting the filters (especially Base Quality score).")
            else:
                # Results table
                st.subheader(f"Quality Bottoming Patterns ({len(candidates)})")

                # Convert to DataFrame for display
                df = results_to_dataframe(candidates)

                # Select columns for display - NEW: Include base quality metrics
                display_cols = [
                    'symbol', 'base_quality', 'confidence', 'box_height_pct',
                    'decline_pct', 'current_price'
                ]
                if 'sector' in df.columns:
                    display_cols.append('sector')
                if 'market_cap_fmt' in df.columns:
                    display_cols.append('market_cap_fmt')

                display_df = df[display_cols].copy()
                display_df.columns = [
                    'Symbol', 'Base Quality', 'Confidence', 'Box Height %',
                    'Decline %', 'Price'
                ] + (['Sector'] if 'sector' in display_cols else []) + \
                  (['Market Cap'] if 'market_cap_fmt' in display_cols else [])

                # Format columns
                display_df['Base Quality'] = display_df['Base Quality'].apply(lambda x: f"{x:.0f}")
                display_df['Confidence'] = display_df['Confidence'].apply(lambda x: f"{x:.1f}%")
                display_df['Box Height %'] = display_df['Box Height %'].apply(lambda x: f"{x:.1f}%")
                display_df['Decline %'] = display_df['Decline %'].apply(lambda x: f"{x:.1f}%")
                display_df['Price'] = display_df['Price'].apply(lambda x: f"${x:.2f}")

                # Display table with selection
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    height=400
                )

                # Export button
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Export to CSV",
                    data=csv,
                    file_name=f"weinstein_candidates_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )

                st.divider()

                # Detail view
                st.subheader("📊 Detail View")

                selected_symbol = st.selectbox(
                    "Select symbol to view chart",
                    options=[c.symbol for c in candidates],
                    format_func=lambda x: f"{x} - Base Quality: {next((c.base_quality for c in candidates if c.symbol == x), 0):.0f}"
                )

                if selected_symbol:
                    # Get the result for this symbol
                    result = next((c for c in candidates if c.symbol == selected_symbol), None)

                    if result:
                        # Score Breakdown Section
                        st.markdown("### Score Breakdown")
                        st.markdown("*How the confidence score is calculated (no double-counting)*")

                        # Visual score breakdown
                        col1, col2 = st.columns([2, 1])

                        with col1:
                            # Bar chart showing score components
                            breakdown_data = {
                                'Component': [
                                    f'Base Quality (70%)',
                                    f'WMA Slope (12%)',
                                    f'Rel. Strength (10%)',
                                    f'Decline (8%)',
                                ],
                                'Score': [
                                    result.base_quality * 0.70,
                                    result.slope_score * 0.12,
                                    result.rs_score * 100 * 0.10,
                                    result.decline_score * 0.08,
                                ]
                            }
                            import plotly.express as px
                            fig_breakdown = px.bar(
                                breakdown_data,
                                x='Score',
                                y='Component',
                                orientation='h',
                                title=f'Confidence Score: {result.confidence:.1f}%',
                                color='Score',
                                color_continuous_scale='Greens'
                            )
                            fig_breakdown.update_layout(
                                height=250,
                                showlegend=False,
                                xaxis_title="Contribution to Score",
                                yaxis_title="",
                                coloraxis_showscale=False
                            )
                            st.plotly_chart(fig_breakdown, use_container_width=True)

                        with col2:
                            st.markdown("**Base Quality Components:**")
                            st.write(f"• Vol Contraction: {result.contraction_score:.0f}")
                            st.write(f"• Volume Dry-up: {result.dryup_score:.0f}")
                            st.write(f"• Box Formation: {result.box_score:.0f}")
                            st.markdown("---")
                            st.write(f"**Total Base Quality: {result.base_quality:.0f}**")

                        st.markdown("---")

                        # Base Quality Indicators
                        st.markdown("**Base Quality Indicators**")
                        col1, col2, col3, col4, col5 = st.columns(5)
                        with col1:
                            st.metric("Base Quality", f"{result.base_quality:.0f}/100")
                        with col2:
                            vol_status = "✅" if result.volatility_contracting else "❌"
                            st.metric("Vol Contracting", vol_status)
                        with col3:
                            dry_status = "✅" if result.volume_drying else "❌"
                            st.metric("Volume Drying", dry_status)
                        with col4:
                            st.metric("Box Height", f"{result.box_height_pct:.1f}%")
                        with col5:
                            st.metric("Up/Down Vol", f"{result.up_down_vol_ratio:.2f}")

                        # Support/Resistance levels
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Support", f"${result.support_level:.2f}")
                        with col2:
                            st.metric("Resistance", f"${result.resistance_level:.2f}")
                        with col3:
                            st.metric("ATR Change", f"{result.atr_change_pct:.1f}%")
                        with col4:
                            st.metric("Confidence", f"{result.confidence:.1f}%")

                        st.markdown("---")
                        st.markdown("**Price & Decline Metrics**")

                        # Price metrics
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Peak Price", f"${result.peak_price:.2f}")
                        with col2:
                            st.metric("Trough Price", f"${result.trough_price:.2f}")
                        with col3:
                            st.metric("Current Price", f"${result.current_price:.2f}")
                        with col4:
                            st.metric("Decline", f"{result.decline_pct:.1f}%")

                        # Load fresh data for chart
                        with st.spinner(f"Loading chart data for {selected_symbol}..."):
                            stock_data = load_symbol(selected_symbol, prefer_cached=True)

                            if stock_data is not None:
                                fig = create_stock_chart(selected_symbol, stock_data)
                                if fig:
                                    st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.error(f"Could not load data for {selected_symbol}")

                        # Refresh button
                        if st.button(f"🔄 Refresh {selected_symbol} with live data"):
                            with st.spinner("Fetching fresh data..."):
                                stock_data = load_symbol(selected_symbol, refresh=True)
                                if stock_data is not None:
                                    fig = create_stock_chart(selected_symbol, stock_data)
                                    if fig:
                                        st.plotly_chart(fig, use_container_width=True)
                                else:
                                    st.error("Could not fetch fresh data")

    # =====================================================================
    # TAB 2: Edge Analysis - Probability-Weighted Trading Signals
    # =====================================================================
    with tab_edge:
        st.subheader("🎯 Edge Analysis")
        st.markdown("""
        *Probability-weighted scoring based on backtested patterns. Higher edge scores = better setups.*

        **Backtest Results:** 75% win rate, +25.7% avg winner, -35.9% avg loser
        """)

        # Need results from session state
        if 'results' not in st.session_state:
            st.info("Run a scan first in the 'Current Candidates' tab to see edge analysis")
        else:
            results = st.session_state['results']
            candidates = filter_stage4_to_stage1(results, min_confidence=30)

            if not candidates:
                st.warning("No Stage 4→1 candidates found. Try adjusting filters.")
            else:
                # Calculate edge scores for all candidates
                edge_scores = []
                benchmark_data = load_benchmark()

                with st.spinner("Calculating edge scores..."):
                    failed_symbols = []
                    for r in candidates[:50]:  # Limit for performance
                        try:
                            df = load_symbol(r.symbol, prefer_cached=True)
                            if df is not None:
                                # Build metrics dict from ScreenResult
                                metrics = {
                                    'base_quality': r.base_quality,
                                    'decline_pct': r.decline_pct,
                                    'box_height_pct': r.box_height_pct,
                                    'volatility_contracting': r.volatility_contracting,
                                    'volume_drying': r.volume_drying,
                                    'wma_slope': r.wma_slope,
                                    'support_level': r.support_level,
                                    'resistance_level': r.resistance_level,
                                    'current_price': r.current_price,
                                    'rs_score': r.rs_score,
                                }
                                edge = analyze_edge(r.symbol, df, metrics)
                                edge_scores.append(edge)
                            else:
                                failed_symbols.append(r.symbol)
                        except Exception as e:
                            failed_symbols.append(f"{r.symbol}: {str(e)[:50]}")
                            continue

                    if failed_symbols:
                        st.warning(f"Could not calculate edge for {len(failed_symbols)} symbols")

                if edge_scores:
                    # Rank by edge
                    ranked = rank_by_edge(edge_scores)

                    # Signal strength filter
                    st.markdown("### Filter by Signal Strength")
                    signal_filter = st.multiselect(
                        "Show signals",
                        options=['elite', 'strong', 'moderate', 'weak'],
                        default=['elite', 'strong'],
                        key="signal_filter"
                    )

                    filtered_edges = [e for e in ranked if e.signal_strength.value in signal_filter]

                    # Summary metrics
                    col1, col2, col3, col4 = st.columns(4)
                    elite_count = len([e for e in filtered_edges if e.signal_strength == SignalStrength.ELITE])
                    strong_count = len([e for e in filtered_edges if e.signal_strength == SignalStrength.STRONG])
                    actionable = filter_actionable(filtered_edges)
                    avg_win_rate = sum(e.expected_win_rate for e in filtered_edges) / len(filtered_edges) if filtered_edges else 0

                    with col1:
                        st.metric("Elite Signals", elite_count, help="90%+ expected win rate")
                    with col2:
                        st.metric("Strong Signals", strong_count, help="75-90% expected win rate")
                    with col3:
                        st.metric("Actionable Now", len(actionable), help="Ready for entry (not watchlist)")
                    with col4:
                        st.metric("Avg Win Rate", f"{avg_win_rate:.0f}%")

                    # Main table
                    st.markdown("### Ranked Candidates")

                    # Create display dataframe
                    display_data = []
                    for e in filtered_edges:
                        row = {
                            'Symbol': e.symbol,
                            'Signal': e.signal_strength.value.upper(),
                            'Edge Score': f"{e.edge_score:.0f}",
                            'Win Rate': f"{e.expected_win_rate:.0f}%",
                            'Entry': e.entry_trigger.value.upper(),
                            'Stop Loss': f"${e.stop_loss:.2f} ({e.stop_loss_pct:.1f}%)",
                            'R:R': f"{e.risk_reward_ratio:.1f}:1",
                            'Position Size': f"{e.suggested_position_size*100:.0f}%",
                            'Breakout Prox.': f"{e.breakout_proximity:.0f}%",
                            'Volume': e.volume_trend,
                        }

                        # Add ML prediction using Ensemble Classifier (preferred) or old classifier
                        if _ensemble is not None:
                            try:
                                # Build features for ensemble classifier
                                vol_trend_map = {'accumulating': 1, 'neutral': 0, 'distributing': -1}
                                ensemble_features = {
                                    'base_quality': e.base_quality,
                                    'box_height_pct': e.box_height_pct,
                                    'volatility_contracting': e.volatility_contracting,
                                    'volume_drying': e.volume_drying,
                                    'decline_pct': e.decline_pct,
                                    'decline_duration_weeks': e.days_in_base // 7 if e.days_in_base else 26,
                                    'wma_slope': 0,
                                    'volume_ratio': 1.0,
                                    'up_down_volume_ratio': 1.2 if e.volume_trend == 'accumulating' else 0.8,
                                    'higher_lows': 1 if e.breakout_proximity > 50 else 0,
                                    'support_tests': 2,
                                    'rs_score': 50,
                                    'sector_momentum': 0,
                                    'rsi_14': 50,
                                    'price_vs_wma_pct': 0,
                                }
                                ensemble_pred = _ensemble.predict(e.symbol, ensemble_features)

                                # Format with confidence indicator
                                conf_icon = {
                                    ConfidenceLevel.HIGH: '●',
                                    ConfidenceLevel.MEDIUM: '◐',
                                    ConfidenceLevel.LOW: '○',
                                    ConfidenceLevel.UNKNOWN: '?',
                                }.get(ensemble_pred.confidence, '?')

                                pred_icon = '✓' if ensemble_pred.prediction == 'BREAKOUT' else '⚠'
                                row['Ensemble'] = f"{pred_icon} {ensemble_pred.probability*100:.0f}% {conf_icon}"
                                row['Confidence'] = ensemble_pred.confidence.value

                            except Exception as ens_err:
                                logger.debug(f"Ensemble prediction failed for {e.symbol}: {ens_err}")
                                row['Ensemble'] = "N/A"
                                row['Confidence'] = "N/A"

                        elif _classifier is not None:
                            # Fallback to old classifier
                            try:
                                vol_trend_map = {'accumulating': 1, 'neutral': 0, 'distributing': -1}
                                vol_trend_numeric = vol_trend_map.get(e.volume_trend, 0)

                                ml_features = {
                                    'base_quality': e.base_quality,
                                    'box_height_pct': e.box_height_pct,
                                    'volatility_contracting': 1 if e.volatility_contracting else 0,
                                    'volume_drying': 1 if e.volume_drying else 0,
                                    'decline_pct': e.decline_pct,
                                    'decline_duration_weeks': e.days_in_base // 7 if e.days_in_base else 26,
                                    'wma_slope': 0,
                                    'wma_slope_change': 0,
                                    'price_vs_wma_pct': 0,
                                    'volume_ratio': 1.0,
                                    'up_down_volume_ratio': 1.2 if e.volume_trend == 'accumulating' else 0.8,
                                    'volume_trend': vol_trend_numeric,
                                    'higher_lows': 1 if e.breakout_proximity > 50 else 0,
                                    'support_tests': 2,
                                    'resistance_distance_pct': 100 - e.breakout_proximity,
                                    'rs_score': 50,
                                    'roc_5': 0,
                                    'roc_10': 0,
                                    'rsi_14': 50,
                                }
                                pred, prob, risks = _classifier.predict(ml_features)
                                row['Ensemble'] = f"{'✓' if pred == 'BREAKOUT' else '⚠'} {prob*100:.0f}% (old)"
                                row['Confidence'] = "N/A"
                            except Exception as ml_err:
                                logger.debug(f"ML prediction failed for {e.symbol}: {ml_err}")
                                row['Ensemble'] = "N/A"
                                row['Confidence'] = "N/A"
                        else:
                            row['Ensemble'] = "N/A"
                            row['Confidence'] = "N/A"

                        display_data.append(row)

                    if display_data:
                        edge_df = pd.DataFrame(display_data)

                        # Color code by signal strength
                        def highlight_signal(val):
                            if val == 'ELITE':
                                return 'background-color: #28a745; color: white'
                            elif val == 'STRONG':
                                return 'background-color: #17a2b8; color: white'
                            elif val == 'MODERATE':
                                return 'background-color: #ffc107; color: black'
                            return ''

                        st.dataframe(
                            edge_df.style.applymap(highlight_signal, subset=['Signal']),
                            use_container_width=True,
                            height=400
                        )

                        # Detailed view for selected symbol
                        st.markdown("---")
                        st.markdown("### Trade Plan Generator")

                        selected_edge_symbol = st.selectbox(
                            "Select symbol for detailed trade plan",
                            options=[e.symbol for e in filtered_edges],
                            key="edge_symbol"
                        )

                        if selected_edge_symbol:
                            selected_edge = next((e for e in filtered_edges if e.symbol == selected_edge_symbol), None)
                            if selected_edge:
                                col1, col2 = st.columns([1, 1])

                                with col1:
                                    # Trade plan
                                    trade_plan = generate_trade_plan(selected_edge)
                                    st.code(trade_plan, language="")

                                with col2:
                                    # Breakout alert check
                                    df = load_symbol(selected_edge_symbol, prefer_cached=True)
                                    if df is not None:
                                        alert = check_breakout_confirmation(
                                            df, selected_edge.resistance_level
                                        )
                                        alert.symbol = selected_edge_symbol

                                        st.markdown("### Breakout Status")

                                        # Alert indicator
                                        if alert.alert_type == 'confirmed':
                                            st.success(f"🚀 {alert.message}")
                                        elif alert.alert_type == 'testing':
                                            st.warning(f"⚡ {alert.message}")
                                        elif alert.alert_type == 'approaching':
                                            st.info(f"👀 {alert.message}")
                                        else:
                                            st.error(f"⚠️ {alert.message}")

                                        st.markdown(f"""
                                        - **Current Price:** ${alert.current_price:.2f}
                                        - **Resistance:** ${alert.resistance_level:.2f}
                                        - **Volume Confirmation:** {'Yes' if alert.volume_confirmation else 'No'}
                                        - **WMA Turning Up:** {'Yes' if alert.wma_slope_turning else 'No'}
                                        """)

                                        # Show chart
                                        fig = create_stock_chart(selected_edge_symbol, df)
                                        if fig:
                                            st.plotly_chart(fig, use_container_width=True)

                    # Portfolio risk calculator
                    st.markdown("---")
                    st.markdown("### Portfolio Risk Calculator")

                    portfolio_value = st.number_input(
                        "Portfolio Value ($)",
                        min_value=1000,
                        max_value=10000000,
                        value=100000,
                        step=10000,
                        key="portfolio_value"
                    )

                    selected_for_portfolio = st.multiselect(
                        "Select positions to analyze",
                        options=[e.symbol for e in filtered_edges],
                        default=[e.symbol for e in filtered_edges[:3]] if len(filtered_edges) >= 3 else [e.symbol for e in filtered_edges],
                        key="portfolio_selection"
                    )

                    if selected_for_portfolio:
                        portfolio_edges = [e for e in filtered_edges if e.symbol in selected_for_portfolio]
                        risk_metrics = calculate_portfolio_risk(portfolio_edges, portfolio_value)

                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Positions", risk_metrics['total_positions'])
                        with col2:
                            st.metric("Total Risk", f"${risk_metrics['total_risk_dollars']:,.0f}")
                        with col3:
                            st.metric("Risk %", f"{risk_metrics['total_risk_pct']:.1f}%")
                        with col4:
                            st.metric("Avg Win Rate", f"{risk_metrics['avg_expected_win_rate']:.0f}%")
                else:
                    st.warning("Could not calculate edge scores for candidates")

    # =====================================================================
    # TAB 3: Historical Examples
    # =====================================================================
    with tab_historical:
        st.subheader("📜 Historical Stage 4→1 Patterns")
        st.markdown("*Past patterns that completed - showing what happened afterward*")

        # Symbol selection for historical analysis
        all_tickers = get_tickers_from_csv()
        hist_symbol = st.selectbox(
            "Select symbol to view historical patterns",
            options=all_tickers[:100] if all_tickers else [],  # Limit to first 100 for performance
            key="hist_symbol"
        )

        if hist_symbol:
            with st.spinner(f"Scanning {hist_symbol} history for patterns..."):
                historical_patterns = scan_symbol_history(hist_symbol)

            if historical_patterns:
                # Calculate stats
                stats = calculate_backtest_stats(historical_patterns)

                # Display stats
                st.markdown("### Pattern Statistics")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Patterns", stats['total_patterns'])
                with col2:
                    st.metric("Win Rate", f"{stats['win_rate']:.1f}%")
                with col3:
                    st.metric("Avg Gain", f"{stats['avg_gain_pct']:.1f}%")
                with col4:
                    st.metric("Avg Weeks to Breakout", f"{stats['avg_weeks_to_breakout']:.0f}")

                # Outcome breakdown
                st.markdown("### Outcome Breakdown")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Breakouts ✅", stats['breakouts'])
                with col2:
                    st.metric("Failed ❌", stats['failed'])
                with col3:
                    st.metric("Still Basing ⏳", stats['still_basing'])
                with col4:
                    st.metric("Unknown", stats['unknown'])

                st.divider()

                # Patterns table
                st.markdown("### Historical Patterns")
                hist_df = patterns_to_dataframe(historical_patterns)

                if not hist_df.empty:
                    # Select display columns
                    display_cols = ['pattern_date', 'pattern_price', 'base_quality',
                                    'outcome', 'breakout_date', 'max_gain_pct', 'weeks_to_breakout']
                    display_cols = [c for c in display_cols if c in hist_df.columns]

                    hist_display = hist_df[display_cols].copy()

                    # Format columns
                    if 'pattern_price' in hist_display.columns:
                        hist_display['pattern_price'] = hist_display['pattern_price'].apply(
                            lambda x: f"${x:.2f}" if pd.notna(x) else "N/A"
                        )
                    if 'base_quality' in hist_display.columns:
                        hist_display['base_quality'] = hist_display['base_quality'].apply(
                            lambda x: f"{x:.0f}" if pd.notna(x) else "N/A"
                        )
                    if 'max_gain_pct' in hist_display.columns:
                        hist_display['max_gain_pct'] = hist_display['max_gain_pct'].apply(
                            lambda x: f"{x:.1f}%" if pd.notna(x) else "N/A"
                        )

                    # Rename columns for display
                    hist_display.columns = ['Pattern Date', 'Pattern Price', 'Base Quality',
                                            'Outcome', 'Breakout Date', 'Max Gain %', 'Weeks to Breakout'][:len(display_cols)]

                    st.dataframe(hist_display, use_container_width=True)

                    # Chart for selected pattern
                    if len(historical_patterns) > 0:
                        st.divider()
                        st.markdown("### Pattern Chart")

                        stock_data = load_symbol(hist_symbol, prefer_cached=True)
                        if stock_data is not None:
                            fig = create_stock_chart(hist_symbol, stock_data)
                            if fig:
                                # Add markers for pattern dates
                                for p in historical_patterns:
                                    fig.add_vline(
                                        x=p.pattern_date,
                                        line_dash="dash",
                                        line_color="purple",
                                        annotation_text=f"Pattern ({p.outcome})",
                                        row=1, col=1
                                    )
                                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(f"No historical Stage 4→1 patterns found for {hist_symbol} in the past 5 years.")

        # Batch historical scan option
        st.divider()
        with st.expander("🔍 Batch Historical Scan"):
            st.markdown("Scan multiple symbols for historical patterns to calculate overall win rates.")

            num_symbols = st.slider("Number of symbols to scan", 10, 100, 25)
            if st.button("Run Batch Historical Scan"):
                all_patterns = []
                tickers = all_tickers[:num_symbols] if all_tickers else []

                progress = st.progress(0)
                for i, symbol in enumerate(tickers):
                    patterns = scan_symbol_history(symbol)
                    all_patterns.extend(patterns)
                    progress.progress((i + 1) / len(tickers))

                if all_patterns:
                    batch_stats = calculate_backtest_stats(all_patterns)
                    st.success(f"Found {batch_stats['total_patterns']} patterns across {num_symbols} symbols")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Overall Win Rate", f"{batch_stats['win_rate']:.1f}%")
                    with col2:
                        st.metric("Avg Max Gain", f"{batch_stats['avg_gain_pct']:.1f}%")
                    with col3:
                        st.metric("Avg Weeks to Breakout", f"{batch_stats['avg_weeks_to_breakout']:.0f}")
                else:
                    st.warning("No historical patterns found in the scanned symbols.")

    # =====================================================================
    # TAB 4: Signal Feedback - Human-in-the-Loop Active Learning
    # =====================================================================
    with tab_feedback:
        st.subheader("🏷️ Signal Feedback")
        st.markdown("""
        *Train the model to learn YOUR trading style by labeling signals.*

        Review signals, mark them as valid or flawed, and periodically retrain
        the model with your "Gold Standard" dataset.
        """)

        # Feedback statistics
        feedback_summary = get_feedback_summary()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Labeled", feedback_summary.get('total_labeled', 0))
        with col2:
            st.metric("Valid Breakouts", feedback_summary.get('valid_breakout', 0))
        with col3:
            st.metric("Loose Bases", feedback_summary.get('loose_base', 0))
        with col4:
            st.metric("Data Errors", feedback_summary.get('data_error', 0))

        st.divider()

        # Two-column layout: Review Queue and Label Signal
        col_review, col_label = st.columns([2, 1])

        with col_review:
            st.markdown("### Signals Awaiting Review")

            # Get review queue
            review_days = st.slider(
                "Days to look back",
                min_value=7, max_value=90, value=30,
                key="review_days"
            )

            review_queue = get_review_queue(
                days_back=review_days,
                min_confidence=30,
                limit=50
            )

            if review_queue:
                # Convert to DataFrame for display
                review_df = pd.DataFrame(review_queue)

                # Select columns for display
                display_cols = ['symbol', 'confidence', 'base_quality', 'signal_date']
                display_cols = [c for c in display_cols if c in review_df.columns]

                if display_cols:
                    st.dataframe(
                        review_df[display_cols],
                        use_container_width=True,
                        height=300
                    )
                else:
                    st.info("No signals in review queue")
            else:
                st.info("No signals awaiting review. Run a scan first!")

        with col_label:
            st.markdown("### Label a Signal")

            # Manual symbol entry or select from review queue
            if review_queue:
                review_symbols = [r.get('symbol', '') for r in review_queue if r.get('symbol')]
                selected_review = st.selectbox(
                    "Select from review queue",
                    options=[''] + review_symbols,
                    key="review_select"
                )
                manual_symbol = st.text_input(
                    "Or enter symbol manually",
                    value=selected_review,
                    key="manual_symbol"
                )
            else:
                manual_symbol = st.text_input(
                    "Enter symbol to label",
                    key="manual_symbol"
                )

            if manual_symbol:
                st.markdown(f"**Labeling: {manual_symbol.upper()}**")

                # Label buttons in a clean layout
                st.markdown("#### Quick Labels")

                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button("👍 Valid Breakout", key="btn_valid", use_container_width=True):
                        success = record_signal_feedback(
                            symbol=manual_symbol.upper(),
                            label=FeedbackLabel.VALID_BREAKOUT,
                            notes="Marked via dashboard"
                        )
                        if success:
                            st.success(f"✅ {manual_symbol.upper()} labeled as Valid Breakout")
                            st.rerun()
                        else:
                            st.error("Failed to record feedback")

                    if st.button("👍 Valid Base", key="btn_base", use_container_width=True):
                        success = record_signal_feedback(
                            symbol=manual_symbol.upper(),
                            label=FeedbackLabel.VALID_BASE,
                            notes="Marked via dashboard"
                        )
                        if success:
                            st.success(f"✅ {manual_symbol.upper()} labeled as Valid Base")
                            st.rerun()
                        else:
                            st.error("Failed to record feedback")

                with col_b:
                    if st.button("👎 Loose Base", key="btn_loose", use_container_width=True):
                        success = record_signal_feedback(
                            symbol=manual_symbol.upper(),
                            label=FeedbackLabel.LOOSE_BASE,
                            notes="Marked via dashboard"
                        )
                        if success:
                            st.success(f"⚠️ {manual_symbol.upper()} labeled as Loose Base")
                            st.rerun()
                        else:
                            st.error("Failed to record feedback")

                    if st.button("👎 Data Error", key="btn_error", use_container_width=True):
                        success = record_signal_feedback(
                            symbol=manual_symbol.upper(),
                            label=FeedbackLabel.DATA_ERROR,
                            notes="Marked via dashboard"
                        )
                        if success:
                            st.success(f"⚠️ {manual_symbol.upper()} labeled as Data Error")
                            st.rerun()
                        else:
                            st.error("Failed to record feedback")

                # Additional labels in expander
                with st.expander("More Labels"):
                    col_c, col_d = st.columns(2)
                    with col_c:
                        if st.button("❌ False Signal", key="btn_false", use_container_width=True):
                            success = record_signal_feedback(
                                symbol=manual_symbol.upper(),
                                label=FeedbackLabel.FALSE_SIGNAL,
                                notes="Marked via dashboard"
                            )
                            if success:
                                st.success(f"❌ {manual_symbol.upper()} labeled as False Signal")
                                st.rerun()

                        if st.button("📉 Failed Breakout", key="btn_failed", use_container_width=True):
                            success = record_signal_feedback(
                                symbol=manual_symbol.upper(),
                                label=FeedbackLabel.FAILED_BREAKOUT,
                                notes="Marked via dashboard"
                            )
                            if success:
                                st.success(f"📉 {manual_symbol.upper()} labeled as Failed Breakout")
                                st.rerun()

                    with col_d:
                        if st.button("🐻 Bear Market Trap", key="btn_bear", use_container_width=True):
                            success = record_signal_feedback(
                                symbol=manual_symbol.upper(),
                                label=FeedbackLabel.BEAR_MARKET_TRAP,
                                notes="Marked via dashboard"
                            )
                            if success:
                                st.success(f"🐻 {manual_symbol.upper()} labeled as Bear Market Trap")
                                st.rerun()

                        if st.button("⏭️ Skip", key="btn_skip", use_container_width=True):
                            success = record_signal_feedback(
                                symbol=manual_symbol.upper(),
                                label=FeedbackLabel.SKIPPED,
                                notes="Skipped via dashboard"
                            )
                            if success:
                                st.info(f"⏭️ {manual_symbol.upper()} skipped")
                                st.rerun()

                # Show chart for the selected symbol
                st.markdown("---")
                st.markdown("#### Signal Chart")
                stock_data = load_symbol(manual_symbol.upper(), prefer_cached=True)
                if stock_data is not None:
                    fig = create_stock_chart(manual_symbol.upper(), stock_data)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning(f"Could not load chart for {manual_symbol.upper()}")

        st.divider()

        # Model Retraining Section
        st.markdown("### Model Retraining")
        st.markdown("""
        Retrain the pattern classifier using your labeled feedback.
        This creates a personalized model tuned to YOUR definition of quality bases.
        """)

        col_train1, col_train2 = st.columns([2, 1])

        with col_train1:
            min_samples = st.number_input(
                "Minimum labeled samples required",
                min_value=10, max_value=500, value=50,
                help="Model needs at least this many labels to train effectively"
            )

            if st.button("🔄 Retrain Model", type="primary"):
                with st.spinner("Retraining model with feedback data..."):
                    result = retrain_with_feedback(min_samples=min_samples)

                if result.get('status') == 'success':
                    st.success(f"""
                    ✅ Model retrained successfully!
                    - Training samples: {result.get('train_size', 0)}
                    - Test samples: {result.get('test_size', 0)}
                    - Test Accuracy: {result.get('test_accuracy', 0)*100:.1f}%
                    - Feature count: {result.get('feature_count', 0)}
                    """)
                elif result.get('status') == 'insufficient_data':
                    st.warning(f"""
                    ⚠️ Not enough labeled data to retrain.
                    - Current labels: {result.get('available', 0)}
                    - Required: {result.get('required', min_samples)}
                    - Need {result.get('required', min_samples) - result.get('available', 0)} more labels
                    """)
                else:
                    st.error(f"❌ Retraining failed: {result.get('error', 'Unknown error')}")

        with col_train2:
            st.markdown("**Label Distribution**")
            if feedback_summary.get('total_labeled', 0) > 0:
                # Show pie chart of label distribution
                import plotly.express as px
                label_counts = {
                    'Valid Breakout': feedback_summary.get('valid_breakout', 0),
                    'Valid Base': feedback_summary.get('valid_base', 0),
                    'Loose Base': feedback_summary.get('loose_base', 0),
                    'False Signal': feedback_summary.get('false_signal', 0),
                    'Failed Breakout': feedback_summary.get('failed_breakout', 0),
                    'Bear Trap': feedback_summary.get('bear_market_trap', 0),
                    'Data Error': feedback_summary.get('data_error', 0),
                }
                # Filter out zeros
                label_counts = {k: v for k, v in label_counts.items() if v > 0}

                if label_counts:
                    fig_pie = px.pie(
                        values=list(label_counts.values()),
                        names=list(label_counts.keys()),
                        title="Label Distribution",
                        color_discrete_sequence=px.colors.qualitative.Set3
                    )
                    fig_pie.update_layout(height=250, margin=dict(t=30, b=0, l=0, r=0))
                    st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.info("No labels yet")
            else:
                st.info("Start labeling signals to see distribution")

    # Stage legend
    with st.expander("📖 Base Quality & Stage Guide"):
        st.markdown("""
        ### What is Base Quality?

        Base Quality (0-100) measures how well-formed a stock's consolidation pattern is.
        **Higher scores = better bases = lower risk entries.**

        The score combines three key components:

        | Component | Weight | What It Measures |
        |-----------|--------|------------------|
        | **Volatility Contraction** | 35% | ATR declining, Bollinger Bands narrowing - classic VCP pattern |
        | **Volume Dry-Up** | 30% | Volume declining during base, spikes on up days (accumulation) |
        | **Box Formation** | 35% | Defined support/resistance with price oscillating between them |

        ### Key Metrics Explained

        - **Box Height %**: Trading range width. <25% = tight base (ideal), >40% = loose/volatile
        - **ATR Change %**: Negative = volatility contracting (good), Positive = still volatile
        - **Up/Down Vol Ratio**: >1.2 = more volume on up days (accumulation), <0.8 = distribution
        - **Support/Resistance**: Defined levels where price has bounced multiple times

        ### Stage Definitions

        | Stage | Name | Characteristics | Color |
        |-------|------|-----------------|-------|
        | 1 | Accumulation | Price oscillates around flat 30 WMA, tight base forming | 🟡 Yellow |
        | 2 | Advancing | Price above rising 30 WMA, uptrend confirmed | 🟢 Green |
        | 3 | Distribution | Price oscillates around flattening WMA after advance | 🟠 Orange |
        | 4 | Declining | Price below falling 30 WMA, downtrend confirmed | 🔴 Red |

        ### What Makes a Quality Stage 4→1 Transition

        1. **Volatility Contracting** - Each swing gets smaller (VCP-style)
        2. **Volume Drying Up** - Interest waning, weak hands selling
        3. **Defined Trading Range** - Clear support/resistance box
        4. **WMA Flattening** - 30 WMA slope approaching zero
        5. **Meaningful Prior Decline** - Stock is "washed out"

        ### Confidence Score (NEW v2)

        - **Base Quality** (50%): Overall consolidation quality
        - **Volatility Contraction** (12%): ATR declining
        - **Volume Dry-Up** (10%): Volume pattern
        - **Box Formation** (8%): Defined trading range
        - **WMA Slope** (8%): Flattening trend
        - **Relative Strength** (7%): RS turning up
        - **Decline Depth** (5%): Prior decline (less important now)
        """)


if __name__ == "__main__":
    main()
