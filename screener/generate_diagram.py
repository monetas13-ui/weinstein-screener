"""
Framework Diagram Generator

Generates visual architecture diagrams for the Weinstein Screener system.
Run this script to create PNG diagrams using matplotlib.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def create_system_architecture():
    """Create the main system architecture diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 20))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 20)
    ax.set_aspect('equal')
    ax.axis('off')

    # Colors
    colors = {
        'header': '#1a1a2e',
        'data_source': '#2d5a27',
        'data_layer': '#1e4d6b',
        'analysis': '#4a1942',
        'scanning': '#614a19',
        'intelligence': '#5c1a1a',
        'presentation': '#19475c',
        'arrow': '#00d4ff',
        'text': 'white',
        'border': '#00d4ff'
    }

    # Title
    ax.text(8, 19.5, 'WEINSTEIN STAGE 4->1 SCREENER',
            fontsize=20, fontweight='bold', ha='center', color=colors['arrow'])
    ax.text(8, 19, 'System Architecture', fontsize=12, ha='center', color='gray')

    # --- DATA SOURCES (Top) ---
    y_sources = 17.5
    sources = [
        ('GCS Bucket', 'Full History\n90 symbols', 3),
        ('Local Lake', 'Parquet Files\nYear partitioned', 8),
        ('yfinance API', 'Live Data\nRefresh', 13),
    ]

    for name, desc, x in sources:
        box = FancyBboxPatch((x-1.5, y_sources-0.5), 3, 1.5,
                             boxstyle="round,pad=0.05",
                             facecolor=colors['data_source'],
                             edgecolor=colors['border'], linewidth=2)
        ax.add_patch(box)
        ax.text(x, y_sources+0.5, name, fontsize=10, fontweight='bold',
                ha='center', va='center', color=colors['text'])
        ax.text(x, y_sources-0.1, desc, fontsize=8, ha='center', va='center',
                color='lightgray')

    # Arrow down
    ax.annotate('', xy=(8, 16.3), xytext=(8, 16.8),
                arrowprops=dict(arrowstyle='->', color=colors['arrow'], lw=2))

    # --- DATA LAYER ---
    y_data = 14.5
    ax.text(8, y_data+1.5, 'DATA ACQUISITION LAYER', fontsize=12,
            fontweight='bold', ha='center', color=colors['arrow'])

    data_modules = [
        ('config.py', 'WMA_PERIOD=30\nMIN_DECLINE=50%', 3),
        ('data_loader.py', 'load_symbol()\nbatch_load()', 8),
        ('fundamentals.py', 'market_cap\nsector', 13),
    ]

    for name, desc, x in data_modules:
        box = FancyBboxPatch((x-1.5, y_data-0.5), 3, 1.5,
                             boxstyle="round,pad=0.05",
                             facecolor=colors['data_layer'],
                             edgecolor=colors['border'], linewidth=2)
        ax.add_patch(box)
        ax.text(x, y_data+0.5, name, fontsize=9, fontweight='bold',
                ha='center', va='center', color=colors['text'], family='monospace')
        ax.text(x, y_data-0.1, desc, fontsize=7, ha='center', va='center',
                color='lightgray')

    # Arrow down
    ax.annotate('', xy=(8, 13.3), xytext=(8, 13.8),
                arrowprops=dict(arrowstyle='->', color=colors['arrow'], lw=2))

    # --- CORE ANALYSIS ---
    y_analysis = 11
    ax.text(8, y_analysis+1.8, 'CORE ANALYSIS ENGINE', fontsize=12,
            fontweight='bold', ha='center', color=colors['arrow'])

    # Main weinstein.py box
    box = FancyBboxPatch((5, y_analysis-0.5), 6, 2,
                         boxstyle="round,pad=0.05",
                         facecolor=colors['analysis'],
                         edgecolor=colors['border'], linewidth=2)
    ax.add_patch(box)
    ax.text(8, y_analysis+1, 'weinstein.py', fontsize=11, fontweight='bold',
            ha='center', va='center', color=colors['text'], family='monospace')
    ax.text(8, y_analysis+0.3, 'calculate_30wma()  |  detect_stage()  |  detect_transition()',
            fontsize=8, ha='center', va='center', color='lightgray')
    ax.text(8, y_analysis-0.2, 'volume_pattern()  |  relative_strength()',
            fontsize=8, ha='center', va='center', color='lightgray')

    # Stage boxes
    stages = [
        ('S1', 'Accumulation', '#ffff00', 2),
        ('S2', 'Advancing', '#00ff00', 5.5),
        ('S3', 'Distribution', '#ffa500', 9),
        ('S4', 'Declining', '#ff0000', 12.5),
    ]

    for stage, name, color, x in stages:
        box = FancyBboxPatch((x-0.8, y_analysis-2), 2.2, 1.2,
                             boxstyle="round,pad=0.02",
                             facecolor=color, alpha=0.3,
                             edgecolor=color, linewidth=2)
        ax.add_patch(box)
        ax.text(x+0.3, y_analysis-1.2, stage, fontsize=14, fontweight='bold',
                ha='center', va='center', color=color)
        ax.text(x+0.3, y_analysis-1.65, name, fontsize=7, ha='center',
                va='center', color='white')

    # Arrow down
    ax.annotate('', xy=(8, 8.3), xytext=(8, 8.8),
                arrowprops=dict(arrowstyle='->', color=colors['arrow'], lw=2))

    # --- SCANNING LAYER ---
    y_scan = 6.5
    ax.text(8, y_scan+1.5, 'SCANNING LAYER', fontsize=12,
            fontweight='bold', ha='center', color=colors['arrow'])

    scan_modules = [
        ('scanner.py', 'scan_all_tickers()\nfilter_stage4_to_1()\nScreenResult', 5),
        ('backtest.py', 'scan_historical()\ncalculate_stats()\nHistoricalPattern', 11),
    ]

    for name, desc, x in scan_modules:
        box = FancyBboxPatch((x-2, y_scan-0.5), 4, 1.5,
                             boxstyle="round,pad=0.05",
                             facecolor=colors['scanning'],
                             edgecolor=colors['border'], linewidth=2)
        ax.add_patch(box)
        ax.text(x, y_scan+0.5, name, fontsize=9, fontweight='bold',
                ha='center', va='center', color=colors['text'], family='monospace')
        ax.text(x, y_scan-0.15, desc, fontsize=7, ha='center', va='center',
                color='lightgray')

    # Arrow down
    ax.annotate('', xy=(8, 5.3), xytext=(8, 5.8),
                arrowprops=dict(arrowstyle='->', color=colors['arrow'], lw=2))

    # --- INTELLIGENCE LAYER ---
    y_intel = 3
    ax.text(8, y_intel+1.8, 'INTELLIGENCE LAYER (ML + Edge)', fontsize=12,
            fontweight='bold', ha='center', color='#e040fb')

    intel_modules = [
        ('edge_optimizer.py', 'analyze_edge()\nwin_rate\nposition_size', 5),
        ('pattern_classifier.py', 'ML Classifier\nBREAKOUT vs\nFALSE ALERT', 11),
    ]

    for name, desc, x in intel_modules:
        box = FancyBboxPatch((x-2, y_intel-0.5), 4, 1.5,
                             boxstyle="round,pad=0.05",
                             facecolor=colors['intelligence'],
                             edgecolor='#e040fb', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y_intel+0.5, name, fontsize=9, fontweight='bold',
                ha='center', va='center', color=colors['text'], family='monospace')
        ax.text(x, y_intel-0.15, desc, fontsize=7, ha='center', va='center',
                color='lightgray')

    # Signal strength indicators
    signals = [
        ('ELITE', '#00c853', 2),
        ('STRONG', '#00b0ff', 5.5),
        ('MODERATE', '#ffc107', 9),
        ('WEAK', '#757575', 12.5),
    ]

    for signal, color, x in signals:
        box = FancyBboxPatch((x-0.8, y_intel-1.8), 2.2, 0.8,
                             boxstyle="round,pad=0.02",
                             facecolor=color, alpha=0.8,
                             edgecolor='white', linewidth=1)
        ax.add_patch(box)
        ax.text(x+0.3, y_intel-1.4, signal, fontsize=8, fontweight='bold',
                ha='center', va='center', color='black' if color != '#757575' else 'white')

    # Arrow down
    ax.annotate('', xy=(8, 0.8), xytext=(8, 1.3),
                arrowprops=dict(arrowstyle='->', color=colors['arrow'], lw=2))

    # --- PRESENTATION LAYER ---
    y_pres = 0
    box = FancyBboxPatch((3, y_pres-0.3), 10, 1,
                         boxstyle="round,pad=0.05",
                         facecolor=colors['presentation'],
                         edgecolor=colors['border'], linewidth=2)
    ax.add_patch(box)
    ax.text(8, y_pres+0.4, 'STREAMLIT DASHBOARD (app.py)', fontsize=11,
            fontweight='bold', ha='center', va='center', color=colors['text'])
    ax.text(8, y_pres-0.05, 'Current Candidates  |  Edge Analysis  |  Historical Examples',
            fontsize=8, ha='center', va='center', color='lightgray')

    plt.tight_layout()
    plt.savefig('screener/system_architecture.png', dpi=150,
                facecolor='#1a1a2e', edgecolor='none', bbox_inches='tight')
    plt.close()
    print("Created: screener/system_architecture.png")


def create_data_flow_diagram():
    """Create data flow diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(7, 9.5, 'DATA FLOW DIAGRAM', fontsize=18, fontweight='bold',
            ha='center', color='#00d4ff')

    # Flow boxes
    flow = [
        (2, 8, 'tickers.csv', 'INPUT', '#2d5a27'),
        (7, 8, 'scanner.py', 'PROCESS', '#4a1942'),
        (12, 8, 'ScreenResults', 'OUTPUT', '#1e4d6b'),
        (7, 6, 'weinstein.py', 'ANALYSIS', '#4a1942'),
        (3, 4, 'Stage\nDetect', 'COMPONENT', '#614a19'),
        (7, 4, 'Base\nQuality', 'COMPONENT', '#614a19'),
        (11, 4, 'Volume\nPattern', 'COMPONENT', '#614a19'),
        (7, 2, 'edge_optimizer.py', 'EDGE', '#5c1a1a'),
        (3, 0, 'Win Rate', 'METRIC', '#19475c'),
        (7, 0, 'Risk Mgmt', 'METRIC', '#19475c'),
        (11, 0, 'ML Predict', 'METRIC', '#19475c'),
    ]

    for x, y, label, category, color in flow:
        box = FancyBboxPatch((x-1.2, y-0.4), 2.4, 0.8,
                             boxstyle="round,pad=0.05",
                             facecolor=color, edgecolor='#00d4ff', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, label, fontsize=9, fontweight='bold',
                ha='center', va='center', color='white')

    # Arrows
    arrows = [
        ((2, 7.6), (7, 8.4)),    # input -> scanner
        ((7, 7.6), (12, 8.4)),   # scanner -> output
        ((7, 7.6), (7, 6.4)),    # scanner -> weinstein
        ((7, 5.6), (3, 4.4)),    # weinstein -> stage
        ((7, 5.6), (7, 4.4)),    # weinstein -> base
        ((7, 5.6), (11, 4.4)),   # weinstein -> volume
        ((3, 3.6), (7, 2.4)),    # stage -> edge
        ((7, 3.6), (7, 2.4)),    # base -> edge
        ((11, 3.6), (7, 2.4)),   # volume -> edge
        ((7, 1.6), (3, 0.4)),    # edge -> win rate
        ((7, 1.6), (7, 0.4)),    # edge -> risk
        ((7, 1.6), (11, 0.4)),   # edge -> ml
    ]

    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='->', color='#00d4ff', lw=1.5))

    plt.tight_layout()
    plt.savefig('screener/data_flow.png', dpi=150,
                facecolor='#1a1a2e', edgecolor='none', bbox_inches='tight')
    plt.close()
    print("Created: screener/data_flow.png")


def create_module_dependency():
    """Create module dependency diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Title
    ax.text(6, 7.5, 'MODULE DEPENDENCY GRAPH', fontsize=18, fontweight='bold',
            ha='center', color='#00d4ff')

    # Modules positioned in hierarchy
    modules = [
        (6, 6.5, 'config.py', '#2d5a27'),
        (2, 5, 'data_loader.py', '#1e4d6b'),
        (6, 5, 'weinstein.py', '#4a1942'),
        (10, 5, 'fundamentals.py', '#1e4d6b'),
        (4, 3.5, 'scanner.py', '#614a19'),
        (8, 3.5, 'backtest.py', '#614a19'),
        (3, 2, 'edge_optimizer.py', '#5c1a1a'),
        (9, 2, 'pattern_classifier.py', '#5c1a1a'),
        (6, 0.5, 'app.py', '#19475c'),
    ]

    for x, y, label, color in modules:
        box = FancyBboxPatch((x-1.3, y-0.3), 2.6, 0.6,
                             boxstyle="round,pad=0.05",
                             facecolor=color, edgecolor='#00d4ff', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, label, fontsize=9, fontweight='bold',
                ha='center', va='center', color='white', family='monospace')

    # Dependencies (arrows pointing down = "depends on")
    deps = [
        ((6, 6.2), (2, 5.3)),    # config -> data_loader
        ((6, 6.2), (6, 5.3)),    # config -> weinstein
        ((6, 6.2), (10, 5.3)),   # config -> fundamentals
        ((2, 4.7), (4, 3.8)),    # data_loader -> scanner
        ((6, 4.7), (4, 3.8)),    # weinstein -> scanner
        ((6, 4.7), (8, 3.8)),    # weinstein -> backtest
        ((4, 3.2), (3, 2.3)),    # scanner -> edge
        ((8, 3.2), (9, 2.3)),    # backtest -> classifier
        ((3, 1.7), (6, 0.8)),    # edge -> app
        ((9, 1.7), (6, 0.8)),    # classifier -> app
    ]

    for start, end in deps:
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='->', color='#888888', lw=1.5))

    plt.tight_layout()
    plt.savefig('screener/module_dependencies.png', dpi=150,
                facecolor='#1a1a2e', edgecolor='none', bbox_inches='tight')
    plt.close()
    print("Created: screener/module_dependencies.png")


if __name__ == "__main__":
    print("Generating Weinstein Screener Framework Diagrams...")
    print("=" * 50)

    create_system_architecture()
    create_data_flow_diagram()
    create_module_dependency()

    print("=" * 50)
    print("All diagrams generated successfully!")
    print("\nFiles created:")
    print("  - screener/system_architecture.png")
    print("  - screener/data_flow.png")
    print("  - screener/module_dependencies.png")
