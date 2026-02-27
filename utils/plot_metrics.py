"""
Visualization utilities for Precision, Recall, F1-Score
"""
import matplotlib.pyplot as plt
import numpy as np
import os


def plot_precision_recall_f1(metrics_dict, output_dir, show=True):
    """
    Plot precision, recall, and F1-score per class
    
    Args:
        metrics_dict: Dictionary with per-class metrics
        output_dir: Directory to save plots
        show: Whether to display plots
    """
    # Extract data (exclude macro_avg for per-class plot)
    classes = [c for c in metrics_dict.keys() if c != 'macro_avg']
    precisions = [metrics_dict[c]['precision'] for c in classes]
    recalls = [metrics_dict[c]['recall'] for c in classes]
    f1_scores = [metrics_dict[c]['f1_score'] for c in classes]
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Precision, Recall, F1-Score per Class', fontsize=16, fontweight='bold')
    
    # 1. Grouped bar chart
    ax = axes[0]
    x = np.arange(len(classes))
    width = 0.25
    
    bars1 = ax.bar(x - width, precisions, width, label='Precision', 
                   color='#3498db', edgecolor='black')
    bars2 = ax.bar(x, recalls, width, label='Recall', 
                   color='#2ecc71', edgecolor='black')
    bars3 = ax.bar(x + width, f1_scores, width, label='F1-Score', 
                   color='#e74c3c', edgecolor='black')
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Per-Class Metrics', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=9)
    ax.legend()
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=7)
    
    # 2. Macro average comparison
    ax = axes[1]
    macro_metrics = metrics_dict.get('macro_avg', {})
    macro_names = ['Precision', 'Recall', 'F1-Score']
    macro_values = [
        macro_metrics.get('precision', 0),
        macro_metrics.get('recall', 0),
        macro_metrics.get('f1_score', 0)
    ]
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    bars = ax.bar(macro_names, macro_values, color=colors, 
                  edgecolor='black', linewidth=1.5, width=0.6)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Macro-Averaged Metrics', fontsize=13, fontweight='bold')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars, macro_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f'{val:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'precision_recall_f1.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()
    print(f"Precision/Recall/F1 plot saved: {plot_path}")
    
    return plot_path


def plot_metrics_heatmap(metrics_dict, output_dir, show=True):
    """
    Create heatmap visualization of metrics per class
    
    Args:
        metrics_dict: Dictionary with per-class metrics
        output_dir: Directory to save plots
        show: Whether to display plots
    """
    # Extract data (exclude macro_avg)
    classes = [c for c in metrics_dict.keys() if c != 'macro_avg']
    precisions = [metrics_dict[c]['precision'] for c in classes]
    recalls = [metrics_dict[c]['recall'] for c in classes]
    f1_scores = [metrics_dict[c]['f1_score'] for c in classes]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data for heatmap
    data = np.array([precisions, recalls, f1_scores])
    
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    
    # Set ticks
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_yticklabels(['Precision', 'Recall', 'F1-Score'])
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Score', rotation=270, labelpad=20)
    
    # Add text annotations
    for i in range(3):
        for j in range(len(classes)):
            text = ax.text(j, i, f'{data[i, j]:.3f}',
                         ha='center', va='center', color='black', fontweight='bold')
    
    ax.set_title('Metrics Heatmap per Class', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    heatmap_path = os.path.join(output_dir, 'metrics_heatmap.png')
    plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()
    print(f"Metrics heatmap saved: {heatmap_path}")
    
    return heatmap_path


def plot_confusion_style_metrics(metrics_dict, output_dir, show=True):
    """
    Plot TP, FP, FN statistics per class
    
    Args:
        metrics_dict: Dictionary with per-class metrics
        output_dir: Directory to save plots
        show: Whether to display plots
    """
    # Extract data (exclude macro_avg)
    classes = [c for c in metrics_dict.keys() if c != 'macro_avg']
    tps = [metrics_dict[c].get('tp', 0) for c in classes]
    fps = [metrics_dict[c].get('fp', 0) for c in classes]
    fns = [metrics_dict[c].get('fn', 0) for c in classes]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(classes))
    width = 0.25
    
    bars1 = ax.bar(x - width, tps, width, label='True Positives', 
                   color='#2ecc71', edgecolor='black')
    bars2 = ax.bar(x, fps, width, label='False Positives', 
                   color='#e74c3c', edgecolor='black')
    bars3 = ax.bar(x + width, fns, width, label='False Negatives', 
                   color='#f39c12', edgecolor='black')
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Detection Statistics per Class', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    stats_path = os.path.join(output_dir, 'detection_statistics.png')
    plt.savefig(stats_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()
    print(f"Detection statistics plot saved: {stats_path}")
    
    return stats_path
