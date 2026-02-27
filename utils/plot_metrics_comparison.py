"""
Plot metrics comparison between train, validation, and test sets
"""

import matplotlib.pyplot as plt
import json
from pathlib import Path
import numpy as np
from typing import Dict, Optional


def plot_metrics_comparison(
    train_metrics_path: Optional[str] = None,
    val_metrics_path: Optional[str] = None,
    test_metrics_path: Optional[str] = None,
    output_dir: Path = Path("outputs/metrics_comparison"),
    class_names: Optional[list] = None
):
    """
    Plot comparison of metrics across train, validation, and test sets
    
    Args:
        train_metrics_path: Path to training metrics JSON
        val_metrics_path: Path to validation metrics JSON
        test_metrics_path: Path to test metrics JSON
        output_dir: Output directory for plots
        class_names: List of class names
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metrics
    metrics = {}
    if train_metrics_path and Path(train_metrics_path).exists():
        with open(train_metrics_path, 'r') as f:
            metrics['train'] = json.load(f)
    
    if val_metrics_path and Path(val_metrics_path).exists():
        with open(val_metrics_path, 'r') as f:
            metrics['val'] = json.load(f)
    
    if test_metrics_path and Path(test_metrics_path).exists():
        with open(test_metrics_path, 'r') as f:
            metrics['test'] = json.load(f)
    
    if len(metrics) == 0:
        print("No metrics files found")
        return
    
    # Extract overall metrics
    sets = list(metrics.keys())
    map_scores = [metrics[s].get('overall', {}).get('mAP', 0) for s in sets]
    precision_scores = [metrics[s].get('overall', {}).get('mean_precision', 0) for s in sets]
    recall_scores = [metrics[s].get('overall', {}).get('mean_recall', 0) for s in sets]
    f1_scores = [metrics[s].get('overall', {}).get('mean_f1', 0) for s in sets]
    
    # Plot 1: Overall metrics comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # mAP
    axes[0, 0].bar(sets, map_scores, color=['#3498db', '#2ecc71', '#e74c3c'][:len(sets)], 
                   edgecolor='black', linewidth=1.5)
    axes[0, 0].set_ylabel('mAP', fontsize=12)
    axes[0, 0].set_title('mAP Comparison', fontsize=13, fontweight='bold')
    axes[0, 0].set_ylim([0, 1.05])
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    for i, (s, v) in enumerate(zip(sets, map_scores)):
        axes[0, 0].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Precision
    axes[0, 1].bar(sets, precision_scores, color=['#3498db', '#2ecc71', '#e74c3c'][:len(sets)],
                   edgecolor='black', linewidth=1.5)
    axes[0, 1].set_ylabel('Precision', fontsize=12)
    axes[0, 1].set_title('Precision Comparison', fontsize=13, fontweight='bold')
    axes[0, 1].set_ylim([0, 1.05])
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    for i, (s, v) in enumerate(zip(sets, precision_scores)):
        axes[0, 1].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Recall
    axes[1, 0].bar(sets, recall_scores, color=['#3498db', '#2ecc71', '#e74c3c'][:len(sets)],
                   edgecolor='black', linewidth=1.5)
    axes[1, 0].set_ylabel('Recall', fontsize=12)
    axes[1, 0].set_title('Recall Comparison', fontsize=13, fontweight='bold')
    axes[1, 0].set_ylim([0, 1.05])
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    for i, (s, v) in enumerate(zip(sets, recall_scores)):
        axes[1, 0].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # F1-Score
    axes[1, 1].bar(sets, f1_scores, color=['#3498db', '#2ecc71', '#e74c3c'][:len(sets)],
                   edgecolor='black', linewidth=1.5)
    axes[1, 1].set_ylabel('F1-Score', fontsize=12)
    axes[1, 1].set_title('F1-Score Comparison', fontsize=13, fontweight='bold')
    axes[1, 1].set_ylim([0, 1.05])
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    for i, (s, v) in enumerate(zip(sets, f1_scores)):
        axes[1, 1].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle('Metrics Comparison: Train vs Validation vs Test', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'metrics_comparison_overall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'metrics_comparison_overall.png'}")
    
    # Plot 2: Per-class metrics comparison
    if class_names is None:
        # Extract class names from first available metrics
        first_metrics = metrics[list(metrics.keys())[0]]
        class_names = [k for k in first_metrics.keys() if k not in ['macro_avg', 'overall']]
    
    if len(class_names) > 0:
        # Prepare data for per-class comparison
        class_data = {class_name: {'mAP': [], 'precision': [], 'recall': [], 'f1': []} 
                     for class_name in class_names}
        
        for set_name in sets:
            set_metrics = metrics[set_name]
            for class_name in class_names:
                if class_name in set_metrics:
                    class_data[class_name]['mAP'].append(set_metrics[class_name].get('ap', 0))
                    class_data[class_name]['precision'].append(set_metrics[class_name].get('precision', 0))
                    class_data[class_name]['recall'].append(set_metrics[class_name].get('recall', 0))
                    class_data[class_name]['f1'].append(set_metrics[class_name].get('f1_score', 0))
                else:
                    class_data[class_name]['mAP'].append(0)
                    class_data[class_name]['precision'].append(0)
                    class_data[class_name]['recall'].append(0)
                    class_data[class_name]['f1'].append(0)
        
        # Plot per-class metrics
        n_classes = len(class_names)
        n_cols = 2
        n_rows = (n_classes + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 6 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, class_name in enumerate(class_names):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            
            x = np.arange(len(sets))
            width = 0.2
            
            ax.bar(x - 1.5*width, class_data[class_name]['mAP'], width, label='mAP', color='#e74c3c')
            ax.bar(x - 0.5*width, class_data[class_name]['precision'], width, label='Precision', color='#3498db')
            ax.bar(x + 0.5*width, class_data[class_name]['recall'], width, label='Recall', color='#2ecc71')
            ax.bar(x + 1.5*width, class_data[class_name]['f1'], width, label='F1', color='#f39c12')
            
            ax.set_xlabel('Dataset', fontsize=10)
            ax.set_ylabel('Score', fontsize=10)
            ax.set_title(class_name, fontsize=11, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(sets)
            ax.set_ylim([0, 1.05])
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3, axis='y')
        
        # Hide unused subplots
        for idx in range(n_classes, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        plt.suptitle('Per-Class Metrics Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_dir / 'metrics_comparison_per_class.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir / 'metrics_comparison_per_class.png'}")
    
    # Save comparison summary
    comparison_summary = {
        'overall': {
            'mAP': {s: metrics[s].get('overall', {}).get('mAP', 0) for s in sets},
            'precision': {s: metrics[s].get('overall', {}).get('mean_precision', 0) for s in sets},
            'recall': {s: metrics[s].get('overall', {}).get('mean_recall', 0) for s in sets},
            'f1': {s: metrics[s].get('overall', {}).get('mean_f1', 0) for s in sets}
        }
    }
    
    summary_path = output_dir / 'comparison_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(comparison_summary, f, indent=2)
    print(f"Saved: {summary_path}")

