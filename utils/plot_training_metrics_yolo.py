"""
Plot training metrics from YOLO training results
"""

import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path
import numpy as np
from typing import Optional


def parse_yolo_training_log(results_dir: Path) -> pd.DataFrame:
    """
    Parse YOLO training results from results.csv
    
    Args:
        results_dir: Directory containing YOLO training results
        
    Returns:
        DataFrame with training metrics
    """
    results_csv = results_dir / "results.csv"
    
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    
    if not results_csv.exists():
        # Try to find results.csv in parent directory
        results_csv = results_dir.parent / "results.csv"
        if not results_csv.exists():
            raise FileNotFoundError(f"results.csv not found in {results_dir}")
    
    # Read CSV
    df = pd.read_csv(results_csv)
    
    return df


def plot_training_metrics(
    results_dir: Path,
    output_dir: Path,
    metrics: Optional[list] = None
):
    """
    Plot training metrics from YOLO training
    
    Args:
        results_dir: Directory containing YOLO training results
        output_dir: Directory to save plots
        metrics: List of metrics to plot (default: all available)
    """
    # Parse results
    df = parse_yolo_training_log(results_dir)
    
    # Default metrics to plot
    if metrics is None:
        metrics = [
            'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
            'metrics/precision(B)', 'metrics/recall(B)',
            'train/box_loss', 'train/cls_loss', 'train/dfl_loss'
        ]
    
    # Filter available metrics
    available_metrics = [m for m in metrics if m in df.columns]
    
    if len(available_metrics) == 0:
        print("No metrics found in results.csv")
        return
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot 1: mAP metrics (Validation metrics)
    map_metrics = [m for m in available_metrics if 'mAP' in m]
    if map_metrics:
        fig, ax = plt.subplots(figsize=(12, 6))
        for metric in map_metrics:
            if metric in df.columns:
                label = metric.replace('metrics/', '').replace('(B)', '')
                ax.plot(df['epoch'], df[metric], label=label, linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('mAP', fontsize=12)
        ax.set_title('mAP Metrics on Validation Set', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'training_map.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir / 'training_map.png'}")
    
    # Plot 2: Precision and Recall (Validation metrics)
    precision_metrics = [m for m in available_metrics if 'precision' in m.lower() and 'metrics' in m]
    recall_metrics = [m for m in available_metrics if 'recall' in m.lower() and 'metrics' in m]
    
    if precision_metrics or recall_metrics:
        fig, ax = plt.subplots(figsize=(12, 6))
        for metric in precision_metrics:
            if metric in df.columns:
                ax.plot(df['epoch'], df[metric], label='Precision (Val)', linewidth=2, color='#3498db')
        for metric in recall_metrics:
            if metric in df.columns:
                ax.plot(df['epoch'], df[metric], label='Recall (Val)', linewidth=2, color='#2ecc71')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Precision and Recall on Validation Set', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])
        plt.tight_layout()
        plt.savefig(output_dir / 'training_precision_recall.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir / 'training_precision_recall.png'}")
    
    # Plot 3: Losses - Train vs Validation
    train_losses = [m for m in available_metrics if 'train/' in m and 'loss' in m.lower()]
    val_losses = [m for m in available_metrics if 'val/' in m and 'loss' in m.lower()]
    
    if train_losses or val_losses:
        # Plot all losses together
        fig, ax = plt.subplots(figsize=(12, 6))
        for metric in train_losses + val_losses:
            if metric in df.columns:
                label = metric.replace('train/', 'Train ').replace('val/', 'Val ').replace('_loss', ' Loss')
                ax.plot(df['epoch'], df[metric], label=label, linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training and Validation Losses', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'training_losses.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir / 'training_losses.png'}")
        
        # Plot train vs val for each loss type
        loss_types = ['box_loss', 'cls_loss', 'dfl_loss']
        for loss_type in loss_types:
            train_col = f'train/{loss_type}'
            val_col = f'val/{loss_type}'
            
            if train_col in df.columns or val_col in df.columns:
                fig, ax = plt.subplots(figsize=(12, 6))
                if train_col in df.columns:
                    ax.plot(df['epoch'], df[train_col], label='Train', linewidth=2, color='#3498db')
                if val_col in df.columns:
                    ax.plot(df['epoch'], df[val_col], label='Validation', linewidth=2, color='#e74c3c')
                ax.set_xlabel('Epoch', fontsize=12)
                ax.set_ylabel('Loss', fontsize=12)
                ax.set_title(f'{loss_type.replace("_", " ").title()} - Train vs Validation', 
                           fontsize=14, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                filename = f'train_val_{loss_type}.png'
                plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"Saved: {output_dir / filename}")
    
    # Plot 4: Combined metrics overview (Validation metrics)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # mAP50 (Validation)
    if 'metrics/mAP50(B)' in df.columns:
        axes[0, 0].plot(df['epoch'], df['metrics/mAP50(B)'], linewidth=2, color='#e74c3c', label='Validation')
        axes[0, 0].set_title('mAP50 (Validation)', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('mAP50')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
    
    # mAP50-95 (Validation)
    if 'metrics/mAP50-95(B)' in df.columns:
        axes[0, 1].plot(df['epoch'], df['metrics/mAP50-95(B)'], linewidth=2, color='#9b59b6', label='Validation')
        axes[0, 1].set_title('mAP50-95 (Validation)', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('mAP50-95')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
    
    # Precision (Validation)
    if precision_metrics and precision_metrics[0] in df.columns:
        axes[1, 0].plot(df['epoch'], df[precision_metrics[0]], linewidth=2, color='#3498db', label='Validation')
        axes[1, 0].set_title('Precision (Validation)', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].set_ylim([0, 1.05])
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
    
    # Recall (Validation)
    if recall_metrics and recall_metrics[0] in df.columns:
        axes[1, 1].plot(df['epoch'], df[recall_metrics[0]], linewidth=2, color='#2ecc71', label='Validation')
        axes[1, 1].set_title('Recall (Validation)', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].set_ylim([0, 1.05])
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
    
    plt.suptitle('Training Metrics Overview (Validation Set)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'training_metrics_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'training_metrics_overview.png'}")
    
    # Plot 5: Train vs Val Loss Comparison
    if train_losses and val_losses:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        loss_pairs = [
            ('box_loss', 'Box Loss'),
            ('cls_loss', 'Classification Loss'),
            ('dfl_loss', 'DFL Loss')
        ]
        
        for idx, (loss_type, loss_name) in enumerate(loss_pairs):
            train_col = f'train/{loss_type}'
            val_col = f'val/{loss_type}'
            
            if train_col in df.columns:
                axes[idx].plot(df['epoch'], df[train_col], label='Train', 
                             linewidth=2, color='#3498db', linestyle='-')
            if val_col in df.columns:
                axes[idx].plot(df['epoch'], df[val_col], label='Validation', 
                             linewidth=2, color='#e74c3c', linestyle='-')
            
            axes[idx].set_xlabel('Epoch', fontsize=11)
            axes[idx].set_ylabel('Loss', fontsize=11)
            axes[idx].set_title(loss_name, fontsize=12, fontweight='bold')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.suptitle('Train vs Validation Losses Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_dir / 'train_val_losses_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir / 'train_val_losses_comparison.png'}")
    
    # Save metrics summary
    summary = {
        'total_epochs': len(df),
        'final_metrics': {}
    }
    
    for metric in available_metrics:
        if metric in df.columns:
            summary['final_metrics'][metric] = {
                'final': float(df[metric].iloc[-1]),
                'max': float(df[metric].max()),
                'min': float(df[metric].min()),
                'mean': float(df[metric].mean())
            }
    
    summary_path = output_dir / 'training_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {summary_path}")


def plot_f1_score_from_precision_recall(
    results_dir: Path,
    output_dir: Path
):
    """
    Calculate and plot F1-score from precision and recall (Validation metrics)
    
    Args:
        results_dir: Directory containing YOLO training results
        output_dir: Directory to save plots
    """
    df = parse_yolo_training_log(results_dir)
    
    # Find precision and recall columns (validation metrics)
    precision_col = None
    recall_col = None
    
    for col in df.columns:
        if 'precision' in col.lower() and 'metrics' in col:
            precision_col = col
        if 'recall' in col.lower() and 'metrics' in col:
            recall_col = col
    
    if precision_col is None or recall_col is None:
        print("Precision or Recall columns not found")
        return
    
    # Calculate F1-score
    precision = df[precision_col].values
    recall = df[recall_col].values
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['epoch'], f1_score, label='F1-Score (Val)', linewidth=2, color='#e67e22')
    ax.plot(df['epoch'], precision, label='Precision (Val)', linewidth=2, color='#3498db', alpha=0.7)
    ax.plot(df['epoch'], recall, label='Recall (Val)', linewidth=2, color='#2ecc71', alpha=0.7)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('F1-Score, Precision, and Recall on Validation Set', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(output_dir / 'training_f1_score.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'training_f1_score.png'}")


def plot_training_dashboard(
    results_dir: Path,
    output_dir: Path
):
    """
    Create comprehensive training dashboard with 3x3 grid showing all metrics
    Each plot shows Train (blue) and Validation (red) lines
    
    Args:
        results_dir: Directory containing YOLO training results
        output_dir: Directory to save plots
    """
    # Parse results
    df = parse_yolo_training_log(results_dir)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create 3x3 grid
    fig, axes = plt.subplots(3, 3, figsize=(24, 18))
    fig.suptitle('TRAINING DASHBOARD - All Metrics', fontsize=20, fontweight='bold', y=0.995)
    
    # Row 1: Loss Metrics
    # 1. Total Loss (sum of box + cls + dfl)
    ax = axes[0, 0]
    if all(col in df.columns for col in ['train/box_loss', 'train/cls_loss', 'train/dfl_loss']):
        train_total = df['train/box_loss'] + df['train/cls_loss'] + df['train/dfl_loss']
        ax.plot(df['epoch'], train_total, label='Train', linewidth=2.5, color='#3498db')
    if all(col in df.columns for col in ['val/box_loss', 'val/cls_loss', 'val/dfl_loss']):
        val_total = df['val/box_loss'] + df['val/cls_loss'] + df['val/dfl_loss']
        ax.plot(df['epoch'], val_total, label='Val', linewidth=2.5, color='#e74c3c')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Total Loss', fontsize=11)
    ax.set_title('Total Loss', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 2. Box Loss
    ax = axes[0, 1]
    if 'train/box_loss' in df.columns:
        ax.plot(df['epoch'], df['train/box_loss'], label='Train', linewidth=2.5, color='#3498db')
    if 'val/box_loss' in df.columns:
        ax.plot(df['epoch'], df['val/box_loss'], label='Val', linewidth=2.5, color='#e74c3c')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Box Loss', fontsize=11)
    ax.set_title('Box Regression Loss', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 3. Class Loss
    ax = axes[0, 2]
    if 'train/cls_loss' in df.columns:
        ax.plot(df['epoch'], df['train/cls_loss'], label='Train', linewidth=2.5, color='#3498db')
    if 'val/cls_loss' in df.columns:
        ax.plot(df['epoch'], df['val/cls_loss'], label='Val', linewidth=2.5, color='#e74c3c')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Class Loss', fontsize=11)
    ax.set_title('Classifier Loss', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Row 2: DFL Loss, mAP50, mAP50-95
    # 4. DFL Loss
    ax = axes[1, 0]
    if 'train/dfl_loss' in df.columns:
        ax.plot(df['epoch'], df['train/dfl_loss'], label='Train', linewidth=2.5, color='#3498db')
    if 'val/dfl_loss' in df.columns:
        ax.plot(df['epoch'], df['val/dfl_loss'], label='Val', linewidth=2.5, color='#e74c3c')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('DFL Loss', fontsize=11)
    ax.set_title('DFL Loss', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 5. mAP50 (Validation only - YOLO doesn't compute train mAP during training)
    ax = axes[1, 1]
    if 'metrics/mAP50(B)' in df.columns:
        ax.plot(df['epoch'], df['metrics/mAP50(B)'], label='Val', linewidth=2.5, color='#e74c3c')
        # Try to get train mAP if available (might not be in results.csv)
        # For now, only show validation
        ax.set_ylabel('mAP50', fontsize=11)
        ax.set_title('Mean Average Precision (mAP50)', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.05])
    else:
        ax.text(0.5, 0.5, 'mAP50 not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Mean Average Precision (mAP50)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 6. mAP50-95 (Validation only)
    ax = axes[1, 2]
    if 'metrics/mAP50-95(B)' in df.columns:
        ax.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='Val', linewidth=2.5, color='#e74c3c')
        ax.set_ylabel('mAP50-95', fontsize=11)
        ax.set_title('Mean Average Precision (mAP50-95)', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.05])
    else:
        ax.text(0.5, 0.5, 'mAP50-95 not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Mean Average Precision (mAP50-95)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Row 3: Precision, Recall, Learning Rate
    # 7. Precision (Validation only)
    ax = axes[2, 0]
    if 'metrics/precision(B)' in df.columns:
        ax.plot(df['epoch'], df['metrics/precision(B)'], label='Val', linewidth=2.5, color='#e74c3c')
        ax.set_ylabel('Precision', fontsize=11)
        ax.set_title('Precision', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.05])
    else:
        ax.text(0.5, 0.5, 'Precision not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Precision', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 8. Recall (Validation only)
    ax = axes[2, 1]
    if 'metrics/recall(B)' in df.columns:
        ax.plot(df['epoch'], df['metrics/recall(B)'], label='Val', linewidth=2.5, color='#e74c3c')
        ax.set_ylabel('Recall', fontsize=11)
        ax.set_title('Recall', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.05])
    else:
        ax.text(0.5, 0.5, 'Recall not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Recall', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 9. Learning Rate
    ax = axes[2, 2]
    # YOLO has multiple learning rate groups (pg0, pg1, pg2)
    # Plot the first available one, or average if multiple
    lr_cols = [col for col in df.columns if col.startswith('lr/')]
    if lr_cols:
        # Use pg0 (first parameter group) as primary
        if 'lr/pg0' in df.columns:
            ax.plot(df['epoch'], df['lr/pg0'], label='LR (pg0)', linewidth=2.5, color='#2ecc71')
        elif len(lr_cols) > 0:
            ax.plot(df['epoch'], df[lr_cols[0]], label=f'LR ({lr_cols[0]})', linewidth=2.5, color='#2ecc71')
        ax.set_ylabel('Learning Rate', fontsize=11)
        ax.set_title('Learning Rate', fontsize=12, fontweight='bold')
        ax.set_yscale('log')  # Log scale for learning rate
    else:
        ax.text(0.5, 0.5, 'Learning Rate not available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Learning Rate', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    output_path = output_dir / 'training_dashboard.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    
    return output_path

