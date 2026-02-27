"""
Plotting utilities for training visualization
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def plot_training_curves(trainer, save_dir, prefix="training"):
    """
    Plot comprehensive training curves

    Args:
        trainer: FasterRCNNTrainer instance with metrics
        save_dir: Directory to save plots
        prefix: Prefix for saved files
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(trainer.train_losses) + 1)

    # ========================================================================
    # 1. TOTAL LOSS CURVES (Train vs Val)
    # ========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Linear scale
    axes[0].plot(
        epochs,
        trainer.train_losses,
        "b-",
        linewidth=2,
        label="Train Loss",
        marker="o",
        markersize=4,
    )
    axes[0].plot(
        epochs, trainer.val_losses, "r-", linewidth=2, label="Val Loss", marker="s", markersize=4
    )
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].set_title("Training vs Validation Loss (Linear Scale)", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Log scale
    axes[1].plot(
        epochs,
        trainer.train_losses,
        "b-",
        linewidth=2,
        label="Train Loss",
        marker="o",
        markersize=4,
    )
    axes[1].plot(
        epochs, trainer.val_losses, "r-", linewidth=2, label="Val Loss", marker="s", markersize=4
    )
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Loss (log scale)", fontsize=12)
    axes[1].set_title("Training vs Validation Loss (Log Scale)", fontsize=14, fontweight="bold")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / f"{prefix}_loss_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  ✓ Saved: {prefix}_loss_curves.png")

    # ========================================================================
    # 2. LOSS COMPONENTS (4 subplots)
    # ========================================================================
    if len(trainer.train_loss_classifier) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Classifier Loss
        axes[0, 0].plot(
            epochs,
            trainer.train_loss_classifier,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=4,
        )
        axes[0, 0].plot(
            epochs,
            trainer.val_loss_classifier,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=4,
        )
        axes[0, 0].set_xlabel("Epoch", fontsize=11)
        axes[0, 0].set_ylabel("Loss", fontsize=11)
        axes[0, 0].set_title("Classifier Loss", fontsize=13, fontweight="bold")
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)

        # Box Regression Loss
        axes[0, 1].plot(
            epochs,
            trainer.train_loss_box_reg,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=4,
        )
        axes[0, 1].plot(
            epochs,
            trainer.val_loss_box_reg,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=4,
        )
        axes[0, 1].set_xlabel("Epoch", fontsize=11)
        axes[0, 1].set_ylabel("Loss", fontsize=11)
        axes[0, 1].set_title("Box Regression Loss", fontsize=13, fontweight="bold")
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)

        # Objectness Loss
        axes[1, 0].plot(
            epochs,
            trainer.train_loss_objectness,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=4,
        )
        axes[1, 0].plot(
            epochs,
            trainer.val_loss_objectness,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=4,
        )
        axes[1, 0].set_xlabel("Epoch", fontsize=11)
        axes[1, 0].set_ylabel("Loss", fontsize=11)
        axes[1, 0].set_title("Objectness Loss (RPN)", fontsize=13, fontweight="bold")
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].grid(True, alpha=0.3)

        # RPN Box Regression Loss
        axes[1, 1].plot(
            epochs,
            trainer.train_loss_rpn_box_reg,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=4,
        )
        axes[1, 1].plot(
            epochs,
            trainer.val_loss_rpn_box_reg,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=4,
        )
        axes[1, 1].set_xlabel("Epoch", fontsize=11)
        axes[1, 1].set_ylabel("Loss", fontsize=11)
        axes[1, 1].set_title("RPN Box Regression Loss", fontsize=13, fontweight="bold")
        axes[1, 1].legend(fontsize=10)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_dir / f"{prefix}_loss_components.png", dpi=300, bbox_inches="tight")
        plt.close()

        print(f"  ✓ Saved: {prefix}_loss_components.png")

    # ========================================================================
    # 3. mAP CURVES (Train vs Val)
    # ========================================================================
    if len(trainer.train_mAP) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))

        eval_epochs = np.linspace(1, len(trainer.train_losses), len(trainer.train_mAP))

        ax.plot(
            eval_epochs,
            trainer.train_mAP,
            "b-",
            linewidth=2.5,
            label="Train mAP",
            marker="o",
            markersize=6,
        )
        ax.plot(
            eval_epochs,
            trainer.val_mAP,
            "r-",
            linewidth=2.5,
            label="Val mAP",
            marker="s",
            markersize=6,
        )
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("mAP @ IoU=0.5", fontsize=12)
        ax.set_title("Mean Average Precision (mAP)", fontsize=14, fontweight="bold")
        ax.set_ylim([0, 1.0])
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_dir / f"{prefix}_mAP_curves.png", dpi=300, bbox_inches="tight")
        plt.close()

        print(f"  ✓ Saved: {prefix}_mAP_curves.png")

    # ========================================================================
    # 4. PRECISION & RECALL CURVES
    # ========================================================================
    if len(trainer.train_precision) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        eval_epochs = np.linspace(1, len(trainer.train_losses), len(trainer.train_precision))

        # Precision
        axes[0].plot(
            eval_epochs,
            trainer.train_precision,
            "b-",
            linewidth=2.5,
            label="Train Precision",
            marker="o",
            markersize=6,
        )
        axes[0].plot(
            eval_epochs,
            trainer.val_precision,
            "r-",
            linewidth=2.5,
            label="Val Precision",
            marker="s",
            markersize=6,
        )
        axes[0].set_xlabel("Epoch", fontsize=12)
        axes[0].set_ylabel("Precision", fontsize=12)
        axes[0].set_title("Precision Curves", fontsize=14, fontweight="bold")
        axes[0].set_ylim([0, 1.0])
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # Recall
        axes[1].plot(
            eval_epochs,
            trainer.train_recall,
            "b-",
            linewidth=2.5,
            label="Train Recall",
            marker="o",
            markersize=6,
        )
        axes[1].plot(
            eval_epochs,
            trainer.val_recall,
            "r-",
            linewidth=2.5,
            label="Val Recall",
            marker="s",
            markersize=6,
        )
        axes[1].set_xlabel("Epoch", fontsize=12)
        axes[1].set_ylabel("Recall", fontsize=12)
        axes[1].set_title("Recall Curves", fontsize=14, fontweight="bold")
        axes[1].set_ylim([0, 1.0])
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            save_dir / f"{prefix}_precision_recall_curves.png", dpi=300, bbox_inches="tight"
        )
        plt.close()

        print(f"  ✓ Saved: {prefix}_precision_recall_curves.png")

    # ========================================================================
    # 5. LEARNING RATE CURVE
    # ========================================================================
    if len(trainer.learning_rates) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(epochs, trainer.learning_rates, "g-", linewidth=2.5, marker="o", markersize=5)
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Learning Rate", fontsize=12)
        ax.set_title("Learning Rate Schedule", fontsize=14, fontweight="bold")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_dir / f"{prefix}_learning_rate.png", dpi=300, bbox_inches="tight")
        plt.close()

        print(f"  ✓ Saved: {prefix}_learning_rate.png")

    # ========================================================================
    # 6. COMPREHENSIVE DASHBOARD (All metrics in one)
    # ========================================================================
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Total Loss
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(
        epochs, trainer.train_losses, "b-", linewidth=2, label="Train", marker="o", markersize=3
    )
    ax1.plot(epochs, trainer.val_losses, "r-", linewidth=2, label="Val", marker="s", markersize=3)
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Total Loss", fontsize=10)
    ax1.set_title("Total Loss", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Classifier Loss
    ax2 = fig.add_subplot(gs[0, 1])
    if len(trainer.train_loss_classifier) > 0:
        ax2.plot(
            epochs,
            trainer.train_loss_classifier,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=3,
        )
        ax2.plot(
            epochs,
            trainer.val_loss_classifier,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=3,
        )
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Classifier Loss", fontsize=10)
    ax2.set_title("Classifier Loss", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # Box Reg Loss
    ax3 = fig.add_subplot(gs[0, 2])
    if len(trainer.train_loss_box_reg) > 0:
        ax3.plot(
            epochs,
            trainer.train_loss_box_reg,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=3,
        )
        ax3.plot(
            epochs,
            trainer.val_loss_box_reg,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=3,
        )
    ax3.set_xlabel("Epoch", fontsize=10)
    ax3.set_ylabel("Box Reg Loss", fontsize=10)
    ax3.set_title("Box Regression Loss", fontsize=11, fontweight="bold")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)

    # Objectness Loss
    ax4 = fig.add_subplot(gs[1, 0])
    if len(trainer.train_loss_objectness) > 0:
        ax4.plot(
            epochs,
            trainer.train_loss_objectness,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=3,
        )
        ax4.plot(
            epochs,
            trainer.val_loss_objectness,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=3,
        )
    ax4.set_xlabel("Epoch", fontsize=10)
    ax4.set_ylabel("Objectness Loss", fontsize=10)
    ax4.set_title("Objectness Loss (RPN)", fontsize=11, fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)

    # RPN Box Reg Loss
    ax5 = fig.add_subplot(gs[1, 1])
    if len(trainer.train_loss_rpn_box_reg) > 0:
        ax5.plot(
            epochs,
            trainer.train_loss_rpn_box_reg,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=3,
        )
        ax5.plot(
            epochs,
            trainer.val_loss_rpn_box_reg,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=3,
        )
    ax5.set_xlabel("Epoch", fontsize=10)
    ax5.set_ylabel("RPN Box Reg Loss", fontsize=10)
    ax5.set_title("RPN Box Regression Loss", fontsize=11, fontweight="bold")
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)

    # mAP
    ax6 = fig.add_subplot(gs[1, 2])
    if len(trainer.train_mAP) > 0:
        eval_epochs = np.linspace(1, len(trainer.train_losses), len(trainer.train_mAP))
        ax6.plot(
            eval_epochs,
            trainer.train_mAP,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=4,
        )
        ax6.plot(
            eval_epochs, trainer.val_mAP, "r-", linewidth=2, label="Val", marker="s", markersize=4
        )
    ax6.set_xlabel("Epoch", fontsize=10)
    ax6.set_ylabel("mAP", fontsize=10)
    ax6.set_title("Mean Average Precision", fontsize=11, fontweight="bold")
    ax6.set_ylim([0, 1.0])
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)

    # Precision
    ax7 = fig.add_subplot(gs[2, 0])
    if len(trainer.train_precision) > 0:
        eval_epochs = np.linspace(1, len(trainer.train_losses), len(trainer.train_precision))
        ax7.plot(
            eval_epochs,
            trainer.train_precision,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=4,
        )
        ax7.plot(
            eval_epochs,
            trainer.val_precision,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=4,
        )
    ax7.set_xlabel("Epoch", fontsize=10)
    ax7.set_ylabel("Precision", fontsize=10)
    ax7.set_title("Precision", fontsize=11, fontweight="bold")
    ax7.set_ylim([0, 1.0])
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3)

    # Recall
    ax8 = fig.add_subplot(gs[2, 1])
    if len(trainer.train_recall) > 0:
        eval_epochs = np.linspace(1, len(trainer.train_losses), len(trainer.train_recall))
        ax8.plot(
            eval_epochs,
            trainer.train_recall,
            "b-",
            linewidth=2,
            label="Train",
            marker="o",
            markersize=4,
        )
        ax8.plot(
            eval_epochs,
            trainer.val_recall,
            "r-",
            linewidth=2,
            label="Val",
            marker="s",
            markersize=4,
        )
    ax8.set_xlabel("Epoch", fontsize=10)
    ax8.set_ylabel("Recall", fontsize=10)
    ax8.set_title("Recall", fontsize=11, fontweight="bold")
    ax8.set_ylim([0, 1.0])
    ax8.legend(fontsize=9)
    ax8.grid(True, alpha=0.3)

    # Learning Rate
    ax9 = fig.add_subplot(gs[2, 2])
    if len(trainer.learning_rates) > 0:
        ax9.plot(epochs, trainer.learning_rates, "g-", linewidth=2, marker="o", markersize=3)
    ax9.set_xlabel("Epoch", fontsize=10)
    ax9.set_ylabel("Learning Rate", fontsize=10)
    ax9.set_title("Learning Rate", fontsize=11, fontweight="bold")
    ax9.set_yscale("log")
    ax9.grid(True, alpha=0.3)

    plt.suptitle("TRAINING DASHBOARD - All Metrics", fontsize=16, fontweight="bold", y=0.995)
    plt.savefig(save_dir / f"{prefix}_dashboard.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  ✓ Saved: {prefix}_dashboard.png")


def plot_metrics_comparison(train_metrics, val_metrics, save_path):
    """
    Plot side-by-side comparison of train vs validation metrics

    Args:
        train_metrics: Dict with train metrics (mAP, precision, recall)
        val_metrics: Dict with val metrics (mAP, precision, recall)
        save_path: Path to save the plot
    """
    metrics_names = ["mAP", "Precision", "Recall"]
    train_values = [
        train_metrics.get("mAP", 0),
        train_metrics.get("mean_precision", 0),
        train_metrics.get("mean_recall", 0),
    ]
    val_values = [
        val_metrics.get("mAP", 0),
        val_metrics.get("mean_precision", 0),
        val_metrics.get("mean_recall", 0),
    ]

    x = np.arange(len(metrics_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(x - width / 2, train_values, width, label="Train", color="#3498db", alpha=0.8)
    bars2 = ax.bar(x + width / 2, val_values, width, label="Validation", color="#e74c3c", alpha=0.8)

    ax.set_xlabel("Metrics", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Train vs Validation Metrics Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.set_ylim([0, 1.0])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  ✓ Saved metrics comparison plot")
