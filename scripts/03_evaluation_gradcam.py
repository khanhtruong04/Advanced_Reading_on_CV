"""
Model Evaluation and Grad-CAM Visualization Script
This script evaluates the trained model and generates Grad-CAM visualizations
"""

import os
import sys
import json
import argparse
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import numpy as np
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.dataset import BoneFractureDataset, collate_fn
from utils.model import create_faster_rcnn_model
from utils.augmentation import get_validation_transform
from utils.evaluation import (
    evaluate_detection,
    print_evaluation_results,
    plot_confusion_matrix,
)
from utils.gradcam import FasterRCNNGradCAM, visualize_multiple_cams


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Faster R-CNN and generate Grad-CAM")

    # Model parameters
    parser.add_argument(
        "--model-path", type=str, required=True, help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=["resnet50", "resnet101"],
        help="Backbone architecture",
    )

    # Evaluation parameters
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for evaluation")
    parser.add_argument(
        "--iou-threshold", type=float, default=0.5, help="IoU threshold for evaluation"
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for detections",
    )
    parser.add_argument("--image-size", type=int, default=800, help="Input image size")

    # Grad-CAM parameters
    parser.add_argument(
        "--num-gradcam-samples",
        type=int,
        default=9,
        help="Number of samples for Grad-CAM visualization",
    )

    # Paths
    parser.add_argument("--data-dir", type=str, default="data_coco", help="Data directory")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation",
        help="Output directory for results",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "test"],
        help="Dataset split to evaluate",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data loading workers")

    return parser.parse_args()


def visualize_predictions(model, dataset, device, class_names, num_samples=9, save_path=None):
    """Visualize model predictions"""
    model.eval()

    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    axes = axes.flatten()

    # Select random samples
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)

    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 128),
    ]

    with torch.no_grad():
        for idx, ax in zip(indices, axes):
            image, target = dataset[idx]

            # Get prediction
            image_tensor = image.unsqueeze(0).to(device)
            prediction = model(image_tensor)[0]

            # Convert image to numpy
            img_np = image.cpu().permute(1, 2, 0).numpy()
            img_np = (img_np * 255).astype(np.uint8)

            # Convert grayscale to RGB if needed
            if img_np.shape[2] == 1:
                img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)

            # Draw predictions
            for box, label, score in zip(
                prediction["boxes"], prediction["labels"], prediction["scores"]
            ):
                if score > 0.5:
                    x1, y1, x2, y2 = box.cpu().numpy().astype(int)
                    class_id = label.item() - 1

                    color = colors[class_id % len(colors)]
                    cv2.rectangle(img_np, (x1, y1), (x2, y2), color, 2)

                    # Add label
                    class_name = (
                        class_names[class_id]
                        if class_id < len(class_names)
                        else f"Class {class_id}"
                    )
                    label_text = f"{class_name}: {score:.2f}"

                    label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    cv2.rectangle(
                        img_np,
                        (x1, y1 - label_size[1] - 5),
                        (x1 + label_size[0], y1),
                        color,
                        -1,
                    )
                    cv2.putText(
                        img_np,
                        label_text,
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        2,
                    )

            # Draw ground truth with class labels
            gt_color = (0, 255, 0)  # Green for ground truth
            for box, label in zip(target["boxes"], target["labels"]):
                x1, y1, x2, y2 = box.cpu().numpy().astype(int)
                cv2.rectangle(img_np, (x1, y1), (x2, y2), gt_color, 3)
                
                # Add GT label with class name
                class_id = label.item() - 1
                class_name = (
                    class_names[class_id]
                    if class_id < len(class_names)
                    else f"Class {class_id}"
                )
                gt_label_text = f"GT: {class_name}"
                
                # Position label at bottom of box to avoid overlap with predictions
                label_size, _ = cv2.getTextSize(gt_label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(
                    img_np,
                    (x1, y2),
                    (x1 + label_size[0], y2 + label_size[1] + 5),
                    gt_color,
                    -1,
                )
                cv2.putText(
                    img_np,
                    gt_label_text,
                    (x1, y2 + label_size[1] + 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),  # Black text on green background
                    2,
                )

            ax.imshow(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB))
            ax.set_title(f"Sample {idx}", fontsize=10)
            ax.axis("off")

    # Hide unused subplots
    for idx in range(len(indices), len(axes)):
        axes[idx].axis("off")

    plt.suptitle(
        "Model Predictions\nColored Boxes: Predictions (Class + Score) | Green Boxes: Ground Truth (GT: Class)",
        fontweight="bold",
        fontsize=13,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_evaluation_metrics(metrics, class_names, save_path):
    """Plot evaluation metrics"""
    fig = plt.figure(figsize=(16, 10))

    # 1. Overall metrics
    ax1 = plt.subplot(2, 2, 1)
    overall_metrics = {
        "mAP": metrics["mAP"],
        "Mean Precision": metrics["mean_precision"],
        "Mean Recall": metrics["mean_recall"],
    }
    bars = ax1.bar(
        overall_metrics.keys(),
        overall_metrics.values(),
        color=["#2ecc71", "#3498db", "#e74c3c"],
    )
    ax1.set_ylim([0, 1])
    ax1.set_title("Overall Metrics", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Score")
    ax1.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # 2. Per-class AP
    ax2 = plt.subplot(2, 2, 2)
    class_names_short = [name[:15] + "..." if len(name) > 15 else name for name in class_names]
    class_aps = metrics["class_aps"][: len(class_names)]

    bars = ax2.barh(range(len(class_aps)), class_aps)
    ax2.set_yticks(range(len(class_aps)))
    ax2.set_yticklabels(class_names_short)
    ax2.set_xlabel("Average Precision")
    ax2.set_xlim([0, 1])
    ax2.set_title("Per-Class Average Precision", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="x")

    # Color bars by value
    for i, bar in enumerate(bars):
        if class_aps[i] >= 0.7:
            bar.set_color("#2ecc71")  # Good
        elif class_aps[i] >= 0.5:
            bar.set_color("#f39c12")  # Medium
        else:
            bar.set_color("#e74c3c")  # Needs improvement

    # 3. Per-class Precision
    ax3 = plt.subplot(2, 2, 3)
    class_precisions = metrics["class_precisions"][: len(class_names)]

    bars = ax3.barh(range(len(class_precisions)), class_precisions, color="#3498db")
    ax3.set_yticks(range(len(class_precisions)))
    ax3.set_yticklabels(class_names_short)
    ax3.set_xlabel("Precision")
    ax3.set_xlim([0, 1])
    ax3.set_title("Per-Class Precision", fontsize=12, fontweight="bold")
    ax3.grid(True, alpha=0.3, axis="x")

    # 4. Per-class Recall
    ax4 = plt.subplot(2, 2, 4)
    class_recalls = metrics["class_recalls"][: len(class_names)]

    bars = ax4.barh(range(len(class_recalls)), class_recalls, color="#e74c3c")
    ax4.set_yticks(range(len(class_recalls)))
    ax4.set_yticklabels(class_names_short)
    ax4.set_xlabel("Recall")
    ax4.set_xlim([0, 1])
    ax4.set_title("Per-Class Recall", fontsize=12, fontweight="bold")
    ax4.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()

    print("=" * 80)
    print("MODEL EVALUATION AND GRAD-CAM VISUALIZATION")
    print("=" * 80)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Set device
    device = torch.device(args.device)
    print(f"\nUsing device: {device}")

    # ========================================================================
    # 1. LOAD MODEL
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: LOADING MODEL")
    print("=" * 80)

    # Load dataset info
    with open("outputs/statistics/dataset_report.json", "r") as f:
        dataset_report = json.load(f)

    class_names = dataset_report["dataset_info"]["class_names"]
    num_classes = len(class_names) + 1

    print(f"\n  Model path: {args.model_path}")
    print(f"  Backbone: {args.backbone}")
    print(f"  Number of classes: {num_classes}")

    # Create model
    model = create_faster_rcnn_model(
        num_classes=num_classes, backbone_name=args.backbone, pretrained=False
    )

    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"\n  ✓ Model loaded successfully")
    if "epoch" in checkpoint:
        print(f"  Training epoch: {checkpoint['epoch'] + 1}")
    if "best_loss" in checkpoint:
        print(f"  Best validation loss: {checkpoint['best_loss']:.4f}")

    # ========================================================================
    # 2. LOAD DATASET
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: LOADING DATASET")
    print("=" * 80)

    data_dir = Path(args.data_dir)

    # Create dataset
    val_transform = get_validation_transform(image_size=args.image_size)

    dataset = BoneFractureDataset(
        root_dir=data_dir / args.split / "images",
        ann_file=data_dir / f"{args.split}.json",
        transforms=val_transform,
        use_mosaic=False,
    )

    print(f"\n  Split: {args.split}")
    print(f"  Number of samples: {len(dataset)}")

    # Create dataloader
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == "cuda" else False,
    )

    print(f"  Number of batches: {len(data_loader)}")

    # ========================================================================
    # 3. EVALUATE MODEL
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: EVALUATING MODEL")
    print("=" * 80)

    print(f"\n  IoU threshold: {args.iou_threshold}")
    print(f"  Confidence threshold: {args.conf_threshold}")

    metrics = evaluate_detection(
        model=model,
        data_loader=data_loader,
        device=device,
        iou_threshold=args.iou_threshold,
        conf_threshold=args.conf_threshold,
        num_classes=len(class_names),  # Number of classes excluding background
    )

    # Print results
    print_evaluation_results(metrics, class_names)

    # Plot metrics
    plot_evaluation_metrics(
        metrics, class_names, save_path=Path(args.output_dir) / "evaluation_metrics.png"
    )
    print(f"\n  Saved metrics plot: {args.output_dir}/evaluation_metrics.png")

    # Plot confusion matrix
    if "confusion_matrix" in metrics:
        print("\n  Generating confusion matrix...")
        confusion_matrix = metrics["confusion_matrix"]
        
        # Plot normalized confusion matrix
        plot_confusion_matrix(
            confusion_matrix=confusion_matrix,
            class_names=class_names,
            save_path=Path(args.output_dir) / "confusion_matrix_normalized.png",
            normalize=True,
        )
        print(f"  Saved normalized confusion matrix: {args.output_dir}/confusion_matrix_normalized.png")
        
        # Plot absolute confusion matrix
        plot_confusion_matrix(
            confusion_matrix=confusion_matrix,
            class_names=class_names,
            save_path=Path(args.output_dir) / "confusion_matrix_absolute.png",
            normalize=False,
        )
        print(f"  Saved absolute confusion matrix: {args.output_dir}/confusion_matrix_absolute.png")

    # Save metrics to JSON
    metrics_dict = {
        "mAP": float(metrics["mAP"]),
        "mean_precision": float(metrics["mean_precision"]),
        "mean_recall": float(metrics["mean_recall"]),
        "per_class": {
            class_names[i]: {
                "ap": float(metrics["class_aps"][i]),
                "precision": float(metrics["class_precisions"][i]),
                "recall": float(metrics["class_recalls"][i]),
            }
            for i in range(min(len(class_names), len(metrics["class_aps"])))
        },
    }
    
    # Add confusion matrix to JSON if available
    if "confusion_matrix" in metrics:
        metrics_dict["confusion_matrix"] = metrics["confusion_matrix"].tolist()

    with open(Path(args.output_dir) / "evaluation_results.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    print(f"  Saved results: {args.output_dir}/evaluation_results.json")

    # ========================================================================
    # 4. VISUALIZE PREDICTIONS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: VISUALIZING PREDICTIONS")
    print("=" * 80)

    visualize_predictions(
        model=model,
        dataset=dataset,
        device=device,
        class_names=class_names,
        num_samples=args.num_gradcam_samples,
        save_path=Path(args.output_dir) / "sample_predictions.png",
    )
    plt.show()

    print(f"\n  Saved predictions: {args.output_dir}/sample_predictions.png")

    # ========================================================================
    # 5. GENERATE GRAD-CAM VISUALIZATIONS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: GENERATING GRAD-CAM VISUALIZATIONS")
    print("=" * 80)

    print(f"\n  Generating Grad-CAM for {args.num_gradcam_samples} samples...")

    # Select random samples
    indices = np.random.choice(
        len(dataset), min(args.num_gradcam_samples, len(dataset)), replace=False
    )
    sample_images = [dataset[i][0] for i in indices]
    sample_targets = [dataset[i][1] for i in indices]

    # Generate Grad-CAM visualizations
    gradcam_visualizations = visualize_multiple_cams(
        model=model,
        images=sample_images,
        class_names=class_names,
        device=device,
        targets=sample_targets,
        save_path=Path(args.output_dir) / "gradcam_visualizations.png",
    )
    plt.show()

    print(f"\n  Saved Grad-CAM visualizations: {args.output_dir}/gradcam_visualizations.png")

    # Generate individual Grad-CAM for detailed view
    print(f"\n  Generating detailed Grad-CAM for 3 samples...")

    gradcam = FasterRCNNGradCAM(model)

    fig, axes = plt.subplots(3, 3, figsize=(18, 18))

    for idx in range(min(3, len(sample_images))):
        image = sample_images[idx].to(device)
        target = sample_targets[idx] if idx < len(sample_targets) else None

        # Generate CAM
        cam, prediction = gradcam.generate_cam(image)

        # Visualize
        # Original image
        ax = axes[idx, 0]
        img_np = image.cpu().permute(1, 2, 0).numpy()
        img_np = (img_np * 255).astype(np.uint8)
        if img_np.shape[2] == 1:
            ax.imshow(img_np.squeeze(), cmap="gray")
        else:
            ax.imshow(img_np)
        ax.set_title("Original Image", fontsize=12)
        ax.axis("off")

        # Grad-CAM heatmap
        ax = axes[idx, 1]
        if cam is not None:
            ax.imshow(cam, cmap="jet")
            ax.set_title("Grad-CAM Heatmap", fontsize=12)
        else:
            ax.text(0.5, 0.5, "No detection", ha="center", va="center")
            ax.set_title("Grad-CAM Heatmap", fontsize=12)
        ax.axis("off")

        # Overlay with predictions and ground truth
        ax = axes[idx, 2]
        vis_image = gradcam.visualize(image, cam, prediction, class_names, target=target)
        ax.imshow(cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB))
        ax.set_title("Grad-CAM + Predictions + GT", fontsize=12)
        ax.axis("off")

    plt.suptitle(
        "Detailed Grad-CAM (Colored: Predictions | Green: Ground Truth)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "detailed_gradcam.png", dpi=300, bbox_inches="tight")
    plt.show()

    print(f"  Saved detailed Grad-CAM: {args.output_dir}/detailed_gradcam.png")

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETED!")
    print("=" * 80)
    print("\nGenerated files:")
    print(f"  - {args.output_dir}/evaluation_metrics.png")
    print(f"  - {args.output_dir}/evaluation_results.json")
    print(f"  - {args.output_dir}/confusion_matrix_normalized.png")
    print(f"  - {args.output_dir}/confusion_matrix_absolute.png")
    print(f"  - {args.output_dir}/sample_predictions.png")
    print(f"  - {args.output_dir}/gradcam_visualizations.png")
    print(f"  - {args.output_dir}/detailed_gradcam.png")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\nmAP @ IoU={args.iou_threshold}: {metrics['mAP']:.4f}")
    print(f"Mean Precision: {metrics['mean_precision']:.4f}")
    print(f"Mean Recall: {metrics['mean_recall']:.4f}")
    
    if "confusion_matrix" in metrics:
        print(f"\nConfusion matrix saved:")
        print(f"  - {args.output_dir}/confusion_matrix_normalized.png")
        print(f"  - {args.output_dir}/confusion_matrix_absolute.png")


if __name__ == "__main__":
    main()
