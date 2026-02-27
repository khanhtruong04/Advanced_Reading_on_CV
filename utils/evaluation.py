"""
Evaluation utilities for object detection
"""

import torch
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay


def compute_iou(box1, box2):
    """
    Compute IoU between two boxes

    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]

    Returns:
        iou: Intersection over Union
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / (union + 1e-6)


def compute_ap(recalls, precisions):
    """
    Compute Average Precision (AP) using 11-point interpolation
    """
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))

    # Make precision monotonically decreasing
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # Compute AP using 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        if np.sum(recalls >= t) == 0:
            p = 0
        else:
            p = np.max(precisions[recalls >= t])
        ap += p / 11.0

    return ap


def evaluate_detection(
    model, data_loader, device, iou_threshold=0.5, conf_threshold=0.05, num_classes=None
):
    """
    Evaluate object detection model

    Args:
        model: Detection model
        data_loader: DataLoader
        device: Device
        iou_threshold: IoU threshold for matching
        conf_threshold: Confidence threshold
        num_classes: Number of classes (excluding background). If None, will be inferred from data.

    Returns:
        metrics: Dictionary with evaluation metrics
    """
    model.eval()

    all_predictions = []
    all_ground_truths = []

    # Collect predictions and ground truths
    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc="Evaluating"):
            images = [img.to(device) for img in images]

            outputs = model(images)

            for i, output in enumerate(outputs):
                image_id = targets[i]["image_id"].item()

                # Filter by confidence
                keep = output["scores"] > conf_threshold
                boxes = output["boxes"][keep].cpu().numpy()
                scores = output["scores"][keep].cpu().numpy()
                labels = output["labels"][keep].cpu().numpy()

                all_predictions.append(
                    {
                        "image_id": image_id,
                        "boxes": boxes,
                        "scores": scores,
                        "labels": labels,
                    }
                )

                all_ground_truths.append(
                    {
                        "image_id": image_id,
                        "boxes": targets[i]["boxes"].cpu().numpy(),
                        "labels": targets[i]["labels"].cpu().numpy(),
                    }
                )

    # Compute metrics per class
    if num_classes is None:
        # Infer from data
        max_gt_label = (
            max([l.max() for gt in all_ground_truths for l in [gt["labels"]] if len(l) > 0])
            if any(len(gt["labels"]) > 0 for gt in all_ground_truths)
            else 0
        )
        max_pred_label = (
            max([l.max() for pred in all_predictions for l in [pred["labels"]] if len(l) > 0])
            if any(len(pred["labels"]) > 0 for pred in all_predictions)
            else 0
        )
        num_classes = max(max_gt_label, max_pred_label)
    
    # num_classes is the maximum label value (1-indexed), which equals the number of classes

    class_aps = []
    class_precisions = []
    class_recalls = []

    for class_id in range(1, num_classes + 1):
        # Get predictions and ground truths for this class
        class_predictions = []
        class_ground_truths = []

        for pred, gt in zip(all_predictions, all_ground_truths):
            # Predictions for this class
            class_mask_pred = pred["labels"] == class_id
            if np.sum(class_mask_pred) > 0:
                class_predictions.append(
                    {
                        "image_id": pred["image_id"],
                        "boxes": pred["boxes"][class_mask_pred],
                        "scores": pred["scores"][class_mask_pred],
                    }
                )

            # Ground truths for this class
            class_mask_gt = gt["labels"] == class_id
            if np.sum(class_mask_gt) > 0:
                class_ground_truths.append(
                    {"image_id": gt["image_id"], "boxes": gt["boxes"][class_mask_gt]}
                )

        if len(class_ground_truths) == 0:
            continue

        # Sort predictions by score
        all_scores = []
        all_boxes = []
        all_image_ids = []

        for pred in class_predictions:
            all_scores.extend(pred["scores"])
            all_boxes.extend(pred["boxes"])
            all_image_ids.extend([pred["image_id"]] * len(pred["scores"]))

        if len(all_scores) == 0:
            class_aps.append(0.0)
            class_precisions.append(0.0)
            class_recalls.append(0.0)
            continue

        sorted_indices = np.argsort(all_scores)[::-1]
        all_boxes = np.array(all_boxes)[sorted_indices]
        all_image_ids = np.array(all_image_ids)[sorted_indices]

        # Match predictions to ground truths
        tp = np.zeros(len(all_boxes))
        fp = np.zeros(len(all_boxes))

        gt_matched = defaultdict(set)

        for i, (box, image_id) in enumerate(zip(all_boxes, all_image_ids)):
            # Find ground truths for this image
            gt_boxes = None
            for gt in class_ground_truths:
                if gt["image_id"] == image_id:
                    gt_boxes = gt["boxes"]
                    break

            if gt_boxes is None or len(gt_boxes) == 0:
                fp[i] = 1
                continue

            # Compute IoU with all ground truths
            ious = [compute_iou(box, gt_box) for gt_box in gt_boxes]
            max_iou_idx = np.argmax(ious)
            max_iou = ious[max_iou_idx]

            if max_iou >= iou_threshold and max_iou_idx not in gt_matched[image_id]:
                tp[i] = 1
                gt_matched[image_id].add(max_iou_idx)
            else:
                fp[i] = 1

        # Compute precision and recall
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)

        total_gt = sum(len(gt["boxes"]) for gt in class_ground_truths)

        recalls = tp_cumsum / (total_gt + 1e-6)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)

        # Compute AP
        ap = compute_ap(recalls, precisions)
        class_aps.append(ap)

        # Store final precision and recall
        if len(precisions) > 0:
            class_precisions.append(precisions[-1])
            class_recalls.append(recalls[-1])
        else:
            class_precisions.append(0.0)
            class_recalls.append(0.0)

    # Compute mAP
    mAP = np.mean(class_aps) if len(class_aps) > 0 else 0.0
    mean_precision = np.mean(class_precisions) if len(class_precisions) > 0 else 0.0
    mean_recall = np.mean(class_recalls) if len(class_recalls) > 0 else 0.0

    # Compute confusion matrix
    confusion_matrix = compute_confusion_matrix(
        all_predictions=all_predictions,
        all_ground_truths=all_ground_truths,
        num_classes=num_classes,
        iou_threshold=iou_threshold,
        conf_threshold=conf_threshold,
    )

    metrics = {
        "mAP": mAP,
        "mean_precision": mean_precision,
        "mean_recall": mean_recall,
        "class_aps": class_aps,
        "class_precisions": class_precisions,
        "class_recalls": class_recalls,
        "confusion_matrix": confusion_matrix,
    }

    return metrics


def compute_confusion_matrix(
    all_predictions, all_ground_truths, num_classes, iou_threshold=0.5, conf_threshold=0.5
):
    """
    Compute confusion matrix for object detection
    
    Args:
        all_predictions: List of predictions with image_id, boxes, scores, labels
        all_ground_truths: List of ground truths with image_id, boxes, labels
        num_classes: Number of classes (excluding background)
        iou_threshold: IoU threshold for matching predictions to ground truths
        conf_threshold: Confidence threshold for predictions
        
    Returns:
        confusion_matrix: numpy array of shape (num_classes, num_classes)
        where confusion_matrix[i, j] = number of GT class i predicted as class j
    """
    # Initialize confusion matrix (rows = GT, cols = Predicted)
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int32)
    
    # Group predictions and ground truths by image
    pred_by_image = defaultdict(list)
    gt_by_image = defaultdict(list)
    
    for pred in all_predictions:
        # Filter by confidence
        keep = pred["scores"] >= conf_threshold
        if np.sum(keep) > 0:
            pred_by_image[pred["image_id"]].append({
                "boxes": pred["boxes"][keep],
                "scores": pred["scores"][keep],
                "labels": pred["labels"][keep],
            })
    
    for gt in all_ground_truths:
        if len(gt["boxes"]) > 0:
            gt_by_image[gt["image_id"]].append({
                "boxes": gt["boxes"],
                "labels": gt["labels"],
            })
    
    # Process each image
    for image_id in set(list(pred_by_image.keys()) + list(gt_by_image.keys())):
        # Get predictions and ground truths for this image
        image_preds = []
        for pred_group in pred_by_image[image_id]:
            for box, score, label in zip(pred_group["boxes"], pred_group["scores"], pred_group["labels"]):
                image_preds.append({
                    "box": box,
                    "score": score,
                    "label": int(label) - 1,  # Convert to 0-indexed
                })
        
        image_gts = []
        for gt_group in gt_by_image[image_id]:
            for box, label in zip(gt_group["boxes"], gt_group["labels"]):
                image_gts.append({
                    "box": box,
                    "label": int(label) - 1,  # Convert to 0-indexed
                })
        
        # Sort predictions by score (highest first)
        image_preds.sort(key=lambda x: x["score"], reverse=True)
        
        # Match predictions to ground truths
        gt_matched = [False] * len(image_gts)
        
        for pred in image_preds:
            pred_label = pred["label"]
            pred_box = pred["box"]
            
            # Skip if label is out of range
            if pred_label < 0 or pred_label >= num_classes:
                continue
            
            best_iou = 0.0
            best_gt_idx = -1
            
            # Find best matching ground truth
            for gt_idx, gt in enumerate(image_gts):
                if gt_matched[gt_idx]:
                    continue
                
                gt_label = gt["label"]
                # Skip if label is out of range
                if gt_label < 0 or gt_label >= num_classes:
                    continue
                
                iou = compute_iou(pred_box, gt["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            # If IoU >= threshold, it's a match
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                gt_label = image_gts[best_gt_idx]["label"]
                gt_matched[best_gt_idx] = True
                
                # Update confusion matrix: GT class i predicted as class j
                if gt_label >= 0 and gt_label < num_classes and pred_label >= 0 and pred_label < num_classes:
                    confusion_matrix[gt_label, pred_label] += 1
    
    return confusion_matrix


def plot_confusion_matrix(
    confusion_matrix, class_names, save_path=None, normalize=True, figsize=(12, 10)
):
    """
    Plot confusion matrix using sklearn's ConfusionMatrixDisplay
    
    Args:
        confusion_matrix: numpy array of shape (num_classes, num_classes)
        class_names: List of class names
        save_path: Path to save the figure
        normalize: Whether to normalize the matrix (show percentages)
        figsize: Figure size
    """
    # Truncate class names for display
    class_names_short = [name[:20] + "..." if len(name) > 20 else name for name in class_names]
    
    # Ensure confusion_matrix is numpy array and convert to int
    confusion_matrix = np.array(confusion_matrix)
    confusion_matrix = np.nan_to_num(confusion_matrix, nan=0, posinf=0, neginf=0).astype(int)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Use sklearn's ConfusionMatrixDisplay
    if normalize:
        # Normalize by row (ground truth) - sklearn uses 'true' normalization
        # Normalize the confusion matrix first
        cm_normalized = confusion_matrix.astype(float)
        row_sums = cm_normalized.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        cm_normalized = cm_normalized / row_sums * 100
        
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm_normalized,
            display_labels=class_names_short,
        )
        display.plot(
            ax=ax,
            values_format=".1f",
            cmap="Blues",
            colorbar=True,
        )
        title_suffix = " (Normalized by Row - Percentage %)"
    else:
        # Display absolute values
        display = ConfusionMatrixDisplay(
            confusion_matrix=confusion_matrix,
            display_labels=class_names_short,
        )
        display.plot(
            ax=ax,
            values_format="d",
            cmap="Blues",
            colorbar=True,
        )
        title_suffix = ""
    
    ax.set_xlabel("Predicted Class", fontsize=12, fontweight="bold")
    ax.set_ylabel("Ground Truth Class", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix{title_suffix}",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    
    # Rotate labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
    
    return fig


def print_evaluation_results(metrics, class_names):
    """Print evaluation results"""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nmAP @ IoU=0.5: {metrics['mAP']:.4f}")
    print(f"Mean Precision: {metrics['mean_precision']:.4f}")
    print(f"Mean Recall: {metrics['mean_recall']:.4f}")

    print("\nPer-Class Results:")
    print("-" * 60)
    print(f"{'Class':<30} {'AP':>10} {'Precision':>10} {'Recall':>10}")
    print("-" * 60)

    for i, (ap, prec, rec) in enumerate(
        zip(metrics["class_aps"], metrics["class_precisions"], metrics["class_recalls"])
    ):
        class_name = class_names[i] if i < len(class_names) else f"Class {i+1}"
        print(f"{class_name:<30} {ap:>10.4f} {prec:>10.4f} {rec:>10.4f}")

    print("=" * 60)
