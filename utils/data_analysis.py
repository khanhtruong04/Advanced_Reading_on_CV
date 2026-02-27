"""
Data analysis utilities for dataset statistics and visualization
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from collections import Counter
from .data_converter import load_yolo_annotations


def analyze_dataset(split_name, images_dir, labels_dir):
    """Analyze a dataset split"""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)

    image_files = sorted(images_dir.glob("*.jpg"))

    stats = {
        "total_images": 0,
        "images_with_labels": 0,
        "images_without_labels": 0,
        "total_annotations": 0,
        "class_distribution": Counter(),
        "image_sizes": [],
        "bbox_sizes": [],
        "bbox_aspect_ratios": [],
        "annotations_per_image": [],
        "image_intensities": [],
        "image_contrasts": [],
    }

    images_to_remove = []

    for img_file in tqdm(image_files, desc=f"Analyzing {split_name}"):
        stats["total_images"] += 1

        # Check corresponding label file
        label_file = labels_dir / (img_file.stem + ".txt")
        annotations = load_yolo_annotations(label_file)

        if not annotations:
            stats["images_without_labels"] += 1
            images_to_remove.append(img_file)
            continue

        stats["images_with_labels"] += 1
        stats["annotations_per_image"].append(len(annotations))

        # Load image for statistics
        img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            h, w = img.shape
            stats["image_sizes"].append((w, h))

            # Image quality metrics for X-ray
            stats["image_intensities"].append(img.mean())
            stats["image_contrasts"].append(img.std())

            # Annotation statistics
            for ann in annotations:
                stats["total_annotations"] += 1
                stats["class_distribution"][ann["class_id"]] += 1

                # Bbox statistics (normalized)
                x, y, bw, bh = ann["bbox"]
                stats["bbox_sizes"].append((bw * w, bh * h))  # Absolute size
                if bh > 0:
                    stats["bbox_aspect_ratios"].append(bw / bh)

    return stats, images_to_remove


def calculate_class_weights(class_distribution, num_classes):
    """Calculate class weights for handling imbalance"""
    class_counts = np.array([class_distribution[i] for i in range(num_classes)])
    total_samples = class_counts.sum()
    class_weights = total_samples / (num_classes * class_counts)
    return class_weights


def visualize_dataset_statistics(all_stats, class_names, save_path=None):
    """Create comprehensive dataset visualizations"""
    fig = plt.figure(figsize=(20, 16))

    # 1. Class distribution across splits
    ax1 = plt.subplot(3, 3, 1)
    class_data = []
    for split in ["train", "valid", "test"]:
        for class_id in range(len(class_names)):
            count = all_stats[split]["class_distribution"][class_id]
            class_data.append(
                {"Split": split, "Class": class_names[class_id], "Count": count}
            )
    df_class = pd.DataFrame(class_data)
    df_class_pivot = df_class.pivot(index="Class", columns="Split", values="Count")
    df_class_pivot.plot(kind="bar", ax=ax1)
    ax1.set_title("Class Distribution Across Splits", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Class")
    ax1.set_ylabel("Count")
    ax1.legend(title="Split")
    ax1.tick_params(axis="x", rotation=45)

    # 2. Class imbalance in training set
    ax2 = plt.subplot(3, 3, 2)
    train_class_counts = [
        all_stats["train"]["class_distribution"][i] for i in range(len(class_names))
    ]
    class_names_short = [
        name[:20] + "..." if len(name) > 20 else name for name in class_names
    ]
    colors = sns.color_palette("husl", len(class_names_short))
    ax2.pie(
        train_class_counts, labels=class_names_short, autopct="%1.1f%%", colors=colors
    )
    ax2.set_title("Training Set Class Distribution", fontsize=12, fontweight="bold")

    # 3. Annotations per image distribution
    ax3 = plt.subplot(3, 3, 3)
    for split in ["train", "valid", "test"]:
        ax3.hist(
            all_stats[split]["annotations_per_image"], alpha=0.5, label=split, bins=20
        )
    ax3.set_title("Annotations per Image", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Number of Annotations")
    ax3.set_ylabel("Frequency")
    ax3.legend()

    # 4. Image size distribution
    ax4 = plt.subplot(3, 3, 4)
    train_widths = [s[0] for s in all_stats["train"]["image_sizes"]]
    train_heights = [s[1] for s in all_stats["train"]["image_sizes"]]
    ax4.scatter(train_widths, train_heights, alpha=0.5)
    ax4.set_title("Image Size Distribution (Training)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Width (pixels)")
    ax4.set_ylabel("Height (pixels)")
    ax4.grid(True, alpha=0.3)

    # 5. Bounding box size distribution
    ax5 = plt.subplot(3, 3, 5)
    bbox_widths = [s[0] for s in all_stats["train"]["bbox_sizes"]]
    bbox_heights = [s[1] for s in all_stats["train"]["bbox_sizes"]]
    ax5.scatter(bbox_widths, bbox_heights, alpha=0.3)
    ax5.set_title("Bounding Box Size Distribution", fontsize=12, fontweight="bold")
    ax5.set_xlabel("Width (pixels)")
    ax5.set_ylabel("Height (pixels)")
    ax5.grid(True, alpha=0.3)

    # 6. Aspect ratio distribution
    ax6 = plt.subplot(3, 3, 6)
    ax6.hist(all_stats["train"]["bbox_aspect_ratios"], bins=50, edgecolor="black")
    ax6.set_title("Bounding Box Aspect Ratio", fontsize=12, fontweight="bold")
    ax6.set_xlabel("Aspect Ratio (width/height)")
    ax6.set_ylabel("Frequency")
    ax6.axvline(x=1.0, color="r", linestyle="--", label="Square")
    ax6.legend()

    # 7. Image intensity distribution (X-ray specific)
    ax7 = plt.subplot(3, 3, 7)
    for split in ["train", "valid", "test"]:
        ax7.hist(all_stats[split]["image_intensities"], alpha=0.5, label=split, bins=30)
    ax7.set_title("Image Intensity Distribution", fontsize=12, fontweight="bold")
    ax7.set_xlabel("Mean Pixel Intensity")
    ax7.set_ylabel("Frequency")
    ax7.legend()

    # 8. Image contrast distribution (X-ray specific)
    ax8 = plt.subplot(3, 3, 8)
    for split in ["train", "valid", "test"]:
        ax8.hist(all_stats[split]["image_contrasts"], alpha=0.5, label=split, bins=30)
    ax8.set_title("Image Contrast Distribution", fontsize=12, fontweight="bold")
    ax8.set_xlabel("Std Dev of Pixel Intensity")
    ax8.set_ylabel("Frequency")
    ax8.legend()

    # 9. Dataset summary table
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis("off")
    summary_data = []
    for split in ["train", "valid", "test"]:
        summary_data.append(
            [
                split.capitalize(),
                all_stats[split]["images_with_labels"],
                all_stats[split]["total_annotations"],
                f"{np.mean(all_stats[split]['annotations_per_image']):.2f}",
            ]
        )
    table = ax9.table(
        cellText=summary_data,
        colLabels=["Split", "Images", "Annotations", "Avg/Image"],
        cellLoc="center",
        loc="center",
        colWidths=[0.2, 0.2, 0.3, 0.3],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax9.set_title("Dataset Summary", fontsize=12, fontweight="bold", pad=20)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def draw_annotations(image, annotations, class_names):
    """Draw bounding boxes and labels on image"""
    img_vis = (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if len(image.shape) == 2
        else image.copy()
    )
    h, w = image.shape[:2]

    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 128),
    ]

    for ann in annotations:
        class_id = ann["class_id"]
        x, y, bw, bh = ann["bbox"]

        # Convert normalized to absolute coordinates
        x1 = int(x * w)
        y1 = int(y * h)
        x2 = int((x + bw) * w)
        y2 = int((y + bh) * h)

        color = colors[class_id % len(colors)]
        cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 2)

        # Add label
        label = class_names[class_id]
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(
            img_vis, (x1, y1 - label_size[1] - 5), (x1 + label_size[0], y1), color, -1
        )
        cv2.putText(
            img_vis,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )

    return img_vis


def generate_training_recommendations(all_stats):
    """Generate training recommendations based on data analysis"""
    train_stats = all_stats["train"]

    # Image size recommendations
    train_widths = [s[0] for s in train_stats["image_sizes"]]
    train_heights = [s[1] for s in train_stats["image_sizes"]]
    median_width = np.median(train_widths)
    median_height = np.median(train_heights)

    # Anchor size recommendations
    bbox_areas = [w * h for w, h in train_stats["bbox_sizes"]]
    bbox_areas_sorted = sorted(bbox_areas)
    percentiles = [20, 40, 60, 80, 95]
    anchor_sizes = [np.sqrt(np.percentile(bbox_areas_sorted, p)) for p in percentiles]

    # FPN level recommendations
    small_objects = sum(1 for area in bbox_areas if area < 32**2)
    medium_objects = sum(1 for area in bbox_areas if 32**2 <= area < 96**2)
    large_objects = sum(1 for area in bbox_areas if area >= 96**2)

    recommendations = {
        "input_size": {
            "median": (int(median_width), int(median_height)),
            "recommended": {"short_side": 800, "long_side": 1333},
        },
        "anchor_sizes": {
            "calculated": [int(s) for s in anchor_sizes],
            "standard_fpn": [32, 64, 128, 256, 512],
        },
        "anchor_ratios": [0.5, 1.0, 2.0],
        "fpn_levels": ["P2", "P3", "P4", "P5"],
        "object_distribution": {
            "small": (small_objects, f"{small_objects/len(bbox_areas)*100:.1f}%"),
            "medium": (medium_objects, f"{medium_objects/len(bbox_areas)*100:.1f}%"),
            "large": (large_objects, f"{large_objects/len(bbox_areas)*100:.1f}%"),
        },
        "training_params": {
            "batch_size": 4,
            "learning_rate": 0.001,
            "roi_batch_size": 256,
            "rpn_nms_thresh": 0.7,
            "detection_nms_thresh": 0.5,
            "max_detections": 100,
        },
    }

    return recommendations
