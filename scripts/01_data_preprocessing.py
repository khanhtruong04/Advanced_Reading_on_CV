"""
Data Preprocessing and Analysis Script
This script performs:
1. Data exploration and statistics
2. Remove images without labels
3. Convert YOLO format to COCO format
4. Data visualization and analysis
5. Class imbalance analysis
"""

import os
import sys
import json
import yaml
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.data_converter import convert_yolo_to_coco, load_yolo_annotations
from utils.data_analysis import (
    analyze_dataset,
    calculate_class_weights,
    visualize_dataset_statistics,
    draw_annotations,
    generate_training_recommendations,
)

# Set style
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")


def main():
    print("=" * 80)
    print("BONE FRACTURE DETECTION - DATA PREPROCESSING")
    print("=" * 80)

    # Create output directories
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("outputs/statistics", exist_ok=True)
    os.makedirs("outputs/visualizations", exist_ok=True)
    os.makedirs("data_coco", exist_ok=True)

    # Load data configuration
    data_path = Path("data_bonefracture")
    with open(data_path / "data.yaml", "r") as f:
        data_config = yaml.safe_load(f)

    print(f"\nDataset Configuration:")
    print(f"  Number of classes: {data_config['nc']}")
    print(f"  Class names: {data_config['names']}")

    # ========================================================================
    # 1. ANALYZE DATASET
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: ANALYZING DATASET")
    print("=" * 80)

    all_stats = {}
    all_images_to_remove = {}

    for split in ["train", "valid", "test"]:
        images_dir = data_path / split / "images"
        labels_dir = data_path / split / "labels"

        stats, images_to_remove = analyze_dataset(split, images_dir, labels_dir)
        all_stats[split] = stats
        all_images_to_remove[split] = images_to_remove

        print(f"\n{split.upper()} SET:")
        print(f"  Total images: {stats['total_images']}")
        print(f"  Images with labels: {stats['images_with_labels']}")
        print(f"  Images without labels: {stats['images_without_labels']}")
        print(f"  Total annotations: {stats['total_annotations']}")
        print(
            f"  Avg annotations per image: {np.mean(stats['annotations_per_image']):.2f}"
        )
        print(f"\n  Class distribution:")
        for class_id, count in sorted(stats["class_distribution"].items()):
            percentage = (
                count / stats["total_annotations"] * 100
                if stats["total_annotations"] > 0
                else 0
            )
            print(f"    {data_config['names'][class_id]}: {count} ({percentage:.1f}%)")

    # ========================================================================
    # 2. REMOVE IMAGES WITHOUT LABELS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: REMOVING IMAGES WITHOUT LABELS")
    print("=" * 80)

    total_removed = 0
    for split, images_to_remove in all_images_to_remove.items():
        if images_to_remove:
            print(f"\n  Removing {len(images_to_remove)} images from {split} set...")
            for img_file in images_to_remove:
                if img_file.exists():
                    img_file.unlink()
                label_file = data_path / split / "labels" / (img_file.stem + ".txt")
                if label_file.exists():
                    label_file.unlink()
            total_removed += len(images_to_remove)

    print(f"\n  Total images removed: {total_removed}")

    # ========================================================================
    # 3. VISUALIZE STATISTICS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: GENERATING VISUALIZATIONS")
    print("=" * 80)

    # Main statistics visualization
    fig = visualize_dataset_statistics(
        all_stats,
        data_config["names"],
        save_path="outputs/statistics/dataset_analysis.png",
    )
    plt.show()
    print("\n  Saved: outputs/statistics/dataset_analysis.png")

    # X-ray quality comparison
    print("\n  Generating X-ray quality comparison...")
    train_images_dir = data_path / "train" / "images"
    sample_images = sorted(train_images_dir.glob("*.jpg"))[:6]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for idx, img_path in enumerate(sample_images):
        if idx >= 6:
            break
        ax = axes[idx // 3, idx % 3]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)

        mean_intensity = img.mean()
        contrast = img.std()

        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_clahe = clahe.apply(img)

        # Display side by side
        combined = np.hstack([img, img_clahe])
        ax.imshow(combined, cmap="gray")
        ax.set_title(
            f"Original | CLAHE\nIntensity: {mean_intensity:.1f}, Contrast: {contrast:.1f}",
            fontsize=9,
        )
        ax.axis("off")

    plt.suptitle(
        "Sample X-ray Images: Original vs CLAHE Enhanced",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(
        "outputs/visualizations/xray_quality_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()
    print("  Saved: outputs/visualizations/xray_quality_comparison.png")

    # Sample annotations
    print("\n  Generating sample annotations...")
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))

    visualized_classes = set()
    sample_count = 0
    train_images = sorted((data_path / "train" / "images").glob("*.jpg"))

    for img_path in train_images:
        if sample_count >= 9:
            break

        label_path = data_path / "train" / "labels" / (img_path.stem + ".txt")
        annotations = load_yolo_annotations(label_path)

        if not annotations:
            continue

        ann_classes = {ann["class_id"] for ann in annotations}
        new_classes = ann_classes - visualized_classes

        if new_classes or len(visualized_classes) < 3:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            img_vis = draw_annotations(img, annotations, data_config["names"])

            ax = axes[sample_count // 3, sample_count % 3]
            ax.imshow(cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB))

            classes_in_image = ", ".join([data_config["names"][c] for c in ann_classes])
            ax.set_title(f"{classes_in_image}", fontsize=9)
            ax.axis("off")

            visualized_classes.update(ann_classes)
            sample_count += 1

    for idx in range(sample_count, 9):
        axes[idx // 3, idx % 3].axis("off")

    plt.suptitle("Sample Annotations from Training Set", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(
        "outputs/visualizations/sample_annotations.png", dpi=300, bbox_inches="tight"
    )
    plt.show()
    print("  Saved: outputs/visualizations/sample_annotations.png")

    # ========================================================================
    # 4. CLASS IMBALANCE ANALYSIS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: CLASS IMBALANCE ANALYSIS")
    print("=" * 80)

    class_weights = calculate_class_weights(
        all_stats["train"]["class_distribution"], data_config["nc"]
    )

    train_class_counts = np.array(
        [all_stats["train"]["class_distribution"][i] for i in range(data_config["nc"])]
    )
    max_count = train_class_counts.max()
    min_count = train_class_counts.min()
    imbalance_ratio = max_count / min_count if min_count > 0 else float("inf")

    print(f"\n  Imbalance Ratio: {imbalance_ratio:.2f}")
    print(
        f"  Most common class: {data_config['names'][train_class_counts.argmax()]} ({max_count} samples)"
    )
    print(
        f"  Least common class: {data_config['names'][train_class_counts.argmin()]} ({min_count} samples)"
    )

    print("\n  Recommended Class Weights:")
    class_weights_dict = {}
    for i, (name, weight) in enumerate(zip(data_config["names"], class_weights)):
        print(f"    {name}: {weight:.3f}")
        class_weights_dict[name] = float(weight)

    # Save class weights
    with open("outputs/statistics/class_weights.json", "w") as f:
        json.dump(class_weights_dict, f, indent=2)
    print("\n  Saved: outputs/statistics/class_weights.json")

    # ========================================================================
    # 5. GENERATE TRAINING RECOMMENDATIONS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: GENERATING TRAINING RECOMMENDATIONS")
    print("=" * 80)

    recommendations = generate_training_recommendations(all_stats)

    print(f"\n  INPUT IMAGE SIZE:")
    print(f"    Median: {recommendations['input_size']['median']}")
    print(f"    Recommended: {recommendations['input_size']['recommended']}")

    print(f"\n  ANCHOR SIZES:")
    print(f"    Calculated: {recommendations['anchor_sizes']['calculated']}")
    print(f"    Standard FPN: {recommendations['anchor_sizes']['standard_fpn']}")

    print(f"\n  ANCHOR RATIOS: {recommendations['anchor_ratios']}")

    print(f"\n  FPN LEVELS: {recommendations['fpn_levels']}")

    print(f"\n  OBJECT SIZE DISTRIBUTION:")
    for size_type, (count, percentage) in recommendations[
        "object_distribution"
    ].items():
        print(f"    {size_type.capitalize()}: {count} ({percentage})")

    print(f"\n  TRAINING PARAMETERS:")
    for param, value in recommendations["training_params"].items():
        print(f"    {param}: {value}")

    # Save recommendations
    with open("outputs/statistics/training_recommendations.json", "w") as f:
        # Convert numpy types to Python types for JSON serialization
        recommendations_serializable = json.loads(
            json.dumps(
                recommendations,
                default=lambda x: int(x) if isinstance(x, np.integer) else x,
            )
        )
        json.dump(recommendations_serializable, f, indent=2)
    print("\n  Saved: outputs/statistics/training_recommendations.json")

    # ========================================================================
    # 6. CONVERT TO COCO FORMAT
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 6: CONVERTING TO COCO FORMAT")
    print("=" * 80)

    output_dir = Path("data_coco")

    for split in ["train", "valid", "test"]:
        images_dir = data_path / split / "images"
        labels_dir = data_path / split / "labels"

        convert_yolo_to_coco(
            split, images_dir, labels_dir, output_dir, data_config["names"]
        )

    # ========================================================================
    # 7. SAVE COMPLETE REPORT
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 7: SAVING COMPLETE REPORT")
    print("=" * 80)

    report = {
        "dataset_info": {
            "num_classes": data_config["nc"],
            "class_names": data_config["names"],
        },
        "splits": {},
        "recommendations": recommendations,
        "class_weights": class_weights_dict,
    }

    for split in ["train", "valid", "test"]:
        stats = all_stats[split]
        report["splits"][split] = {
            "total_images": stats["images_with_labels"],
            "total_annotations": stats["total_annotations"],
            "avg_annotations_per_image": float(np.mean(stats["annotations_per_image"])),
            "class_distribution": {
                data_config["names"][i]: int(stats["class_distribution"][i])
                for i in range(data_config["nc"])
            },
            "image_stats": {
                "median_width": float(np.median([s[0] for s in stats["image_sizes"]])),
                "median_height": float(np.median([s[1] for s in stats["image_sizes"]])),
                "mean_intensity": float(np.mean(stats["image_intensities"])),
                "mean_contrast": float(np.mean(stats["image_contrasts"])),
            },
        }

    with open("outputs/statistics/dataset_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n  Saved: outputs/statistics/dataset_report.json")

    # ========================================================================
    # DONE
    # ========================================================================
    print("\n" + "=" * 80)
    print("DATA PREPROCESSING COMPLETED!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - outputs/statistics/dataset_analysis.png")
    print("  - outputs/statistics/class_weights.json")
    print("  - outputs/statistics/training_recommendations.json")
    print("  - outputs/statistics/dataset_report.json")
    print("  - outputs/visualizations/xray_quality_comparison.png")
    print("  - outputs/visualizations/sample_annotations.png")
    print("  - data_coco/train.json")
    print("  - data_coco/valid.json")
    print("  - data_coco/test.json")


if __name__ == "__main__":
    main()
