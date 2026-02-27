"""
Analyze Augmented Dataset Statistics
Compare original vs augmented dataset in COCO format
"""

import os
import sys
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from collections import Counter
import argparse

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze augmented dataset and compare with original"
    )
    
    parser.add_argument(
        "--original-dir",
        type=str,
        default="data_coco",
        help="Path to original COCO dataset",
    )
    parser.add_argument(
        "--augmented-dir",
        type=str,
        default="data_coco_augmented",
        help="Path to augmented COCO dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/statistics_augmented",
        help="Path to save analysis results",
    )
    
    return parser.parse_args()


def load_coco_dataset(ann_file, img_dir):
    """Load COCO format dataset"""
    with open(ann_file, "r") as f:
        coco = json.load(f)
    
    return coco


def analyze_coco_split(split_name, ann_file, img_dir):
    """Analyze a COCO format dataset split"""
    print(f"\nAnalyzing {split_name}...")
    
    # Load annotations
    with open(ann_file, "r") as f:
        coco = json.load(f)
    
    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]
    
    # Build image_id to annotations mapping
    img_to_anns = {}
    for ann in annotations:
        img_id = ann["image_id"]
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)
    
    stats = {
        "total_images": len(images),
        "total_annotations": len(annotations),
        "class_distribution": Counter(),
        "image_sizes": [],
        "bbox_sizes": [],
        "bbox_aspect_ratios": [],
        "annotations_per_image": [],
        "image_intensities": [],
        "image_contrasts": [],
        "bbox_areas": [],
        "categories": categories,
    }
    
    # Analyze images
    for img_info in tqdm(images, desc=f"Processing {split_name}"):
        img_id = img_info["id"]
        img_path = img_dir / img_info["file_name"]
        
        # Image size
        stats["image_sizes"].append((img_info["width"], img_info["height"]))
        
        # Annotations per image
        anns = img_to_anns.get(img_id, [])
        stats["annotations_per_image"].append(len(anns))
        
        # Load image for quality metrics
        if img_path.exists():
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                stats["image_intensities"].append(img.mean())
                stats["image_contrasts"].append(img.std())
        
        # Annotation statistics
        for ann in anns:
            stats["class_distribution"][ann["category_id"]] += 1
            
            # Bbox statistics (COCO format: [x, y, width, height])
            x, y, w, h = ann["bbox"]
            stats["bbox_sizes"].append((w, h))
            stats["bbox_areas"].append(w * h)
            if h > 0:
                stats["bbox_aspect_ratios"].append(w / h)
    
    return stats


def create_comparison_visualizations(orig_stats, aug_stats, class_names, save_dir):
    """Create comprehensive comparison visualizations"""
    
    fig = plt.figure(figsize=(20, 24))
    
    # Define splits
    splits = ["train", "valid", "test"]
    split_labels = {"train": "Training", "valid": "Validation", "test": "Test"}
    
    # ========================================================================
    # 1. DATASET SIZE COMPARISON
    # ========================================================================
    ax1 = plt.subplot(4, 3, 1)
    
    data = []
    for split in splits:
        data.append({
            "Split": split_labels[split],
            "Dataset": "Original",
            "Images": orig_stats[split]["total_images"]
        })
        data.append({
            "Split": split_labels[split],
            "Dataset": "Augmented",
            "Images": aug_stats[split]["total_images"]
        })
    
    df = pd.DataFrame(data)
    df_pivot = df.pivot(index="Split", columns="Dataset", values="Images")
    df_pivot.plot(kind="bar", ax=ax1, color=["#3498db", "#e74c3c"])
    ax1.set_title("Dataset Size Comparison (Images)", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Split")
    ax1.set_ylabel("Number of Images")
    ax1.legend(title="Dataset")
    ax1.tick_params(axis="x", rotation=0)
    
    # Add value labels on bars
    for container in ax1.containers:
        ax1.bar_label(container, fmt='%d', fontsize=10)
    
    # ========================================================================
    # 2. ANNOTATIONS COMPARISON
    # ========================================================================
    ax2 = plt.subplot(4, 3, 2)
    
    data = []
    for split in splits:
        data.append({
            "Split": split_labels[split],
            "Dataset": "Original",
            "Annotations": orig_stats[split]["total_annotations"]
        })
        data.append({
            "Split": split_labels[split],
            "Dataset": "Augmented",
            "Annotations": aug_stats[split]["total_annotations"]
        })
    
    df = pd.DataFrame(data)
    df_pivot = df.pivot(index="Split", columns="Dataset", values="Annotations")
    df_pivot.plot(kind="bar", ax=ax2, color=["#3498db", "#e74c3c"])
    ax2.set_title("Total Annotations Comparison", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Split")
    ax2.set_ylabel("Number of Annotations")
    ax2.legend(title="Dataset")
    ax2.tick_params(axis="x", rotation=0)
    
    # Add value labels
    for container in ax2.containers:
        ax2.bar_label(container, fmt='%d', fontsize=10)
    
    # ========================================================================
    # 3. AUGMENTATION FACTOR
    # ========================================================================
    ax3 = plt.subplot(4, 3, 3)
    
    factors = []
    labels = []
    for split in splits:
        factor = aug_stats[split]["total_images"] / orig_stats[split]["total_images"]
        factors.append(factor)
        labels.append(split_labels[split])
    
    bars = ax3.bar(labels, factors, color=["#2ecc71" if f > 1 else "#95a5a6" for f in factors])
    ax3.axhline(y=1, color='red', linestyle='--', linewidth=2, label='Original Size')
    ax3.set_title("Augmentation Factor", fontsize=14, fontweight="bold")
    ax3.set_xlabel("Split")
    ax3.set_ylabel("Augmentation Factor (x)")
    ax3.legend()
    
    # Add value labels
    for bar, factor in zip(bars, factors):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{factor:.2f}x',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # ========================================================================
    # 4. CLASS DISTRIBUTION - TRAINING (Original)
    # ========================================================================
    ax4 = plt.subplot(4, 3, 4)
    
    train_class_counts_orig = [
        orig_stats["train"]["class_distribution"][i+1] 
        for i in range(len(class_names))
    ]
    
    colors = sns.color_palette("husl", len(class_names))
    wedges, texts, autotexts = ax4.pie(
        train_class_counts_orig, 
        labels=class_names, 
        autopct='%1.1f%%',
        colors=colors,
        startangle=90
    )
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)
    
    ax4.set_title("Training Class Distribution\n(Original Dataset)", 
                  fontsize=12, fontweight="bold")
    
    # ========================================================================
    # 5. CLASS DISTRIBUTION - TRAINING (Augmented)
    # ========================================================================
    ax5 = plt.subplot(4, 3, 5)
    
    train_class_counts_aug = [
        aug_stats["train"]["class_distribution"][i+1] 
        for i in range(len(class_names))
    ]
    
    wedges, texts, autotexts = ax5.pie(
        train_class_counts_aug, 
        labels=class_names, 
        autopct='%1.1f%%',
        colors=colors,
        startangle=90
    )
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)
    
    ax5.set_title("Training Class Distribution\n(Augmented Dataset)", 
                  fontsize=12, fontweight="bold")
    
    # ========================================================================
    # 6. CLASS COUNTS COMPARISON
    # ========================================================================
    ax6 = plt.subplot(4, 3, 6)
    
    data = []
    for i, class_name in enumerate(class_names):
        data.append({
            "Class": class_name,
            "Dataset": "Original",
            "Count": train_class_counts_orig[i]
        })
        data.append({
            "Class": class_name,
            "Dataset": "Augmented",
            "Count": train_class_counts_aug[i]
        })
    
    df = pd.DataFrame(data)
    df_pivot = df.pivot(index="Class", columns="Dataset", values="Count")
    df_pivot.plot(kind="bar", ax=ax6, color=["#3498db", "#e74c3c"])
    ax6.set_title("Training Class Counts Comparison", fontsize=12, fontweight="bold")
    ax6.set_xlabel("Class")
    ax6.set_ylabel("Count")
    ax6.legend(title="Dataset")
    ax6.tick_params(axis="x", rotation=45)
    
    # ========================================================================
    # 7. ANNOTATIONS PER IMAGE - TRAINING
    # ========================================================================
    ax7 = plt.subplot(4, 3, 7)
    
    ax7.hist(orig_stats["train"]["annotations_per_image"], 
             alpha=0.6, label='Original', bins=20, color='#3498db', edgecolor='black')
    ax7.hist(aug_stats["train"]["annotations_per_image"], 
             alpha=0.6, label='Augmented', bins=20, color='#e74c3c', edgecolor='black')
    
    ax7.set_title("Annotations per Image\n(Training Set)", fontsize=12, fontweight="bold")
    ax7.set_xlabel("Number of Annotations")
    ax7.set_ylabel("Frequency")
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # Add mean lines
    orig_mean = np.mean(orig_stats["train"]["annotations_per_image"])
    aug_mean = np.mean(aug_stats["train"]["annotations_per_image"])
    ax7.axvline(orig_mean, color='#3498db', linestyle='--', linewidth=2, 
                label=f'Orig Mean: {orig_mean:.2f}')
    ax7.axvline(aug_mean, color='#e74c3c', linestyle='--', linewidth=2,
                label=f'Aug Mean: {aug_mean:.2f}')
    
    # ========================================================================
    # 8. IMAGE SIZE DISTRIBUTION
    # ========================================================================
    ax8 = plt.subplot(4, 3, 8)
    
    orig_widths = [s[0] for s in orig_stats["train"]["image_sizes"]]
    orig_heights = [s[1] for s in orig_stats["train"]["image_sizes"]]
    aug_widths = [s[0] for s in aug_stats["train"]["image_sizes"]]
    aug_heights = [s[1] for s in aug_stats["train"]["image_sizes"]]
    
    ax8.scatter(orig_widths, orig_heights, alpha=0.5, s=20, 
                label='Original', color='#3498db')
    ax8.scatter(aug_widths, aug_heights, alpha=0.3, s=10, 
                label='Augmented', color='#e74c3c')
    
    ax8.set_title("Image Size Distribution\n(Training Set)", fontsize=12, fontweight="bold")
    ax8.set_xlabel("Width (pixels)")
    ax8.set_ylabel("Height (pixels)")
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # ========================================================================
    # 9. IMAGE QUALITY - INTENSITY
    # ========================================================================
    ax9 = plt.subplot(4, 3, 9)
    
    if orig_stats["train"]["image_intensities"] and aug_stats["train"]["image_intensities"]:
        ax9.hist(orig_stats["train"]["image_intensities"], 
                 alpha=0.6, label='Original', bins=30, color='#3498db', edgecolor='black')
        ax9.hist(aug_stats["train"]["image_intensities"], 
                 alpha=0.6, label='Augmented', bins=30, color='#e74c3c', edgecolor='black')
        
        ax9.set_title("Image Intensity Distribution\n(Training Set)", 
                      fontsize=12, fontweight="bold")
        ax9.set_xlabel("Mean Intensity")
        ax9.set_ylabel("Frequency")
        ax9.legend()
        ax9.grid(True, alpha=0.3)
    
    # ========================================================================
    # 10. IMAGE QUALITY - CONTRAST
    # ========================================================================
    ax10 = plt.subplot(4, 3, 10)
    
    if orig_stats["train"]["image_contrasts"] and aug_stats["train"]["image_contrasts"]:
        ax10.hist(orig_stats["train"]["image_contrasts"], 
                  alpha=0.6, label='Original', bins=30, color='#3498db', edgecolor='black')
        ax10.hist(aug_stats["train"]["image_contrasts"], 
                  alpha=0.6, label='Augmented', bins=30, color='#e74c3c', edgecolor='black')
        
        ax10.set_title("Image Contrast Distribution\n(Training Set)", 
                       fontsize=12, fontweight="bold")
        ax10.set_xlabel("Contrast (Std Dev)")
        ax10.set_ylabel("Frequency")
        ax10.legend()
        ax10.grid(True, alpha=0.3)
    
    # ========================================================================
    # 11. BBOX SIZE DISTRIBUTION
    # ========================================================================
    ax11 = plt.subplot(4, 3, 11)
    
    orig_bbox_areas = orig_stats["train"]["bbox_areas"]
    aug_bbox_areas = aug_stats["train"]["bbox_areas"]
    
    ax11.hist(np.sqrt(orig_bbox_areas), alpha=0.6, label='Original', 
              bins=30, color='#3498db', edgecolor='black')
    ax11.hist(np.sqrt(aug_bbox_areas), alpha=0.6, label='Augmented', 
              bins=30, color='#e74c3c', edgecolor='black')
    
    ax11.set_title("Bounding Box Size Distribution\n(Training Set)", 
                   fontsize=12, fontweight="bold")
    ax11.set_xlabel("Bbox Size (sqrt of area)")
    ax11.set_ylabel("Frequency")
    ax11.legend()
    ax11.grid(True, alpha=0.3)
    
    # ========================================================================
    # 12. SUMMARY STATISTICS TABLE
    # ========================================================================
    ax12 = plt.subplot(4, 3, 12)
    ax12.axis('off')
    
    # Create summary table
    summary_data = []
    summary_data.append(["Metric", "Original", "Augmented", "Change"])
    summary_data.append(["", "", "", ""])
    
    # Training images
    orig_train_imgs = orig_stats["train"]["total_images"]
    aug_train_imgs = aug_stats["train"]["total_images"]
    change = f"+{aug_train_imgs - orig_train_imgs}\n({aug_train_imgs/orig_train_imgs:.2f}x)"
    summary_data.append(["Train Images", f"{orig_train_imgs:,}", f"{aug_train_imgs:,}", change])
    
    # Training annotations
    orig_train_anns = orig_stats["train"]["total_annotations"]
    aug_train_anns = aug_stats["train"]["total_annotations"]
    change = f"+{aug_train_anns - orig_train_anns}\n({aug_train_anns/orig_train_anns:.2f}x)"
    summary_data.append(["Train Annotations", f"{orig_train_anns:,}", f"{aug_train_anns:,}", change])
    
    # Avg annotations per image
    orig_avg = np.mean(orig_stats["train"]["annotations_per_image"])
    aug_avg = np.mean(aug_stats["train"]["annotations_per_image"])
    change = f"{aug_avg - orig_avg:+.2f}"
    summary_data.append(["Avg Anns/Image", f"{orig_avg:.2f}", f"{aug_avg:.2f}", change])
    
    # Image size
    orig_w = np.mean([s[0] for s in orig_stats["train"]["image_sizes"]])
    orig_h = np.mean([s[1] for s in orig_stats["train"]["image_sizes"]])
    aug_w = np.mean([s[0] for s in aug_stats["train"]["image_sizes"]])
    aug_h = np.mean([s[1] for s in aug_stats["train"]["image_sizes"]])
    summary_data.append(["Avg Image Size", 
                        f"{orig_w:.0f}x{orig_h:.0f}", 
                        f"{aug_w:.0f}x{aug_h:.0f}", 
                        ""])
    
    table = ax12.table(cellText=summary_data, cellLoc='center', loc='center',
                      colWidths=[0.3, 0.25, 0.25, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style data rows
    for i in range(2, len(summary_data)):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
    
    ax12.set_title("Summary Statistics", fontsize=14, fontweight="bold", pad=20)
    
    plt.tight_layout()
    plt.savefig(save_dir / "augmented_dataset_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved visualization: {save_dir}/augmented_dataset_comparison.png")


def generate_detailed_statistics(stats, dataset_name):
    """Generate detailed descriptive statistics"""
    
    detailed_stats = {}
    
    for split in ["train", "valid", "test"]:
        split_stats = stats[split]
        detailed_stats[split] = {
            "basic": {
                "total_images": split_stats["total_images"],
                "total_annotations": split_stats["total_annotations"],
            },
            "annotations_per_image": {
                "mean": float(np.mean(split_stats["annotations_per_image"])) if split_stats["annotations_per_image"] else 0,
                "median": float(np.median(split_stats["annotations_per_image"])) if split_stats["annotations_per_image"] else 0,
                "std": float(np.std(split_stats["annotations_per_image"])) if split_stats["annotations_per_image"] else 0,
                "min": int(np.min(split_stats["annotations_per_image"])) if split_stats["annotations_per_image"] else 0,
                "max": int(np.max(split_stats["annotations_per_image"])) if split_stats["annotations_per_image"] else 0,
                "q25": float(np.percentile(split_stats["annotations_per_image"], 25)) if split_stats["annotations_per_image"] else 0,
                "q75": float(np.percentile(split_stats["annotations_per_image"], 75)) if split_stats["annotations_per_image"] else 0,
            },
            "image_sizes": {
                "width": {
                    "mean": float(np.mean([s[0] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                    "median": float(np.median([s[0] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                    "std": float(np.std([s[0] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                    "min": int(np.min([s[0] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                    "max": int(np.max([s[0] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                },
                "height": {
                    "mean": float(np.mean([s[1] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                    "median": float(np.median([s[1] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                    "std": float(np.std([s[1] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                    "min": int(np.min([s[1] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                    "max": int(np.max([s[1] for s in split_stats["image_sizes"]])) if split_stats["image_sizes"] else 0,
                },
            },
            "image_quality": {
                "intensity": {
                    "mean": float(np.mean(split_stats["image_intensities"])) if split_stats["image_intensities"] else 0,
                    "median": float(np.median(split_stats["image_intensities"])) if split_stats["image_intensities"] else 0,
                    "std": float(np.std(split_stats["image_intensities"])) if split_stats["image_intensities"] else 0,
                    "min": float(np.min(split_stats["image_intensities"])) if split_stats["image_intensities"] else 0,
                    "max": float(np.max(split_stats["image_intensities"])) if split_stats["image_intensities"] else 0,
                },
                "contrast": {
                    "mean": float(np.mean(split_stats["image_contrasts"])) if split_stats["image_contrasts"] else 0,
                    "median": float(np.median(split_stats["image_contrasts"])) if split_stats["image_contrasts"] else 0,
                    "std": float(np.std(split_stats["image_contrasts"])) if split_stats["image_contrasts"] else 0,
                    "min": float(np.min(split_stats["image_contrasts"])) if split_stats["image_contrasts"] else 0,
                    "max": float(np.max(split_stats["image_contrasts"])) if split_stats["image_contrasts"] else 0,
                },
            },
            "bbox_statistics": {
                "area": {
                    "mean": float(np.mean(split_stats["bbox_areas"])) if split_stats["bbox_areas"] else 0,
                    "median": float(np.median(split_stats["bbox_areas"])) if split_stats["bbox_areas"] else 0,
                    "std": float(np.std(split_stats["bbox_areas"])) if split_stats["bbox_areas"] else 0,
                    "min": float(np.min(split_stats["bbox_areas"])) if split_stats["bbox_areas"] else 0,
                    "max": float(np.max(split_stats["bbox_areas"])) if split_stats["bbox_areas"] else 0,
                },
                "aspect_ratio": {
                    "mean": float(np.mean(split_stats["bbox_aspect_ratios"])) if split_stats["bbox_aspect_ratios"] else 0,
                    "median": float(np.median(split_stats["bbox_aspect_ratios"])) if split_stats["bbox_aspect_ratios"] else 0,
                    "std": float(np.std(split_stats["bbox_aspect_ratios"])) if split_stats["bbox_aspect_ratios"] else 0,
                },
            },
            "class_distribution": {
                class_names[i]: int(split_stats["class_distribution"][i+1])
                for i in range(len(class_names))
            },
        }
    
    return detailed_stats


def create_detailed_eda_visualizations(orig_stats, aug_stats, class_names, save_dir):
    """Create detailed EDA visualizations with box plots, violin plots, etc."""
    
    fig = plt.figure(figsize=(24, 20))
    
    # ========================================================================
    # 1. BOX PLOT: Annotations per Image
    # ========================================================================
    ax1 = plt.subplot(4, 4, 1)
    data_to_plot = [
        orig_stats["train"]["annotations_per_image"],
        aug_stats["train"]["annotations_per_image"]
    ]
    bp = ax1.boxplot(data_to_plot, labels=['Original', 'Augmented'], 
                     patch_artist=True, showmeans=True)
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][1].set_facecolor('#e74c3c')
    ax1.set_title("Annotations per Image\n(Box Plot)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Number of Annotations")
    ax1.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # 2. VIOLIN PLOT: Annotations per Image
    # ========================================================================
    ax2 = plt.subplot(4, 4, 2)
    parts = ax2.violinplot(data_to_plot, positions=[0, 1], widths=0.6, 
                          showmeans=True, showmedians=True)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(['#3498db', '#e74c3c'][i])
        pc.set_alpha(0.7)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(['Original', 'Augmented'])
    ax2.set_title("Annotations per Image\n(Violin Plot)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Number of Annotations")
    ax2.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # 3. BOX PLOT: Image Intensity
    # ========================================================================
    ax3 = plt.subplot(4, 4, 3)
    if orig_stats["train"]["image_intensities"] and aug_stats["train"]["image_intensities"]:
        data_to_plot = [
            orig_stats["train"]["image_intensities"],
            aug_stats["train"]["image_intensities"]
        ]
        bp = ax3.boxplot(data_to_plot, labels=['Original', 'Augmented'], 
                         patch_artist=True, showmeans=True)
        bp['boxes'][0].set_facecolor('#3498db')
        bp['boxes'][1].set_facecolor('#e74c3c')
        ax3.set_title("Image Intensity\n(Box Plot)", fontsize=12, fontweight="bold")
        ax3.set_ylabel("Mean Intensity")
        ax3.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # 4. BOX PLOT: Image Contrast
    # ========================================================================
    ax4 = plt.subplot(4, 4, 4)
    if orig_stats["train"]["image_contrasts"] and aug_stats["train"]["image_contrasts"]:
        data_to_plot = [
            orig_stats["train"]["image_contrasts"],
            aug_stats["train"]["image_contrasts"]
        ]
        bp = ax4.boxplot(data_to_plot, labels=['Original', 'Augmented'], 
                         patch_artist=True, showmeans=True)
        bp['boxes'][0].set_facecolor('#3498db')
        bp['boxes'][1].set_facecolor('#e74c3c')
        ax4.set_title("Image Contrast\n(Box Plot)", fontsize=12, fontweight="bold")
        ax4.set_ylabel("Std Dev")
        ax4.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # 5. BOX PLOT: Bbox Area
    # ========================================================================
    ax5 = plt.subplot(4, 4, 5)
    orig_bbox_areas = orig_stats["train"]["bbox_areas"]
    aug_bbox_areas = aug_stats["train"]["bbox_areas"]
    data_to_plot = [orig_bbox_areas, aug_bbox_areas]
    bp = ax5.boxplot(data_to_plot, labels=['Original', 'Augmented'], 
                     patch_artist=True, showmeans=True)
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][1].set_facecolor('#e74c3c')
    ax5.set_title("Bounding Box Area\n(Box Plot)", fontsize=12, fontweight="bold")
    ax5.set_ylabel("Area (pixels²)")
    ax5.set_yscale('log')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # 6. BOX PLOT: Bbox Aspect Ratio
    # ========================================================================
    ax6 = plt.subplot(4, 4, 6)
    orig_ar = orig_stats["train"]["bbox_aspect_ratios"]
    aug_ar = aug_stats["train"]["bbox_aspect_ratios"]
    data_to_plot = [orig_ar, aug_ar]
    bp = ax6.boxplot(data_to_plot, labels=['Original', 'Augmented'], 
                     patch_artist=True, showmeans=True)
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][1].set_facecolor('#e74c3c')
    ax6.set_title("Bbox Aspect Ratio\n(Box Plot)", fontsize=12, fontweight="bold")
    ax6.set_ylabel("Aspect Ratio")
    ax6.axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    ax6.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # 7. STATISTICAL SUMMARY TABLE
    # ========================================================================
    ax7 = plt.subplot(4, 4, 7)
    ax7.axis('off')
    
    # Create detailed statistics table
    table_data = []
    table_data.append(["Metric", "Original", "Augmented"])
    
    # Annotations per image
    orig_ann_mean = np.mean(orig_stats["train"]["annotations_per_image"])
    aug_ann_mean = np.mean(aug_stats["train"]["annotations_per_image"])
    table_data.append(["Avg Anns/Image", f"{orig_ann_mean:.2f}", f"{aug_ann_mean:.2f}"])
    
    orig_ann_std = np.std(orig_stats["train"]["annotations_per_image"])
    aug_ann_std = np.std(aug_stats["train"]["annotations_per_image"])
    table_data.append(["Std Anns/Image", f"{orig_ann_std:.2f}", f"{aug_ann_std:.2f}"])
    
    # Image intensity
    if orig_stats["train"]["image_intensities"]:
        orig_int_mean = np.mean(orig_stats["train"]["image_intensities"])
        aug_int_mean = np.mean(aug_stats["train"]["image_intensities"])
        table_data.append(["Avg Intensity", f"{orig_int_mean:.1f}", f"{aug_int_mean:.1f}"])
    
    # Image contrast
    if orig_stats["train"]["image_contrasts"]:
        orig_contrast_mean = np.mean(orig_stats["train"]["image_contrasts"])
        aug_contrast_mean = np.mean(aug_stats["train"]["image_contrasts"])
        table_data.append(["Avg Contrast", f"{orig_contrast_mean:.1f}", f"{aug_contrast_mean:.1f}"])
    
    # Bbox area
    orig_bbox_mean = np.mean(orig_bbox_areas)
    aug_bbox_mean = np.mean(aug_bbox_areas)
    table_data.append(["Avg Bbox Area", f"{orig_bbox_mean:.0f}", f"{aug_bbox_mean:.0f}"])
    
    table = ax7.table(cellText=table_data, cellLoc='center', loc='center',
                      colWidths=[0.4, 0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    
    # Style header
    for i in range(3):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax7.set_title("Statistical Summary", fontsize=12, fontweight="bold", pad=10)
    
    # ========================================================================
    # 8. HISTOGRAM: Image Width Distribution
    # ========================================================================
    ax8 = plt.subplot(4, 4, 8)
    orig_widths = [s[0] for s in orig_stats["train"]["image_sizes"]]
    aug_widths = [s[0] for s in aug_stats["train"]["image_sizes"]]
    ax8.hist(orig_widths, alpha=0.6, label='Original', bins=30, color='#3498db', edgecolor='black')
    ax8.hist(aug_widths, alpha=0.6, label='Augmented', bins=30, color='#e74c3c', edgecolor='black')
    ax8.set_title("Image Width Distribution", fontsize=12, fontweight="bold")
    ax8.set_xlabel("Width (pixels)")
    ax8.set_ylabel("Frequency")
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # ========================================================================
    # 9. HISTOGRAM: Image Height Distribution
    # ========================================================================
    ax9 = plt.subplot(4, 4, 9)
    orig_heights = [s[1] for s in orig_stats["train"]["image_sizes"]]
    aug_heights = [s[1] for s in aug_stats["train"]["image_sizes"]]
    ax9.hist(orig_heights, alpha=0.6, label='Original', bins=30, color='#3498db', edgecolor='black')
    ax9.hist(aug_heights, alpha=0.6, label='Augmented', bins=30, color='#e74c3c', edgecolor='black')
    ax9.set_title("Image Height Distribution", fontsize=12, fontweight="bold")
    ax9.set_xlabel("Height (pixels)")
    ax9.set_ylabel("Frequency")
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    # ========================================================================
    # 10. SCATTER: Image Size (Width vs Height)
    # ========================================================================
    ax10 = plt.subplot(4, 4, 10)
    ax10.scatter(orig_widths, orig_heights, alpha=0.4, s=10, label='Original', color='#3498db')
    ax10.scatter(aug_widths, aug_heights, alpha=0.3, s=5, label='Augmented', color='#e74c3c')
    ax10.set_title("Image Size Scatter", fontsize=12, fontweight="bold")
    ax10.set_xlabel("Width (pixels)")
    ax10.set_ylabel("Height (pixels)")
    ax10.legend()
    ax10.grid(True, alpha=0.3)
    
    # ========================================================================
    # 11. HISTOGRAM: Bbox Aspect Ratio
    # ========================================================================
    ax11 = plt.subplot(4, 4, 11)
    ax11.hist(orig_ar, alpha=0.6, label='Original', bins=30, color='#3498db', edgecolor='black')
    ax11.hist(aug_ar, alpha=0.6, label='Augmented', bins=30, color='#e74c3c', edgecolor='black')
    ax11.axvline(x=1.0, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Square')
    ax11.set_title("Bbox Aspect Ratio Distribution", fontsize=12, fontweight="bold")
    ax11.set_xlabel("Aspect Ratio")
    ax11.set_ylabel("Frequency")
    ax11.legend()
    ax11.grid(True, alpha=0.3)
    
    # ========================================================================
    # 12. HISTOGRAM: Bbox Area (Log Scale)
    # ========================================================================
    ax12 = plt.subplot(4, 4, 12)
    ax12.hist(np.log10(orig_bbox_areas + 1), alpha=0.6, label='Original', bins=30, 
              color='#3498db', edgecolor='black')
    ax12.hist(np.log10(aug_bbox_areas + 1), alpha=0.6, label='Augmented', bins=30, 
              color='#e74c3c', edgecolor='black')
    ax12.set_title("Bbox Area Distribution (Log10)", fontsize=12, fontweight="bold")
    ax12.set_xlabel("Log10(Area)")
    ax12.set_ylabel("Frequency")
    ax12.legend()
    ax12.grid(True, alpha=0.3)
    
    # ========================================================================
    # 13. CLASS DISTRIBUTION COMPARISON (Bar Chart)
    # ========================================================================
    ax13 = plt.subplot(4, 4, 13)
    train_class_counts_orig = [
        orig_stats["train"]["class_distribution"][i+1] 
        for i in range(len(class_names))
    ]
    train_class_counts_aug = [
        aug_stats["train"]["class_distribution"][i+1] 
        for i in range(len(class_names))
    ]
    x = np.arange(len(class_names))
    width = 0.35
    ax13.bar(x - width/2, train_class_counts_orig, width, label='Original', color='#3498db')
    ax13.bar(x + width/2, train_class_counts_aug, width, label='Augmented', color='#e74c3c')
    ax13.set_title("Class Distribution Comparison", fontsize=12, fontweight="bold")
    ax13.set_xlabel("Class")
    ax13.set_ylabel("Count")
    ax13.set_xticks(x)
    ax13.set_xticklabels([name[:10] + "..." if len(name) > 10 else name for name in class_names], 
                         rotation=45, ha='right')
    ax13.legend()
    ax13.grid(True, alpha=0.3, axis='y')
    
    # ========================================================================
    # 14. PERCENTAGE CHANGE BY CLASS
    # ========================================================================
    ax14 = plt.subplot(4, 4, 14)
    percentage_changes = [
        ((train_class_counts_aug[i] - train_class_counts_orig[i]) / train_class_counts_orig[i] * 100)
        if train_class_counts_orig[i] > 0 else 0
        for i in range(len(class_names))
    ]
    colors_bar = ['#2ecc71' if p >= 0 else '#e74c3c' for p in percentage_changes]
    ax14.barh(range(len(class_names)), percentage_changes, color=colors_bar)
    ax14.set_title("Percentage Change by Class", fontsize=12, fontweight="bold")
    ax14.set_xlabel("Change (%)")
    ax14.set_yticks(range(len(class_names)))
    ax14.set_yticklabels([name[:15] + "..." if len(name) > 15 else name for name in class_names])
    ax14.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax14.grid(True, alpha=0.3, axis='x')
    
    # ========================================================================
    # 15. CUMULATIVE DISTRIBUTION: Annotations per Image
    # ========================================================================
    ax15 = plt.subplot(4, 4, 15)
    orig_sorted = np.sort(orig_stats["train"]["annotations_per_image"])
    aug_sorted = np.sort(aug_stats["train"]["annotations_per_image"])
    orig_cdf = np.arange(1, len(orig_sorted) + 1) / len(orig_sorted)
    aug_cdf = np.arange(1, len(aug_sorted) + 1) / len(aug_sorted)
    ax15.plot(orig_sorted, orig_cdf, label='Original', linewidth=2, color='#3498db')
    ax15.plot(aug_sorted, aug_cdf, label='Augmented', linewidth=2, color='#e74c3c')
    ax15.set_title("CDF: Annotations per Image", fontsize=12, fontweight="bold")
    ax15.set_xlabel("Number of Annotations")
    ax15.set_ylabel("Cumulative Probability")
    ax15.legend()
    ax15.grid(True, alpha=0.3)
    
    # ========================================================================
    # 16. STATISTICAL COMPARISON TABLE
    # ========================================================================
    ax16 = plt.subplot(4, 4, 16)
    ax16.axis('off')
    
    comparison_data = []
    comparison_data.append(["Metric", "Original", "Augmented", "Change"])
    
    # Images
    orig_imgs = orig_stats["train"]["total_images"]
    aug_imgs = aug_stats["train"]["total_images"]
    change_pct = ((aug_imgs - orig_imgs) / orig_imgs * 100) if orig_imgs > 0 else 0
    comparison_data.append(["Images", f"{orig_imgs:,}", f"{aug_imgs:,}", f"+{change_pct:.1f}%"])
    
    # Annotations
    orig_anns = orig_stats["train"]["total_annotations"]
    aug_anns = aug_stats["train"]["total_annotations"]
    change_pct = ((aug_anns - orig_anns) / orig_anns * 100) if orig_anns > 0 else 0
    comparison_data.append(["Annotations", f"{orig_anns:,}", f"{aug_anns:,}", f"+{change_pct:.1f}%"])
    
    # Mean annotations per image
    comparison_data.append(["Mean Anns/Img", f"{orig_ann_mean:.2f}", f"{aug_ann_mean:.2f}", 
                           f"{aug_ann_mean - orig_ann_mean:+.2f}"])
    
    # Mean intensity
    if orig_stats["train"]["image_intensities"]:
        comparison_data.append(["Mean Intensity", f"{orig_int_mean:.1f}", f"{aug_int_mean:.1f}", 
                               f"{aug_int_mean - orig_int_mean:+.1f}"])
    
    table = ax16.table(cellText=comparison_data, cellLoc='center', loc='center',
                      colWidths=[0.35, 0.25, 0.25, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax16.set_title("Key Metrics Comparison", fontsize=12, fontweight="bold", pad=10)
    
    plt.tight_layout()
    plt.savefig(save_dir / "detailed_eda_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved detailed EDA visualization: {save_dir}/detailed_eda_analysis.png")


def generate_report(orig_stats, aug_stats, class_names, save_dir):
    """Generate JSON report with detailed statistics"""
    
    report = {
        "comparison_type": "Original vs Augmented Dataset - EDA Analysis",
        "original_dataset": generate_detailed_statistics(orig_stats, "original"),
        "augmented_dataset": generate_detailed_statistics(aug_stats, "augmented"),
        "comparison": {}
    }
    
    for dataset_name, stats in [("original_dataset", orig_stats), 
                                 ("augmented_dataset", aug_stats)]:
        report[dataset_name] = {
            "splits": {}
        }
        
        for split in ["train", "valid", "test"]:
            split_stats = stats[split]
            report[dataset_name]["splits"][split] = {
                "total_images": split_stats["total_images"],
                "total_annotations": split_stats["total_annotations"],
                "avg_annotations_per_image": float(np.mean(split_stats["annotations_per_image"])) 
                    if split_stats["annotations_per_image"] else 0,
                "class_distribution": {
                    class_names[i]: int(split_stats["class_distribution"][i+1])
                    for i in range(len(class_names))
                },
                "image_stats": {
                    "mean_width": float(np.mean([s[0] for s in split_stats["image_sizes"]])) 
                        if split_stats["image_sizes"] else 0,
                    "mean_height": float(np.mean([s[1] for s in split_stats["image_sizes"]])) 
                        if split_stats["image_sizes"] else 0,
                    "mean_intensity": float(np.mean(split_stats["image_intensities"])) 
                        if split_stats["image_intensities"] else 0,
                    "mean_contrast": float(np.mean(split_stats["image_contrasts"])) 
                        if split_stats["image_contrasts"] else 0,
                }
            }
    
    # Comparison metrics
    report["comparison"]["augmentation_factors"] = {
        "train": aug_stats["train"]["total_images"] / orig_stats["train"]["total_images"],
        "valid": aug_stats["valid"]["total_images"] / orig_stats["valid"]["total_images"],
        "test": aug_stats["test"]["total_images"] / orig_stats["test"]["total_images"],
    }
    
    report["comparison"]["training_set"] = {
        "original_images": orig_stats["train"]["total_images"],
        "augmented_images": aug_stats["train"]["total_images"],
        "images_added": aug_stats["train"]["total_images"] - orig_stats["train"]["total_images"],
        "annotations_added": aug_stats["train"]["total_annotations"] - orig_stats["train"]["total_annotations"],
    }
    
    # Save report
    with open(save_dir / "augmented_dataset_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"✓ Saved report: {save_dir}/augmented_dataset_report.json")


def main():
    args = parse_args()
    
    print("=" * 80)
    print("AUGMENTED DATASET ANALYSIS")
    print("=" * 80)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Paths
    orig_dir = Path(args.original_dir)
    aug_dir = Path(args.augmented_dir)
    
    # Get class names from original dataset
    with open(orig_dir / "train.json", "r") as f:
        orig_train = json.load(f)
    
    categories = orig_train["categories"]
    class_names = [cat["name"] for cat in sorted(categories, key=lambda x: x["id"])]
    
    print(f"\nOriginal dataset: {orig_dir}")
    print(f"Augmented dataset: {aug_dir}")
    print(f"Classes: {', '.join(class_names)}")
    
    # Analyze both datasets
    orig_stats = {}
    aug_stats = {}
    
    print("\n" + "=" * 80)
    print("ANALYZING ORIGINAL DATASET")
    print("=" * 80)
    
    for split in ["train", "valid", "test"]:
        ann_file = orig_dir / f"{split}.json"
        img_dir = orig_dir / split / "images"
        orig_stats[split] = analyze_coco_split(split, ann_file, img_dir)
    
    print("\n" + "=" * 80)
    print("ANALYZING AUGMENTED DATASET")
    print("=" * 80)
    
    for split in ["train", "valid", "test"]:
        ann_file = aug_dir / f"{split}.json"
        img_dir = aug_dir / split / "images"
        aug_stats[split] = analyze_coco_split(split, ann_file, img_dir)
    
    # Print comparison
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)
    
    for split in ["train", "valid", "test"]:
        print(f"\n{split.upper()}:")
        print(f"  Original images:   {orig_stats[split]['total_images']:>6,}")
        print(f"  Augmented images:  {aug_stats[split]['total_images']:>6,}")
        
        factor = aug_stats[split]['total_images'] / orig_stats[split]['total_images']
        diff = aug_stats[split]['total_images'] - orig_stats[split]['total_images']
        print(f"  Augmentation:      {factor:>6.2f}x (+{diff:,} images)")
        
        print(f"\n  Original anns:     {orig_stats[split]['total_annotations']:>6,}")
        print(f"  Augmented anns:    {aug_stats[split]['total_annotations']:>6,}")
        
        ann_diff = aug_stats[split]['total_annotations'] - orig_stats[split]['total_annotations']
        print(f"  Added annotations: {ann_diff:>6,}")
    
    # Generate visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    create_comparison_visualizations(orig_stats, aug_stats, class_names, output_dir)
    
    # Generate detailed EDA visualizations
    print("\n  Generating detailed EDA visualizations...")
    create_detailed_eda_visualizations(orig_stats, aug_stats, class_names, output_dir)
    
    # Generate report
    print("\n" + "=" * 80)
    print("GENERATING REPORT")
    print("=" * 80)
    
    generate_report(orig_stats, aug_stats, class_names, output_dir)
    
    # Done
    print("\n" + "=" * 80)
    print("✅ ANALYSIS COMPLETED!")
    print("=" * 80)
    
    print("\nGenerated files:")
    print(f"  - {output_dir}/augmented_dataset_comparison.png")
    print(f"  - {output_dir}/detailed_eda_analysis.png")
    print(f"  - {output_dir}/augmented_dataset_report.json")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()

