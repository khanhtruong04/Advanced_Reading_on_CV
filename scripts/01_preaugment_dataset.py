"""
Pre-Augment Training Dataset
Generate augmented training images offline and save to disk
"""

import os
import sys
import json
import cv2
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import shutil

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.augmentation import get_training_augmentation


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pre-augment training dataset and save to disk"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data_coco",
        help="Path to original COCO dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data_coco_augmented",
        help="Path to save augmented dataset",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=5000,
        help="Target number of augmented training images",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="Image size for augmentation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    
    return parser.parse_args()


def load_coco_annotations(ann_file):
    """Load COCO format annotations"""
    with open(ann_file, "r") as f:
        coco = json.load(f)
    return coco


def create_augmented_dataset(args):
    """Create pre-augmented dataset"""
    
    print("=" * 80)
    print("PRE-AUGMENT TRAINING DATASET")
    print("=" * 80)
    
    # Set random seed
    np.random.seed(args.seed)
    
    # Load original training data
    data_dir = Path(args.data_dir)
    train_ann_file = data_dir / "train.json"
    
    print(f"\nLoading original training data from: {train_ann_file}")
    coco = load_coco_annotations(train_ann_file)
    
    original_images = coco["images"]
    original_annotations = coco["annotations"]
    categories = coco["categories"]
    
    print(f"  Original training images: {len(original_images)}")
    print(f"  Original annotations: {len(original_annotations)}")
    print(f"  Target augmented images: {args.target_size}")
    
    # Calculate how many augmented versions per image
    num_original = len(original_images)
    augmentations_per_image = args.target_size // num_original
    
    if augmentations_per_image < 1:
        augmentations_per_image = 1
        print(f"\n⚠️  Warning: Target size ({args.target_size}) is less than original size ({num_original})")
        print(f"   Will create 1 augmented version per image")
    else:
        print(f"\n  Augmentations per image: {augmentations_per_image}")
    
    # Create output directories
    output_dir = Path(args.output_dir)
    output_train_dir = output_dir / "train" / "images"
    output_train_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Output directory: {output_dir}")
    
    # Create image_id to annotations mapping
    img_to_anns = {}
    for ann in original_annotations:
        img_id = ann["image_id"]
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)
    
    # Get augmentation transform
    transform = get_training_augmentation(image_size=args.image_size)
    
    # Initialize new COCO structure
    new_images = []
    new_annotations = []
    new_image_id = 1
    new_ann_id = 1
    
    print("\n" + "=" * 80)
    print("GENERATING AUGMENTED IMAGES")
    print("=" * 80)
    
    # Process each original image
    for img_info in tqdm(original_images, desc="Processing images"):
        img_id = img_info["id"]
        img_path = data_dir / "train" / "images" / img_info["file_name"]
        
        # Load original image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"\n⚠️  Warning: Could not load {img_path}")
            continue
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get annotations for this image
        anns = img_to_anns.get(img_id, [])
        
        # Extract bounding boxes and labels
        bboxes = []
        class_labels = []
        for ann in anns:
            bbox = ann["bbox"]  # COCO format: [x, y, width, height]
            bboxes.append(bbox)
            class_labels.append(ann["category_id"])
        
        # Generate multiple augmented versions
        for aug_idx in range(augmentations_per_image):
            try:
                # Apply augmentation
                if len(bboxes) > 0:
                    transformed = transform(
                        image=image,
                        bboxes=bboxes,
                        class_labels=class_labels
                    )
                    aug_image = transformed["image"]
                    aug_bboxes = transformed["bboxes"]
                    aug_labels = transformed["class_labels"]
                else:
                    # No annotations, just transform image
                    transformed = transform(image=image, bboxes=[], class_labels=[])
                    aug_image = transformed["image"]
                    aug_bboxes = []
                    aug_labels = []
                
                # Skip if augmentation removed all boxes
                if len(bboxes) > 0 and len(aug_bboxes) == 0:
                    continue
                
                # Save augmented image
                aug_filename = f"aug_{new_image_id:06d}.png"
                aug_image_path = output_train_dir / aug_filename
                
                # Convert RGB back to BGR for saving
                aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(aug_image_path), aug_image_bgr)
                
                # Add to new images list
                new_images.append({
                    "id": new_image_id,
                    "file_name": aug_filename,
                    "height": aug_image.shape[0],
                    "width": aug_image.shape[1],
                    "original_id": img_id,
                    "augmentation_index": aug_idx
                })
                
                # Add augmented annotations
                for bbox, label in zip(aug_bboxes, aug_labels):
                    new_annotations.append({
                        "id": new_ann_id,
                        "image_id": new_image_id,
                        "category_id": int(label),
                        "bbox": [float(x) for x in bbox],
                        "area": float(bbox[2] * bbox[3]),
                        "iscrowd": 0
                    })
                    new_ann_id += 1
                
                new_image_id += 1
                
            except Exception as e:
                print(f"\n⚠️  Error processing image {img_id}, aug {aug_idx}: {e}")
                continue
    
    print(f"\n✓ Generated {len(new_images)} augmented images")
    print(f"✓ Generated {len(new_annotations)} augmented annotations")
    
    # Create new COCO annotation file
    new_coco = {
        "images": new_images,
        "annotations": new_annotations,
        "categories": categories,
        "info": {
            "description": "Pre-augmented training dataset",
            "version": "1.0",
            "original_images": len(original_images),
            "augmented_images": len(new_images),
            "augmentations_per_image": augmentations_per_image,
            "image_size": args.image_size
        }
    }
    
    # Save annotation file
    output_ann_file = output_dir / "train.json"
    with open(output_ann_file, "w") as f:
        json.dump(new_coco, f, indent=2)
    
    print(f"\n✓ Saved annotations to: {output_ann_file}")
    
    # Copy validation and test sets (no augmentation)
    print("\n" + "=" * 80)
    print("COPYING VALIDATION AND TEST SETS")
    print("=" * 80)
    
    # Support both "val" and "valid" naming conventions
    for split in ["valid", "val", "test"]:
        split_ann_file = data_dir / f"{split}.json"
        if split_ann_file.exists():
            # Copy annotation file
            output_split_ann = output_dir / f"{split}.json"
            shutil.copy(split_ann_file, output_split_ann)
            print(f"✓ Copied {split}.json")
            
            # Copy images
            split_img_dir = data_dir / split / "images"
            output_split_img_dir = output_dir / split / "images"
            
            if split_img_dir.exists():
                output_split_img_dir.mkdir(parents=True, exist_ok=True)
                
                # Load split annotations to get image list
                with open(split_ann_file, "r") as f:
                    split_coco = json.load(f)
                
                for img_info in tqdm(split_coco["images"], desc=f"Copying {split} images"):
                    src = split_img_dir / img_info["file_name"]
                    dst = output_split_img_dir / img_info["file_name"]
                    if src.exists():
                        shutil.copy(src, dst)
                
                print(f"✓ Copied {len(split_coco['images'])} {split} images")
    
    print("\n" + "=" * 80)
    print("DATASET STATISTICS")
    print("=" * 80)
    
    print(f"\nOriginal dataset:")
    print(f"  Train images: {len(original_images)}")
    print(f"  Train annotations: {len(original_annotations)}")
    
    print(f"\nAugmented dataset:")
    print(f"  Train images: {len(new_images)}")
    print(f"  Train annotations: {len(new_annotations)}")
    print(f"  Augmentation factor: {len(new_images) / len(original_images):.2f}x")
    
    print(f"\nDataset saved to: {output_dir}")
    
    print("\n" + "=" * 80)
    print("✅ PRE-AUGMENTATION COMPLETED!")
    print("=" * 80)
    
    print("\nNext steps:")
    print(f"  1. Train with augmented dataset:")
    print(f"     python scripts/02_model_training.py --data-dir {output_dir}")
    print(f"  2. No need to use --augmentation-multiplier or strong augmentation")
    print(f"     The dataset is already augmented and fixed!")


def main():
    args = parse_args()
    create_augmented_dataset(args)


if __name__ == "__main__":
    main()

