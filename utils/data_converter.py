"""
Data conversion utilities for converting YOLO format to COCO format
"""

import os
import json
import cv2
import shutil
from pathlib import Path
from tqdm import tqdm


def load_yolo_annotations(label_file):
    """Load YOLO format annotations (polygon format)"""
    annotations = []
    if os.path.exists(label_file):
        with open(label_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:  # At least class + 2 points
                    class_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    # Convert polygon to bbox
                    x_coords = coords[0::2]
                    y_coords = coords[1::2]
                    x_min, x_max = min(x_coords), max(x_coords)
                    y_min, y_max = min(y_coords), max(y_coords)
                    annotations.append(
                        {
                            "class_id": class_id,
                            "bbox": [
                                x_min,
                                y_min,
                                x_max - x_min,
                                y_max - y_min,
                            ],  # x, y, w, h
                            "polygon": coords,
                        }
                    )
    return annotations


def convert_yolo_to_coco(split_name, images_dir, labels_dir, output_dir, class_names):
    """Convert YOLO format to COCO format"""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)

    # Create output directories
    (output_dir / split_name / "images").mkdir(parents=True, exist_ok=True)

    # Initialize COCO format
    coco_format = {"images": [], "annotations": [], "categories": []}

    # Add categories
    for idx, name in enumerate(class_names):
        coco_format["categories"].append(
            {
                "id": idx + 1,  # COCO uses 1-indexed categories
                "name": name,
                "supercategory": "fracture",
            }
        )

    image_files = sorted(images_dir.glob("*.jpg"))
    annotation_id = 1

    for image_id, img_path in enumerate(
        tqdm(image_files, desc=f"Converting {split_name}"), 1
    ):
        # Read image to get dimensions
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        height, width = img.shape[:2]

        # Copy image to new location
        output_img_path = output_dir / split_name / "images" / img_path.name
        shutil.copy2(img_path, output_img_path)

        # Add image info
        coco_format["images"].append(
            {
                "id": image_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )

        # Load annotations
        label_path = labels_dir / (img_path.stem + ".txt")
        annotations = load_yolo_annotations(label_path)

        for ann in annotations:
            x, y, w, h = ann["bbox"]

            # Convert normalized to absolute coordinates
            abs_x = x * width
            abs_y = y * height
            abs_w = w * width
            abs_h = h * height

            # COCO format uses [x, y, width, height]
            coco_format["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": ann["class_id"] + 1,  # COCO uses 1-indexed
                    "bbox": [abs_x, abs_y, abs_w, abs_h],
                    "area": abs_w * abs_h,
                    "iscrowd": 0,
                    "segmentation": [],  # Empty for bbox-only
                }
            )
            annotation_id += 1

    # Save COCO format JSON
    output_json = output_dir / f"{split_name}.json"
    with open(output_json, "w") as f:
        json.dump(coco_format, f, indent=2)

    print(f"\n{split_name.capitalize()} set converted:")
    print(f"  Images: {len(coco_format['images'])}")
    print(f"  Annotations: {len(coco_format['annotations'])}")
    print(f"  Saved to: {output_json}")

    return coco_format
