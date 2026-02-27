"""
Data augmentation utilities for X-ray images
"""

import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_training_augmentation(image_size=512):
    """
    Get STRONG training augmentation pipeline to prevent overfitting
    Includes: CLAHE, Flip, Brightness/Contrast, Rotation, Noise, Blur
    Default size: 512 (matches average dataset resolution ~398x492)
    """
    transform = A.Compose(
        [
            # X-ray specific: CLAHE for contrast enhancement (increased probability)
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.8),
            # Geometric transformations (stronger)
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),  # NEW: Sometimes X-rays can be flipped
            A.ShiftScaleRotate(
                shift_limit=0.1,      # Increased from 0.05
                scale_limit=0.15,     # Increased from 0.1
                rotate_limit=15,      # Increased from 10
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.8,                # Increased from 0.7
            ),
            # Intensity transformations
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            # Resize
            A.LongestMaxSize(max_size=image_size, p=1.0),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=1.0,
            ),
        ],
        bbox_params=A.BboxParams(
            format="coco", min_area=1, min_visibility=0.1, label_fields=["class_labels"]
        ),
    )

    return transform


def get_validation_transform(image_size=512):
    """Get validation transformation (no augmentation)
    Default size: 512 (matches average dataset resolution ~398x492)"""
    transform = A.Compose(
        [
            A.LongestMaxSize(max_size=image_size, p=1.0),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=1.0,
            ),
        ],
        bbox_params=A.BboxParams(
            format="coco", min_area=1, min_visibility=0.1, label_fields=["class_labels"]
        ),
    )

    return transform


def mosaic_augmentation(images, bboxes, labels, output_size=512):
    """
    Create mosaic augmentation by combining 4 images

    Args:
        images: List of 4 images
        bboxes: List of 4 bbox lists (in COCO format)
        labels: List of 4 label lists
        output_size: Output image size (default: 512 to match dataset resolution)

    Returns:
        mosaic_image, mosaic_bboxes, mosaic_labels
    """
    assert len(images) == 4, "Mosaic requires exactly 4 images"

    # Create output image
    mosaic_img = np.zeros((output_size, output_size, 3), dtype=np.uint8)

    # Random center point
    center_x = np.random.randint(output_size // 4, output_size * 3 // 4)
    center_y = np.random.randint(output_size // 4, output_size * 3 // 4)

    mosaic_bboxes = []
    mosaic_labels = []

    # Place 4 images in quadrants
    positions = [
        (0, 0, center_x, center_y),  # Top-left
        (center_x, 0, output_size, center_y),  # Top-right
        (0, center_y, center_x, output_size),  # Bottom-left
        (center_x, center_y, output_size, output_size),  # Bottom-right
    ]

    for idx, (img, boxes, lbls) in enumerate(zip(images, bboxes, labels)):
        x1, y1, x2, y2 = positions[idx]
        w, h = x2 - x1, y2 - y1

        # Resize image to fit quadrant
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img_resized = cv2.resize(img, (w, h))

        # Place image
        mosaic_img[y1:y2, x1:x2] = img_resized

        # Adjust bboxes
        orig_h, orig_w = img.shape[:2]
        scale_x = w / orig_w
        scale_y = h / orig_h

        for box, lbl in zip(boxes, lbls):
            bx, by, bw, bh = box

            # Scale and translate
            new_x = bx * scale_x + x1
            new_y = by * scale_y + y1
            new_w = bw * scale_x
            new_h = bh * scale_y

            # Check if bbox is within bounds
            if (
                new_x + new_w > 0
                and new_y + new_h > 0
                and new_x < output_size
                and new_y < output_size
            ):
                # Clip to image bounds
                new_x = max(0, new_x)
                new_y = max(0, new_y)
                new_w = min(output_size - new_x, new_w)
                new_h = min(output_size - new_y, new_h)

                if new_w > 1 and new_h > 1:
                    mosaic_bboxes.append([new_x, new_y, new_w, new_h])
                    mosaic_labels.append(lbl)

    return mosaic_img, mosaic_bboxes, mosaic_labels


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to image"""
    if len(image.shape) == 3:
        # Convert to grayscale if needed
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image)


def normalize_xray(image):
    """Normalize X-ray image to [0, 255] range"""
    image = image.astype(np.float32)
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    image = (image * 255).astype(np.uint8)
    return image
