"""
PyTorch Dataset classes for bone fracture detection
"""

import os
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class BoneFractureDataset(Dataset):
    """
    Custom Dataset for bone fracture detection in COCO format
    """

    def __init__(
        self, root_dir, ann_file, transforms=None, use_mosaic=False, mosaic_prob=0.5
    ):
        """
        Args:
            root_dir: Root directory containing images
            ann_file: Path to COCO format annotation JSON file
            transforms: Albumentations transforms
            use_mosaic: Whether to use mosaic augmentation
            mosaic_prob: Probability of applying mosaic
        """
        self.root_dir = Path(root_dir)
        self.transforms = transforms
        self.use_mosaic = use_mosaic
        self.mosaic_prob = mosaic_prob

        # Load annotations
        with open(ann_file, "r") as f:
            self.coco = json.load(f)

        self.images = self.coco["images"]
        self.annotations = self.coco["annotations"]
        self.categories = self.coco["categories"]

        # Create image_id to annotations mapping
        self.img_to_anns = {}
        for ann in self.annotations:
            img_id = ann["image_id"]
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Get image info
        img_info = self.images[idx]
        img_id = img_info["id"]
        img_path = self.root_dir / img_info["file_name"]

        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Get annotations
        anns = self.img_to_anns.get(img_id, [])

        # Extract boxes and labels
        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, w, h])
            labels.append(ann["category_id"])

        # Apply mosaic augmentation if enabled
        if self.use_mosaic and np.random.random() < self.mosaic_prob and len(self) >= 4:
            # Select 3 more random images
            indices = [idx]
            while len(indices) < 4:
                rand_idx = np.random.randint(0, len(self))
                if rand_idx not in indices:
                    indices.append(rand_idx)

            # Load additional images
            images_list = []
            boxes_list = []
            labels_list = []

            for i in indices:
                img_info_i = self.images[i]
                img_path_i = self.root_dir / img_info_i["file_name"]
                img_i = cv2.imread(str(img_path_i))
                img_i = cv2.cvtColor(img_i, cv2.COLOR_BGR2RGB)

                anns_i = self.img_to_anns.get(img_info_i["id"], [])
                boxes_i = [ann["bbox"] for ann in anns_i]
                labels_i = [ann["category_id"] for ann in anns_i]

                images_list.append(img_i)
                boxes_list.append(boxes_i)
                labels_list.append(labels_i)

            # Apply mosaic
            from .augmentation import mosaic_augmentation

            image, boxes, labels = mosaic_augmentation(
                images_list, boxes_list, labels_list
            )

        # Apply transforms
        if self.transforms:
            transformed = self.transforms(
                image=image, bboxes=boxes, class_labels=labels
            )
            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["class_labels"]

        # Convert to tensors
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            # Convert COCO format (x, y, w, h) to (x1, y1, x2, y2)
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            boxes[:, 2] = boxes[:, 0] + boxes[:, 2]  # x2 = x + w
            boxes[:, 3] = boxes[:, 1] + boxes[:, 3]  # y2 = y + h
            labels = torch.as_tensor(labels, dtype=torch.int64)

        # Prepare target
        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([img_id])}

        # Convert image to tensor and normalize
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        return image, target

    def get_class_distribution(self):
        """Get class distribution in dataset"""
        from collections import Counter

        labels = [ann["category_id"] for ann in self.annotations]
        return Counter(labels)


def collate_fn(batch):
    """
    Custom collate function for DataLoader
    """
    images = []
    targets = []

    for image, target in batch:
        images.append(image)
        targets.append(target)

    images = torch.stack(images, dim=0)

    return images, targets
