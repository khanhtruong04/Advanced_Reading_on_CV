#!/usr/bin/env python3
"""
Create YOLO Dataset with Enhanced Preprocessing
Converts COCO format to YOLO format with morphological preprocessing (CLAHE enhancement).
"""

import os
import json
import argparse
import yaml
import shutil
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm


class YOLODatasetCreator:
    """Create YOLO dataset from COCO with enhanced preprocessing."""
    
    def __init__(self, input_dir: str, output_dir: str, preprocessing: str = "enhanced"):
        """
        Initialize dataset creator.
        
        Args:
            input_dir: Path to COCO dataset (data_coco_augmented)
            output_dir: Path to output YOLO dataset
            preprocessing: Type of preprocessing ("enhanced", "masked", or "none")
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.preprocessing = preprocessing
        
        # Create output directories
        self.create_directory_structure()
        
        # CLAHE parameters (from optimized config)
        self.clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
    
    def create_directory_structure(self):
        """Create YOLO dataset directory structure."""
        for split in ['train', 'valid', 'test']:
            (self.output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
        print(f"Created directory structure at: {self.output_dir}")
    
    def load_coco_annotations(self, split: str) -> Dict:
        """Load COCO format annotations."""
        json_path = self.input_dir / f"{split}.json"
        with open(json_path, 'r') as f:
            data = json.load(f)
        return data
    
    def apply_enhanced_preprocessing(self, img: np.ndarray) -> np.ndarray:
        """
        Apply enhanced preprocessing (CLAHE only).
        
        Args:
            img: Input image (BGR)
            
        Returns:
            Enhanced image (BGR)
        """
        # Convert to grayscale for CLAHE
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
        
        # Apply CLAHE
        enhanced = self.clahe.apply(gray)
        
        # Convert back to BGR for consistency
        enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        
        return enhanced_bgr
    
    def convert_bbox_coco_to_yolo(self, bbox: List[float], img_width: int, img_height: int) -> List[float]:
        """
        Convert COCO bbox to YOLO format.
        
        COCO: [x_min, y_min, width, height] (absolute)
        YOLO: [x_center, y_center, width, height] (normalized)
        
        Args:
            bbox: COCO format bbox [x, y, w, h]
            img_width: Image width
            img_height: Image height
            
        Returns:
            YOLO format bbox [x_center, y_center, w, h] (normalized)
        """
        x, y, w, h = bbox
        
        # Calculate center
        x_center = x + w / 2
        y_center = y + h / 2
        
        # Normalize
        x_center_norm = x_center / img_width
        y_center_norm = y_center / img_height
        w_norm = w / img_width
        h_norm = h / img_height
        
        # Clip to [0, 1]
        x_center_norm = max(0, min(1, x_center_norm))
        y_center_norm = max(0, min(1, y_center_norm))
        w_norm = max(0, min(1, w_norm))
        h_norm = max(0, min(1, h_norm))
        
        return [x_center_norm, y_center_norm, w_norm, h_norm]
    
    def process_split(self, split: str):
        """
        Process a single split (train/valid/test).
        
        Args:
            split: Split name
        """
        print(f"\nProcessing {split} split...")
        
        # Load COCO annotations
        coco_data = self.load_coco_annotations(split)
        
        images = coco_data['images']
        annotations = coco_data['annotations']
        categories = coco_data['categories']
        
        # Create category ID to index mapping
        cat_id_to_idx = {cat['id']: idx for idx, cat in enumerate(categories)}
        
        # Create image_id to annotations mapping
        img_to_anns = {}
        for ann in annotations:
            img_id = ann['image_id']
            if img_id not in img_to_anns:
                img_to_anns[img_id] = []
            img_to_anns[img_id].append(ann)
        
        # Process each image
        for img_info in tqdm(images, desc=f"Processing {split}"):
            img_id = img_info['id']
            filename = img_info['file_name']
            width = img_info['width']
            height = img_info['height']
            
            # Load image
            img_path = self.input_dir / split / 'images' / filename
            img = cv2.imread(str(img_path))
            
            if img is None:
                print(f"Warning: Could not load {img_path}")
                continue
            
            # Apply preprocessing
            if self.preprocessing == "enhanced":
                processed_img = self.apply_enhanced_preprocessing(img)
            elif self.preprocessing == "none":
                processed_img = img
            else:
                print(f"Unknown preprocessing: {self.preprocessing}, using original")
                processed_img = img
            
            # Save processed image
            output_img_path = self.output_dir / 'images' / split / filename
            cv2.imwrite(str(output_img_path), processed_img)
            
            # Convert annotations to YOLO format
            yolo_annotations = []
            if img_id in img_to_anns:
                for ann in img_to_anns[img_id]:
                    if 'bbox' not in ann:
                        continue
                    
                    category_id = ann['category_id']
                    class_idx = cat_id_to_idx[category_id]
                    
                    # Convert bbox
                    bbox_coco = ann['bbox']
                    bbox_yolo = self.convert_bbox_coco_to_yolo(bbox_coco, width, height)
                    
                    # YOLO format: class_idx x_center y_center width height
                    yolo_line = f"{class_idx} {' '.join(map(str, bbox_yolo))}"
                    yolo_annotations.append(yolo_line)
            
            # Save YOLO label file
            label_filename = Path(filename).stem + '.txt'
            output_label_path = self.output_dir / 'labels' / split / label_filename
            
            with open(output_label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
        
        print(f"Completed {split}: {len(images)} images processed")
    
    def create_data_yaml(self):
        """Create data.yaml for YOLO training."""
        # Load categories from train split
        coco_data = self.load_coco_annotations('train')
        categories = coco_data['categories']
        
        # Sort by ID to ensure consistent ordering
        categories = sorted(categories, key=lambda x: x['id'])
        class_names = [cat['name'] for cat in categories]
        
        # Create data.yaml content
        data_yaml = {
            'path': str(self.output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/valid',
            'test': 'images/test',
            'nc': len(class_names),
            'names': class_names
        }
        
        # Save data.yaml
        yaml_path = self.output_dir / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
        
        print(f"\nCreated data.yaml:")
        print(f"  Classes: {len(class_names)}")
        print(f"  Names: {class_names}")
        print(f"  Path: {yaml_path}")
    
    def verify_dataset(self):
        """Verify dataset integrity."""
        print("\nVerifying dataset...")
        
        for split in ['train', 'valid', 'test']:
            img_dir = self.output_dir / 'images' / split
            label_dir = self.output_dir / 'labels' / split
            
            img_files = list(img_dir.glob('*.png')) + list(img_dir.glob('*.jpg'))
            label_files = list(label_dir.glob('*.txt'))
            
            print(f"\n{split}:")
            print(f"  Images: {len(img_files)}")
            print(f"  Labels: {len(label_files)}")
            
            # Check for missing labels
            missing_labels = []
            for img_file in img_files:
                label_file = label_dir / (img_file.stem + '.txt')
                if not label_file.exists():
                    missing_labels.append(img_file.name)
            
            if missing_labels:
                print(f"  Warning: {len(missing_labels)} images without labels")
                if len(missing_labels) <= 5:
                    print(f"    {missing_labels}")
            else:
                print(f"  ✓ All images have corresponding labels")
    
    def run(self):
        """Run the complete dataset creation pipeline."""
        print("="*60)
        print("YOLO Dataset Creation with Enhanced Preprocessing")
        print("="*60)
        print(f"Input: {self.input_dir}")
        print(f"Output: {self.output_dir}")
        print(f"Preprocessing: {self.preprocessing}")
        print("="*60)
        
        # Process all splits
        for split in ['train', 'valid', 'test']:
            self.process_split(split)
        
        # Create data.yaml
        self.create_data_yaml()
        
        # Verify dataset
        self.verify_dataset()
        
        print("\n" + "="*60)
        print("Dataset creation completed successfully!")
        print("="*60)
        print(f"\nYou can now train YOLO with:")
        print(f"  uv run python train_yolo.py --data {self.output_dir}/data.yaml")


def main():
    parser = argparse.ArgumentParser(
        description="Create YOLO dataset from COCO with enhanced preprocessing"
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        default='data_coco_augmented',
        help='Input COCO dataset directory'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data_yolo_enhanced',
        help='Output YOLO dataset directory'
    )
    parser.add_argument(
        '--preprocessing',
        type=str,
        choices=['enhanced', 'masked', 'none'],
        default='enhanced',
        help='Preprocessing type'
    )
    
    args = parser.parse_args()
    
    # Create dataset
    creator = YOLODatasetCreator(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        preprocessing=args.preprocessing
    )
    creator.run()


if __name__ == "__main__":
    main()
