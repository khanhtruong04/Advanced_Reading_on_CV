"""
Calculate Precision, Recall, F1-Score, mAP for YOLO models
"""

import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
from typing import Dict, List, Tuple
from ultralytics import YOLO


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calculate IoU between two boxes [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def load_yolo_labels(label_path: Path, img_w: int, img_h: int) -> List[Tuple[np.ndarray, int]]:
    """
    Load YOLO format labels and convert to absolute coordinates
    
    Args:
        label_path: Path to YOLO label file
        img_w: Image width
        img_h: Image height
    
    Returns:
        List of (bbox, class_id) tuples
        bbox format: [x1, y1, x2, y2] in absolute image coordinates
    """
    annotations = []
    
    if not label_path.exists():
        return annotations
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            
            class_id = int(parts[0])
            # YOLO format: normalized center_x, center_y, width, height
            cx_norm, cy_norm, w_norm, h_norm = map(float, parts[1:5])
            
            # Convert normalized to absolute coordinates
            cx = cx_norm * img_w
            cy = cy_norm * img_h
            w = w_norm * img_w
            h = h_norm * img_h
            
            # Convert center to corner coordinates [x1, y1, x2, y2]
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
            
            annotations.append((np.array([x1, y1, x2, y2]), class_id))
    
    return annotations


def compute_per_class_metrics_yolo(
    model_path: str,
    test_images_dir: str,
    test_labels_dir: str,
    class_names: List[str],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25
) -> Dict:
    """
    Compute precision, recall, F1-score, mAP per class for YOLO model
    
    Args:
        model_path: Path to trained YOLO model
        test_images_dir: Directory containing test images
        test_labels_dir: Directory containing test labels (YOLO format)
        class_names: List of class names
        iou_threshold: IoU threshold for matching
        conf_threshold: Confidence threshold for predictions
    
    Returns:
        dict: Per-class metrics including precision, recall, F1-score, mAP
    """
    # Load model
    model = YOLO(model_path)
    
    # Get test images
    test_images = list(Path(test_images_dir).glob("*.jpg")) + \
                  list(Path(test_images_dir).glob("*.png"))
    
    num_classes = len(class_names)
    
    # Per-class statistics
    class_stats = {i: {'tp': 0, 'fp': 0, 'fn': 0} for i in range(num_classes)}
    
    print(f"Computing metrics on {len(test_images)} test images...")
    
    for img_path in tqdm(test_images, desc="Evaluating"):
        # Load image to get dimensions
        import cv2
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        
        # Get ground truth
        label_path = Path(test_labels_dir) / (img_path.stem + ".txt")
        gt_annotations = load_yolo_labels(label_path, img_w, img_h)
        
        if len(gt_annotations) == 0:
            continue
        
        gt_bboxes = []
        gt_labels = []
        for bbox, cls_id in gt_annotations:
            gt_bboxes.append(bbox)
            gt_labels.append(cls_id)
        
        # Run inference
        results = model(str(img_path), conf=conf_threshold, verbose=False)
        
        if len(results) == 0 or results[0].boxes is None:
            # All GT are false negatives
            for gt_label in gt_labels:
                class_stats[gt_label]['fn'] += 1
            continue
        
        result = results[0]
        boxes = result.boxes
        
        # Get predictions
        pred_bboxes = []
        pred_labels = []
        pred_scores = []
        
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            pred_bboxes.append(xyxy)
            pred_labels.append(cls)
            pred_scores.append(conf)
        
        # Match predictions to ground truth
        matched_gt = set()
        
        # Sort predictions by confidence
        if len(pred_bboxes) > 0:
            sorted_indices = np.argsort(pred_scores)[::-1]
            pred_bboxes = [pred_bboxes[i] for i in sorted_indices]
            pred_labels = [pred_labels[i] for i in sorted_indices]
        
        for pred_bbox, pred_label in zip(pred_bboxes, pred_labels):
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, (gt_bbox, gt_label) in enumerate(zip(gt_bboxes, gt_labels)):
                if gt_idx in matched_gt:
                    continue
                
                # Calculate IoU
                iou = compute_iou(pred_bbox, gt_bbox)
                
                if iou > best_iou and pred_label == gt_label:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            # Check if match
            if best_iou >= iou_threshold and best_gt_idx != -1:
                # True Positive
                class_stats[pred_label]['tp'] += 1
                matched_gt.add(best_gt_idx)
            else:
                # False Positive
                class_stats[pred_label]['fp'] += 1
        
        # Count False Negatives (unmatched ground truth)
        for gt_idx, gt_label in enumerate(gt_labels):
            if gt_idx not in matched_gt:
                class_stats[gt_label]['fn'] += 1
    
    # Calculate metrics per class
    class_metrics = {}
    class_aps = []
    
    for class_id in range(num_classes):
        tp = class_stats[class_id]['tp']
        fp = class_stats[class_id]['fp']
        fn = class_stats[class_id]['fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Simplified AP calculation (using precision at recall)
        ap = precision * recall  # Simplified - full AP requires PR curve
        
        class_aps.append(ap)
        
        class_metrics[class_names[class_id]] = {
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'ap': float(ap),
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn)
        }
    
    # Calculate macro-averaged metrics
    macro_precision = np.mean([m['precision'] for m in class_metrics.values()])
    macro_recall = np.mean([m['recall'] for m in class_metrics.values()])
    macro_f1 = np.mean([m['f1_score'] for m in class_metrics.values()])
    mAP = np.mean(class_aps)
    
    class_metrics['macro_avg'] = {
        'precision': float(macro_precision),
        'recall': float(macro_recall),
        'f1_score': float(macro_f1),
        'mAP': float(mAP)
    }
    
    class_metrics['overall'] = {
        'mAP': float(mAP),
        'mean_precision': float(macro_precision),
        'mean_recall': float(macro_recall),
        'mean_f1': float(macro_f1)
    }
    
    return class_metrics


def save_metrics_yolo(metrics_dict: Dict, output_path: str):
    """Save metrics to JSON file"""
    with open(output_path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"Metrics saved to: {output_path}")


def print_metrics_yolo(metrics_dict: Dict):
    """Print formatted metrics"""
    print("\n" + "="*70)
    print("YOLO EVALUATION METRICS")
    print("="*70)
    
    # Overall metrics
    if 'overall' in metrics_dict:
        overall = metrics_dict['overall']
        print(f"\nOverall Metrics:")
        print(f"  mAP: {overall['mAP']:.4f}")
        print(f"  Mean Precision: {overall['mean_precision']:.4f}")
        print(f"  Mean Recall: {overall['mean_recall']:.4f}")
        print(f"  Mean F1-Score: {overall['mean_f1']:.4f}")
    
    # Per-class metrics
    print(f"\nPer-Class Metrics:")
    print("-"*70)
    print(f"{'Class':<30} {'AP':>8} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-"*70)
    
    for class_name, metrics in metrics_dict.items():
        if class_name in ['macro_avg', 'overall']:
            continue
        
        print(f"{class_name:<30} {metrics['ap']:>8.4f} {metrics['precision']:>10.4f} "
              f"{metrics['recall']:>10.4f} {metrics['f1_score']:>10.4f}")
    
    # Macro average
    if 'macro_avg' in metrics_dict:
        macro = metrics_dict['macro_avg']
        print("-"*70)
        print(f"{'Macro Average':<30} {macro.get('mAP', 0):>8.4f} {macro['precision']:>10.4f} "
              f"{macro['recall']:>10.4f} {macro['f1_score']:>10.4f}")
    
    print("="*70)

