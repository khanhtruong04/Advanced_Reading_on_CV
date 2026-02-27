"""
Calculate Precision, Recall, F1-Score for Object Detection
"""
import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support
import json


def compute_per_class_metrics(model, dataloader, device, num_classes, class_names, 
                              iou_threshold=0.5, conf_threshold=0.5):
    """
    Compute precision, recall, F1-score per class for object detection
    
    Args:
        model: MMDetection model
        dataloader: Validation/Test dataloader
        device: Device (cuda/cpu)
        num_classes: Number of classes
        class_names: Tuple of class names
        iou_threshold: IoU threshold for matching
        conf_threshold: Confidence threshold for predictions
    
    Returns:
        dict: Per-class metrics including precision, recall, F1-score
    """
    from mmdet.apis import inference_detector
    
    # Per-class statistics
    class_stats = {i: {'tp': 0, 'fp': 0, 'fn': 0} for i in range(num_classes)}
    
    print("Computing per-class metrics...")
    
    # Get dataset
    dataset = dataloader.dataset
    
    for idx in tqdm(range(len(dataset)), desc="Evaluating"):
        data_info = dataset.get_data_info(idx)
        img_path = data_info['img_path']
        
        # Get ground truth
        gt_instances = data_info.get('instances', {})
        gt_bboxes = gt_instances.get('bboxes', [])
        gt_labels = gt_instances.get('labels', [])
        
        if len(gt_bboxes) == 0:
            continue
        
        # Run inference
        result = inference_detector(model, img_path)
        pred_instances = result.pred_instances
        
        pred_bboxes = pred_instances.bboxes.cpu().numpy()
        pred_scores = pred_instances.scores.cpu().numpy()
        pred_labels = pred_instances.labels.cpu().numpy()
        
        # Filter by confidence
        conf_mask = pred_scores >= conf_threshold
        pred_bboxes = pred_bboxes[conf_mask]
        pred_labels = pred_labels[conf_mask]
        
        # Match predictions to ground truth using IoU
        matched_gt = set()
        
        for pred_bbox, pred_label in zip(pred_bboxes, pred_labels):
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, (gt_bbox, gt_label) in enumerate(zip(gt_bboxes, gt_labels)):
                if gt_idx in matched_gt:
                    continue
                
                # Calculate IoU
                x1 = max(pred_bbox[0], gt_bbox[0])
                y1 = max(pred_bbox[1], gt_bbox[1])
                x2 = min(pred_bbox[2], gt_bbox[2])
                y2 = min(pred_bbox[3], gt_bbox[3])
                
                if x2 > x1 and y2 > y1:
                    intersection = (x2 - x1) * (y2 - y1)
                    pred_area = (pred_bbox[2] - pred_bbox[0]) * (pred_bbox[3] - pred_bbox[1])
                    gt_area = (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1])
                    union = pred_area + gt_area - intersection
                    iou = intersection / union if union > 0 else 0
                    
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
    
    for class_id in range(num_classes):
        tp = class_stats[class_id]['tp']
        fp = class_stats[class_id]['fp']
        fn = class_stats[class_id]['fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        class_metrics[class_names[class_id]] = {
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn)
        }
    
    # Calculate macro-averaged metrics
    macro_precision = np.mean([m['precision'] for m in class_metrics.values()])
    macro_recall = np.mean([m['recall'] for m in class_metrics.values()])
    macro_f1 = np.mean([m['f1_score'] for m in class_metrics.values()])
    
    class_metrics['macro_avg'] = {
        'precision': float(macro_precision),
        'recall': float(macro_recall),
        'f1_score': float(macro_f1)
    }
    
    return class_metrics


def save_metrics(metrics_dict, output_path):
    """Save metrics to JSON file"""
    with open(output_path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"Metrics saved to: {output_path}")


def print_metrics(metrics_dict):
    """Print formatted metrics"""
    print("\n" + "="*60)
    print("PER-CLASS METRICS")
    print("="*60)
    
    for class_name, metrics in metrics_dict.items():
        if class_name == 'macro_avg':
            print(f"\n{class_name.upper()}:")
        else:
            print(f"\n{class_name}:")
        
        for metric_name, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric_name}: {value:.4f}")
            else:
                print(f"  {metric_name}: {value}")
    
    print("="*60)
