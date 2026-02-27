#!/usr/bin/env python3
"""
Train YOLOv11 Model for Bone Fracture Detection
Trains YOLO model on enhanced preprocessed dataset.
Includes:
- Training with logging
- Plotting training metrics (mAP, precision, recall, F1-score, loss)
- Computing metrics on test set
- Grad-CAM visualization on test set
- Saving best and last models
"""

import argparse
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch
import sys

# Add utils to path
sys.path.append(str(Path(__file__).parent))

from utils.plot_training_metrics_yolo import (
    plot_training_metrics, 
    plot_f1_score_from_precision_recall,
    plot_training_dashboard
)
from utils.calculate_metrics_yolo import compute_per_class_metrics_yolo, save_metrics_yolo, print_metrics_yolo
from utils.gradcam_yolo import visualize_gradcam_on_test_set, visualize_gradcam_grid_2x2, visualize_gradcam_detailed_2x2
from utils.plot_metrics_comparison import plot_metrics_comparison


def train_yolo(
    data_yaml: str,
    model: str = 'yolo11n.pt',
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = '0',
    project: str = 'runs/detect',
    name: str = 'bone_fracture_yolo11',
    patience: int = 20,
    save_period: int = 10,
    resume: bool = False,
    pretrained: bool = True
):
    """
    Train YOLO model.
    
    Args:
        data_yaml: Path to data.yaml
        model: Model name or path to weights
        epochs: Number of training epochs
        imgsz: Image size
        batch: Batch size
        device: Device (0 for GPU, cpu for CPU)
        project: Project directory
        name: Experiment name
        patience: Early stopping patience
        save_period: Save checkpoint every N epochs
        resume: Resume from last checkpoint
        pretrained: Use pretrained weights
    """
    print("="*70)
    print("YOLOv11 Training for Bone Fracture Detection")
    print("="*70)
    
    # Check if CUDA is available
    if device != 'cpu':
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ CUDA not available, using CPU")
            device = 'cpu'
    
    # Load model
    print(f"\nLoading model: {model}")
    if pretrained:
        print("  Using pretrained weights (transfer learning)")
    else:
        print("  Training from scratch")
    
    yolo_model = YOLO(model)
    
    # Print model info
    print(f"\nModel: {model}")
    print(f"Parameters: {sum(p.numel() for p in yolo_model.model.parameters()):,}")
    
    # Load data config
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"\nDataset: {data_config['path']}")
    print(f"Classes: {data_config['nc']}")
    print(f"Names: {data_config['names']}")
    
    # Training configuration
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Image size: {imgsz}")
    print(f"  Batch size: {batch}")
    print(f"  Device: {device}")
    print(f"  Patience: {patience}")
    print(f"  Save period: {save_period}")
    
    print("\n" + "="*70)
    print("Starting training...")
    print("="*70 + "\n")
    
    # Train model
    results = yolo_model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        patience=patience,
        save_period=save_period,
        resume=resume,
        
        # Optimization
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        
        # Other settings
        verbose=True,
        seed=42,
        deterministic=True,
        single_cls=False,
        rect=False,
        cos_lr=False,
        close_mosaic=10,
        amp=True,
        fraction=1.0,
        profile=False,
        overlap_mask=True,
        mask_ratio=4,
        dropout=0.0,
        val=True,
        plots=True,
        save=True,
        save_json=False,
        conf=None,
        iou=0.7,
        max_det=300,
        half=False,
        dnn=False,
        workers=8,
        cache=False,
        exist_ok=False,
        pretrained=pretrained
    )
    
    print("\n" + "="*70)
    print("Training completed!")
    print("="*70)
    
    # Print results
    best_model_path = results.save_dir / 'weights' / 'best.pt'
    last_model_path = results.save_dir / 'weights' / 'last.pt'
    
    print(f"\n✓ Best weights saved to: {best_model_path}")
    print(f"✓ Last weights saved to: {last_model_path}")
    
    # Print final metrics
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print(f"\nFinal Training Metrics:")
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"  {key}: {value:.4f}")
    
    # ===== POST-TRAINING PROCESSING =====
    print("\n" + "="*70)
    print("POST-TRAINING PROCESSING")
    print("="*70)
    
    # Get data paths
    data_path = Path(data_config['path'])
    train_images_dir = data_path / data_config.get('train', 'images/train')
    train_labels_dir = data_path / 'labels' / 'train'
    val_images_dir = data_path / data_config.get('val', 'images/valid')
    val_labels_dir = data_path / 'labels' / 'valid'
    test_images_dir = data_path / data_config.get('test', 'images/test')
    test_labels_dir = data_path / 'labels' / 'test'
    
    # 1. Plot training metrics
    print("\n[1/6] Plotting training metrics...")
    try:
        plots_dir = results.save_dir / 'training_plots'
        # Create comprehensive dashboard (3x3 grid with all metrics)
        plot_training_dashboard(results.save_dir, plots_dir)
        # Also create individual plots
        plot_training_metrics(results.save_dir, plots_dir)
        plot_f1_score_from_precision_recall(results.save_dir, plots_dir)
        print(f"✓ Training plots saved to: {plots_dir}")
        print(f"✓ Dashboard saved to: {plots_dir / 'training_dashboard.png'}")
    except Exception as e:
        print(f"⚠ Error plotting training metrics: {e}")
        import traceback
        traceback.print_exc()
    
    # 2. Compute metrics on training set
    print("\n[2/6] Computing metrics on training set...")
    train_metrics = None
    try:
        if train_images_dir.exists() and train_labels_dir.exists():
            train_metrics = compute_per_class_metrics_yolo(
                model_path=str(best_model_path),
                test_images_dir=str(train_images_dir),
                test_labels_dir=str(train_labels_dir),
                class_names=data_config['names'],
                iou_threshold=0.5,
                conf_threshold=0.25
            )
            
            # Print metrics
            print("\n" + "="*70)
            print("TRAINING SET METRICS")
            print("="*70)
            print_metrics_yolo(train_metrics)
            
            # Save metrics
            train_metrics_path = results.save_dir / 'train_metrics.json'
            save_metrics_yolo(train_metrics, str(train_metrics_path))
            print(f"✓ Training metrics saved to: {train_metrics_path}")
        else:
            print(f"⚠ Training directory not found: {train_images_dir} or {train_labels_dir}")
    except Exception as e:
        print(f"⚠ Error computing training metrics: {e}")
        import traceback
        traceback.print_exc()
    
    # 3. Compute metrics on validation set
    print("\n[3/6] Computing metrics on validation set...")
    val_metrics = None
    try:
        if val_images_dir.exists() and val_labels_dir.exists():
            val_metrics = compute_per_class_metrics_yolo(
                model_path=str(best_model_path),
                test_images_dir=str(val_images_dir),
                test_labels_dir=str(val_labels_dir),
                class_names=data_config['names'],
                iou_threshold=0.5,
                conf_threshold=0.25
            )
            
            # Print metrics
            print("\n" + "="*70)
            print("VALIDATION SET METRICS")
            print("="*70)
            print_metrics_yolo(val_metrics)
            
            # Save metrics
            val_metrics_path = results.save_dir / 'val_metrics.json'
            save_metrics_yolo(val_metrics, str(val_metrics_path))
            print(f"✓ Validation metrics saved to: {val_metrics_path}")
        else:
            print(f"⚠ Validation directory not found: {val_images_dir} or {val_labels_dir}")
    except Exception as e:
        print(f"⚠ Error computing validation metrics: {e}")
        import traceback
        traceback.print_exc()
    
    # 4. Compute metrics on test set
    print("\n[4/6] Computing metrics on test set...")
    test_metrics = None
    try:
        if test_images_dir.exists() and test_labels_dir.exists():
            test_metrics = compute_per_class_metrics_yolo(
                model_path=str(best_model_path),
                test_images_dir=str(test_images_dir),
                test_labels_dir=str(test_labels_dir),
                class_names=data_config['names'],
                iou_threshold=0.5,
                conf_threshold=0.25
            )
            
            # Print metrics
            print("\n" + "="*70)
            print("TEST SET METRICS")
            print("="*70)
            print_metrics_yolo(test_metrics)
            
            # Save metrics
            test_metrics_path = results.save_dir / 'test_metrics.json'
            save_metrics_yolo(test_metrics, str(test_metrics_path))
            print(f"✓ Test metrics saved to: {test_metrics_path}")
        else:
            print(f"⚠ Test directory not found: {test_images_dir} or {test_labels_dir}")
    except Exception as e:
        print(f"⚠ Error computing test metrics: {e}")
        import traceback
        traceback.print_exc()
    
    # 5. Plot metrics comparison
    print("\n[5/6] Plotting metrics comparison...")
    try:
        train_metrics_path = results.save_dir / 'train_metrics.json' if train_metrics else None
        val_metrics_path = results.save_dir / 'val_metrics.json' if val_metrics else None
        test_metrics_path = results.save_dir / 'test_metrics.json' if test_metrics else None
        
        comparison_dir = results.save_dir / 'metrics_comparison'
        plot_metrics_comparison(
            train_metrics_path=str(train_metrics_path) if train_metrics_path and train_metrics_path.exists() else None,
            val_metrics_path=str(val_metrics_path) if val_metrics_path and val_metrics_path.exists() else None,
            test_metrics_path=str(test_metrics_path) if test_metrics_path and test_metrics_path.exists() else None,
            output_dir=comparison_dir,
            class_names=data_config['names']
        )
        print(f"✓ Metrics comparison plots saved to: {comparison_dir}")
    except Exception as e:
        print(f"⚠ Error plotting metrics comparison: {e}")
        import traceback
        traceback.print_exc()
    
    # 6. Grad-CAM visualization on test set
    print("\n[6/7] Generating Grad-CAM visualizations on test set...")
    try:
        if test_images_dir.exists() and test_labels_dir.exists():
            gradcam_dir = results.save_dir / 'gradcam'
            
            # Create detailed 2x2 grid (original, heatmap, overlay for each image)
            visualize_gradcam_detailed_2x2(
                model_path=str(best_model_path),
                test_images_dir=str(test_images_dir),
                test_labels_dir=str(test_labels_dir),
                class_names=data_config['names'],
                output_dir=str(gradcam_dir),
                conf_threshold=0.25
            )
            print(f"✓ Detailed Grad-CAM 2x2 grid saved to: {gradcam_dir}")
            
            # Create simple 2x2 grid with predictions and ground truth
            visualize_gradcam_grid_2x2(
                model_path=str(best_model_path),
                test_images_dir=str(test_images_dir),
                test_labels_dir=str(test_labels_dir),
                class_names=data_config['names'],
                output_dir=str(gradcam_dir),
                conf_threshold=0.25
            )
            print(f"✓ Grad-CAM 2x2 grid saved to: {gradcam_dir}")
            
            # Also create the original grid visualization
            visualize_gradcam_on_test_set(
                model_path=str(best_model_path),
                test_images_dir=str(test_images_dir),
                class_names=data_config['names'],
                num_samples=9,
                output_dir=str(gradcam_dir),
                conf_threshold=0.25
            )
            print(f"✓ Grad-CAM visualizations saved to: {gradcam_dir}")
        else:
            print(f"⚠ Test images or labels directory not found")
            if not test_images_dir.exists():
                print(f"  Missing: {test_images_dir}")
            if not test_labels_dir.exists():
                print(f"  Missing: {test_labels_dir}")
    except Exception as e:
        print(f"⚠ Error generating Grad-CAM: {e}")
        import traceback
        traceback.print_exc()
    
    # 7. Copy best and last models to outputs directory
    print("\n[7/7] Copying models to outputs directory...")
    try:
        import shutil
        outputs_models_dir = Path('outputs/models')
        outputs_models_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy best model
        best_dest = outputs_models_dir / f'{name}_best.pt'
        shutil.copy(best_model_path, best_dest)
        print(f"✓ Best model copied to: {best_dest}")
        
        # Copy last model
        last_dest = outputs_models_dir / f'{name}_last.pt'
        shutil.copy(last_model_path, last_dest)
        print(f"✓ Last model copied to: {last_dest}")
    except Exception as e:
        print(f"⚠ Error copying models: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    print(f"Training directory: {results.save_dir}")
    print(f"Best model: {best_model_path}")
    print(f"Last model: {last_model_path}")
    print(f"\nGenerated files:")
    print(f"  Training plots: {results.save_dir / 'training_plots'}")
    if train_metrics:
        print(f"  Training metrics: {results.save_dir / 'train_metrics.json'}")
    if val_metrics:
        print(f"  Validation metrics: {results.save_dir / 'val_metrics.json'}")
    if test_metrics:
        print(f"  Test metrics: {results.save_dir / 'test_metrics.json'}")
    print(f"  Metrics comparison: {results.save_dir / 'metrics_comparison'}")
    print(f"  Grad-CAM: {results.save_dir / 'gradcam'}")
    
    # Print overall metrics summary
    if train_metrics or val_metrics or test_metrics:
        print(f"\nOverall Metrics Summary:")
        print("-"*70)
        print(f"{'Dataset':<15} {'mAP':>10} {'Precision':>12} {'Recall':>12} {'F1-Score':>12}")
        print("-"*70)
        if train_metrics and 'overall' in train_metrics:
            overall = train_metrics['overall']
            print(f"{'Training':<15} {overall.get('mAP', 0):>10.4f} {overall.get('mean_precision', 0):>12.4f} "
                  f"{overall.get('mean_recall', 0):>12.4f} {overall.get('mean_f1', 0):>12.4f}")
        if val_metrics and 'overall' in val_metrics:
            overall = val_metrics['overall']
            print(f"{'Validation':<15} {overall.get('mAP', 0):>10.4f} {overall.get('mean_precision', 0):>12.4f} "
                  f"{overall.get('mean_recall', 0):>12.4f} {overall.get('mean_f1', 0):>12.4f}")
        if test_metrics and 'overall' in test_metrics:
            overall = test_metrics['overall']
            print(f"{'Test':<15} {overall.get('mAP', 0):>10.4f} {overall.get('mean_precision', 0):>12.4f} "
                  f"{overall.get('mean_recall', 0):>12.4f} {overall.get('mean_f1', 0):>12.4f}")
        print("-"*70)
    
    print("="*70)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv11 for bone fracture detection"
    )
    parser.add_argument(
        '--data',
        type=str,
        default='data_yolo_enhanced/data.yaml',
        help='Path to data.yaml'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='yolo11n.pt',
        help='Model name (yolo11n.pt, yolo11s.pt, yolo11m.pt, etc.)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch',
        type=int,
        default=16,
        help='Batch size'
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Image size'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='0',
        help='Device (0 for GPU, cpu for CPU)'
    )
    parser.add_argument(
        '--project',
        type=str,
        default='runs/detect',
        help='Project directory'
    )
    parser.add_argument(
        '--name',
        type=str,
        default='bone_fracture_yolo11',
        help='Experiment name'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=20,
        help='Early stopping patience'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from last checkpoint'
    )
    parser.add_argument(
        '--no-pretrained',
        action='store_true',
        help='Train from scratch (no pretrained weights)'
    )
    
    args = parser.parse_args()
    
    # Train model
    results = train_yolo(
        data_yaml=args.data,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        resume=args.resume,
        pretrained=not args.no_pretrained
    )


if __name__ == "__main__":
    main()
