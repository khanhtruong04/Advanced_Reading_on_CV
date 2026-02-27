"""
Faster R-CNN Model Training Script
This script trains Faster R-CNN with ResNet-50/101 backbone
"""

import os
import sys
import json
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.dataset import BoneFractureDataset, collate_fn
from utils.model import create_faster_rcnn_model, get_model_summary
from utils.augmentation import get_training_augmentation, get_validation_transform
from utils.trainer import FasterRCNNTrainer, get_lr_scheduler, warmup_lr_scheduler
from utils.evaluation import evaluate_detection
from utils.plotting import (
    plot_training_curves as plot_comprehensive_curves,
    plot_metrics_comparison,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Faster R-CNN for bone fracture detection"
    )

    # Model parameters
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=["resnet50", "resnet101"],
        help="Backbone architecture",
    )
    parser.add_argument(
        "--pretrained", action="store_true", default=True, help="Use pretrained weights"
    )
    parser.add_argument(
        "--trainable-backbone-layers",
        type=int,
        default=0,
        help="Initial number of trainable backbone layers (0=freeze all backbone)",
    )
    parser.add_argument(
        "--progressive-unfreeze",
        action="store_true",
        default=True,
        help="Enable progressive gradual unfreezing (freeze all first, then unfreeze layer by layer)",
    )
    parser.add_argument(
        "--unfreeze-at-epoch",
        type=int,
        nargs="+",
        default=[5, 15, 25, 35, 45],
        help="Epochs to unfreeze additional layers (default: 5,15,25,35,45 for gradual strategy)",
    )

    # Training parameters
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Batch size for training"
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of training epochs"
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["sgd", "adam", "adamw"],
        help="Optimizer (adamw recommended for transfer learning)",
    )
    parser.add_argument(
        "--lr", type=float, default=0.0001, help="Initial learning rate"
    )
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for SGD")

    # Data augmentation
    parser.add_argument(
        "--use-mosaic",
        action="store_true",
        default=False,
        help="Use mosaic augmentation",
    )
    parser.add_argument(
        "--mosaic-prob",
        type=float,
        default=0.5,
        help="Probability of mosaic augmentation",
    )
    parser.add_argument(
        "--image-size", type=int, default=800, help="Input image size (short side)"
    )

    # Model-specific parameters
    parser.add_argument(
        "--rpn-nms-thresh", type=float, default=0.7, help="RPN NMS threshold"
    )
    parser.add_argument(
        "--detection-nms-thresh",
        type=float,
        default=0.5,
        help="Detection NMS threshold",
    )
    parser.add_argument(
        "--box-score-thresh",
        type=float,
        default=0.35,
        help="Minimum confidence score threshold for detections (higher = higher precision, lower recall)",
    )
    parser.add_argument(
        "--max-detections", type=int, default=15, help="Maximum detections per image"
    )

    # Paths
    parser.add_argument(
        "--data-dir", type=str, default="data_coco", help="Data directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/models",
        help="Output directory for models",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, help="Number of data loading workers"
    )

    # Checkpointing
    parser.add_argument(
        "--save-every", type=int, default=5, help="Save model every N epochs"
    )
    parser.add_argument(
        "--eval-every", type=int, default=1, help="Evaluate mAP every N epochs"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Resume from checkpoint"
    )

    return parser.parse_args()


def plot_training_curves(train_losses, val_losses, save_path):
    """Plot and save training curves"""
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label="Train Loss", linewidth=2)
    plt.plot(val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.title("Training and Validation Loss (Log Scale)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()

    print("=" * 80)
    print("FASTER R-CNN TRAINING - BONE FRACTURE DETECTION")
    print("=" * 80)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("outputs/training_logs", exist_ok=True)

    # Set device
    device = torch.device(args.device)
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
        )

    # ========================================================================
    # 1. LOAD DATA CONFIGURATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: LOADING DATA CONFIGURATION")
    print("=" * 80)

    data_dir = Path(args.data_dir)

    # Load training recommendations
    with open("outputs/statistics/training_recommendations.json", "r") as f:
        recommendations = json.load(f)

    # Load class weights
    with open("outputs/statistics/class_weights.json", "r") as f:
        class_weights_dict = json.load(f)

    # Load dataset report for class names
    with open("outputs/statistics/dataset_report.json", "r") as f:
        dataset_report = json.load(f)

    class_names = dataset_report["dataset_info"]["class_names"]
    num_classes = len(class_names) + 1  # +1 for background

    print(f"\n  Number of classes: {num_classes} (including background)")
    print(f"  Class names: {class_names}")

    # ========================================================================
    # 2. CREATE DATASETS AND DATALOADERS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: CREATING DATASETS")
    print("=" * 80)

    # Training augmentation
    train_transform = get_training_augmentation(image_size=args.image_size)
    val_transform = get_validation_transform(image_size=args.image_size)

    # Create datasets
    train_dataset = BoneFractureDataset(
        root_dir=data_dir / "train" / "images",
        ann_file=data_dir / "train.json",
        transforms=train_transform,
        use_mosaic=args.use_mosaic,
        mosaic_prob=args.mosaic_prob,
    )

    val_dataset = BoneFractureDataset(
        root_dir=data_dir / "valid" / "images",
        ann_file=data_dir / "valid.json",
        transforms=val_transform,
        use_mosaic=False,
    )

    print(f"\n  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == "cuda" else False,
    )

    print(f"\n  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")

    # ========================================================================
    # 3. CREATE MODEL
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: CREATING MODEL")
    print("=" * 80)

    print(f"\n  Model: Faster R-CNN V2")
    print(f"  Backbone: {args.backbone}")
    print(f"  Pretrained: {args.pretrained}")
    print(f"  Initial trainable backbone layers: {args.trainable_backbone_layers}")
    print(f"  Progressive unfreezing: {args.progressive_unfreeze}")
    print(f"\n  Detection Parameters:")
    print(f"    Box score threshold: {args.box_score_thresh}")
    print(f"    Detection NMS threshold: {args.detection_nms_thresh}")
    print(f"    Max detections per image: {args.max_detections}")

    # Create model
    model = create_faster_rcnn_model(
        num_classes=num_classes,
        backbone_name=args.backbone,
        pretrained=args.pretrained,
        trainable_backbone_layers=args.trainable_backbone_layers,
        anchor_sizes=tuple(
            (size,) for size in recommendations["anchor_sizes"]["standard_fpn"]
        ),
        anchor_ratios=tuple((ratio,) for ratio in recommendations["anchor_ratios"]),
        rpn_nms_thresh=args.rpn_nms_thresh,
        detection_nms_thresh=args.detection_nms_thresh,
        box_score_thresh=args.box_score_thresh,
        box_detections_per_img=args.max_detections,
    )

    model = model.to(device)

    # Print model summary
    summary = get_model_summary(model)
    print(f"\n  Total parameters: {summary['total_params']:,}")
    print(f"  Trainable parameters: {summary['trainable_params']:,}")
    print(f"  Non-trainable parameters: {summary['non_trainable_params']:,}")

    # ========================================================================
    # 4. CREATE OPTIMIZER AND SCHEDULER
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: CREATING OPTIMIZER AND SCHEDULER")
    print("=" * 80)

    # Group parameters
    params = [p for p in model.parameters() if p.requires_grad]

    # Create optimizer based on choice
    if args.optimizer == "sgd":
        optimizer = optim.SGD(
            params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
        )
    elif args.optimizer == "adam":
        optimizer = optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adamw":
        optimizer = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    # Learning rate scheduler (different for SGD vs Adam/AdamW)
    if args.optimizer in ["adam", "adamw"]:
        lr_scheduler = get_lr_scheduler(
            optimizer, scheduler_type="cosine", T_max=args.epochs, eta_min=1e-6
        )
        scheduler_name = "CosineAnnealingLR"
    else:
        lr_scheduler = get_lr_scheduler(
            optimizer, scheduler_type="step", step_size=10, gamma=0.1
        )
        scheduler_name = "StepLR"

    print(f"\n  Optimizer: {args.optimizer.upper()}")
    print(f"  Learning rate: {args.lr}")
    if args.optimizer == "sgd":
        print(f"  Momentum: {args.momentum}")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  LR scheduler: {scheduler_name}")

    # ========================================================================
    # 5. TRAINING
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: TRAINING")
    print("=" * 80)

    # Create trainer
    trainer = FasterRCNNTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        class_weights=None,  # Can add class weights if needed
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume:
        print(f"\n  Resuming from checkpoint: {args.resume}")
        checkpoint = trainer.load_checkpoint(args.resume)
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_loss = checkpoint.get("best_loss", float("inf"))
        print(f"  Resumed from epoch {start_epoch}")
        print(f"  Best validation loss: {best_val_loss:.4f}")

    # Progressive gradual unfreezing schedule
    current_trainable_layers = args.trainable_backbone_layers

    if args.progressive_unfreeze:
        print(f"\n  Progressive Gradual Unfreezing Schedule:")
        print(
            f"    Epochs 1-{args.unfreeze_at_epoch[0]}: {current_trainable_layers} layers (freeze all backbone)"
        )

        temp_layers = current_trainable_layers
        for i, unfreeze_epoch in enumerate(args.unfreeze_at_epoch):
            temp_layers = min(temp_layers + 1, 5)
            next_epoch = (
                args.unfreeze_at_epoch[i + 1]
                if i + 1 < len(args.unfreeze_at_epoch)
                else args.epochs
            )
            print(f"    Epochs {unfreeze_epoch+1}-{next_epoch}: {temp_layers} layers")

        if temp_layers < 5:
            print(
                f"    Final: {temp_layers} layers (increase --epochs for full unfreezing)"
            )
        else:
            print(f"    Final: All backbone layers trainable (full fine-tuning)")

    # Reset to initial
    current_trainable_layers = args.trainable_backbone_layers

    # Training loop
    print(f"\n  Starting training for {args.epochs} epochs...")

    for epoch in range(start_epoch, args.epochs):
        # Progressive unfreezing
        if args.progressive_unfreeze and epoch in args.unfreeze_at_epoch:
            current_trainable_layers = min(current_trainable_layers + 1, 5)
            print(f"\n{'='*80}")
            print(f"🔓 PROGRESSIVE UNFREEZING @ Epoch {epoch + 1}")
            print(f"{'='*80}")
            print(
                f"  Increasing trainable layers: {current_trainable_layers - 1} → {current_trainable_layers}"
            )

            # Update model's trainable layers
            from utils.model import set_trainable_layers

            set_trainable_layers(
                model, trainable_backbone_layers=current_trainable_layers
            )

            # Count trainable parameters
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            print(f"  New trainable parameters: {trainable_params:,}")
            print(f"{'='*80}\n")
        print(f"\n{'='*80}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*80}")

        train_loss, train_loss_components = trainer.train_epoch(train_loader, epoch + 1)

        print(f"\n  Training Loss: {train_loss:.4f}")
        print(f"  Loss Components:")
        for key, value in train_loss_components.items():
            print(f"    {key}: {value:.4f}")

        val_loss, val_loss_components = trainer.validate(val_loader)

        print(f"\n  Validation Loss: {val_loss:.4f}")
        print(f"  Loss Components:")
        for key, value in val_loss_components.items():
            print(f"    {key}: {value:.4f}")

        # Update learning rate
        lr_scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n  Learning Rate: {current_lr:.6f}")

        # Track learning rate
        trainer.learning_rates.append(current_lr)

        # Evaluate mAP periodically
        if (epoch + 1) % args.eval_every == 0 or (epoch + 1) == args.epochs:
            print(f"\n{'='*80}")
            print(f"EVALUATING mAP @ Epoch {epoch + 1}")
            print(f"{'='*80}")

            # Evaluate on train set (sample)
            print("\n  Evaluating on training set (sample)...")
            train_eval_metrics = evaluate_detection(
                model, train_loader, device, iou_threshold=0.5, conf_threshold=0.05
            )
            trainer.train_mAP.append(train_eval_metrics["mAP"])
            trainer.train_precision.append(train_eval_metrics["mean_precision"])
            trainer.train_recall.append(train_eval_metrics["mean_recall"])

            print(f"    Train mAP: {train_eval_metrics['mAP']:.4f}")
            print(f"    Train Precision: {train_eval_metrics['mean_precision']:.4f}")
            print(f"    Train Recall: {train_eval_metrics['mean_recall']:.4f}")

            # Evaluate on validation set
            print("\n  Evaluating on validation set...")
            val_eval_metrics = evaluate_detection(
                model, val_loader, device, iou_threshold=0.5, conf_threshold=0.05
            )
            trainer.val_mAP.append(val_eval_metrics["mAP"])
            trainer.val_precision.append(val_eval_metrics["mean_precision"])
            trainer.val_recall.append(val_eval_metrics["mean_recall"])

            print(f"    Val mAP: {val_eval_metrics['mAP']:.4f}")
            print(f"    Val Precision: {val_eval_metrics['mean_precision']:.4f}")
            print(f"    Val Recall: {val_eval_metrics['mean_recall']:.4f}")
            print(f"{'='*80}\n")

        # Save checkpoint
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            print(f"\n  ✓ New best model! Validation loss: {best_val_loss:.4f}")

        # Save regular checkpoint
        if (epoch + 1) % args.save_every == 0:
            checkpoint_path = Path(args.output_dir) / f"checkpoint_epoch_{epoch+1}.pth"
            trainer.save_checkpoint(
                checkpoint_path,
                epoch=epoch,
                best_loss=best_val_loss,
                backbone=args.backbone,
                num_classes=num_classes,
            )
            print(f"  Saved checkpoint: {checkpoint_path}")

        # Save best model
        if is_best:
            best_model_path = Path(args.output_dir) / f"best_model_{args.backbone}.pth"
            trainer.save_checkpoint(
                best_model_path,
                epoch=epoch,
                best_loss=best_val_loss,
                backbone=args.backbone,
                num_classes=num_classes,
            )
            print(f"  Saved best model: {best_model_path}")

        # Plot comprehensive training curves
        if (epoch + 1) % args.eval_every == 0 or (epoch + 1) == args.epochs:
            print(f"\n  Generating training plots...")
            plots_dir = Path(args.output_dir).parent / "training_logs"
            plots_dir.mkdir(parents=True, exist_ok=True)

            plot_comprehensive_curves(trainer, plots_dir, prefix="training")

            # Plot simple loss curves for backward compatibility
            plot_training_curves(
                trainer.train_losses,
                trainer.val_losses,
                plots_dir / "simple_loss_curves.png",
            )

            # Plot metrics comparison if we have evaluation metrics
            if len(trainer.train_mAP) > 0 and len(trainer.val_mAP) > 0:
                train_metrics_dict = {
                    "mAP": trainer.train_mAP[-1],
                    "mean_precision": trainer.train_precision[-1],
                    "mean_recall": trainer.train_recall[-1],
                }
                val_metrics_dict = {
                    "mAP": trainer.val_mAP[-1],
                    "mean_precision": trainer.val_precision[-1],
                    "mean_recall": trainer.val_recall[-1],
                }
                plot_metrics_comparison(
                    train_metrics_dict,
                    val_metrics_dict,
                    plots_dir / "metrics_comparison.png",
                )

    print("\n" + "=" * 80)
    print("STEP 6: SAVING LAST MODEL")
    print("=" * 80)

    last_model_path = Path(args.output_dir) / f"last_model_{args.backbone}.pth"
    trainer.save_checkpoint(
        last_model_path,
        epoch=args.epochs - 1,
        best_loss=best_val_loss,
        backbone=args.backbone,
        num_classes=num_classes,
    )

    print(f"\n  Saved last model: {last_model_path}")
    print(f"  Best validation loss: {best_val_loss:.4f}")

    # Plot final comprehensive training curves
    print("\n  Generating final training plots...")
    plots_dir = Path(args.output_dir).parent / "training_logs"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_comprehensive_curves(trainer, plots_dir, prefix="final")

    # Plot simple loss curves for backward compatibility
    plot_training_curves(
        trainer.train_losses,
        trainer.val_losses,
        plots_dir / "final_simple_loss_curves.png",
    )

    # Plot final metrics comparison
    if len(trainer.train_mAP) > 0 and len(trainer.val_mAP) > 0:
        final_train_metrics = {
            "mAP": trainer.train_mAP[-1],
            "mean_precision": trainer.train_precision[-1],
            "mean_recall": trainer.train_recall[-1],
        }
        final_val_metrics = {
            "mAP": trainer.val_mAP[-1],
            "mean_precision": trainer.val_precision[-1],
            "mean_recall": trainer.val_recall[-1],
        }
        plot_metrics_comparison(
            final_train_metrics,
            final_val_metrics,
            plots_dir / "final_metrics_comparison.png",
        )
    print(f"  Saved training curves: outputs/training_logs/final_training_curves.png")

    # Save training log
    training_log = {
        "args": vars(args),
        "train_losses": [float(x) for x in trainer.train_losses],
        "val_losses": [float(x) for x in trainer.val_losses],
        "best_val_loss": float(best_val_loss),
        "final_epoch": args.epochs,
        "model_summary": summary,
    }

    with open("outputs/training_logs/training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)

    print(f"  Saved training log: outputs/training_logs/training_log.json")

    print("\n" + "=" * 80)
    print("TRAINING COMPLETED!")
    print("=" * 80)
    print("\nGenerated files:")
    print(f"  - {best_model_path}")
    print(f"  - {last_model_path}")
    print(f"  - outputs/training_logs/training_curves.png")
    print(f"  - outputs/training_logs/training_log.json")


if __name__ == "__main__":
    main()
