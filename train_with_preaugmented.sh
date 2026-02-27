#!/bin/bash

echo "========================================="
echo "TRAINING WITH PRE-AUGMENTED DATASET"
echo "========================================="
echo ""
echo "This script trains on a FIXED pre-augmented dataset"
echo "No online augmentation during training"
echo ""

# Step 1: Check if pre-augmented dataset exists
if [ ! -d "data_coco_augmented" ]; then
    echo "Pre-augmented dataset not found!"
    echo ""
    echo "Please run pre-augmentation first:"
    echo "  uv run python3 scripts/01_preaugment_dataset.py \\"
    echo "    --data-dir data_coco \\"
    echo "    --output-dir data_coco_augmented \\"
    echo "    --target-size 5000 \\"
    echo "    --image-size 512"
    echo ""
    exit 1
fi

echo "Pre-augmented dataset found: data_coco_augmented"
echo ""

# Check dataset size
num_train_images=$(find data_coco_augmented/train/images -name "*.png" | wc -l)
echo "  Pre-augmented training images: $num_train_images"
echo ""

# Step 2: Train with pre-augmented dataset
echo "========================================="
echo "STARTING TRAINING"
echo "========================================="
echo ""

uv run python3 scripts/02_model_training.py \
    --backbone resnet50 \
    --pretrained \
    --trainable-backbone-layers 0 \
    --progressive-unfreeze \
    --unfreeze-at-epoch 10 20 35 \
    --batch-size 12 \
    --epochs 50 \
    --optimizer adamw \
    --lr 0.00005 \
    --weight-decay 0.05 \
    --image-size 512 \
    --data-dir data_coco_augmented \
    --rpn-nms-thresh 0.7 \
    --detection-nms-thresh 0.5 \
    --box-score-thresh 0.05 \
    --max-detections 15 \
    --output-dir outputs/models_preaugmented \
    --device cuda \
    --num-workers 4 \
    --save-every 5 \
    --eval-every 2

echo ""
echo "========================================="
echo "TRAINING COMPLETED!"
echo "========================================="
echo ""
echo "Model saved to: outputs/models_preaugmented/"
echo ""
echo "Note: Training used FIXED pre-augmented dataset"
echo "      No online augmentation was applied"
