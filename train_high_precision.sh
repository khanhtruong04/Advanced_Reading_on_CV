#!/bin/bash

echo "========================================="
echo "TRAINING WITH ANTI-OVERFITTING SETTINGS"
echo "========================================="

uv run scripts/02_model_training.py \
    --backbone resnet50 \
    --pretrained \
    --trainable-backbone-layers 0 \
    --progressive-unfreeze \
    --unfreeze-at-epoch 10 20 35 \
    --batch-size 8 \
    --epochs 50 \
    --optimizer adamw \
    --lr 0.00005 \
    --weight-decay 0.05 \
    --image-size 512 \
    --use-mosaic \
    --mosaic-prob 0.3 \
    --rpn-nms-thresh 0.7 \
    --detection-nms-thresh 0.5 \
    --box-score-thresh 0.25 \
    --max-detections 15 \
    --data-dir data_coco \
    --output-dir outputs/models \
    --device cuda \
    --num-workers 4 \
    --save-every 5 \
    --eval-every 2
