"""
Model utilities for Faster R-CNN with custom configurations
"""

import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone


def create_faster_rcnn_model(
    num_classes,
    backbone_name="resnet50",
    pretrained=True,
    trainable_backbone_layers=3,
    rpn_nms_thresh=0.7,
    detection_nms_thresh=0.5,
    box_detections_per_img=20,
    box_score_thresh=0.05,
    **kwargs,
):
    """
    Create Faster R-CNN V2 model with ResNet backbone

    Args:
        num_classes: Number of classes (including background)
        backbone_name: 'resnet50' or 'resnet101'
        pretrained: Use pretrained weights (COCO dataset)
        trainable_backbone_layers: Number of trainable backbone layers (0-5)
        rpn_nms_thresh: RPN NMS threshold
        detection_nms_thresh: Detection NMS threshold
        box_detections_per_img: Maximum detections per image
        box_score_thresh: Minimum confidence score for detections (higher = higher precision)

    Returns:
        model: Faster R-CNN V2 model
    """

    # Use Faster R-CNN V2
    if backbone_name == "resnet50":
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn_v2,
            FasterRCNN_ResNet50_FPN_V2_Weights,
        )

        if pretrained:
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        else:
            weights = None

        model = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            trainable_backbone_layers=trainable_backbone_layers,
            # RPN parameters
            rpn_pre_nms_top_n_train=12000,
            rpn_pre_nms_top_n_test=6000,
            rpn_post_nms_top_n_train=2000,
            rpn_post_nms_top_n_test=1000,
            rpn_nms_thresh=rpn_nms_thresh,
            rpn_fg_iou_thresh=0.7,
            rpn_bg_iou_thresh=0.3,
            rpn_batch_size_per_image=256,
            rpn_positive_fraction=0.5,
            # Box parameters
            box_score_thresh=box_score_thresh,
            box_nms_thresh=detection_nms_thresh,
            box_detections_per_img=box_detections_per_img,
            box_fg_iou_thresh=0.5,
            box_bg_iou_thresh=0.5,
            box_batch_size_per_image=256,
            box_positive_fraction=0.25,
            **kwargs,
        )

    elif backbone_name == "resnet101":
        backbone = resnet_fpn_backbone(
            "resnet101",
            pretrained=pretrained,
            trainable_layers=trainable_backbone_layers,
        )

        # Use standard anchor generator if not specified
        anchor_sizes = kwargs.get('anchor_sizes', None)
        anchor_ratios = kwargs.get('anchor_ratios', None)
        
        if anchor_sizes is None:
            anchor_sizes = ((32,), (64,), (128,), (256,), (512,))
        if anchor_ratios is None:
            anchor_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)

        anchor_generator = AnchorGenerator(
            sizes=anchor_sizes, aspect_ratios=anchor_ratios
        )

        roi_pooler = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3"],
            output_size=7,
            sampling_ratio=2,
        )

        model = FasterRCNN(
            backbone=backbone,
            num_classes=91,  # COCO default, will be replaced
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler,
            rpn_pre_nms_top_n_train=12000,
            rpn_pre_nms_top_n_test=6000,
            rpn_post_nms_top_n_train=2000,
            rpn_post_nms_top_n_test=1000,
            rpn_nms_thresh=rpn_nms_thresh,
            rpn_fg_iou_thresh=0.7,
            rpn_bg_iou_thresh=0.3,
            rpn_batch_size_per_image=256,
            rpn_positive_fraction=0.5,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=detection_nms_thresh,
            box_detections_per_img=box_detections_per_img,
            box_fg_iou_thresh=0.5,
            box_bg_iou_thresh=0.5,
            box_batch_size_per_image=256,
            box_positive_fraction=0.25,
            **kwargs,
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    # Replace box predictor with custom number of classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def get_model_summary(model, input_size=(3, 800, 800)):
    """
    Get model summary

    Args:
        model: PyTorch model
        input_size: Input tensor size

    Returns:
        summary: Dictionary with model information
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": total_params - trainable_params,
    }

    return summary


def freeze_backbone(model, freeze=True):
    """
    Freeze or unfreeze backbone parameters

    Args:
        model: Faster R-CNN model
        freeze: Whether to freeze backbone
    """
    for name, param in model.named_parameters():
        if "backbone" in name:
            param.requires_grad = not freeze


def set_trainable_layers(model, trainable_backbone_layers=3):
    """
    Set number of trainable backbone layers

    Args:
        model: Faster R-CNN model
        trainable_backbone_layers: Number of trainable layers (0-5)
    """
    layers = [
        "backbone.body.layer4",
        "backbone.body.layer3",
        "backbone.body.layer2",
        "backbone.body.layer1",
        "backbone.body.conv1",
        "backbone.body.bn1",
    ]

    freeze_backbone(model, freeze=True)

    # Unfreeze specified number of layers
    for i in range(trainable_backbone_layers):
        if i < len(layers):
            layer_name = layers[i]
            for name, param in model.named_parameters():
                if layer_name in name:
                    param.requires_grad = True

    # Always keep FPN trainable
    for name, param in model.named_parameters():
        if "backbone.fpn" in name:
            param.requires_grad = True
