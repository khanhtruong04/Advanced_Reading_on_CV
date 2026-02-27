"""
Grad-CAM visualization for Faster R-CNN
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from typing import List, Tuple


class FasterRCNNGradCAM:
    """
    Grad-CAM for Faster R-CNN
    Visualizes which regions of the image the model focuses on
    """

    def __init__(self, model, target_layer=None):
        """
        Args:
            model: Faster R-CNN model
            target_layer: Target layer for Grad-CAM (default: last backbone layer)
        """
        self.model = model
        self.model.eval()

        # Find target layer (default to last FPN layer)
        if target_layer is None:
            # Use the last layer of the backbone (before FPN)
            self.target_layer = model.backbone.body.layer4
        else:
            self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        """Hook to save activations"""
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save gradients"""
        self.gradients = grad_output[0].detach()

    def generate_cam(self, image, target_class=None, target_box=None):
        """
        Generate Grad-CAM heatmap

        Args:
            image: Input image tensor [C, H, W]
            target_class: Target class for CAM (if None, use highest scoring detection)
            target_box: Target box for CAM (if None, use highest scoring detection)

        Returns:
            cam: Grad-CAM heatmap
            prediction: Model prediction
        """
        self.model.eval()

        # Forward pass
        image = image.unsqueeze(0)  # Add batch dimension

        # Get prediction
        with torch.no_grad():
            prediction = self.model(image)[0]

        # If no target specified, use highest scoring detection
        if target_class is None and len(prediction["scores"]) > 0:
            target_idx = prediction["scores"].argmax()
            target_class = prediction["labels"][target_idx].item()
            target_box = prediction["boxes"][target_idx]

        if target_class is None:
            # No detections
            return None, prediction

        # Forward pass with gradient
        # Keep model in eval mode but enable gradients for backward pass
        self.model.eval()

        # Enable gradients for input
        image.requires_grad = True

        # Forward pass with gradients enabled
        with torch.set_grad_enabled(True):
            outputs = self.model(image)

        # Find the target detection
        target_score = None
        for output in outputs:
            if len(output["labels"]) > 0:
                # Find matching class
                class_mask = output["labels"] == target_class
                if class_mask.sum() > 0:
                    # Use highest scoring detection of target class
                    class_scores = output["scores"][class_mask]
                    target_score = class_scores.max()
                    break

        if target_score is None:
            return None, prediction

        # Backward pass
        self.model.zero_grad()
        target_score.backward()

        # Generate CAM
        if self.gradients is None or self.activations is None:
            return None, prediction

        # Global average pooling on gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)

        # Apply ReLU
        cam = F.relu(cam)

        # Normalize
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Resize to input size
        h, w = image.shape[2:]
        cam = cv2.resize(cam, (w, h))

        self.model.eval()

        return cam, prediction

    def visualize(
        self, image, cam, prediction, class_names, alpha=0.5, colormap=cv2.COLORMAP_JET, target=None
    ):
        """
        Visualize Grad-CAM on image with predictions and ground truth

        Args:
            image: Original image (numpy array or tensor)
            cam: Grad-CAM heatmap
            prediction: Model prediction
            class_names: List of class names
            alpha: Transparency of heatmap
            colormap: OpenCV colormap
            target: Ground truth target (optional, dict with 'boxes' and 'labels')

        Returns:
            vis_image: Visualization image
        """
        # Convert image to numpy if tensor
        if torch.is_tensor(image):
            image = image.cpu().permute(1, 2, 0).numpy()
            image = (image * 255).astype(np.uint8)

        # Convert grayscale to RGB if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # Apply colormap to CAM
        if cam is not None:
            cam_colored = cv2.applyColorMap((cam * 255).astype(np.uint8), colormap)

            # Blend with original image
            vis_image = cv2.addWeighted(image, 1 - alpha, cam_colored, alpha, 0)
        else:
            vis_image = image.copy()

        # Draw bounding boxes
        colors = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
            (128, 0, 128),
        ]

        for box, label, score in zip(
            prediction["boxes"], prediction["labels"], prediction["scores"]
        ):
            if score > 0.5:  # Confidence threshold
                x1, y1, x2, y2 = box.cpu().numpy().astype(int)
                class_id = label.item() - 1  # Adjust for 1-indexed classes

                color = colors[class_id % len(colors)]
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

                # Add label
                class_name = (
                    class_names[class_id] if class_id < len(class_names) else f"Class {class_id}"
                )
                label_text = f"{class_name}: {score:.2f}"

                label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(
                    vis_image,
                    (x1, y1 - label_size[1] - 5),
                    (x1 + label_size[0], y1),
                    color,
                    -1,
                )
                cv2.putText(
                    vis_image,
                    label_text,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2,
                )

        # Draw ground truth boxes if provided
        if target is not None and "boxes" in target and "labels" in target:
            gt_color = (0, 255, 0)  # Green for ground truth
            for box, label in zip(target["boxes"], target["labels"]):
                x1, y1, x2, y2 = (
                    box.cpu().numpy().astype(int) if torch.is_tensor(box) else box.astype(int)
                )

                # Draw thicker box for GT
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), gt_color, 3)

                # Add GT label
                class_id = label.item() - 1 if torch.is_tensor(label) else label - 1
                class_name = (
                    class_names[class_id] if class_id < len(class_names) else f"Class {class_id}"
                )
                gt_label_text = f"GT: {class_name}"

                # Position label at bottom of box to avoid overlap with predictions
                label_size, _ = cv2.getTextSize(gt_label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(
                    vis_image,
                    (x1, y2),
                    (x1 + label_size[0], y2 + label_size[1] + 5),
                    gt_color,
                    -1,
                )
                cv2.putText(
                    vis_image,
                    gt_label_text,
                    (x1, y2 + label_size[1] + 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),  # Black text on green background
                    2,
                )

        return vis_image


def visualize_multiple_cams(model, images, class_names, device, save_path=None, targets=None):
    """
    Visualize Grad-CAM for multiple images with ground truth

    Args:
        model: Faster R-CNN model
        images: List of image tensors
        class_names: List of class names
        device: Device
        save_path: Path to save visualization
        targets: List of ground truth targets (optional, for showing GT boxes)

    Returns:
        visualizations: List of visualization images
    """
    gradcam = FasterRCNNGradCAM(model)
    visualizations = []

    for idx, image in enumerate(images):
        image = image.to(device)

        # Generate CAM
        cam, prediction = gradcam.generate_cam(image)

        # Get corresponding target if provided
        target = targets[idx] if targets is not None and idx < len(targets) else None

        # Visualize
        vis_image = gradcam.visualize(image, cam, prediction, class_names, target=target)
        visualizations.append(vis_image)

    if save_path:
        # Save grid of visualizations
        import matplotlib.pyplot as plt

        n_images = len(visualizations)
        n_cols = min(3, n_images)
        n_rows = (n_images + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 6))
        if n_images == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for idx, (vis_image, ax) in enumerate(zip(visualizations, axes)):
            ax.imshow(cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB))
            ax.axis("off")
            ax.set_title(f"Image {idx + 1}", fontsize=12)

        # Hide unused subplots
        for idx in range(n_images, len(axes)):
            axes[idx].axis("off")

        # Add legend for box colors
        legend_text = "Colored Boxes: Predictions (>50% confidence) | Green Boxes: Ground Truth"
        plt.suptitle(legend_text, fontsize=14, fontweight="bold", y=0.98)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    return visualizations
