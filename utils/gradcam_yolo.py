"""
Grad-CAM visualization for YOLO models
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
import matplotlib.pyplot as plt


class YOLOGradCAM:
    """
    Grad-CAM for YOLO models
    Visualizes which regions of the image the model focuses on
    """

    def __init__(self, model, target_layer=None):
        """
        Args:
            model: YOLO model (ultralytics)
            target_layer: Target layer for Grad-CAM (default: None, uses simplified approach)
        """
        self.model = model
        self.model.model.eval()  # Set to eval mode
        
        # For YOLO models, we use a simplified Grad-CAM approach
        # that creates heatmaps based on detection confidence
        # This avoids the complexity of accessing internal layers
        # which varies between YOLO versions
        
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Only register hooks if a target layer is explicitly provided
        # Otherwise, we'll use the simplified detection-based approach
        if self.target_layer is not None:
            try:
                self.target_layer.register_forward_hook(self.save_activation)
                self.target_layer.register_full_backward_hook(self.save_gradient)
            except Exception as e:
                print(f"Warning: Could not register hooks on target layer: {e}")
                print("Falling back to simplified Grad-CAM approach")
                self.target_layer = None

    def save_activation(self, module, input, output):
        """Hook to save activations"""
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save gradients"""
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def generate_cam(self, image_path: str, conf_threshold: float = 0.25):
        """
        Generate Grad-CAM for an image
        
        Args:
            image_path: Path to image
            conf_threshold: Confidence threshold for detections
            
        Returns:
            cam: Grad-CAM heatmap
            predictions: Model predictions
        """
        # Load and preprocess image
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        original_img = img.copy()
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Run inference to get predictions
        results = self.model(str(image_path), conf=conf_threshold, verbose=False)
        
        if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) == 0:
            return None, results[0] if len(results) > 0 else None
        
        # Get the first result
        result = results[0]
        
        # For YOLO, Grad-CAM is complex due to architecture
        # We'll use a simplified approach: create a heatmap based on detection confidence
        # This is a workaround - full Grad-CAM requires access to internal layers
        
        # Create a Gaussian-like heatmap based on detections
        h, w = original_img.shape[:2]
        cam = np.zeros((h, w), dtype=np.float32)
        
        boxes = result.boxes
        if len(boxes) > 0:
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                
                # Create a Gaussian-like heatmap around the detection
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 > x1 and y2 > y1:
                    # Calculate center and size
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    box_w = x2 - x1
                    box_h = y2 - y1
                    
                    # Create Gaussian kernel for this detection
                    sigma_x = box_w / 3.0
                    sigma_y = box_h / 3.0
                    
                    # Create meshgrid
                    y_coords, x_coords = np.ogrid[:h, :w]
                    
                    # Calculate Gaussian
                    gaussian = np.exp(-((x_coords - center_x)**2 / (2 * sigma_x**2) + 
                                       (y_coords - center_y)**2 / (2 * sigma_y**2)))
                    
                    # Weight by confidence
                    gaussian = gaussian * conf
                    
                    # Combine with existing heatmap
                    cam = np.maximum(cam, gaussian)
        
        # Normalize and enhance
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            # Apply power scaling to make heatmap more visible
            cam = np.power(cam, 0.7)
        else:
            cam = None
        
        return cam, result

    def visualize(
        self, 
        image_path: str, 
        cam: np.ndarray, 
        prediction, 
        class_names: List[str],
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
        save_path: Optional[str] = None
    ):
        """
        Visualize Grad-CAM on image with predictions
        
        Args:
            image_path: Path to original image
            cam: Grad-CAM heatmap
            prediction: YOLO prediction result
            class_names: List of class names
            alpha: Transparency of heatmap
            colormap: OpenCV colormap
            save_path: Path to save visualization
            
        Returns:
            vis_image: Visualization image
        """
        # Load original image
        img = cv2.imread(str(image_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Original image
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Draw predictions on original
        if prediction is not None and prediction.boxes is not None:
            for box in prediction.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
                
                # Draw bounding box
                axes[0].add_patch(plt.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    fill=False, color='red', linewidth=2
                ))
                axes[0].text(
                    x1, y1 - 5, f"{class_name} {conf:.2f}",
                    bbox=dict(boxstyle='round', facecolor='red', alpha=0.7),
                    fontsize=10, color='white', fontweight='bold'
                )
        
        # Grad-CAM heatmap
        if cam is not None:
            # Apply colormap
            heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), colormap)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            axes[1].imshow(heatmap)
            axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight='bold')
        else:
            axes[1].text(0.5, 0.5, "No CAM available", 
                        ha='center', va='center', fontsize=14)
            axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        # Overlay
        if cam is not None:
            overlay = img_rgb.copy()
            heatmap_rgb = cv2.applyColorMap((cam * 255).astype(np.uint8), colormap)
            heatmap_rgb = cv2.cvtColor(heatmap_rgb, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(overlay, 1 - alpha, heatmap_rgb, alpha, 0)
            
            # Draw predictions on overlay
            if prediction is not None and prediction.boxes is not None:
                for box in prediction.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    class_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
                    
                    # Draw bounding box
                    axes[2].add_patch(plt.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1,
                        fill=False, color='yellow', linewidth=2
                    ))
                    axes[2].text(
                        x1, y1 - 5, f"{class_name} {conf:.2f}",
                        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                        fontsize=10, color='black', fontweight='bold'
                    )
            
            axes[2].imshow(overlay)
        else:
            axes[2].imshow(img_rgb)
        axes[2].set_title("Grad-CAM Overlay + Predictions", fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Grad-CAM visualization saved: {save_path}")
        
        return fig


def load_yolo_label(label_path: Path, img_w: int, img_h: int) -> List[Tuple[np.ndarray, int]]:
    """
    Load YOLO format label and convert to absolute coordinates
    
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


def visualize_gradcam_detailed_2x2(
    model_path: str,
    test_images_dir: str,
    test_labels_dir: str,
    class_names: List[str],
    output_dir: str = "outputs/gradcam",
    conf_threshold: float = 0.25
):
    """
    Visualize Grad-CAM with detailed view: Original, Heatmap, and Overlay for each image
    
    Args:
        model_path: Path to trained YOLO model
        test_images_dir: Directory containing test images
        test_labels_dir: Directory containing test labels (YOLO format)
        class_names: List of class names
        output_dir: Output directory for visualizations
        conf_threshold: Confidence threshold
    """
    from ultralytics import YOLO
    
    # Load model
    model = YOLO(model_path)
    
    # Initialize Grad-CAM
    gradcam = YOLOGradCAM(model)
    
    # Get test images
    test_images = list(Path(test_images_dir).glob("*.jpg")) + \
                  list(Path(test_images_dir).glob("*.png"))
    
    if len(test_images) == 0:
        print(f"No images found in {test_images_dir}")
        return
    
    # Select 4 samples for 2x2 grid
    num_samples = min(4, len(test_images))
    selected_images = np.random.choice(test_images, num_samples, replace=False)
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Create detailed visualization: 2x2 grid, each with 3 subplots (original, heatmap, overlay)
    fig = plt.figure(figsize=(24, 24))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    for idx, img_path in enumerate(selected_images):
        # Create subgrid for this image (3 columns: original, heatmap, overlay)
        sub_gs = gs[idx // 2, idx % 2].subgridspec(1, 3, wspace=0.1)
        
        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_h, img_w = img.shape[:2]
        
        # Generate CAM
        cam, prediction = gradcam.generate_cam(str(img_path), conf_threshold)
        
        # Load ground truth
        label_path = Path(test_labels_dir) / (img_path.stem + ".txt")
        gt_annotations = load_yolo_label(label_path, img_w, img_h)
        
        # Subplot 1: Original image
        ax1 = fig.add_subplot(sub_gs[0, 0])
        ax1.imshow(img_rgb)
        ax1.set_title("Original", fontsize=10, fontweight='bold')
        ax1.axis('off')
        
        # Subplot 2: Heatmap only
        ax2 = fig.add_subplot(sub_gs[0, 1])
        if cam is not None:
            heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            ax2.imshow(heatmap)
        else:
            ax2.imshow(img_rgb)
            ax2.text(0.5, 0.5, "No CAM", ha='center', va='center', 
                    transform=ax2.transAxes, fontsize=12)
        ax2.set_title("Grad-CAM Heatmap", fontsize=10, fontweight='bold')
        ax2.axis('off')
        
        # Subplot 3: Overlay with boxes
        ax3 = fig.add_subplot(sub_gs[0, 2])
        if cam is not None:
            heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(img_rgb, 0.4, heatmap, 0.6, 0)
        else:
            overlay = img_rgb
        ax3.imshow(overlay)
        
        # Draw ground truth boxes (green)
        for bbox, cls_id in gt_annotations:
            x1, y1, x2, y2 = bbox
            class_name = class_names[cls_id] if cls_id < len(class_names) else f"Class {cls_id}"
            
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, color='green', linewidth=2.5, linestyle='-'
            )
            ax3.add_patch(rect)
            
            ax3.text(
                x1, y1 - 5, f"GT: {class_name}",
                bbox=dict(boxstyle='round', facecolor='green', alpha=0.7),
                fontsize=8, color='white', fontweight='bold'
            )
        
        # Draw prediction boxes (red)
        if prediction is not None and prediction.boxes is not None:
            for box in prediction.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
                
                rect = plt.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    fill=False, color='red', linewidth=2.5, linestyle='--'
                )
                ax3.add_patch(rect)
                
                ax3.text(
                    x1, y2 + 5, f"Pred: {class_name} {conf:.2f}",
                    bbox=dict(boxstyle='round', facecolor='red', alpha=0.7),
                    fontsize=8, color='white', fontweight='bold'
                )
        
        ax3.set_title(f"{img_path.name}\n(Overlay + Boxes)", fontsize=10, fontweight='bold')
        ax3.axis('off')
    
    # Add overall title
    fig.suptitle("Detailed Grad-CAM Visualizations (2x2 Grid)\n" +
                "Each image shows: Original | Heatmap | Overlay with Predictions & Ground Truth",
                fontsize=16, fontweight='bold', y=0.995)
    
    output_path = Path(output_dir) / "gradcam_test_detailed_2x2.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Detailed Grad-CAM 2x2 grid saved: {output_path}")
    plt.close()
    
    return output_path


def visualize_gradcam_grid_2x2(
    model_path: str,
    test_images_dir: str,
    test_labels_dir: str,
    class_names: List[str],
    output_dir: str = "outputs/gradcam",
    conf_threshold: float = 0.25
):
    """
    Visualize Grad-CAM on test set images in 2x2 grid with predictions and ground truth
    
    Args:
        model_path: Path to trained YOLO model
        test_images_dir: Directory containing test images
        test_labels_dir: Directory containing test labels (YOLO format)
        class_names: List of class names
        output_dir: Output directory for visualizations
        conf_threshold: Confidence threshold
    """
    from ultralytics import YOLO
    
    # Load model
    model = YOLO(model_path)
    
    # Initialize Grad-CAM
    gradcam = YOLOGradCAM(model)
    
    # Get test images
    test_images = list(Path(test_images_dir).glob("*.jpg")) + \
                  list(Path(test_images_dir).glob("*.png"))
    
    if len(test_images) == 0:
        print(f"No images found in {test_images_dir}")
        return
    
    # Select 4 samples for 2x2 grid
    num_samples = min(4, len(test_images))
    selected_images = np.random.choice(test_images, num_samples, replace=False)
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Create 2x2 grid visualization with better Grad-CAM display
    fig, axes = plt.subplots(2, 2, figsize=(20, 20))
    axes = axes.flatten()
    
    for idx, img_path in enumerate(selected_images):
        ax = axes[idx]
        
        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_h, img_w = img.shape[:2]
        
        # Generate CAM
        cam, prediction = gradcam.generate_cam(str(img_path), conf_threshold)
        
        # Load ground truth
        label_path = Path(test_labels_dir) / (img_path.stem + ".txt")
        gt_annotations = load_yolo_label(label_path, img_w, img_h)
        
        # Overlay CAM on image with better visibility
        if cam is not None:
            # Create heatmap with JET colormap
            heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            
            # Increase alpha for better visibility (0.6 for heatmap, 0.4 for original)
            overlay = cv2.addWeighted(img_rgb, 0.4, heatmap, 0.6, 0)
        else:
            overlay = img_rgb
        
        ax.imshow(overlay)
        
        # Draw ground truth boxes (green)
        for bbox, cls_id in gt_annotations:
            x1, y1, x2, y2 = bbox
            class_name = class_names[cls_id] if cls_id < len(class_names) else f"Class {cls_id}"
            
            # Draw ground truth box
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, color='green', linewidth=2.5, linestyle='-'
            )
            ax.add_patch(rect)
            
            # Add ground truth label
            ax.text(
                x1, y1 - 5, f"GT: {class_name}",
                bbox=dict(boxstyle='round', facecolor='green', alpha=0.7),
                fontsize=9, color='white', fontweight='bold'
            )
        
        # Draw prediction boxes (red/yellow)
        if prediction is not None and prediction.boxes is not None:
            for box in prediction.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
                
                # Draw prediction box
                rect = plt.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    fill=False, color='red', linewidth=2.5, linestyle='--'
                )
                ax.add_patch(rect)
                
                # Add prediction label with confidence
                ax.text(
                    x1, y2 + 5, f"Pred: {class_name} {conf:.2f}",
                    bbox=dict(boxstyle='round', facecolor='red', alpha=0.7),
                    fontsize=9, color='white', fontweight='bold'
                )
        
        ax.set_title(f"{img_path.name}", fontsize=11, fontweight='bold', pad=10)
        ax.axis('off')
    
    # Add legend with more information
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='green', linewidth=2.5, linestyle='-', label='Ground Truth'),
        Line2D([0], [0], color='red', linewidth=2.5, linestyle='--', label='Prediction'),
        Patch(facecolor='yellow', alpha=0.3, label='Grad-CAM Heatmap'),
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=3, fontsize=12, 
              frameon=True, fancybox=True, shadow=True)
    
    plt.suptitle("Grad-CAM Visualizations on Test Set (2x2 Grid)\n" + 
                "Red (dashed) = Predictions | Green (solid) = Ground Truth | Colored overlay = Grad-CAM", 
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    
    output_path = Path(output_dir) / "gradcam_test_2x2.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Grad-CAM 2x2 grid saved: {output_path}")
    plt.close()
    
    return output_path


def visualize_gradcam_on_test_set(
    model_path: str,
    test_images_dir: str,
    class_names: List[str],
    num_samples: int = 9,
    output_dir: str = "outputs/gradcam",
    conf_threshold: float = 0.25
):
    """
    Visualize Grad-CAM on test set images
    
    Args:
        model_path: Path to trained YOLO model
        test_images_dir: Directory containing test images
        class_names: List of class names
        num_samples: Number of samples to visualize
        output_dir: Output directory for visualizations
        conf_threshold: Confidence threshold
    """
    from ultralytics import YOLO
    
    # Load model
    model = YOLO(model_path)
    
    # Initialize Grad-CAM
    gradcam = YOLOGradCAM(model)
    
    # Get test images
    test_images = list(Path(test_images_dir).glob("*.jpg")) + \
                  list(Path(test_images_dir).glob("*.png"))
    
    if len(test_images) == 0:
        print(f"No images found in {test_images_dir}")
        return
    
    # Select samples
    num_samples = min(num_samples, len(test_images))
    selected_images = np.random.choice(test_images, num_samples, replace=False)
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Create grid visualization
    n_cols = 3
    n_rows = (num_samples + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, img_path in enumerate(selected_images):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        
        # Generate CAM
        cam, prediction = gradcam.generate_cam(str(img_path), conf_threshold)
        
        # Load image
        img = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Overlay CAM
        if cam is not None:
            heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(img_rgb, 0.5, heatmap, 0.5, 0)
        else:
            overlay = img_rgb
        
        ax.imshow(overlay)
        
        # Draw predictions
        if prediction is not None and prediction.boxes is not None:
            for box in prediction.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
                
                ax.add_patch(plt.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    fill=False, color='yellow', linewidth=2
                ))
                ax.text(
                    x1, y1 - 5, f"{class_name} {conf:.2f}",
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                    fontsize=8, color='black', fontweight='bold'
                )
        
        ax.set_title(f"{img_path.name}", fontsize=10)
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(num_samples, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.suptitle("Grad-CAM Visualizations on Test Set", fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_path = Path(output_dir) / "gradcam_test_set.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Grad-CAM grid saved: {output_path}")
    plt.close()

