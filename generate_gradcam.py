#!/usr/bin/env python3
"""
Generate Grad-CAM Visualizations from Test Set
Standalone script to generate Grad-CAM visualizations without training
"""

import argparse
import yaml
from pathlib import Path
import sys

# Add utils to path
sys.path.append(str(Path(__file__).parent))

from utils.gradcam_yolo import visualize_gradcam_grid_2x2, visualize_gradcam_detailed_2x2


def main():
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM visualizations from test set"
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained YOLO model (.pt file)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data_yolo_enhanced',
        help='Data directory (default: data_yolo_enhanced)'
    )
    parser.add_argument(
        '--test-images',
        type=str,
        default=None,
        help='Test images directory (default: {data_dir}/images/test)'
    )
    parser.add_argument(
        '--test-labels',
        type=str,
        default=None,
        help='Test labels directory (default: {data_dir}/labels/test)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='outputs/gradcam',
        help='Output directory (default: outputs/gradcam)'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold (default: 0.25)'
    )
    parser.add_argument(
        '--grid-type',
        type=str,
        choices=['2x2', 'detailed', 'both'],
        default='both',
        help='Grid type: 2x2 (simple), detailed (3 views per image), or both (default: both)'
    )
    
    args = parser.parse_args()
    
    # Validate model path
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)
    
    # Load class names from data.yaml
    data_dir = Path(args.data_dir)
    data_yaml = data_dir / 'data.yaml'
    
    if not data_yaml.exists():
        print(f"Error: data.yaml not found: {data_yaml}")
        sys.exit(1)
    
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    class_names = data_config['names']
    print(f"Classes: {class_names}")
    
    # Determine test directories
    if args.test_images:
        test_images_dir = Path(args.test_images)
    else:
        test_images_dir = data_dir / 'images' / 'test'
    
    if args.test_labels:
        test_labels_dir = Path(args.test_labels)
    else:
        test_labels_dir = data_dir / 'labels' / 'test'
    
    # Validate directories
    if not test_images_dir.exists():
        print(f"Error: Test images directory not found: {test_images_dir}")
        sys.exit(1)
    
    if not test_labels_dir.exists():
        print(f"Warning: Test labels directory not found: {test_labels_dir}")
        print("Ground truth boxes will not be displayed")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("Generating Grad-CAM Visualizations")
    print("="*70)
    print(f"Model: {model_path}")
    print(f"Test images: {test_images_dir}")
    print(f"Test labels: {test_labels_dir}")
    print(f"Output: {output_dir}")
    print(f"Confidence threshold: {args.conf}")
    print(f"Grid type: {args.grid_type}")
    print("="*70)
    print()
    
    # Generate visualizations
    try:
        if args.grid_type in ['detailed', 'both']:
            print("[1/2] Generating detailed 2x2 grid (original, heatmap, overlay)...")
            visualize_gradcam_detailed_2x2(
                model_path=str(model_path),
                test_images_dir=str(test_images_dir),
                test_labels_dir=str(test_labels_dir),
                class_names=class_names,
                output_dir=str(output_dir),
                conf_threshold=args.conf
            )
            print("✓ Detailed grid saved")
            print()
        
        if args.grid_type in ['2x2', 'both']:
            if args.grid_type == 'both':
                print("[2/2] Generating simple 2x2 grid...")
            else:
                print("[1/1] Generating 2x2 grid...")
            
            visualize_gradcam_grid_2x2(
                model_path=str(model_path),
                test_images_dir=str(test_images_dir),
                test_labels_dir=str(test_labels_dir),
                class_names=class_names,
                output_dir=str(output_dir),
                conf_threshold=args.conf
            )
            print("✓ Simple grid saved")
            print()
        
        print("="*70)
        print("Grad-CAM Generation Completed!")
        print("="*70)
        print(f"\nOutput files:")
        if args.grid_type in ['detailed', 'both']:
            print(f"  - {output_dir}/gradcam_test_detailed_2x2.png")
        if args.grid_type in ['2x2', 'both']:
            print(f"  - {output_dir}/gradcam_test_2x2.png")
        print(f"\nTo view images:")
        print(f"  ./show_gradcam.sh --dir {output_dir} --open")
        print()
        
    except Exception as e:
        print(f"Error generating Grad-CAM: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

