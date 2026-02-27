#!/bin/bash
################################################################################
# Bone Fracture Detection - Training Pipeline
# This script trains YOLOv11 model on existing YOLO dataset:
# 1. Check if data_yolo_enhanced dataset exists
# 2. Train YOLOv11 model on the existing data
# 3. Generate training metrics, plots, and evaluations
################################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
DATA_DIR="data_yolo_enhanced"
MODEL="yolo11n.pt"
EPOCHS=50
BATCH=16
DEVICE="0"  # Change to "cpu" for GPU, "cpu" for CPU
PROJECT="runs/detect"
NAME="bone_fracture_yolo11"

################################################################################
# Helper Functions
################################################################################

print_header() {
    echo -e "${BLUE}"
    echo "========================================================================"
    echo "$1"
    echo "========================================================================"
    echo -e "${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

################################################################################
# Step 1: Check Dependencies
################################################################################

check_dependencies() {
    print_header "Step 1: Checking Dependencies and Dataset"
    
    # Check if uv is installed
    if ! command -v uv &> /dev/null; then
        print_error "uv is not installed. Please install it first."
        exit 1
    fi
    print_success "uv is installed"
    
    # Check if train_yolo.py exists
    if [ ! -f "train_yolo.py" ]; then
        print_error "train_yolo.py not found"
        exit 1
    fi
    print_success "train_yolo.py found"
    
    # Check if data directory exists
    if [ ! -d "$DATA_DIR" ]; then
        print_error "Data directory $DATA_DIR not found"
        print_info "Please ensure the YOLO dataset exists in $DATA_DIR"
        exit 1
    fi
    print_success "Data directory $DATA_DIR found"
    
    # Check if data.yaml exists
    if [ ! -f "$DATA_DIR/data.yaml" ]; then
        print_error "data.yaml not found in $DATA_DIR"
        exit 1
    fi
    print_success "data.yaml found"
    
    # Check if images directories exist
    if [ ! -d "$DATA_DIR/images/train" ]; then
        print_warning "Training images directory not found: $DATA_DIR/images/train"
    else
        TRAIN_COUNT=$(find "$DATA_DIR/images/train" -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)
        print_success "Training images found: $TRAIN_COUNT images"
    fi
    
    if [ ! -d "$DATA_DIR/images/valid" ]; then
        print_warning "Validation images directory not found: $DATA_DIR/images/valid"
    else
        VAL_COUNT=$(find "$DATA_DIR/images/valid" -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)
        print_success "Validation images found: $VAL_COUNT images"
    fi
    
    if [ ! -d "$DATA_DIR/images/test" ]; then
        print_warning "Test images directory not found: $DATA_DIR/images/test"
    else
        TEST_COUNT=$(find "$DATA_DIR/images/test" -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)
        print_success "Test images found: $TEST_COUNT images"
    fi
    
    # Check if labels directories exist
    if [ ! -d "$DATA_DIR/labels/train" ]; then
        print_warning "Training labels directory not found: $DATA_DIR/labels/train"
    else
        print_success "Training labels directory found"
    fi
    
    if [ ! -d "$DATA_DIR/labels/valid" ]; then
        print_warning "Validation labels directory not found: $DATA_DIR/labels/valid"
    else
        print_success "Validation labels directory found"
    fi
    
    if [ ! -d "$DATA_DIR/labels/test" ]; then
        print_warning "Test labels directory not found: $DATA_DIR/labels/test"
    else
        print_success "Test labels directory found"
    fi
    
    echo ""
}

################################################################################
# Step 2: Train YOLO Model
################################################################################

train_model() {
    print_header "Step 2: Training YOLOv11 Model"
    
    print_info "Configuration:"
    print_info "  Model: $MODEL"
    print_info "  Epochs: $EPOCHS"
    print_info "  Batch size: $BATCH"
    print_info "  Device: $DEVICE"
    print_info "  Data: $DATA_DIR/data.yaml"
    print_info "  Project: $PROJECT"
    print_info "  Name: $NAME"
    echo ""
    
    # Check if data.yaml exists
    if [ ! -f "$DATA_DIR/data.yaml" ]; then
        print_error "data.yaml not found in $DATA_DIR"
        exit 1
    fi
    
    # Run training
    print_info "Starting training... (this may take a while)"
    if [ "$DEVICE" = "cpu" ]; then
        print_warning "Training on CPU will be slow. Consider using GPU if available."
    else
        print_info "Using GPU device: $DEVICE"
    fi
    echo ""
    
    uv run python train_yolo.py \
        --data "$DATA_DIR/data.yaml" \
        --model "$MODEL" \
        --epochs "$EPOCHS" \
        --batch "$BATCH" \
        --device "$DEVICE" \
        --project "$PROJECT" \
        --name "$NAME"
    
    if [ $? -eq 0 ]; then
        print_success "Training completed successfully"
    else
        print_error "Training failed"
        exit 1
    fi
    
    echo ""
}

################################################################################
# Step 3: Summary
################################################################################

print_summary() {
    print_header "Training Pipeline Completed Successfully!"
    
    echo "Dataset:"
    echo "  Location: $DATA_DIR"
    echo "  Format: YOLO"
    echo ""
    
    echo "Model:"
    echo "  Architecture: $MODEL"
    echo "  Training epochs: $EPOCHS"
    echo "  Batch size: $BATCH"
    echo "  Device: $DEVICE"
    echo ""
    
    echo "Outputs:"
    echo "  Best weights: $PROJECT/$NAME/weights/best.pt"
    echo "  Last weights: $PROJECT/$NAME/weights/last.pt"
    echo "  Training plots: $PROJECT/$NAME/training_plots/"
    echo "  Metrics: $PROJECT/$NAME/train_metrics.json, val_metrics.json, test_metrics.json"
    echo "  Metrics comparison: $PROJECT/$NAME/metrics_comparison/"
    echo "  Grad-CAM: $PROJECT/$NAME/gradcam/"
    echo ""
    
    echo "Next steps:"
    echo "  1. View training metrics and plots:"
    echo "     Check $PROJECT/$NAME/training_plots/ for training curves"
    echo "     Check $PROJECT/$NAME/metrics_comparison/ for train/val/test comparison"
    echo ""
    echo "  2. Evaluate model:"
    echo "     uv run yolo val model=$PROJECT/$NAME/weights/best.pt data=$DATA_DIR/data.yaml"
    echo ""
    echo "  3. Run inference:"
    echo "     uv run yolo predict model=$PROJECT/$NAME/weights/best.pt source=path/to/image.jpg"
    echo ""
    echo "  4. View all results:"
    echo "     ls -la $PROJECT/$NAME/"
    echo ""
}

################################################################################
# Main Pipeline
################################################################################

main() {
    print_header "Bone Fracture Detection - Training Pipeline"
    echo "This script will:"
    echo "  1. Check dataset in $DATA_DIR"
    echo "  2. Train YOLOv11 model on existing dataset"
    echo "  3. Generate training metrics, plots, and evaluations"
    echo "  4. Save trained weights and results"
    echo ""
    
    # Ask for confirmation
    read -p "Continue? (y/n) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        print_warning "Pipeline cancelled"
        exit 0
    fi
    
    # Run pipeline steps
    check_dependencies
    train_model
    print_summary
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch)
            BATCH="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "This script trains YOLOv11 model on existing dataset in $DATA_DIR"
            echo ""
            echo "Options:"
            echo "  --epochs N        Number of training epochs (default: 50)"
            echo "  --batch N         Batch size (default: 16)"
            echo "  --device DEVICE   Device (cpu or 0 for GPU, default: 0)"
            echo "  --model MODEL     Model name (default: yolo11n.pt)"
            echo "  --help            Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0                                    # Use default settings"
            echo "  $0 --epochs 100 --batch 32            # Custom epochs and batch"
            echo "  $0 --device cpu                      # Force CPU training"
            echo "  $0 --model yolo11s.pt                 # Use different model"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Run main pipeline
main
