#!/bin/bash
################################################################################
# Generate Grad-CAM Visualizations from Test Set
# This script generates Grad-CAM visualizations for test images
# with predictions and ground truth bounding boxes
################################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default configuration
MODEL_PATH=""
DATA_DIR="data_yolo_enhanced"
TEST_IMAGES_DIR=""
TEST_LABELS_DIR=""
OUTPUT_DIR="outputs/gradcam"
CONF_THRESHOLD=0.25
GRID_TYPE="both"  # Options: "2x2", "detailed", "both"
USE_UV=false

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
# Check Dependencies
################################################################################

check_dependencies() {
    print_header "Checking Dependencies"
    
    # Check if uv is installed (preferred for this project)
    if command -v uv &> /dev/null; then
        print_success "uv found (will use uv run)"
        USE_UV=true
        # With uv, we don't need to check ultralytics separately
    else
        print_warning "uv not found, trying direct Python"
        USE_UV=false
        
        # Check if Python is available
        if ! command -v python &> /dev/null && ! command -v python3 &> /dev/null; then
            print_error "Python not found"
            exit 1
        fi
        print_success "Python found"
        
        # Check if ultralytics is installed (only if not using uv)
        if ! python -c "import ultralytics" 2>/dev/null && ! python3 -c "import ultralytics" 2>/dev/null; then
            print_error "ultralytics not installed"
            print_info "Please install: pip install ultralytics"
            print_info "Or install uv and use: uv run python generate_gradcam.py"
            exit 1
        fi
        print_success "ultralytics installed"
    fi
    
    # Check if model file exists
    if [ -z "$MODEL_PATH" ]; then
        print_error "Model path not specified"
        print_info "Use --model to specify model path"
        exit 1
    fi
    
    if [ ! -f "$MODEL_PATH" ]; then
        print_error "Model file not found: $MODEL_PATH"
        exit 1
    fi
    print_success "Model file found: $MODEL_PATH"
    
    # Check data directory
    if [ ! -d "$DATA_DIR" ]; then
        print_error "Data directory not found: $DATA_DIR"
        exit 1
    fi
    print_success "Data directory found: $DATA_DIR"
    
    # Check data.yaml
    if [ ! -f "$DATA_DIR/data.yaml" ]; then
        print_error "data.yaml not found in $DATA_DIR"
        exit 1
    fi
    print_success "data.yaml found"
    
    # Auto-detect test directories if not specified
    if [ -z "$TEST_IMAGES_DIR" ]; then
        TEST_IMAGES_DIR="$DATA_DIR/images/test"
    fi
    
    if [ -z "$TEST_LABELS_DIR" ]; then
        TEST_LABELS_DIR="$DATA_DIR/labels/test"
    fi
    
    # Check test images directory
    if [ ! -d "$TEST_IMAGES_DIR" ]; then
        print_error "Test images directory not found: $TEST_IMAGES_DIR"
        exit 1
    fi
    
    TEST_COUNT=$(find "$TEST_IMAGES_DIR" -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l)
    if [ "$TEST_COUNT" -eq 0 ]; then
        print_error "No test images found in $TEST_IMAGES_DIR"
        exit 1
    fi
    print_success "Test images found: $TEST_COUNT images"
    
    # Check test labels directory
    if [ ! -d "$TEST_LABELS_DIR" ]; then
        print_warning "Test labels directory not found: $TEST_LABELS_DIR"
        print_warning "Ground truth boxes will not be displayed"
    else
        print_success "Test labels directory found"
    fi
    
    echo ""
}

################################################################################
# Generate Grad-CAM
################################################################################

generate_gradcam() {
    print_header "Generating Grad-CAM Visualizations"
    
    print_info "Configuration:"
    print_info "  Model: $MODEL_PATH"
    print_info "  Test images: $TEST_IMAGES_DIR"
    print_info "  Test labels: $TEST_LABELS_DIR"
    print_info "  Output directory: $OUTPUT_DIR"
    print_info "  Confidence threshold: $CONF_THRESHOLD"
    print_info "  Grid type: $GRID_TYPE"
    echo ""
    
    # Create output directory
    mkdir -p "$OUTPUT_DIR"
    
    # Build command arguments
    cmd_args=(
        "--model" "$MODEL_PATH"
        "--data-dir" "$DATA_DIR"
        "--output" "$OUTPUT_DIR"
        "--conf" "$CONF_THRESHOLD"
        "--grid-type" "$GRID_TYPE"
    )
    
    if [ -n "$TEST_IMAGES_DIR" ]; then
        cmd_args+=("--test-images" "$TEST_IMAGES_DIR")
    fi
    
    if [ -n "$TEST_LABELS_DIR" ]; then
        cmd_args+=("--test-labels" "$TEST_LABELS_DIR")
    fi
    
    # Run Python script
    # Prefer uv run (as used in other scripts)
    if command -v uv &> /dev/null; then
        print_info "Running with uv run..."
        uv run python generate_gradcam.py "${cmd_args[@]}"
    elif [ "$USE_UV" = "true" ]; then
        print_info "Running with uv run..."
        uv run python generate_gradcam.py "${cmd_args[@]}"
    elif command -v python3 &> /dev/null; then
        print_info "Running with python3..."
        python3 generate_gradcam.py "${cmd_args[@]}"
    else
        print_info "Running with python..."
        python generate_gradcam.py "${cmd_args[@]}"
    fi
    
    if [ $? -eq 0 ]; then
        print_success "Grad-CAM visualizations generated successfully"
    else
        print_error "Failed to generate Grad-CAM visualizations"
        exit 1
    fi
    
    echo ""
}

################################################################################
# Summary
################################################################################

print_summary() {
    print_header "Grad-CAM Generation Completed!"
    
    echo "Generated files:"
    if [ "$GRID_TYPE" == "detailed" ] || [ "$GRID_TYPE" == "both" ]; then
        echo "  - $OUTPUT_DIR/gradcam_test_detailed_2x2.png"
    fi
    if [ "$GRID_TYPE" == "2x2" ] || [ "$GRID_TYPE" == "both" ]; then
        echo "  - $OUTPUT_DIR/gradcam_test_2x2.png"
    fi
    echo ""
    
    echo "Visualization details:"
    echo "  - Grid: 2x2 (4 test images)"
    echo "  - Red dashed boxes: Predictions with class name + confidence"
    echo "  - Green solid boxes: Ground truth with class name"
    echo "  - Colored overlay: Grad-CAM heatmap showing model attention"
    echo ""
    
    echo "To view images:"
    echo "  ./show_gradcam.sh --dir $OUTPUT_DIR --open"
    echo ""
}

################################################################################
# Main Function
################################################################################

main() {
    print_header "Grad-CAM Visualization Generator"
    
    echo "This script will:"
    echo "  1. Load trained YOLO model"
    echo "  2. Generate Grad-CAM visualizations from test set"
    echo "  3. Create 2x2 grid with predictions and ground truth"
    echo ""
    
    # Check dependencies
    check_dependencies
    
    # Generate Grad-CAM
    generate_gradcam
    
    # Print summary
    print_summary
}

################################################################################
# Parse Arguments
################################################################################

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_PATH="$2"
            shift 2
            ;;
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --test-images)
            TEST_IMAGES_DIR="$2"
            shift 2
            ;;
        --test-labels)
            TEST_LABELS_DIR="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --conf)
            CONF_THRESHOLD="$2"
            shift 2
            ;;
        --grid-type)
            GRID_TYPE="$2"
            if [[ ! "$GRID_TYPE" =~ ^(2x2|detailed|both)$ ]]; then
                print_error "Invalid grid type: $GRID_TYPE (must be '2x2', 'detailed', or 'both')"
                exit 1
            fi
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Generate Grad-CAM visualizations from test set"
            echo ""
            echo "Required:"
            echo "  --model PATH        Path to trained YOLO model (.pt file)"
            echo ""
            echo "Optional:"
            echo "  --data-dir DIR      Data directory (default: data_yolo_enhanced)"
            echo "  --test-images DIR   Test images directory (default: data_yolo_enhanced/images/test)"
            echo "  --test-labels DIR   Test labels directory (default: data_yolo_enhanced/labels/test)"
            echo "  --output DIR        Output directory (default: outputs/gradcam)"
            echo "  --conf FLOAT        Confidence threshold (default: 0.25)"
            echo "  --grid-type TYPE    Grid type: '2x2', 'detailed', or 'both' (default: both)"
            echo "  --help              Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Basic usage"
            echo "  $0 --model runs/detect/bone_fracture_yolo11/weights/best.pt"
            echo ""
            echo "  # With custom paths"
            echo "  $0 --model best.pt --data-dir data_yolo_enhanced --output my_gradcam"
            echo ""
            echo "  # Detailed grid (3 views per image)"
            echo "  $0 --model best.pt --grid-type detailed"
            echo ""
            echo "  # Higher confidence threshold"
            echo "  $0 --model best.pt --conf 0.5"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Run main function
main

