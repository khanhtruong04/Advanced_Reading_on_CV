#!/bin/bash
################################################################################
# Show Grad-CAM Visualizations
# This script displays Grad-CAM images generated during training
################################################################################

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default paths
DEFAULT_PROJECT="runs/detect"
DEFAULT_NAME="bone_fracture_yolo11"
GRADCAM_DIR=""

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
# Find Grad-CAM Directory
################################################################################

find_gradcam_dir() {
    local project_dir="$1"
    local name="$2"
    
    # Try to find gradcam directory
    local possible_dirs=(
        "$project_dir/$name/gradcam"
        "$project_dir/$name"
        "outputs/gradcam"
        "runs/detect/$name/gradcam"
    )
    
    for dir in "${possible_dirs[@]}"; do
        if [ -d "$dir" ]; then
            GRADCAM_DIR="$dir"
            return 0
        fi
    done
    
    # Try to find any gradcam directory in runs
    if [ -d "runs/detect" ]; then
        local latest_dir=$(find runs/detect -type d -name "*gradcam" -o -type d -name "bone_fracture_yolo*" | head -1)
        if [ -n "$latest_dir" ]; then
            if [ -d "$latest_dir/gradcam" ]; then
                GRADCAM_DIR="$latest_dir/gradcam"
            elif [ -d "$latest_dir" ]; then
                GRADCAM_DIR="$latest_dir"
            fi
        fi
    fi
    
    return 1
}

################################################################################
# List Grad-CAM Images
################################################################################

list_gradcam_images() {
    if [ -z "$GRADCAM_DIR" ] || [ ! -d "$GRADCAM_DIR" ]; then
        print_error "Grad-CAM directory not found"
        return 1
    fi
    
    print_header "Grad-CAM Images Found"
    
    local images=()
    while IFS= read -r -d '' file; do
        images+=("$file")
    done < <(find "$GRADCAM_DIR" -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \) -print0 | sort -z)
    
    if [ ${#images[@]} -eq 0 ]; then
        print_warning "No Grad-CAM images found in $GRADCAM_DIR"
        return 1
    fi
    
    echo "Directory: $GRADCAM_DIR"
    echo ""
    echo "Found ${#images[@]} image(s):"
    echo ""
    
    local idx=1
    for img in "${images[@]}"; do
        local filename=$(basename "$img")
        local size=$(du -h "$img" | cut -f1)
        echo "  [$idx] $filename ($size)"
        ((idx++))
    done
    
    echo ""
    return 0
}

################################################################################
# Display Images
################################################################################

display_images() {
    local viewer=""
    
    # Try to find image viewer
    if command -v eog &> /dev/null; then
        viewer="eog"
    elif command -v xdg-open &> /dev/null; then
        viewer="xdg-open"
    elif command -v open &> /dev/null; then
        viewer="open"
    elif command -v feh &> /dev/null; then
        viewer="feh"
    elif command -v display &> /dev/null; then
        viewer="display"
    else
        print_warning "No image viewer found. Images will be listed only."
        return 1
    fi
    
    print_info "Using image viewer: $viewer"
    echo ""
    
    local images=()
    while IFS= read -r -d '' file; do
        images+=("$file")
    done < <(find "$GRADCAM_DIR" -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \) -print0 | sort -z)
    
    if [ ${#images[@]} -eq 0 ]; then
        print_error "No images to display"
        return 1
    fi
    
    # Display all images
    for img in "${images[@]}"; do
        print_info "Opening: $(basename "$img")"
        if [ "$viewer" = "feh" ]; then
            $viewer "$img" &
        else
            $viewer "$img" 2>/dev/null &
        fi
        sleep 0.5
    done
    
    print_success "All images opened"
    return 0
}

################################################################################
# Copy Images to Output
################################################################################

copy_to_output() {
    local output_dir="outputs/gradcam_display"
    
    if [ -z "$GRADCAM_DIR" ] || [ ! -d "$GRADCAM_DIR" ]; then
        print_error "Grad-CAM directory not found"
        return 1
    fi
    
    mkdir -p "$output_dir"
    
    print_info "Copying Grad-CAM images to $output_dir..."
    
    local count=0
    while IFS= read -r file; do
        cp "$file" "$output_dir/"
        ((count++))
    done < <(find "$GRADCAM_DIR" -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \))
    
    print_success "Copied $count image(s) to $output_dir"
    echo "  Location: $output_dir"
    return 0
}

################################################################################
# Main Function
################################################################################

main() {
    print_header "Grad-CAM Image Viewer"
    
    local project="$DEFAULT_PROJECT"
    local name="$DEFAULT_NAME"
    local action="list"
    
    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --project)
                project="$2"
                shift 2
                ;;
            --name)
                name="$2"
                shift 2
                ;;
            --dir)
                GRADCAM_DIR="$2"
                shift 2
                ;;
            --open)
                action="open"
                shift
                ;;
            --copy)
                action="copy"
                shift
                ;;
            --list)
                action="list"
                shift
                ;;
            --help)
                echo "Usage: $0 [OPTIONS]"
                echo ""
                echo "Options:"
                echo "  --project DIR     Project directory (default: $DEFAULT_PROJECT)"
                echo "  --name NAME       Experiment name (default: $DEFAULT_NAME)"
                echo "  --dir DIR         Direct path to gradcam directory"
                echo "  --list            List images only (default)"
                echo "  --open            Open images with image viewer"
                echo "  --copy            Copy images to outputs/gradcam_display"
                echo "  --help            Show this help message"
                echo ""
                echo "Examples:"
                echo "  $0                                    # List images from default location"
                echo "  $0 --open                             # Open images with viewer"
                echo "  $0 --name bone_fracture_yolo114       # Use specific experiment"
                echo "  $0 --dir runs/detect/bone_fracture_yolo114/gradcam  # Use specific directory"
                exit 0
                ;;
            *)
                print_error "Unknown option: $1"
                echo "Use --help for usage information"
                exit 1
                ;;
        esac
    done
    
    # Find gradcam directory if not specified
    if [ -z "$GRADCAM_DIR" ]; then
        print_info "Searching for Grad-CAM directory..."
        if ! find_gradcam_dir "$project" "$name"; then
            print_error "Could not find Grad-CAM directory"
            echo ""
            echo "Please specify the directory using:"
            echo "  $0 --dir /path/to/gradcam"
            echo ""
            echo "Or specify project and name:"
            echo "  $0 --project $project --name $name"
            exit 1
        fi
    fi
    
    print_success "Found Grad-CAM directory: $GRADCAM_DIR"
    echo ""
    
    # Execute action
    case $action in
        list)
            list_gradcam_images
            ;;
        open)
            list_gradcam_images
            echo ""
            read -p "Open images? (y/n) " -n 1 -r
            echo ""
            if [[ $REPLY =~ ^[Yy]$ ]]; then
                display_images
            fi
            ;;
        copy)
            copy_to_output
            ;;
    esac
    
    echo ""
}

# Run main function
main "$@"

