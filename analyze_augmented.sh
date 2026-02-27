#!/bin/bash

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║      ANALYZE AUGMENTED DATASET                                ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# Check if augmented dataset exists
if [ ! -d "data_coco_augmented" ]; then
    echo "Augmented dataset not found!"
    echo ""
    echo "Please run pre-augmentation first:"
    echo "  bash preaugment_dataset.sh"
    echo ""
    exit 1
fi

echo "Analyzing datasets..."
echo "  Original: data_coco/"
echo "  Augmented: data_coco_augmented/"
echo ""

# Run analysis
uv run python3 scripts/analyze_augmented_dataset.py \
    --original-dir data_coco \
    --augmented-dir data_coco_augmented \
    --output-dir outputs/statistics_augmented

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                    ✅ COMPLETED!                             ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Check results:"
echo "  outputs/statistics_augmented/augmented_dataset_comparison.png"
echo "  outputs/statistics_augmented/detailed_eda_analysis.png"
echo "  outputs/statistics_augmented/augmented_dataset_report.json"
echo ""
echo "EDA Analysis includes:"
echo "  - Box plots for distributions"
echo "  - Violin plots for density"
echo "  - Statistical summaries"
echo "  - Class distribution comparisons"
echo "  - Image quality metrics"
echo ""
