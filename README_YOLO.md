# Bone Fracture Detection with YOLO - Complete Pipeline

## Quick Start

### Run Complete Pipeline
```bash
# Run with default settings (50 epochs, batch 8, CPU)
./run_complete_pipeline.sh

# Run with custom settings
./run_complete_pipeline.sh --epochs 100 --batch 16 --device 0

# Skip dataset creation (if already created)
./run_complete_pipeline.sh --skip-dataset --epochs 30
```

### Manual Steps

#### 1. Create YOLO Dataset
```bash
uv run python create_yolo_dataset.py \
  --input_dir data_coco_augmented \
  --output_dir data_yolo_enhanced \
  --preprocessing enhanced
```

#### 2. Train YOLO Model
```bash
uv run python train_yolo.py \
  --data data_yolo_enhanced/data.yaml \
  --model yolo11n.pt \
  --epochs 50 \
  --batch 8 \
  --device cpu
```

#### 3. Evaluate Model
```bash
uv run yolo val \
  model=runs/detect/bone_fracture_yolo11/weights/best.pt \
  data=data_yolo_enhanced/data.yaml
```

#### 4. Run Inference
```bash
uv run yolo predict \
  model=runs/detect/bone_fracture_yolo11/weights/best.pt \
  source=path/to/image.jpg \
  conf=0.25
```

## Pipeline Overview

### 1. Dataset Creation (`create_yolo_dataset.py`)
- **Input**: COCO format dataset (`data_coco_augmented`)
- **Preprocessing**: CLAHE enhancement (clip_limit=5.0, tile_grid=4x4)
- **Output**: YOLO format dataset (`data_yolo_enhanced`)
- **Features**:
  - Converts COCO bbox to YOLO format
  - Applies morphological preprocessing
  - Verifies dataset integrity
  - Creates `data.yaml` configuration

### 2. Model Training (`train_yolo.py`)
- **Model**: YOLOv11n (2.59M parameters)
- **Transfer Learning**: Pretrained on COCO
- **Optimizer**: AdamW
- **Augmentation**: HSV, flip, mosaic, etc.
- **Features**:
  - Early stopping (patience=20)
  - Checkpoint saving every 10 epochs
  - Training plots and metrics
  - Validation during training

### 3. Complete Pipeline (`run_complete_pipeline.sh`)
- Automated end-to-end execution
- Dependency checking
- Progress monitoring
- Error handling
- Summary report

## Configuration

### Dataset Settings
- **Preprocessing**: Enhanced (CLAHE only, no masking)
- **Format**: YOLO (normalized bbox)
- **Classes**: 6 bone fracture types
- **Splits**: train/valid/test

### Training Settings
- **Epochs**: 50 (configurable)
- **Batch size**: 8 (configurable)
- **Image size**: 640x640
- **Device**: CPU (change to "0" for GPU)
- **Learning rate**: 0.001
- **Weight decay**: 0.0005

## Output Structure

```
data_yolo_enhanced/
├── images/
│   ├── train/     # 3,606 enhanced images
│   ├── valid/     # 173 enhanced images
│   └── test/      # 83 enhanced images
├── labels/
│   ├── train/     # YOLO format labels
│   ├── valid/
│   └── test/
└── data.yaml      # Dataset configuration

runs/detect/bone_fracture_yolo11/
├── weights/
│   ├── best.pt    # Best model weights
│   └── last.pt    # Last epoch weights
├── results.png    # Training curves
├── confusion_matrix.png
├── F1_curve.png
├── PR_curve.png
└── labels.jpg     # Label distribution
```

## Performance Expectations

### Dataset Creation
- Time: ~1 minute for 3,862 images
- Disk space: ~500MB

### Training (CPU)
- Time per epoch: ~25-30 minutes
- Total time (50 epochs): ~20-25 hours
- Memory: ~2-4GB RAM

### Training (GPU)
- Time per epoch: ~2-5 minutes
- Total time (50 epochs): ~2-4 hours
- Memory: ~4-6GB VRAM

## Troubleshooting

### CUDA Not Available
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# If False, training will use CPU (slower)
# To use GPU, ensure CUDA is properly installed
```

### Out of Memory
```bash
# Reduce batch size
./run_complete_pipeline.sh --batch 4

# Or reduce image size (edit train_yolo.py)
# Change imgsz from 640 to 512 or 416
```

### Dataset Already Exists
```bash
# Skip dataset creation
./run_complete_pipeline.sh --skip-dataset
```

## Advanced Usage

### Resume Training
```bash
uv run python train_yolo.py \
  --data data_yolo_enhanced/data.yaml \
  --resume
```

### Train Different Model Sizes
```bash
# Nano (fastest, least accurate)
./run_complete_pipeline.sh --model yolo11n.pt

# Small (balanced)
./run_complete_pipeline.sh --model yolo11s.pt

# Medium (slower, more accurate)
./run_complete_pipeline.sh --model yolo11m.pt
```

### Export Model
```bash
# Export to ONNX
uv run yolo export \
  model=runs/detect/bone_fracture_yolo11/weights/best.pt \
  format=onnx

# Export to TensorRT
uv run yolo export \
  model=runs/detect/bone_fracture_yolo11/weights/best.pt \
  format=engine
```

## Files Created

- `create_yolo_dataset.py` - Dataset creation script
- `train_yolo.py` - Training script
- `run_complete_pipeline.sh` - Complete automation script
- `README_YOLO.md` - This file

## References

- [Ultralytics YOLOv11 Docs](https://docs.ultralytics.com/)
- [YOLO Training Guide](https://docs.ultralytics.com/modes/train/)
- [YOLO Configuration](https://docs.ultralytics.com/usage/cfg/)
