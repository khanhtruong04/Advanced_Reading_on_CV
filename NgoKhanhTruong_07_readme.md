# Bone Fracture Detection using YOLO v11 and Faster R-CNN

## Thông Tin Thành Viên và Phần Việc Tương Ứng

### Thành Viên Nhóm

| STT | Họ và Tên | MSSV | Phần Việc Đảm Nhiệm |
|-----|-----------|------|---------------------|
| 1 | Ngô Khánh Trượng | [22001650] | - Tìm dữ liệu<br>- Phân tích dữ liệu<br> -Training và fine-tuning model Swin Transformer<br> - Viết báo cáo |
| 2 | Bùi Hữu Phước | [22001630] | - Tăng cường dữ liệu<br> - Training và fine-tuning model YOLO v11, Grad-CAM visualization<br>- Viết báo cáo |
| 3 | Nguyễn Văn Ninh | [22001628] | - Tiền xử lý ảnh<br> - Data augmentation<br>- Training và fine-tuning model YOLO v8<br>- Viết báo cáo<br> |

## Hướng Dẫn Tải Dữ Liệu

### Dataset: Bone Fracture Detection

Dataset này chứa ảnh X-ray với annotations cho việc phát hiện gãy xương.

#### Cách Tải Dataset và Checpoints của model đã huấn luyện

#### Link Dataset

- **Data gốc (bắt buộc tải để sử dụng):** https://drive.google.com/drive/folders/1gMi014pUb4sA9OuzQsKgB3J5uVHvPNg5?usp=sharing

- **Data đã xử lý annotation và chưa augmentation:** https://drive.google.com/drive/folders/1cGoIvyFtvwf5vm_6i4knR0OeHq8eJn2s?usp=sharing

- **Data đã xử lý annotation và augmentation trước khi huấn luyện:** https://drive.google.com/drive/folders/1nk3bvF8QG_kP2fLSjkwIYI-lmATWSv5b?usp=sharing

- **Data đã xử lý annotation và augmentation cho model YOLO v11:** https://drive.google.com/drive/folders/1pFcwK8jHF7vBpvFrAKKkDjUoCK2Ca-HE?usp=sharing

#### Link Checkpoints

- **Link checkpoints các model đã huấn luyện:** https://drive.google.com/drive/folders/1NLWDHlZuzvU38X4W_UBVPXRrXkBVNzYg?usp=sharing

- Sau khi tải, checkpoints đặt tại:
  - YOLO v11: `project_bone_fracture_detection_swin_transformers/outputs/models/`
  - Faster R-CNN: `project_bone_fracture_detection_resnet/outputs/models` và `project_bone_fracture_detection_resnet/outputs/models_preaugmented`

## Cách Tổ Chức Thư Mục và Kịch Bản Thực Nghiệm

### Cấu Trúc Thư Mục Dự Án

```
project_bone_fracture_detection_swin_transformers/
├── data_bonefracture/          # Dataset gốc (YOLO format)
│   ├── train/
│   ├── valid/
│   └── test/
├── data_coco_enhanced/        # Dataset đã augmentation (COCO format)
│   ├── train/
│   ├── valid/
│   ├── test/
│   ├── train.json
│   ├── valid.json
│   └── test.json
├── data_yolo_enhanced/        # Dataset YOLO format với preprocessing
│   ├── images/
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   ├── labels/
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   └── data.yaml
├── utils/                     
├── scripts/                   
├── notebooks/                  # Jupyter notebooks
├── outputs/                    # Generated outputs
│   ├── statistics/             # Dataset statistics
│   ├── statistics_augmented/   # Augmented dataset analysis
│   ├── visualizations/        
│   ├── models/                # Trained models (YOLO v11)
│   ├── gradcam/               # Grad-CAM visualizations
│   ├── training_logs/         # Training logs and curves
│   └── evaluation/            # Evaluation results
├── runs/                      # YOLO training outputs
│   └── detect/
│       └── bone_fracture_yolo11*/
├── *.sh                       # Shell scripts cho các kịch bản
└── README.md                  
```

### Cài đặt thư viện

Sử dụng thư viện uv.

Khởi tạo môi trường ảo: uv venv .venv

Kích hoạt môi trường

Cài đặt các thư viện cần thiết: uv sync

### Kịch Bản Thực Nghiệm

#### Pre-Augmentation

```bash
# Tạo dataset đã augmentation trước
bash preaugment_dataset.sh
```

**Kịch bản này sẽ:**
- Load dataset gốc
- Áp dụng augmentation cho training set
- Lưu dataset đã augmentation vào `data_coco_augmented/`

#### Phân tích và trực quan dữ liệu

```bash
# Dữ liệu gốc
uv run scripts/01_data_preprocessing.py
```

```bash
# Dữ liệu pre-augmentation
uv run python3 scripts/analyze_augmented_dataset.py \
    --original-dir data_coco \
    --augmented-dir data_coco_augmented \
    --output-dir outputs/statistics_augmented
```

## Training và Evaluation với YOLO v11

### Tạo Dataset YOLO từ COCO Format

Chuyển đổi dataset từ COCO format sang YOLO format với preprocessing (CLAHE enhancement):

```bash
uv run python create_yolo_dataset.py \
    --input_dir data_coco_augmented \
    --output_dir data_yolo_enhanced \
    --preprocessing enhanced
```

**Tham số:**
- `--input_dir`: Thư mục dataset COCO
- `--output_dir`: Thư mục output YOLO
- `--preprocessing`: Loại preprocessing cho dữ liệu

**Kịch bản này sẽ:**
- Chuyển đổi annotations từ COCO sang YOLO format
- Áp dụng CLAHE enhancement cho ảnh
- Tạo cấu trúc thư mục YOLO (`images/`, `labels/`)
- Tạo file `data.yaml` cho training

### Training Model YOLO v11

Training model YOLO v11 với dataset đã tạo:

```bash
# Sử dụng script tự động
bash run_complete_pipeline.sh
```

Hoặc training thủ công:

```bash
uv run python train_yolo.py \
    --data data_yolo_enhanced/data.yaml \
    --model yolo11n.pt \
    --epochs 100 \
    --batch 16 \
    --device 0 \
    --project runs/detect \
    --name bone_fracture_yolo11
```

**Tham số:**
- `--data`: Đường dẫn đến `data.yaml`
- `--model`: Model YOLO
- `--epochs`: Số epochs
- `--batch`: Batch size
- `--device`: `0` cho GPU, `cpu` cho CPU

**Kết quả training:**
- Model weights: `runs/detect/bone_fracture_yolo11/weights/best.pt` và `last.pt`
- Training plots: `runs/detect/bone_fracture_yolo11/training_plots/`
- Metrics: `runs/detect/bone_fracture_yolo11/train_metrics.json`, `val_metrics.json`, `test_metrics.json`
- Metrics comparison: `runs/detect/bone_fracture_yolo11/metrics_comparison/`
- Models được copy vào: `outputs/models/`

### Tạo Grad-CAM Visualizations với YOLO v11

Tạo ảnh Grad-CAM từ tập test với predictions và ground truth:

```bash
# Sử dụng script tự động
bash generate_gradcam.sh \
    --model runs/detect/bone_fracture_yolo11/weights/best.pt \
    --data data_yolo_enhanced \
    --output outputs/gradcam
```

Hoặc chạy trực tiếp:

```bash
uv run python generate_gradcam.py \
    --model runs/detect/bone_fracture_yolo11/weights/best.pt \
    --data data_yolo_enhanced \
    --output outputs/gradcam \
    --conf 0.25
```

**Tham số:**
- `--model`: Đường dẫn đến model weights
- `--data`: Thư mục dataset YOLO
- `--output`: Thư mục lưu kết quả
- `--conf`: Confidence threshold
- `--grid`: Loại grid hiển thị

**Kết quả:**: Bao gồm ảnh grid 2x2 với Grad-CAM overlay, predicted boxes, confidence và ground truth boxes

## Training và Evaluation với YOLO v8
Để training và evaluation với model YOLO v8, thực hiện chạy file cv_main.ipynb.

**Lưu ý:** Cần sửa lại đường dẫn dữ liệu, output của quá trình huấn luyên mô hình và đánh giá mô hình phù hợp.

## Training và Evaluation với Swin Transformers
Để training và evaluation với model Swin Transformers, thực hiện chạy file transformer-swin.ipynb

**Lưu ý:** Cần sửa lại đường dẫn dữ liệu, output của quá trình huấn luyên mô hình và đánh giá mô hình phù hợp.

## Training và Evaluation với Faster R-CNN

### Training model Faster RCNN với backbone Resnet50 với Pre-Augmented Data

```bash
# Training với dataset đã augmentation
bash train_with_preaugmented.sh
```

**Kịch bản này sẽ:**
- Load dataset đã augmentation
- Training mô hình với data đã tăng cường
- Lưu model vào `outputs/models_preaugmented/`

### Training model Faster RCNN với backbone Resnet50/101 với tăng cường dữ liệu khi huấn luyện

Trong file `train_high_precision.sh`, điền backbone là resnet50 hoăc resnet101

```bash
# Training với dataset đã augmentation
bash train_high_precision.sh
```

**Kịch bản này sẽ:**
- Load dataset đã augmentation
- Training mô hình với data được tăng cường khi huấn luyện
- Lưu model vào `outputs/models`

### Evaluation model sau khi training với tập dữ liệu test

```bash
uv run scripts/03_evaluation_gradcam.py \
    --model-path <model_path> \
    --backbone <resnet50 hoặc resnet101> \
    --split test \
    --device <cpu hoặc cuda> \
    --num-gradcam-samples 9
```

Ví dụ với model sử dụng backbone Resnet50:

```bash
uv run scripts/03_evaluation_gradcam.py \
    --model-path outputs/models/best_model_resnet50.pth \
    --backbone resnet50 \
    --split test \
    --device cpu \
    --num-gradcam-samples 9
```

Ví dụ với model sử dụng backbone Resnet101:

```bash
uv run scripts/03_evaluation_gradcam.py \
    --model-path outputs/models/best_model_resnet101.pth \
    --backbone resnet101 \
    --split test \
    --device cpu \
    --num-gradcam-samples 9
```

Dữ liệu sau khi đánh giá được lưu tại `project_bone_fracture_detection_resnet/outputs/evaluation`, bao gồm: Ảnh gốc, ảnh dự đoán, ảnh đánh dấu vùng quan tâm với Grad-CAM
