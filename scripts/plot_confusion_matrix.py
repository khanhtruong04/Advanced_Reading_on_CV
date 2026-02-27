"""
Script để hiển thị ma trận nhầm lẫn (confusion matrix) theo phần trăm
cho tập test sử dụng seaborn
"""

import os
import sys
import json
import argparse
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.dataset import BoneFractureDataset, collate_fn
from utils.model import create_faster_rcnn_model
from utils.augmentation import get_validation_transform
from utils.evaluation import evaluate_detection


def plot_confusion_matrix_seaborn(
    confusion_matrix,
    class_names,
    total_gt_counts=None,
    total_pred_counts=None,
    normalize_mode="row",
    save_path=None,
    figsize=(12, 10),
):
    """
    Vẽ confusion matrix sử dụng seaborn với phần trăm

    Args:
        confusion_matrix: numpy array của shape (num_classes, num_classes)
        class_names: Danh sách tên các class
        total_gt_counts: Tổng số ground truth thực sự cho mỗi class (để normalize theo hàng)
        total_pred_counts: Tổng số predictions cho mỗi class (để normalize theo cột)
        normalize_mode: 'row' (theo hàng - GT), 'column' (theo cột - Predicted), hoặc 'both'
        save_path: Đường dẫn để lưu hình
        figsize: Kích thước hình
    """
    # Chuyển đổi sang numpy array
    cm = np.array(confusion_matrix).astype(float)

    # Tính phần trăm
    if normalize_mode == "row":
        # Normalize theo hàng (GT): Mỗi hàng tổng = 100%
        if total_gt_counts is not None:
            # Sử dụng tổng số GT thực sự để tính phần trăm chính xác
            total_gt = np.array(total_gt_counts).astype(float)
            total_gt = total_gt.reshape(-1, 1)  # Reshape để broadcast
            total_gt[total_gt == 0] = 1  # Tránh chia cho 0
            cm_percent = (cm / total_gt) * 100
            print("\n  Normalize theo HÀNG (GT): Sử dụng tổng số GT thực sự")
        else:
            # Fallback: tính theo số GT đã được match
            row_sums = cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1  # Tránh chia cho 0
            cm_percent = (cm / row_sums) * 100
            print("\n  Normalize theo HÀNG: Sử dụng số GT đã match (có thể không chính xác)")
        title_suffix = " - Normalize theo HÀNG (GT) - Tổng mỗi hàng = 100%"
    elif normalize_mode == "column":
        # Normalize theo cột (Predicted): Mỗi cột tổng = 100%
        if total_pred_counts is not None:
            # Sử dụng tổng số predictions thực sự
            total_pred = np.array(total_pred_counts).astype(float)
            total_pred = total_pred.reshape(1, -1)  # Reshape để broadcast
            total_pred[total_pred == 0] = 1  # Tránh chia cho 0
            cm_percent = (cm / total_pred) * 100
            print("\n  Normalize theo CỘT (Predicted): Sử dụng tổng số predictions thực sự")
        else:
            # Fallback: tính theo số predictions đã match
            col_sums = cm.sum(axis=0, keepdims=True)
            col_sums[col_sums == 0] = 1  # Tránh chia cho 0
            cm_percent = (cm / col_sums) * 100
            print(
                "\n  Normalize theo CỘT: Sử dụng số predictions đã match (có thể không chính xác)"
            )
        title_suffix = " - Normalize theo CỘT (Predicted) - Tổng mỗi cột = 100%"
    else:
        # Normalize theo tổng số (all): Tổng toàn bộ = 100%
        total_all = cm.sum()
        if total_all == 0:
            total_all = 1
        cm_percent = (cm / total_all) * 100
        print("\n  Normalize theo TỔNG: Tổng toàn bộ = 100%")
        title_suffix = " - Normalize theo TỔNG - Tổng toàn bộ = 100%"

    # Tạo figure
    plt.figure(figsize=figsize)

    # Tạo annotation với cả số lượng và phần trăm
    annotations = []
    for i in range(len(class_names)):
        row = []
        for j in range(len(class_names)):
            count = int(cm[i, j])
            percent = cm_percent[i, j]
            # Hiển thị: số lượng\nphần trăm%
            row.append(f"{count}\n({percent:.1f}%)")
        annotations.append(row)

    # Vẽ heatmap bằng seaborn
    sns.heatmap(
        cm_percent,
        annot=annotations,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Phần trăm (%)"},
        vmin=0,
        vmax=100,
        linewidths=0.5,
        linecolor="gray",
        annot_kws={"size": 9},
    )

    plt.xlabel("Dự đoán (Predicted)", fontsize=12, fontweight="bold")
    plt.ylabel("Thực tế (Ground Truth)", fontsize=12, fontweight="bold")
    plt.title(
        f"Ma trận nhầm lẫn - Phần trăm (%){title_suffix}",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )

    # Xoay nhãn để dễ đọc hơn
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\n✓ Đã lưu confusion matrix: {save_path}")
        plt.close()
    else:
        plt.show()

    return plt.gcf()


def parse_args():
    parser = argparse.ArgumentParser(description="Hiển thị ma trận nhầm lẫn cho tập test")

    # Model parameters
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Đường dẫn đến model checkpoint",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=["resnet50", "resnet101"],
        help="Kiến trúc backbone",
    )

    # Evaluation parameters
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size cho evaluation")
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Ngưỡng IoU cho evaluation",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.5,
        help="Ngưỡng confidence cho detections",
    )
    parser.add_argument("--image-size", type=int, default=800, help="Kích thước ảnh đầu vào")

    # Paths
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data_coco",
        help="Thư mục dữ liệu",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation",
        help="Thư mục lưu kết quả",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Thiết bị sử dụng",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="Số worker cho data loading")

    # Normalization mode
    parser.add_argument(
        "--normalize-mode",
        type=str,
        default="row",
        choices=["row", "column", "all"],
        help="Cách normalize: 'row' (theo hàng - GT), 'column' (theo cột - Predicted), 'all' (theo tổng)",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 80)
    print("HIỂN THỊ MA TRẬN NHẦM LẪN CHO TẬP TEST")
    print("=" * 80)

    # Tạo thư mục output
    os.makedirs(args.output_dir, exist_ok=True)

    # Set device
    device = torch.device(args.device)
    print(f"\nSử dụng thiết bị: {device}")

    # ========================================================================
    # 1. LOAD MODEL
    # ========================================================================
    print("\n" + "=" * 80)
    print("BƯỚC 1: LOAD MODEL")
    print("=" * 80)

    # Load dataset info để lấy class names
    dataset_report_path = Path("outputs/statistics/dataset_report.json")
    if not dataset_report_path.exists():
        # Nếu không có file report, đọc từ test.json
        test_json_path = Path(args.data_dir) / "test.json"
        with open(test_json_path, "r") as f:
            test_data = json.load(f)
        categories = test_data["categories"]
        class_names = [cat["name"] for cat in sorted(categories, key=lambda x: x["id"])]
    else:
        with open(dataset_report_path, "r") as f:
            dataset_report = json.load(f)
        class_names = dataset_report["dataset_info"]["class_names"]

    num_classes = len(class_names) + 1  # +1 cho background

    print(f"\n  Đường dẫn model: {args.model_path}")
    print(f"  Backbone: {args.backbone}")
    print(f"  Số classes: {num_classes}")
    print(f"  Tên các class: {', '.join(class_names)}")

    # Tạo model
    model = create_faster_rcnn_model(
        num_classes=num_classes, backbone_name=args.backbone, pretrained=False
    )

    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"\n  ✓ Model đã được load thành công")
    if "epoch" in checkpoint:
        print(f"  Epoch huấn luyện: {checkpoint['epoch'] + 1}")
    if "best_loss" in checkpoint:
        print(f"  Best validation loss: {checkpoint['best_loss']:.4f}")

    # ========================================================================
    # 2. LOAD DATASET TEST
    # ========================================================================
    print("\n" + "=" * 80)
    print("BƯỚC 2: LOAD TẬP TEST")
    print("=" * 80)

    data_dir = Path(args.data_dir)

    # Tạo dataset
    val_transform = get_validation_transform(image_size=args.image_size)

    dataset = BoneFractureDataset(
        root_dir=data_dir / "test" / "images",
        ann_file=data_dir / "test.json",
        transforms=val_transform,
        use_mosaic=False,
    )

    print(f"\n  Số lượng ảnh test: {len(dataset)}")

    # Tạo dataloader
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == "cuda" else False,
    )

    print(f"  Số batches: {len(data_loader)}")

    # ========================================================================
    # 3. EVALUATE MODEL VÀ TÍNH CONFUSION MATRIX
    # ========================================================================
    print("\n" + "=" * 80)
    print("BƯỚC 3: ĐÁNH GIÁ MODEL VÀ TÍNH CONFUSION MATRIX")
    print("=" * 80)

    print(f"\n  Ngưỡng IoU: {args.iou_threshold}")
    print(f"  Ngưỡng confidence: {args.conf_threshold}")

    metrics = evaluate_detection(
        model=model,
        data_loader=data_loader,
        device=device,
        iou_threshold=args.iou_threshold,
        conf_threshold=args.conf_threshold,
        num_classes=len(class_names),  # Số classes không tính background
    )

    if "confusion_matrix" not in metrics:
        print("\n  ✗ Không tìm thấy confusion matrix trong kết quả đánh giá")
        return

    confusion_matrix = metrics["confusion_matrix"]
    print(f"\n  ✓ Đã tính confusion matrix: {confusion_matrix.shape}")

    # Tính tổng số GT thực sự cho mỗi class từ dataset
    print("\n  Đang tính tổng số ground truth thực sự...")
    total_gt_counts = [0] * len(class_names)
    for _, target in dataset:
        labels = target["labels"].cpu().numpy()
        for label in labels:
            class_idx = int(label) - 1  # Convert từ 1-indexed sang 0-indexed
            if 0 <= class_idx < len(class_names):
                total_gt_counts[class_idx] += 1

    print("  Tổng số GT cho mỗi class:")
    for i, name in enumerate(class_names):
        print(f"    {name}: {total_gt_counts[i]}")

    # Tính tổng số predictions cho mỗi class (nếu cần normalize theo cột)
    total_pred_counts = None
    if args.normalize_mode == "column":
        print("\n  Đang tính tổng số predictions thực sự...")
        total_pred_counts = [0] * len(class_names)
        model.eval()
        with torch.no_grad():
            for images, _ in data_loader:
                images = [img.to(device) for img in images]
                outputs = model(images)
                for output in outputs:
                    # Filter by confidence
                    keep = output["scores"] > args.conf_threshold
                    labels = output["labels"][keep].cpu().numpy()
                    for label in labels:
                        class_idx = int(label) - 1  # Convert từ 1-indexed sang 0-indexed
                        if 0 <= class_idx < len(class_names):
                            total_pred_counts[class_idx] += 1

        print("  Tổng số Predictions cho mỗi class:")
        for i, name in enumerate(class_names):
            print(f"    {name}: {total_pred_counts[i]}")

    # In ra confusion matrix dạng số
    print("\n  Confusion Matrix (số lượng):")
    print("  " + "-" * 60)
    header = "GT\\Pred"
    print(f"  {header:<20}", end="")
    for name in class_names:
        print(f"{name[:10]:>10}", end="")
    print()
    print("  " + "-" * 60)
    for i, name in enumerate(class_names):
        print(f"  {name[:18]:<20}", end="")
        for j in range(len(class_names)):
            print(f"{confusion_matrix[i, j]:>10}", end="")
        print(f"  (Tổng GT: {total_gt_counts[i]})")

    # ========================================================================
    # 4. VẼ CONFUSION MATRIX BẰNG SEABORN
    # ========================================================================
    print("\n" + "=" * 80)
    print("BƯỚC 4: VẼ CONFUSION MATRIX BẰNG SEABORN")
    print("=" * 80)

    # Tạo tên file dựa trên normalize mode
    if args.normalize_mode == "row":
        output_filename = "confusion_matrix_percentage_seaborn_row.png"
    elif args.normalize_mode == "column":
        output_filename = "confusion_matrix_percentage_seaborn_column.png"
    else:
        output_filename = "confusion_matrix_percentage_seaborn_all.png"

    output_path = Path(args.output_dir) / output_filename

    plot_confusion_matrix_seaborn(
        confusion_matrix=confusion_matrix,
        class_names=class_names,
        total_gt_counts=total_gt_counts if args.normalize_mode == "row" else None,
        total_pred_counts=total_pred_counts if args.normalize_mode == "column" else None,
        normalize_mode=args.normalize_mode,
        save_path=output_path,
        figsize=(14, 10),
    )

    print("\n" + "=" * 80)
    print("HOÀN THÀNH!")
    print("=" * 80)
    print(f"\nMa trận nhầm lẫn đã được lưu tại: {output_path}")
    print("\nCác metrics tổng quan:")
    print(f"  mAP @ IoU={args.iou_threshold}: {metrics['mAP']:.4f}")
    print(f"  Mean Precision: {metrics['mean_precision']:.4f}")
    print(f"  Mean Recall: {metrics['mean_recall']:.4f}")


if __name__ == "__main__":
    main()
