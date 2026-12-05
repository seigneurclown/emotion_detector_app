# ==========================================================
# HUẤN LUYỆN MÔ HÌNH YOLOv11 TRÊN TẬP DỮ LIỆU CẢM XÚC (AFFECTNET / FER-YOLO)
# Tuần 3-6: Chuẩn hóa dữ liệu (.yaml, bounding box) & Fine-tune YOLOv11
# ==========================================================
import os
import shutil
import argparse
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
MODELS_DIR = os.path.join(ROOT_DIR, 'models')

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']


def create_emotion_yaml(dataset_dir, output_yaml_path):
    """Tạo file cấu hình dataset.yaml chuẩn YOLO cho 7 lớp cảm xúc."""
    yaml_content = f"""# AffectNet / FER2013 YOLO Format Dataset Configuration
path: {os.path.abspath(dataset_dir).replace('\\', '/')}
train: train/images
val: val/images
test: test/images

# 7 Facial Emotion Classes
nc: 7
names:
  0: Angry
  1: Disgust
  2: Fear
  3: Happy
  4: Sad
  5: Surprise
  6: Neutral
"""
    os.makedirs(os.path.dirname(output_yaml_path), exist_ok=True)
    with open(output_yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"[INFO] Đã khởi tạo file cấu hình YOLO: {output_yaml_path}")
    return output_yaml_path


def train_yolo11(data_yaml, epochs=50, imgsz=640, batch=16, device='cpu'):
    """Fine-tune mô hình YOLOv11n trên tập dữ liệu 7 cảm xúc và xuất yolo11_best.pt."""
    base_weights = os.path.join(MODELS_DIR, 'yolo11n.pt')
    if not os.path.exists(base_weights):
        base_weights = 'yolo11n.pt'

    print(f"[INFO] Bắt đầu huấn luyện YOLOv11 từ trọng số: {base_weights}")
    model = YOLO(base_weights)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=os.path.join(ROOT_DIR, 'runs', 'emotion_yolo11'),
        name='affectnet_7emotions',
        exist_ok=True
    )

    best_pt = os.path.join(
        ROOT_DIR, 'runs', 'emotion_yolo11', 'affectnet_7emotions', 'weights', 'best.pt'
    )
    target_pt = os.path.join(MODELS_DIR, 'yolo11_best.pt')
    if os.path.exists(best_pt):
        shutil.copy2(best_pt, target_pt)
        print(f"[SUCCESS] Đã xuất trọng số huấn luyện tốt nhất tại: {target_pt}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train YOLOv11 for 7 Facial Emotions (AffectNet/FER)')
    parser.add_argument('--dataset', type=str, default=os.path.join(ROOT_DIR, 'dataset', 'affectnet_yolo'),
                        help='Đường dẫn thư mục dataset chuẩn YOLO')
    parser.add_argument('--epochs', type=int, default=50, help='Số epochs huấn luyện')
    parser.add_argument('--imgsz', type=int, default=640, help='Kích thước ảnh đầu vào')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--device', type=str, default='cpu', help='Thiết bị huấn luyện (cpu hoặc 0 cho GPU)')
    parser.add_argument('--init-only', action='store_true', help='Chỉ tạo file cấu hình affectnet_emotion.yaml')
    args = parser.parse_args()

    yaml_path = os.path.join(MODELS_DIR, 'affectnet_emotion.yaml')
    create_emotion_yaml(args.dataset, yaml_path)

    if not args.init_only:
        if not os.path.exists(os.path.join(args.dataset, 'train', 'images')):
            print(f"[LƯU Ý] Thư mục ảnh huấn luyện '{args.dataset}/train/images' chưa tồn tại.")
            print("Đã tạo sẵn file cấu hình 'models/affectnet_emotion.yaml'.")
            print("Khi có dataset AffectNet/FER định dạng YOLO, chạy lệnh:")
            print("  python scripts/train_yolo11.py --dataset dataset/affectnet_yolo --epochs 50")
        else:
            train_yolo11(yaml_path, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device)
