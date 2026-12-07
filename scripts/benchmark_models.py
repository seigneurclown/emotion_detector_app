# ==========================================================
# BENCHMARK & ĐÁNH GIÁ THẬT 2 MÔ HÌNH ĐỘC LẬP: CUSTOM CNN vs YOLOv11
# KHÔNG HARD-CODE SỐ LIỆU — ĐO TRỰC TIẾP TRÊN TẬP TEST CÓ NHÃN (test_dataset/)
# ==========================================================
import os
import sys
import glob
import time
import json
import argparse
import platform
from datetime import datetime, timezone

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import psutil
except ImportError:
    psutil = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
MODELS_DIR = os.path.join(ROOT_DIR, 'models')
DOCS_DIR = os.path.join(ROOT_DIR, 'docs')
CHARTS_DIR = os.path.join(DOCS_DIR, 'charts')
DEFAULT_TEST_DIR = os.path.join(ROOT_DIR, 'test_dataset')

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
EMOTION_ALIAS = {
    'angry': 'Angry', 'anger': 'Angry',
    'disgust': 'Disgust', 'contempt': 'Disgust',
    'fear': 'Fear',
    'happy': 'Happy', 'happiness': 'Happy',
    'sad': 'Sad', 'sadness': 'Sad',
    'surprise': 'Surprise', 'surprised': 'Surprise',
    'neutral': 'Neutral',
}


class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def normalize_emotion(raw_label, cls_id=None):
    if raw_label is not None:
        key = str(raw_label).strip().lower()
        if key in EMOTION_ALIAS:
            return EMOTION_ALIAS[key]
    if cls_id is not None and 0 <= int(cls_id) < len(EMOTIONS):
        return EMOTIONS[int(cls_id)]
    return 'Neutral'


def load_labeled_test_dataset(test_dir):
    """Tải danh sách ảnh có nhãn thật từ test_dataset/<Emotion>/*."""
    samples = []
    if not test_dir or not os.path.isdir(test_dir):
        return samples

    for entry in sorted(os.listdir(test_dir)):
        sub_path = os.path.join(test_dir, entry)
        if not os.path.isdir(sub_path):
            continue
        label = EMOTION_ALIAS.get(entry.strip().lower())
        if not label:
            continue
        for pat in ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp'):
            for fpath in sorted(glob.glob(os.path.join(sub_path, pat))):
                samples.append((fpath, label))
    return samples


def compute_real_metrics(y_true, y_pred):
    """Tính thật Accuracy (%), Macro F1-Score và Confusion Matrix 7x7 từ kết quả dự đoán."""
    n = len(y_true)
    if n == 0:
        return None, None, [[0] * 7 for _ in range(7)], {}

    idx_map = {em: i for i, em in enumerate(EMOTIONS)}
    cm = np.zeros((7, 7), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt in idx_map and yp in idx_map:
            cm[idx_map[yt], idx_map[yp]] += 1

    correct = int(np.trace(cm))
    accuracy = round((correct / n) * 100.0, 2)

    f1_per_class = {}
    valid_f1s = []
    for i, em in enumerate(EMOTIONS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_per_class[em] = {
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1': round(f1, 4),
            'support': support
        }
        if support > 0:
            valid_f1s.append(f1)

    macro_f1 = round(float(np.mean(valid_f1s)), 4) if valid_f1s else 0.0
    return accuracy, macro_f1, cm.tolist(), f1_per_class


def save_confusion_matrix_plot(cm_list, title, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=160)
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(EMOTIONS)),
        yticks=np.arange(len(EMOTIONS)),
        xticklabels=EMOTIONS,
        yticklabels=EMOTIONS,
        ylabel='Nhãn thật (Ground Truth)',
        xlabel='Nhãn dự đoán (Predicted)',
        title=title
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def get_ram_mb():
    if psutil is None:
        return 0.0
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_benchmark(test_dir=DEFAULT_TEST_DIR):
    device = torch.device('cpu')
    cnn_path = os.path.join(MODELS_DIR, 'fer2013_model.pth')
    cascade_path = os.path.join(MODELS_DIR, 'haarcascade_frontalface_default.xml')
    yolo_best_path = os.path.join(MODELS_DIR, 'yolo11_best.pt')

    samples = load_labeled_test_dataset(test_dir)
    if not samples:
        print("=" * 78)
        print("  [CẢNH BÁO] CHƯA CÓ ẢNH KIỂM THỬ THẬT TRONG THƯ MỤC test_dataset/")
        print("=" * 78)
        print("  Để đo Accuracy, F1-score, Confusion Matrix và FPS THẬT (không hard-code):")
        print("  1. Chép ảnh chưa huấn luyện vào 7 thư mục con trong test_dataset/:")
        print("     test_dataset/Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral")
        print("  2. Hoặc chạy notebooks/Train_YOLOv11_AffectNet_Colab.ipynb để tự xuất gói")
        print("     chứa cả models/yolo11_best.pt và test_dataset/ (140 ảnh thật).")
        print("  3. Sau đó chạy lại: python benchmark_models.py")
        return None

    proc = psutil.Process(os.getpid()) if psutil else None
    cpu_cores = os.cpu_count() or 1

    # Đọc sẵn ảnh thật vào bộ nhớ (dùng np.fromfile + cv2.imdecode để hỗ trợ đường dẫn tiếng Việt trên Windows)
    loaded_samples = []
    for fpath, true_label in samples:
        try:
            data_bytes = np.fromfile(fpath, dtype=np.uint8)
            img = cv2.imdecode(data_bytes, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is not None:
            loaded_samples.append((fpath, img, true_label))

    # ==========================================================
    # 1. ĐÁNH GIÁ THẬT MÔ HÌNH 1: Custom CNN (fer2013_model.pth)
    # ==========================================================
    cnn_model = EmotionCNN(num_classes=7).to(device)
    cnn_model.load_state_dict(torch.load(cnn_path, map_location=device))
    cnn_model.eval()
    face_cascade = cv2.CascadeClassifier(os.path.relpath(cascade_path))

    cnn_params = sum(p.numel() for p in cnn_model.parameters())
    cnn_size_mb = os.path.getsize(cnn_path) / (1024 * 1024)

    # Warm-up
    with torch.no_grad():
        _ = cnn_model(torch.randn(1, 1, 48, 48, device=device))

    if proc:
        proc.cpu_percent(interval=None)

    cnn_y_true, cnn_y_pred, cnn_latencies, cnn_cpu = [], [], [], []
    for _, img, true_label in loaded_samples:
        t0 = time.perf_counter()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(24, 24))
        if len(faces) > 0:
            # Lấy khuôn mặt lớn nhất
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            roi = gray[y:y + h, x:x + w]
        else:
            # Ảnh tập Test đã crop sẵn khuôn mặt (48x48 hoặc chân dung sát mặt)
            roi = gray

        roi_48 = cv2.resize(roi, (48, 48)).astype(np.float32) / 255.0
        roi_48 = (roi_48 - 0.5) / 0.5
        tensor = torch.tensor(roi_48).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            out = cnn_model(tensor)
            pred_idx = int(torch.argmax(out, dim=1).item())

        cnn_latencies.append((time.perf_counter() - t0) * 1000.0)
        cnn_y_true.append(true_label)
        cnn_y_pred.append(EMOTIONS[pred_idx])
        if proc:
            cnn_cpu.append(proc.cpu_percent(interval=None))

    cnn_acc, cnn_f1, cnn_cm, cnn_per_class = compute_real_metrics(cnn_y_true, cnn_y_pred)
    cnn_avg_ms = round(float(np.mean(cnn_latencies)), 2)
    cnn_p95_ms = round(float(np.percentile(cnn_latencies, 95)), 2)
    cnn_fps = round(1000.0 / cnn_avg_ms, 1) if cnn_avg_ms > 0 else 0.0
    cnn_ram = round(get_ram_mb(), 1)
    cnn_cpu_pct = min(100.0, round(float(np.mean([c for c in cnn_cpu if c > 0])) / cpu_cores, 1)) if any(c > 0 for c in cnn_cpu) else 0.0

    save_confusion_matrix_plot(
        cnn_cm,
        f'Confusion Matrix - Custom CNN (Acc: {cnn_acc}%, F1: {cnn_f1})',
        os.path.join(CHARTS_DIR, 'confusion_matrix_cnn.png')
    )

    # ==========================================================
    # 2. ĐÁNH GIÁ THẬT MÔ HÌNH 2: YOLOv11 cảm xúc (models/yolo11_best.pt)
    # ==========================================================
    yolo_result = {
        "ready": False,
        "name": "YOLOv11 (AffectNet)",
        "weights_file": "models/yolo11_best.pt (CHƯA CÓ)",
        "note": "Chạy notebooks/Train_YOLOv11_AffectNet_Colab.ipynb trên Google Colab và chép yolo11_best.pt vào models/."
    }

    if os.path.exists(yolo_best_path):
        from ultralytics import YOLO
        ymodel = YOLO(yolo_best_path)
        num_cls = len(ymodel.names) if isinstance(ymodel.names, dict) else 0
        if num_cls <= 10:
            ytask = getattr(ymodel, 'task', 'detect')
            yolo_params = sum(p.numel() for p in ymodel.model.parameters())
            yolo_size_mb = os.path.getsize(yolo_best_path) / (1024 * 1024)

            # Warm-up
            _ = ymodel(loaded_samples[0][1], verbose=False)
            if proc:
                proc.cpu_percent(interval=None)

            yolo_y_true, yolo_y_pred, yolo_latencies, yolo_cpu = [], [], [], []
            for _, img, true_label in loaded_samples:
                t0 = time.perf_counter()
                if ytask == 'classify':
                    pred = ymodel(img, imgsz=224, verbose=False)[0]
                    cls_id = int(pred.probs.top1)
                    pred_label = normalize_emotion(ymodel.names.get(cls_id), cls_id)
                else:
                    pred = ymodel(img, conf=0.15, imgsz=640, verbose=False)[0]
                    if len(pred.boxes) > 0:
                        best_box = max(pred.boxes, key=lambda b: float(b.conf[0].item()))
                        cls_id = int(best_box.cls[0].item())
                        pred_label = normalize_emotion(ymodel.names.get(cls_id), cls_id)
                    else:
                        pred_label = 'Neutral'

                yolo_latencies.append((time.perf_counter() - t0) * 1000.0)
                yolo_y_true.append(true_label)
                yolo_y_pred.append(pred_label)
                if proc:
                    yolo_cpu.append(proc.cpu_percent(interval=None))

            yolo_acc, yolo_f1, yolo_cm, yolo_per_class = compute_real_metrics(yolo_y_true, yolo_y_pred)
            yolo_avg_ms = round(float(np.mean(yolo_latencies)), 2)
            yolo_p95_ms = round(float(np.percentile(yolo_latencies, 95)), 2)
            yolo_fps = round(1000.0 / yolo_avg_ms, 1) if yolo_avg_ms > 0 else 0.0
            yolo_ram = round(get_ram_mb(), 1)
            yolo_cpu_pct = min(100.0, round(float(np.mean([c for c in yolo_cpu if c > 0])) / cpu_cores, 1)) if any(c > 0 for c in yolo_cpu) else 0.0

            save_confusion_matrix_plot(
                yolo_cm,
                f'Confusion Matrix - YOLOv11 (Acc: {yolo_acc}%, F1: {yolo_f1})',
                os.path.join(CHARTS_DIR, 'confusion_matrix_yolo11.png')
            )

            yolo_result = {
                "ready": True,
                "name": f"YOLOv11-{ytask} (AffectNet)",
                "weights_file": "models/yolo11_best.pt",
                "task": ytask,
                "size_mb": round(yolo_size_mb, 2),
                "parameters": yolo_params,
                "avg_latency_ms": yolo_avg_ms,
                "p95_latency_ms": yolo_p95_ms,
                "fps": yolo_fps,
                "ram_rss_mb": yolo_ram,
                "cpu_usage_pct": yolo_cpu_pct,
                "accuracy_val": yolo_acc,
                "f1_score": yolo_f1,
                "per_class": yolo_per_class,
                "confusion_matrix": yolo_cm
            }

    report_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verified_real_evaluation": True,
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "cpu_cores": cpu_cores,
            "device": str(device),
            "test_dir": os.path.relpath(test_dir, ROOT_DIR),
            "test_samples": len(loaded_samples),
        },
        "models": {
            "cnn": {
                "ready": True,
                "name": "Custom CNN (FER-2013)",
                "weights_file": "models/fer2013_model.pth",
                "size_mb": round(cnn_size_mb, 2),
                "parameters": cnn_params,
                "avg_latency_ms": cnn_avg_ms,
                "p95_latency_ms": cnn_p95_ms,
                "fps": cnn_fps,
                "ram_rss_mb": cnn_ram,
                "cpu_usage_pct": cnn_cpu_pct,
                "accuracy_val": cnn_acc,
                "f1_score": cnn_f1,
                "per_class": cnn_per_class,
                "confusion_matrix": cnn_cm
            },
            "yolo11": yolo_result
        }
    }

    root_json = os.path.join(ROOT_DIR, 'benchmark_results.json')
    with open(root_json, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    os.makedirs(DOCS_DIR, exist_ok=True)
    with open(os.path.join(DOCS_DIR, 'benchmark_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    # In bảng kết quả thực tế ra terminal
    y_acc_str = f"{yolo_result['accuracy_val']}%" if yolo_result['ready'] else "CHƯA TRAIN"
    y_f1_str = f"{yolo_result['f1_score']}" if yolo_result['ready'] else "CHƯA TRAIN"
    y_lat_str = f"{yolo_result['avg_latency_ms']} ms" if yolo_result['ready'] else "—"
    y_fps_str = f"{yolo_result['fps']} FPS" if yolo_result['ready'] else "—"
    y_ram_str = f"{yolo_result['ram_rss_mb']} MB" if yolo_result['ready'] else "—"

    line = "+" + "-" * 26 + "+" + "-" * 24 + "+" + "-" * 24 + "+"
    print("\n" + "=" * 78)
    print(f"  KẾT QUẢ ĐÁNH GIÁ THẬT TRÊN {len(loaded_samples)} ẢNH CÓ NHÃN ({os.path.relpath(test_dir, ROOT_DIR)})")
    print("=" * 78)
    print(line)
    print(f"| {'Tiêu chí đo THẬT':<24} | {'Custom CNN':^22} | {'YOLOv11':^22} |")
    print(line)
    print(f"| {'Accuracy (Real Test)':<24} | {f'{cnn_acc}%':^22} | {y_acc_str:^22} |")
    print(f"| {'Macro F1-Score':<24} | {f'{cnn_f1}':^22} | {y_f1_str:^22} |")
    print(f"| {'Avg Latency (ms/frame)':<24} | {f'{cnn_avg_ms} ms':^22} | {y_lat_str:^22} |")
    print(f"| {'Estimated FPS':<24} | {f'{cnn_fps} FPS':^22} | {y_fps_str:^22} |")
    print(f"| {'RAM RSS (MB)':<24} | {f'{cnn_ram} MB':^22} | {y_ram_str:^22} |")
    print(line)
    print(f"  [OK] Đã xuất JSON thật : {root_json}")
    print(f"  [OK] Confusion Matrix  : {os.path.join(CHARTS_DIR, 'confusion_matrix_cnn.png')}\n")
    return report_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Real Ground-Truth Benchmark: Custom CNN vs YOLOv11')
    parser.add_argument('--test-dir', type=str, default=DEFAULT_TEST_DIR,
                        help='Thư mục chứa 7 thư mục cảm xúc có nhãn thật (mặc định: test_dataset)')
    args = parser.parse_args()
    run_benchmark(test_dir=args.test_dir)
