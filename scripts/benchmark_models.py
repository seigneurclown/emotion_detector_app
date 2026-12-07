import os
import sys
import glob
import time
import json
import argparse
import platform
from datetime import datetime, timezone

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

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR = os.path.join(ROOT_DIR, 'models')
CHARTS_DIR = os.path.join(ROOT_DIR, 'docs', 'charts')
DEFAULT_TEST_DIR = os.path.join(ROOT_DIR, 'test_dataset')
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
ALIAS = {'angry': 'Angry', 'anger': 'Angry', 'disgust': 'Disgust', 'contempt': 'Disgust', 'fear': 'Fear',
         'happy': 'Happy', 'happiness': 'Happy', 'sad': 'Sad', 'sadness': 'Sad', 'surprise': 'Surprise', 'neutral': 'Neutral'}

class EmotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 * 6 * 6, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, 7))
    def forward(self, x):
        return self.classifier(self.features(x).view(x.size(0), -1))

def compute_metrics(y_true, y_pred):
    idx = {e: i for i, e in enumerate(EMOTIONS)}
    cm = np.zeros((7, 7), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt in idx and yp in idx:
            cm[idx[yt], idx[yp]] += 1
    acc = round((np.trace(cm) / max(1, len(y_true))) * 100.0, 2)
    per_cls, f1s = {}, []
    for i, em in enumerate(EMOTIONS):
        tp, fp, fn, sup = int(cm[i, i]), int(cm[:, i].sum() - cm[i, i]), int(cm[i, :].sum() - cm[i, i]), int(cm[i, :].sum())
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        per_cls[em] = {'precision': round(p, 4), 'recall': round(r, 4), 'f1': round(f1, 4), 'support': sup}
        if sup > 0:
            f1s.append(f1)
    return acc, round(float(np.mean(f1s)) if f1s else 0.0, 4), cm.tolist(), per_cls

def plot_cm(cm_list, title, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(7, 5.8), dpi=160)
    ax.imshow(cm, cmap='Blues')
    ax.set(xticks=range(7), yticks=range(7), xticklabels=EMOTIONS, yticklabels=EMOTIONS,
           ylabel='Ground Truth', xlabel='Predicted', title=title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    for i in range(7):
        for j in range(7):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def run_benchmark(test_dir=DEFAULT_TEST_DIR):
    samples = []
    for em in EMOTIONS:
        for pat in ('*.jpg', '*.jpeg', '*.png', '*.webp'):
            for fp in sorted(glob.glob(os.path.join(test_dir, em, pat))):
                img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    samples.append((img, em))
    if not samples:
        print("Chưa có ảnh trong test_dataset/")
        return None

    proc = psutil.Process(os.getpid()) if psutil else None
    cores = os.cpu_count() or 1
    cnn_path = os.path.join(MODELS_DIR, 'fer2013_model.pth')
    cnn = EmotionCNN()
    cnn.load_state_dict(torch.load(cnn_path, map_location='cpu'))
    cnn.eval()
    cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
    with torch.no_grad():
        _ = cnn(torch.randn(1, 1, 48, 48))

    c_true, c_pred, c_lat, c_cpu = [], [], [], []
    if proc: proc.cpu_percent(None)
    for img, gt in samples:
        t0 = time.perf_counter()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.2, 5, minSize=(24, 24))
        roi = gray[faces[0][1]:faces[0][1]+faces[0][3], faces[0][0]:faces[0][0]+faces[0][2]] if len(faces) else gray
        x = (cv2.resize(roi, (48, 48)).astype(np.float32) / 255.0 - 0.5) / 0.5
        with torch.no_grad():
            pred = EMOTIONS[int(torch.argmax(cnn(torch.tensor(x).unsqueeze(0).unsqueeze(0))))]
        c_lat.append((time.perf_counter() - t0) * 1000.0)
        c_true.append(gt); c_pred.append(pred)
        if proc: c_cpu.append(proc.cpu_percent(None))
    c_acc, c_f1, c_cm, c_cls = compute_metrics(c_true, c_pred)
    plot_cm(c_cm, f'Confusion Matrix - Custom CNN (Acc: {c_acc}%, F1: {c_f1})', os.path.join(CHARTS_DIR, 'confusion_matrix_cnn.png'))

    yolo_path = os.path.join(MODELS_DIR, 'yolo11_best.pt')
    yolo_res = {'ready': False}
    if os.path.exists(yolo_path):
        from ultralytics import YOLO
        ym = YOLO(yolo_path)
        _ = ym(samples[0][0], verbose=False)
        y_true, y_pred, y_lat, y_cpu = [], [], [], []
        if proc: proc.cpu_percent(None)
        for img, gt in samples:
            t0 = time.perf_counter()
            p = ym(img, imgsz=224, verbose=False)[0]
            y_lat.append((time.perf_counter() - t0) * 1000.0)
            y_true.append(gt); y_pred.append(ALIAS.get(str(ym.names[int(p.probs.top1)]).lower(), 'Neutral'))
            if proc: y_cpu.append(proc.cpu_percent(None))
        y_acc, y_f1, y_cm, y_cls = compute_metrics(y_true, y_pred)
        plot_cm(y_cm, f'Confusion Matrix - YOLOv11 (Acc: {y_acc}%, F1: {y_f1})', os.path.join(CHARTS_DIR, 'confusion_matrix_yolo11.png'))
        yolo_res = {
            'ready': True, 'name': 'YOLOv11-classify (AffectNet)', 'weights_file': 'models/yolo11_best.pt', 'task': 'classify',
            'size_mb': round(os.path.getsize(yolo_path) / (1024 * 1024), 2), 'parameters': sum(p.numel() for p in ym.model.parameters()),
            'avg_latency_ms': round(float(np.mean(y_lat)), 2), 'p95_latency_ms': round(float(np.percentile(y_lat, 95)), 2),
            'fps': round(1000.0 / float(np.mean(y_lat)), 1), 'ram_rss_mb': round(proc.memory_info().rss / (1024 * 1024), 1) if proc else 0.0,
            'cpu_usage_pct': min(100.0, round(float(np.mean([c for c in y_cpu if c > 0] or [0])) / cores, 1)),
            'accuracy_val': y_acc, 'f1_score': y_f1, 'per_class': y_cls, 'confusion_matrix': y_cm,
        }

    report = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'environment': {'os': f'{platform.system()} {platform.release()}', 'cpu_cores': cores, 'device': 'cpu', 'test_dir': 'test_dataset', 'test_samples': len(samples)},
        'models': {
            'cnn': {
                'ready': True, 'name': 'Custom CNN (FER-2013)', 'weights_file': 'models/fer2013_model.pth',
                'size_mb': round(os.path.getsize(cnn_path) / (1024 * 1024), 2), 'parameters': sum(p.numel() for p in cnn.parameters()),
                'avg_latency_ms': round(float(np.mean(c_lat)), 2), 'p95_latency_ms': round(float(np.percentile(c_lat, 95)), 2),
                'fps': round(1000.0 / float(np.mean(c_lat)), 1), 'ram_rss_mb': round(proc.memory_info().rss / (1024 * 1024), 1) if proc else 0.0,
                'cpu_usage_pct': min(100.0, round(float(np.mean([c for c in c_cpu if c > 0] or [0])) / cores, 1)),
                'accuracy_val': c_acc, 'f1_score': c_f1, 'per_class': c_cls, 'confusion_matrix': c_cm,
            },
            'yolo11': yolo_res,
        },
    }
    for out_p in (os.path.join(ROOT_DIR, 'benchmark_results.json'), os.path.join(ROOT_DIR, 'docs', 'benchmark_metrics.json')):
        with open(out_p, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"CNN: Acc={c_acc}% F1={c_f1} | YOLOv11: Acc={yolo_res.get('accuracy_val')}% F1={yolo_res.get('f1_score')}")
    return report

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-dir', default=DEFAULT_TEST_DIR)
    run_benchmark(ap.parse_args().test_dir)
