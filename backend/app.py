import sys
import base64
import os
import time
import glob
import random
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
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient

# Thiết lập template folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
if not os.path.exists(TEMPLATE_DIR):
    TEMPLATE_DIR = os.path.join(BASE_DIR, '..', 'templates')

app = Flask(__name__, template_folder=TEMPLATE_DIR)
# Enable CORS cho tất cả origins
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# ==========================================
# Helper: Định vị file thông minh
# ==========================================
def resolve_path(filename, subfolder='models'):
    """Tự động tìm kiếm file trong models/ dựa trên vị trí thực của backend/app.py."""
    candidates = [
        os.path.join(BASE_DIR, '..', subfolder, filename),
        os.path.join(BASE_DIR, subfolder, filename),
        os.path.join(subfolder, filename),
        os.path.join('..', subfolder, filename),
        os.path.join(BASE_DIR, '..', filename),
        filename
    ]
    for p in candidates:
        abs_p = os.path.abspath(p)
        if os.path.exists(abs_p):
            try:
                rel_p = os.path.relpath(abs_p)
                # OpenCV CascadeClassifier trên Windows cần đường dẫn tương đối không chứa ký tự có dấu
                return rel_p
            except Exception:
                return abs_p
    return filename

# ==========================================
# 1. Cấu hình MongoDB
# ==========================================
MONGO_URI = os.getenv(
    'MONGO_URI',
    'mongodb://admin:password123@localhost:27017/emotion_db?authSource=admin'
)
mongo_client = None
db = None

def get_db():
    global mongo_client, db
    if db is not None:
        try:
            mongo_client.admin.command('ping')
            return db
        except Exception:
            db = None
    try:
        mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        mongo_client.admin.command('ping')
        db = mongo_client['emotion_db']
        return db
    except Exception:
        try:
            # Fallback không dùng authSource
            mongo_client = MongoClient('mongodb://localhost:27017/emotion_db', serverSelectionTimeoutMS=1500)
            mongo_client.admin.command('ping')
            db = mongo_client['emotion_db']
            return db
        except Exception:
            return None

def serialize_doc(doc):
    """Chuyển đổi ObjectId và Datetime sang định dạng JSON-serializable."""
    if isinstance(doc, list):
        return [serialize_doc(d) for d in doc]
    if isinstance(doc, dict):
        result = {}
        for k, v in doc.items():
            if k == '_id':
                continue
            if isinstance(v, (datetime,)):
                result[k] = v.isoformat()
            else:
                result[k] = serialize_doc(v)
        return result
    if isinstance(doc, (datetime,)):
        return doc.isoformat()
    return doc

# ==========================================
# 2. Định nghĩa mô hình PyTorch & Load weights
# ==========================================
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

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
device = torch.device('cpu')

# Nạp model weights Custom CNN từ models/
model_file = resolve_path('fer2013_model.pth', 'models')
model = EmotionCNN(num_classes=7)
model.load_state_dict(torch.load(model_file, map_location=device))
model.eval()

# Nạp Face Detector từ models/
cascade_file = resolve_path('haarcascade_frontalface_default.xml', 'models')
face_cascade = cv2.CascadeClassifier(cascade_file)

# Nạp YOLOv11 cảm xúc thật từ models/yolo11_best.pt (KHÔNG chạy giả bằng CNN hay yolo11n COCO)
yolo_model = None
yolo_task = None  # 'detect' hoặc 'classify'

EMOTION_ALIAS_MAP = {
    'angry': 'Angry',
    'anger': 'Angry',
    'disgust': 'Disgust',
    'contempt': 'Disgust',
    'fear': 'Fear',
    'happy': 'Happy',
    'happiness': 'Happy',
    'sad': 'Sad',
    'sadness': 'Sad',
    'surprise': 'Surprise',
    'surprised': 'Surprise',
    'neutral': 'Neutral',
}

def normalize_emotion_label(raw_label, cls_id=None):
    """Chuẩn hóa tên lớp cảm xúc từ YOLOv11 về đúng 7 lớp chuẩn của hệ thống."""
    if raw_label is not None:
        key = str(raw_label).strip().lower()
        if key in EMOTION_ALIAS_MAP:
            return EMOTION_ALIAS_MAP[key]
        for em in EMOTIONS:
            if em.lower() == key:
                return em
    if cls_id is not None and 0 <= int(cls_id) < len(EMOTIONS):
        return EMOTIONS[int(cls_id)]
    return 'Neutral'

def get_yolo_model():
    """Chỉ nạp mô hình YOLOv11 cảm xúc đã huấn luyện (models/yolo11_best.pt). Tự động nạp ngay khi file xuất hiện."""
    global yolo_model, yolo_task
    if yolo_model is not None:
        return yolo_model
    best_pt = os.path.abspath(os.path.join(BASE_DIR, '..', 'models', 'yolo11_best.pt'))
    if not os.path.exists(best_pt):
        best_pt = resolve_path('yolo11_best.pt', 'models')
    if not os.path.exists(best_pt):
        return None
    try:
        from ultralytics import YOLO
        loaded = YOLO(best_pt)
        num_classes = len(loaded.names) if isinstance(loaded.names, dict) else 0
        if num_classes > 10:
            print(f"[WARN] {best_pt} có {num_classes} lớp (không phải mô hình 7-8 lớp cảm xúc).")
            return None
        yolo_model = loaded
        yolo_task = getattr(loaded, 'task', 'detect')
        print(f"[AI Server] Đã nạp YOLOv11 cảm xúc thật: {best_pt} (task={yolo_task}, classes={loaded.names})")
        return yolo_model
    except Exception as e:
        print(f"[WARN] Không thể nạp models/yolo11_best.pt: {e}")
        return None

# Bộ cân bằng tương phản CLAHE giúp bắt khuôn mặt nhạy hơn trong phòng thiếu sáng / webcam mờ
clahe_filter = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def detect_faces_fast(gray):
    """Phát hiện khuôn mặt nhạy cho Webcam Realtime & Ảnh Upload:
    - Cân bằng tương phản cục bộ (CLAHE) để bắt mặt tốt khi ánh sáng phòng yếu.
    - Xử lý ở chiều rộng 480px với scaleFactor=1.1, minNeighbors=4 (cân bằng giữa tốc độ ~20ms và độ nhạy cao).
    """
    if face_cascade.empty():
        # Khởi tạo lại bằng đường dẫn встроен của cv2.data.haarcascades (không bị lỗi ký tự tiếng Việt trên Windows)
        fallback_xml = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        face_cascade.load(fallback_xml)

    enhanced = clahe_filter.apply(gray)
    h, w = enhanced.shape[:2]

    if w > 480:
        scale = 480.0 / w
        small = cv2.resize(enhanced, (480, max(1, int(h * scale))))
        raw_faces = face_cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
        if len(raw_faces) == 0:
            # Thử lại ngưỡng nhạy hơn nếu ánh sáng yếu hoặc mặt hơi xa camera
            raw_faces = face_cascade.detectMultiScale(small, scaleFactor=1.08, minNeighbors=3, minSize=(32, 32))
        inv = 1.0 / scale
        return [(int(x * inv), int(y * inv), int(fw * inv), int(fh * inv)) for (x, y, fw, fh) in raw_faces]

    raw_faces = face_cascade.detectMultiScale(enhanced, scaleFactor=1.1, minNeighbors=4, minSize=(28, 28))
    if len(raw_faces) == 0:
        raw_faces = face_cascade.detectMultiScale(enhanced, scaleFactor=1.08, minNeighbors=3, minSize=(24, 24))
    return [(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in raw_faces]

def classify_face_roi_cnn(gray_roi):
    """Phân loại 7 cảm xúc trên vùng mặt grayscale 48x48 bằng Custom CNN (FER-2013)."""
    face_roi = cv2.resize(gray_roi, (48, 48))
    face_tensor = face_roi.astype(np.float32) / 255.0
    face_tensor = (face_tensor - 0.5) / 0.5
    face_tensor = torch.tensor(face_tensor).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(face_tensor)
        probs = torch.softmax(output, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = float(probs[0][pred_idx].item())
    return EMOTIONS[pred_idx], round(confidence * 100, 1)

def run_cnn_inference(frame, gray=None):
    """Nhánh 1 độc lập: Fast Face Detector + Custom CNN (fer2013_model.pth)."""
    if gray is None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces_fast(gray)
    results = []
    for (x, y, w, h) in faces:
        emo, conf = classify_face_roi_cnn(gray[y:y+h, x:x+w])
        results.append({
            'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
            'emotion': emo,
            'confidence': conf,
            'model': 'cnn',
            'model_used': 'cnn'
        })
    return results

def run_yolo11_inference(frame, gray=None, allow_cropped_fallback=False):
    """Nhánh 2 độc lập hoàn toàn: YOLOv11 cảm xúc thật (models/yolo11_best.pt).
    Hỗ trợ cả YOLOv11-Detect (end-to-end box + cảm xúc) và YOLOv11-Classify (phân loại ROI mặt RGB).
    Tuyệt đối KHÔNG gọi lại EmotionCNN.
    """
    ymodel = get_yolo_model()
    if ymodel is None:
        return None

    results = []
    names = ymodel.names

    if yolo_task == 'classify':
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces_fast(gray)
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                face_bgr = frame[y:y+h, x:x+w]
                if face_bgr.size == 0:
                    continue
                pred = ymodel(face_bgr, imgsz=224, verbose=False)[0]
                cls_id = int(pred.probs.top1)
                conf = float(pred.probs.top1conf.item()) * 100.0
                emo = normalize_emotion_label(names.get(cls_id), cls_id)
                results.append({
                    'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
                    'emotion': emo,
                    'confidence': round(conf, 1),
                    'model': 'yolo11',
                    'model_used': 'yolo11'
                })
        elif allow_cropped_fallback or max(frame.shape[:2]) <= 260:
            # Chỉ áp dụng cho ảnh khuôn mặt đã crop sẵn (như ảnh tập Test 48x48 / 96x96 ở Cấp độ 1)
            h_img, w_img = frame.shape[:2]
            pred = ymodel(frame, imgsz=224, verbose=False)[0]
            cls_id = int(pred.probs.top1)
            conf = float(pred.probs.top1conf.item()) * 100.0
            emo = normalize_emotion_label(names.get(cls_id), cls_id)
            results.append({
                'box': {'x': 0, 'y': 0, 'w': int(w_img), 'h': int(h_img)},
                'emotion': emo,
                'confidence': round(conf, 1),
                'model': 'yolo11',
                'model_used': 'yolo11'
            })
    else:
        # YOLOv11-Detect: 1-Stage End-to-End xác định trực tiếp box và 7 lớp cảm xúc
        yolo_preds = ymodel(frame, conf=0.25, imgsz=640, verbose=False)
        boxes = yolo_preds[0].boxes
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item()) * 100.0
            emo = normalize_emotion_label(names.get(cls_id), cls_id)
            results.append({
                'box': {'x': x1, 'y': y1, 'w': max(1, x2 - x1), 'h': max(1, y2 - y1)},
                'emotion': emo,
                'confidence': round(conf, 1),
                'model': 'yolo11',
                'model_used': 'yolo11'
            })

    return results

# ==========================================
# 3. Routes nhận diện AI & Giao diện cũ
# ==========================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/models', methods=['GET', 'OPTIONS'])
def list_models():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    cnn_ready = os.path.exists(resolve_path('fer2013_model.pth', 'models'))
    yolo_ready = get_yolo_model() is not None
    return jsonify({
        'models': [
            {
                'id': 'cnn',
                'name': 'Custom CNN (FER-2013)',
                'weights': 'models/fer2013_model.pth',
                'dataset': 'FER-2013 (48x48 Grayscale)',
                'ready': cnn_ready
            },
            {
                'id': 'yolo11',
                'name': 'YOLOv11 (AffectNet)',
                'weights': 'models/yolo11_best.pt',
                'dataset': 'AffectNet (RGB)',
                'task': yolo_task,
                'ready': yolo_ready,
                'note': None if yolo_ready else 'Chưa có file models/yolo11_best.pt đã huấn luyện 7 cảm xúc. Hãy chạy notebooks/Train_YOLOv11_AffectNet_Colab.ipynb trên Google Colab.'
            }
        ]
    }), 200

@app.route('/predict', methods=['GET', 'POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200

    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400

        model_type = data.get('model_type', 'cnn').lower()
        if model_type not in ('cnn', 'yolo11'):
            return jsonify({'error': f"model_type không hợp lệ: '{model_type}'. Chỉ hỗ trợ 'cnn' hoặc 'yolo11'."}), 400

        t0 = time.perf_counter()

        # Giải mã ảnh từ Base64 do trình duyệt gửi lên
        image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        image_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Invalid image format'}), 400

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if model_type == 'yolo11':
            results = run_yolo11_inference(frame, gray)
            if results is None:
                return jsonify({
                    'error': 'Chưa tìm thấy mô hình YOLOv11 cảm xúc thật (models/yolo11_best.pt). Vui lòng huấn luyện bằng notebooks/Train_YOLOv11_AffectNet_Colab.ipynb và chép yolo11_best.pt vào thư mục models/.',
                    'model_used': 'yolo11',
                    'ready': False
                }), 503
        else:
            results = run_cnn_inference(frame, gray)

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        estimated_fps = round(1000.0 / inference_ms, 1) if inference_ms > 0 else 0.0
        return jsonify({
            'faces': results,
            'model_used': model_type,
            'inference_ms': inference_ms,
            'fps': estimated_fps
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==========================================
# 4. RESTful APIs quản lý Logs & Analytics (MongoDB)
# ==========================================

def normalize_model_group(model_name):
    """Chuẩn hóa tên mô hình về 2 nhóm đối chuẩn chính: 'cnn' hoặc 'yolo11'."""
    if not model_name:
        return 'cnn'
    m = str(model_name).lower()
    if 'yolo' in m:
        return 'yolo11'
    return 'cnn'


@app.route('/api/logs', methods=['POST', 'OPTIONS'])
def save_logs():
    """Lưu batch kết quả nhận diện vào prediction_logs và cập nhật detection_sessions."""
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200

    database = get_db()
    if database is None:
        return jsonify({
            'error': 'MongoDB chưa sẵn sàng. Hãy đảm bảo container emotion_mongodb đang chạy trên port 27017.'
        }), 503

    try:
        data = request.get_json() or {}
        session_id = data.get('session_id')
        user_email = data.get('user_email', 'anonymous@user.com')
        faces = data.get('faces', [])
        payload_model = data.get('model_used') or data.get('model') or 'cnn'
        payload_latency = data.get('inference_ms')

        if not session_id:
            return jsonify({'error': 'session_id là bắt buộc'}), 400

        if not faces:
            return jsonify({'message': 'Không có khuôn mặt nào để lưu', 'inserted_count': 0}), 200

        now_utc = datetime.now(timezone.utc)
        records = []
        for f in faces:
            raw_model = f.get('model_used') or f.get('model') or payload_model
            raw_latency = f.get('inference_ms') if f.get('inference_ms') is not None else payload_latency
            latency_val = round(float(raw_latency), 2) if raw_latency is not None else None
            records.append({
                'session_id': session_id,
                'user_email': user_email,
                'timestamp': now_utc,
                'emotion': f.get('emotion', 'Neutral'),
                'confidence': float(f.get('confidence', 0.0)),
                'model_used': str(raw_model).lower(),
                'inference_ms': latency_val,
                'box': f.get('box', {})
            })

        # Batch insert vào collection prediction_logs
        insert_res = database['prediction_logs'].insert_many(records)
        inserted_count = len(insert_res.inserted_ids)

        # Cập nhật thông tin phiên vào detection_sessions (upsert)
        database['detection_sessions'].update_one(
            {'session_id': session_id},
            {
                '$setOnInsert': {
                    'session_id': session_id,
                    'user_email': user_email,
                    'created_at': now_utc
                },
                '$set': {
                    'last_active': now_utc,
                    'user_email': user_email,
                    'last_model': str(payload_model).lower()
                },
                '$inc': {
                    'total_logs': inserted_count
                }
            },
            upsert=True
        )

        return jsonify({
            'status': 'success',
            'session_id': session_id,
            'inserted_count': inserted_count
        }), 201

    except Exception as e:
        return jsonify({'error': f'Lỗi lưu log: {str(e)}'}), 500


@app.route('/api/sessions', methods=['GET', 'OPTIONS'])
def get_sessions():
    """Trả về danh sách 10 phiên gần nhất sắp xếp giảm dần theo thời gian tạo."""
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200

    database = get_db()
    if database is None:
        return jsonify({
            'error': 'MongoDB chưa sẵn sàng. Vui lòng kiểm tra Docker.',
            'sessions': []
        }), 503

    try:
        sessions_cursor = database['detection_sessions'].find(
            {}, {'_id': 0}
        ).sort('created_at', -1).limit(10)

        sessions = list(sessions_cursor)
        return jsonify({'sessions': serialize_doc(sessions)}), 200
    except Exception as e:
        return jsonify({'error': f'Lỗi lấy danh sách phiên: {str(e)}', 'sessions': []}), 500


@app.route('/api/analytics/<session_id>', methods=['GET', 'OPTIONS'])
def get_analytics(session_id):
    """
    Trả về dữ liệu phân tích bằng MongoDB Aggregation Pipeline:
    - distribution: Số lượng 7 cảm xúc
    - timeline: 50 bản ghi gần nhất (timestamp, emotion, confidence, model_used, inference_ms) theo chiều thời gian tăng dần
    - summary: total_logs, dominant_emotion, avg_confidence, avg_latency_ms (tổng & tách riêng CNN vs YOLOv11)
    """
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200

    empty_model_stats = {
        'cnn': {'count': 0, 'avg_latency_ms': 0.0, 'fps': 0.0, 'avg_confidence': 0.0},
        'yolo11': {'count': 0, 'avg_latency_ms': 0.0, 'fps': 0.0, 'avg_confidence': 0.0}
    }

    database = get_db()
    if database is None:
        return jsonify({
            'error': 'MongoDB chưa sẵn sàng',
            'distribution': {em: 0 for em in EMOTIONS},
            'timeline': [],
            'total_logs': 0,
            'dominant_emotion': None,
            'avg_confidence': 0.0,
            'avg_latency_ms': 0.0,
            'summary': {
                'total_logs': 0,
                'dominant_emotion': None,
                'avg_confidence': 0.0,
                'avg_latency_ms': {
                    'overall': 0.0,
                    'cnn': 0.0,
                    'yolo11': 0.0
                },
                'model_comparison': empty_model_stats
            }
        }), 503

    try:
        match_query = {}
        if session_id and session_id.lower() != 'all':
            match_query['session_id'] = session_id

        # 1. Emotion distribution via Aggregation Pipeline
        pipeline = [
            {'$match': match_query},
            {'$group': {'_id': '$emotion', 'count': {'$sum': 1}}}
        ]
        agg_results = list(database['prediction_logs'].aggregate(pipeline))

        distribution = {em: 0 for em in EMOTIONS}
        for item in agg_results:
            em = item.get('_id')
            if em in distribution:
                distribution[em] = item['count']
            elif em:
                distribution[em] = item['count']

        total_logs = sum(distribution.values())

        # 2. Timeline: 50 bản ghi gần nhất đầy đủ model_used & inference_ms
        timeline_docs = list(
            database['prediction_logs']
            .find(
                match_query,
                {'_id': 0, 'timestamp': 1, 'emotion': 1, 'confidence': 1, 'model_used': 1, 'inference_ms': 1}
            )
            .sort('timestamp', -1)
            .limit(50)
        )
        timeline_docs.reverse()
        for doc in timeline_docs:
            doc['model_used'] = doc.get('model_used') or 'cnn'
            doc['inference_ms'] = round(float(doc['inference_ms']), 2) if doc.get('inference_ms') is not None else None

        # 3. Dominant Emotion
        dominant_emotion = None
        if total_logs > 0:
            dominant_emotion = max(distribution, key=distribution.get)

        # 4. Overall Average Confidence & Average Latency
        avg_confidence = 0.0
        overall_avg_latency = 0.0
        if total_logs > 0:
            overall_pipeline = [
                {'$match': match_query},
                {
                    '$group': {
                        '_id': None,
                        'avg_conf': {'$avg': '$confidence'},
                        'avg_lat': {'$avg': '$inference_ms'}
                    }
                }
            ]
            overall_res = list(database['prediction_logs'].aggregate(overall_pipeline))
            if overall_res:
                if overall_res[0].get('avg_conf') is not None:
                    avg_confidence = round(float(overall_res[0]['avg_conf']), 1)
                if overall_res[0].get('avg_lat') is not None:
                    overall_avg_latency = round(float(overall_res[0]['avg_lat']), 2)

        # 5. Model Comparison Aggregation (tách riêng CNN vs YOLOv11)
        model_comparison = {
            'cnn': {'count': 0, 'avg_latency_ms': 0.0, 'fps': 0.0, 'avg_confidence': 0.0},
            'yolo11': {'count': 0, 'avg_latency_ms': 0.0, 'fps': 0.0, 'avg_confidence': 0.0}
        }
        if total_logs > 0:
            model_pipeline = [
                {'$match': match_query},
                {
                    '$project': {
                        'confidence': 1,
                        'inference_ms': 1,
                        'model_group': {
                            '$cond': [
                                {
                                    '$regexMatch': {
                                        'input': {'$ifNull': ['$model_used', 'cnn']},
                                        'regex': 'yolo',
                                        'options': 'i'
                                    }
                                },
                                'yolo11',
                                'cnn'
                            ]
                        }
                    }
                },
                {
                    '$group': {
                        '_id': '$model_group',
                        'count': {'$sum': 1},
                        'avg_conf': {'$avg': '$confidence'},
                        'avg_lat': {'$avg': '$inference_ms'}
                    }
                }
            ]
            model_res = list(database['prediction_logs'].aggregate(model_pipeline))
            for item in model_res:
                grp = item.get('_id')
                if grp in model_comparison:
                    avg_lat = round(float(item['avg_lat']), 2) if item.get('avg_lat') is not None else 0.0
                    avg_conf = round(float(item['avg_conf']), 1) if item.get('avg_conf') is not None else 0.0
                    fps_val = round(1000.0 / avg_lat, 1) if avg_lat > 0 else 0.0
                    model_comparison[grp] = {
                        'count': int(item.get('count', 0)),
                        'avg_latency_ms': avg_lat,
                        'fps': fps_val,
                        'avg_confidence': avg_conf
                    }

        summary = {
            'total_logs': total_logs,
            'dominant_emotion': dominant_emotion,
            'avg_confidence': avg_confidence,
            'avg_latency_ms': {
                'overall': overall_avg_latency,
                'cnn': model_comparison['cnn']['avg_latency_ms'],
                'yolo11': model_comparison['yolo11']['avg_latency_ms']
            },
            'model_comparison': model_comparison
        }

        return jsonify({
            'session_id': session_id,
            'total_logs': total_logs,
            'dominant_emotion': dominant_emotion,
            'avg_confidence': avg_confidence,
            'avg_latency_ms': overall_avg_latency,
            'summary': summary,
            'distribution': distribution,
            'timeline': serialize_doc(timeline_docs)
        }), 200

    except Exception as e:
        return jsonify({'error': f'Lỗi phân tích dữ liệu: {str(e)}'}), 500


# ==========================================
# 5. API CẤP ĐỘ 1: Kiểm thử trên tập Test chưa huấn luyện (Ground Truth Đúng/Sai)
# ==========================================

def get_test_dataset_root():
    candidates = [
        os.path.join(BASE_DIR, '..', 'test_dataset'),
        os.path.join(BASE_DIR, 'test_dataset'),
        'test_dataset',
    ]
    for p in candidates:
        if os.path.isdir(p):
            return os.path.abspath(p)
    return os.path.abspath(os.path.join(BASE_DIR, '..', 'test_dataset'))


def scan_test_dataset():
    """Quét toàn bộ ảnh có nhãn trong test_dataset/<Emotion>/*."""
    root = get_test_dataset_root()
    samples = []
    counts = {em: 0 for em in EMOTIONS}
    if not os.path.isdir(root):
        return root, samples, counts

    for em in EMOTIONS:
        em_dir = os.path.join(root, em)
        if not os.path.isdir(em_dir):
            continue
        files = []
        for pat in ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp'):
            files.extend(glob.glob(os.path.join(em_dir, pat)))
        files = sorted(files)
        counts[em] = len(files)
        for fp in files:
            fname = os.path.basename(fp)
            samples.append({
                'id': f'{em}/{fname}',
                'filename': fname,
                'ground_truth': em,
                'path': fp
            })
    return root, samples, counts


@app.route('/api/test-dataset', methods=['GET', 'OPTIONS'])
def list_test_dataset():
    """Trả về danh sách ảnh tập Test chưa huấn luyện cho giao diện Cấp độ 1."""
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    root, samples, counts = scan_test_dataset()
    public_samples = [
        {'id': s['id'], 'filename': s['filename'], 'ground_truth': s['ground_truth']}
        for s in samples
    ]
    return jsonify({
        'test_dir': 'test_dataset/',
        'total': len(public_samples),
        'counts_by_emotion': counts,
        'samples': public_samples
    }), 200


@app.route('/api/test-dataset/evaluate', methods=['POST', 'OPTIONS'])
def evaluate_test_sample():
    """
    Cấp độ 1: Chọn hoặc Random 1 ảnh từ test_dataset/ chưa huấn luyện,
    chạy độc lập Custom CNN & YOLOv11, đối chiếu với Ground Truth (Đúng/Sai).
    """
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200

    try:
        data = request.get_json() or {}
        sample_id = data.get('sample_id')
        emotion_filter = data.get('emotion_filter', 'all')

        _, samples, _ = scan_test_dataset()
        if not samples:
            return jsonify({
                'error': 'Thư mục test_dataset/ chưa có ảnh kiểm thử thật. Vui lòng chép ảnh vào 7 thư mục con trong test_dataset/ hoặc giải nén gói từ Google Colab.'
            }), 404

        chosen = None
        if sample_id:
            for s in samples:
                if s['id'] == sample_id:
                    chosen = s
                    break
        if chosen is None:
            pool = samples
            if emotion_filter and emotion_filter.lower() != 'all':
                filtered = [s for s in samples if s['ground_truth'].lower() == emotion_filter.lower()]
                if filtered:
                    pool = filtered
            chosen = random.choice(pool)

        try:
            img_bytes = np.fromfile(chosen['path'], dtype=np.uint8)
            frame = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        except Exception:
            frame = None
        if frame is None:
            return jsonify({'error': f"Không đọc được file ảnh: {chosen['id']}"}), 500

        # Mã hóa ảnh gốc sang Data URL để hiển thị trên Frontend
        ok, buf = cv2.imencode('.jpg', frame)
        img_b64 = 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('utf-8') if ok else ''

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ground_truth = chosen['ground_truth']

        # 1. Đánh giá độc lập nhánh Custom CNN (FER-2013)
        t0_cnn = time.perf_counter()
        cnn_faces = run_cnn_inference(frame, gray)
        if cnn_faces:
            best_cnn = max(cnn_faces, key=lambda x: x['confidence'])
            cnn_pred, cnn_conf = best_cnn['emotion'], best_cnn['confidence']
        else:
            # Nếu ảnh tập Test là ảnh khuôn mặt đã crop sẵn (VD: 48x48 FER-2013)
            cnn_pred, cnn_conf = classify_face_roi_cnn(gray)
        cnn_ms = round((time.perf_counter() - t0_cnn) * 1000.0, 2)
        cnn_fps = round(1000.0 / cnn_ms, 1) if cnn_ms > 0 else 0.0

        cnn_eval = {
            'ready': True,
            'predicted': cnn_pred,
            'confidence': cnn_conf,
            'is_correct': cnn_pred == ground_truth,
            'inference_ms': cnn_ms,
            'fps': cnn_fps
        }

        # 2. Đánh giá độc lập nhánh YOLOv11 cảm xúc thật (models/yolo11_best.pt)
        t0_yolo = time.perf_counter()
        yolo_faces = run_yolo11_inference(frame, gray, allow_cropped_fallback=True)
        if yolo_faces is None:
            yolo_eval = {
                'ready': False,
                'predicted': None,
                'confidence': 0.0,
                'is_correct': None,
                'inference_ms': 0.0,
                'fps': 0.0,
                'note': 'Chưa có file models/yolo11_best.pt đã huấn luyện 7 cảm xúc.'
            }
        else:
            yolo_ms = round((time.perf_counter() - t0_yolo) * 1000.0, 2)
            yolo_fps = round(1000.0 / yolo_ms, 1) if yolo_ms > 0 else 0.0
            if yolo_faces:
                best_y = max(yolo_faces, key=lambda x: x['confidence'])
                y_pred, y_conf = best_y['emotion'], best_y['confidence']
            else:
                y_pred, y_conf = None, 0.0
            yolo_eval = {
                'ready': True,
                'predicted': y_pred,
                'confidence': y_conf,
                'is_correct': (y_pred == ground_truth) if y_pred else False,
                'inference_ms': yolo_ms,
                'fps': yolo_fps
            }

        return jsonify({
            'sample_id': chosen['id'],
            'filename': chosen['filename'],
            'ground_truth': ground_truth,
            'image_data': img_b64,
            'cnn': cnn_eval,
            'yolo11': yolo_eval
        }), 200

    except Exception as e:
        return jsonify({'error': f'Lỗi kiểm thử Cấp độ 1: {str(e)}'}), 500


if __name__ == '__main__':
    print("[AI Server] Flask AI & MongoDB API server started at http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
