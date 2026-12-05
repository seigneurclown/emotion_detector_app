import sys
import base64
import os
import time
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
    """Tự động tìm kiếm file trong subfolder, thư mục hiện tại, hoặc thư mục cha.
    Ưu tiên đường dẫn tương đối để tránh lỗi OpenCV trên Windows với ký tự có dấu.
    """
    candidates = [
        os.path.join(subfolder, filename),
        os.path.join('..', subfolder, filename),
        os.path.join(BASE_DIR, subfolder, filename),
        os.path.join(BASE_DIR, '..', subfolder, filename),
        filename
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return os.path.relpath(p)
            except Exception:
                return p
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

# Nạp YOLOv11 model (lazy load để khởi động server nhanh và an toàn)
yolo_model = None
yolo_is_emotion_finetuned = False

def get_yolo_model():
    global yolo_model, yolo_is_emotion_finetuned
    if yolo_model is not None:
        return yolo_model
    try:
        from ultralytics import YOLO
        best_pt = resolve_path('yolo11_best.pt', 'models')
        base_pt = resolve_path('yolo11n.pt', 'models')
        if os.path.exists(best_pt):
            yolo_model = YOLO(best_pt)
            yolo_is_emotion_finetuned = True
        elif os.path.exists(base_pt):
            yolo_model = YOLO(base_pt)
            yolo_is_emotion_finetuned = False
        return yolo_model
    except Exception as e:
        print(f"[WARN] Không thể nạp YOLOv11: {e}")
        return None

def classify_face_roi(gray_roi):
    """Phân loại 7 cảm xúc trên vùng mặt grayscale bằng EmotionCNN."""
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
    best_exists = os.path.exists(resolve_path('yolo11_best.pt', 'models'))
    return jsonify({
        'models': [
            {
                'id': 'cnn',
                'name': 'Custom CNN (FER-2013)',
                'weights': 'fer2013_model.pth',
                'dataset': 'FER-2013 (48x48)'
            },
            {
                'id': 'yolo11',
                'name': 'YOLOv11 + Emotion (AffectNet)',
                'weights': 'yolo11_best.pt' if best_exists else 'yolo11n.pt',
                'dataset': 'AffectNet (640x640)'
            },
            {
                'id': 'yolo11_all',
                'name': 'YOLOv11 Multi-Object & Emotion (Webcam Project)',
                'weights': 'yolo11n.pt',
                'dataset': 'COCO 80 Classes + FER-2013'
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
        t0 = time.perf_counter()

        # Giải mã ảnh từ Base64 do trình duyệt gửi lên (Webcam hoặc Ảnh Upload)
        image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        image_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Invalid image format'}), 400

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        results = []
        objects_detected = []

        if model_type in ('yolo11', 'yolo11_all'):
            ymodel = get_yolo_model()
            if ymodel is not None:
                yolo_preds = ymodel(frame, conf=0.25, imgsz=640, verbose=False)
                boxes = yolo_preds[0].boxes
                names = ymodel.names

                if yolo_is_emotion_finetuned and model_type == 'yolo11':
                    # Nếu dùng yolo11_best.pt đã train trực tiếp 7 lớp cảm xúc
                    for box in boxes:
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item()) * 100.0
                        emotion_label = names.get(cls_id, 'Neutral')
                        if emotion_label not in EMOTIONS and 0 <= cls_id < len(EMOTIONS):
                            emotion_label = EMOTIONS[cls_id]
                        results.append({
                            'box': {'x': x1, 'y': y1, 'w': max(1, x2 - x1), 'h': max(1, y2 - y1)},
                            'emotion': emotion_label,
                            'confidence': round(conf, 1),
                            'model': 'yolo11',
                            'type': 'emotion'
                        })
                else:
                    # 1. Nhận diện cảm xúc khuôn mặt
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5)
                    if len(faces) > 0:
                        for (x, y, w, h) in faces:
                            emo, conf = classify_face_roi(gray[y:y+h, x:x+w])
                            results.append({
                                'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
                                'emotion': emo,
                                'confidence': conf,
                                'model': model_type,
                                'type': 'emotion'
                            })

                    # 2. Xử lý các bounding box của YOLOv11
                    for box in boxes:
                        cls_id = int(box.cls[0].item())
                        conf = round(float(box.conf[0].item()) * 100.0, 1)
                        obj_name = names.get(cls_id, f'class_{cls_id}')
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                        w_box = max(1, x2 - x1)
                        h_box = max(1, y2 - y1)

                        # Nếu chưa tìm thấy mặt bằng Haar mà YOLOv11 phát hiện person (cls_id == 0)
                        if cls_id == 0 and len(faces) == 0:
                            head_h = max(1, int(h_box * 0.45))
                            roi = gray[max(0, y1):min(gray.shape[0], y1 + head_h), max(0, x1):min(gray.shape[1], x2)]
                            if roi.size > 0:
                                emo, emo_conf = classify_face_roi(roi)
                                results.append({
                                    'box': {'x': x1, 'y': y1, 'w': w_box, 'h': head_h},
                                    'emotion': emo,
                                    'confidence': emo_conf,
                                    'model': model_type,
                                    'type': 'emotion'
                                })

                        # Nếu ở chế độ yolo11_all (giữ nguyên tính năng nhận diện đa vật thể của project webcam)
                        if model_type == 'yolo11_all':
                            objects_detected.append({
                                'box': {'x': x1, 'y': y1, 'w': w_box, 'h': h_box},
                                'label': obj_name,
                                'confidence': conf,
                                'type': 'object'
                            })

        if model_type == 'cnn' or (model_type in ('yolo11', 'yolo11_all') and get_yolo_model() is None):
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
            for (x, y, w, h) in faces:
                emo, conf = classify_face_roi(gray[y:y+h, x:x+w])
                results.append({
                    'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
                    'emotion': emo,
                    'confidence': conf,
                    'model': 'cnn',
                    'type': 'emotion'
                })

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        estimated_fps = round(1000.0 / inference_ms, 1) if inference_ms > 0 else 0.0
        return jsonify({
            'faces': results,
            'objects': objects_detected,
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


if __name__ == '__main__':
    print("[AI Server] Flask AI & MongoDB API server started at http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
