import sys
import os
import glob
import time
import base64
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
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
EMOTION_ALIAS = {
    'angry': 'Angry', 'anger': 'Angry', 'disgust': 'Disgust', 'contempt': 'Disgust',
    'fear': 'Fear', 'happy': 'Happy', 'happiness': 'Happy', 'sad': 'Sad',
    'sadness': 'Sad', 'surprise': 'Surprise', 'surprised': 'Surprise', 'neutral': 'Neutral',
}

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

@app.after_request
def after_request(res):
    res.headers['Access-Control-Allow-Origin'] = '*'
    res.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
    res.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    return res

def resolve_model(filename):
    for p in (os.path.join(ROOT_DIR, 'models', filename), os.path.join(ROOT_DIR, filename), filename):
        if os.path.exists(p):
            try:
                return os.path.relpath(p)
            except Exception:
                return p
    return filename

# --- MongoDB Connection ---
MONGO_URI = os.getenv('MONGO_URI', 'mongodb://admin:password123@localhost:27017/emotion_db?authSource=admin')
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
    for uri in (MONGO_URI, 'mongodb://localhost:27017/emotion_db'):
        try:
            mongo_client = MongoClient(uri, serverSelectionTimeoutMS=1500, tz_aware=True)
            mongo_client.admin.command('ping')
            db = mongo_client['emotion_db']
            return db
        except Exception:
            continue
    return None

def serialize_doc(obj):
    if isinstance(obj, list):
        return [serialize_doc(x) for x in obj]
    if isinstance(obj, dict):
        return {k: serialize_doc(v) for k, v in obj.items() if k != '_id'}
    if isinstance(obj, datetime):
        return (obj.replace(tzinfo=timezone.utc) if obj.tzinfo is None else obj).isoformat()
    return obj

# --- Model 1: Custom CNN (FER-2013) + Fast Face Detector ---
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(128 * 6 * 6, 256), nn.ReLU(),
            nn.Dropout(0.4), nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.features(x).view(x.size(0), -1))

device = torch.device('cpu')
model = EmotionCNN(7)
model.load_state_dict(torch.load(resolve_model('fer2013_model.pth'), map_location=device))
model.eval()

face_cascade = cv2.CascadeClassifier(resolve_model('haarcascade_frontalface_default.xml'))
if face_cascade.empty():
    face_cascade.load(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
clahe_filter = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# --- Model 2: Independent YOLOv11 (AffectNet) ---
yolo_model = None
yolo_task = None

def get_yolo_model():
    global yolo_model, yolo_task
    if yolo_model is not None:
        return yolo_model
    best_pt = os.path.join(ROOT_DIR, 'models', 'yolo11_best.pt')
    if not os.path.exists(best_pt):
        return None
    try:
        from ultralytics import YOLO
        loaded = YOLO(best_pt)
        if isinstance(loaded.names, dict) and len(loaded.names) > 10:
            return None
        yolo_model = loaded
        yolo_task = getattr(loaded, 'task', 'detect')
        return yolo_model
    except Exception:
        return None

def normalize_emotion(raw_label, cls_id=None):
    if raw_label is not None:
        mapped = EMOTION_ALIAS.get(str(raw_label).strip().lower())
        if mapped:
            return mapped
    return EMOTIONS[int(cls_id)] if cls_id is not None and 0 <= int(cls_id) < 7 else 'Neutral'

def detect_faces_fast(gray):
    enhanced = clahe_filter.apply(gray)
    h, w = enhanced.shape[:2]
    scale = 480.0 / w if w > 480 else 1.0
    target = cv2.resize(enhanced, (480, max(1, int(h * scale)))) if scale < 1.0 else enhanced
    faces = face_cascade.detectMultiScale(target, scaleFactor=1.1, minNeighbors=4, minSize=(32, 32))
    if len(faces) == 0:
        faces = face_cascade.detectMultiScale(target, scaleFactor=1.08, minNeighbors=3, minSize=(24, 24))
    inv = 1.0 / scale
    return [(int(x * inv), int(y * inv), int(fw * inv), int(fh * inv)) for (x, y, fw, fh) in faces]

def classify_roi_cnn(gray_roi):
    roi = (cv2.resize(gray_roi, (48, 48)).astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = torch.tensor(roi).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)
        idx = int(torch.argmax(probs, dim=1).item())
        return EMOTIONS[idx], round(float(probs[0][idx].item()) * 100, 1)

def run_cnn_inference(frame, gray=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if gray is None else gray
    out = []
    for (x, y, w, h) in detect_faces_fast(gray):
        emo, conf = classify_roi_cnn(gray[y:y+h, x:x+w])
        out.append({'box': {'x': x, 'y': y, 'w': w, 'h': h}, 'emotion': emo, 'confidence': conf, 'model': 'cnn', 'model_used': 'cnn'})
    return out

def run_yolo11_inference(frame, gray=None, allow_cropped_fallback=False):
    ymodel = get_yolo_model()
    if ymodel is None:
        return None
    names, out = ymodel.names, []
    if yolo_task == 'classify':
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if gray is None else gray
        faces = detect_faces_fast(gray)
        boxes = faces if len(faces) > 0 else ([(0, 0, frame.shape[1], frame.shape[0])] if allow_cropped_fallback or max(frame.shape[:2]) <= 260 else [])
        for (x, y, w, h) in boxes:
            roi = frame[y:y+h, x:x+w]
            if roi.size == 0:
                continue
            pred = ymodel(roi, imgsz=224, verbose=False)[0]
            cid = int(pred.probs.top1)
            out.append({'box': {'x': x, 'y': y, 'w': w, 'h': h}, 'emotion': normalize_emotion(names.get(cid), cid),
                        'confidence': round(float(pred.probs.top1conf.item()) * 100, 1), 'model': 'yolo11', 'model_used': 'yolo11'})
    else:
        for b in ymodel(frame, conf=0.25, imgsz=640, verbose=False)[0].boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            cid = int(b.cls[0].item())
            out.append({'box': {'x': x1, 'y': y1, 'w': max(1, x2 - x1), 'h': max(1, y2 - y1)},
                        'emotion': normalize_emotion(names.get(cid), cid),
                        'confidence': round(float(b.conf[0].item()) * 100, 1), 'model': 'yolo11', 'model_used': 'yolo11'})
    return out

# --- API Routes ---
@app.route('/')
def health():
    return jsonify({'status': 'ok', 'service': 'EmotionAI Flask Server (:5000)'})

@app.route('/api/models', methods=['GET', 'OPTIONS'])
def list_models():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    return jsonify({'models': [
        {'id': 'cnn', 'name': 'Custom CNN (FER-2013)', 'weights': 'models/fer2013_model.pth', 'ready': True},
        {'id': 'yolo11', 'name': 'YOLOv11 (AffectNet)', 'weights': 'models/yolo11_best.pt', 'ready': get_yolo_model() is not None},
    ]}), 200

@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    try:
        data = request.get_json() or {}
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        model_type = str(data.get('model_type', 'cnn')).lower()
        if model_type not in ('cnn', 'yolo11'):
            return jsonify({'error': f"Invalid model_type: {model_type}"}), 400
        t0 = time.perf_counter()
        raw = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(raw), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'error': 'Invalid image format'}), 400
        faces = run_yolo11_inference(frame) if model_type == 'yolo11' else run_cnn_inference(frame)
        if faces is None:
            return jsonify({'error': 'Missing models/yolo11_best.pt', 'ready': False}), 503
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return jsonify({'faces': faces, 'model_used': model_type, 'inference_ms': ms, 'fps': round(1000.0 / ms, 1) if ms > 0 else 0.0})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/logs', methods=['POST', 'OPTIONS'])
def save_logs():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    database = get_db()
    if database is None:
        return jsonify({'error': 'MongoDB chưa sẵn sàng trên port 27017.'}), 503
    try:
        data = request.get_json() or {}
        sid, faces = data.get('session_id'), data.get('faces', [])
        if not sid:
            return jsonify({'error': 'session_id là bắt buộc'}), 400
        if not faces:
            return jsonify({'inserted_count': 0}), 200
        now = datetime.now(timezone.utc)
        m_default, lat_default = str(data.get('model_used', 'cnn')).lower(), data.get('inference_ms')
        records = [{
            'session_id': sid, 'timestamp': now, 'emotion': f.get('emotion', 'Neutral'),
            'confidence': float(f.get('confidence', 0.0)),
            'model_used': str(f.get('model_used') or m_default).lower(),
            'inference_ms': round(float(f['inference_ms']), 2) if f.get('inference_ms') is not None else (round(float(lat_default), 2) if lat_default is not None else None),
            'box': f.get('box', {}),
        } for f in faces]
        count = len(database['prediction_logs'].insert_many(records).inserted_ids)
        database['detection_sessions'].update_one(
            {'session_id': sid},
            {'$setOnInsert': {'session_id': sid, 'created_at': now}, '$set': {'last_active': now, 'last_model': m_default}, '$inc': {'total_logs': count}},
            upsert=True,
        )
        return jsonify({'status': 'success', 'session_id': sid, 'inserted_count': count}), 201
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sessions', methods=['GET', 'OPTIONS'])
def get_sessions():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    database = get_db()
    if database is None:
        return jsonify({'error': 'MongoDB chưa sẵn sàng', 'sessions': []}), 503
    sessions = list(database['detection_sessions'].find({}, {'_id': 0}).sort('last_active', -1).limit(10))
    return jsonify({'sessions': serialize_doc(sessions)}), 200

@app.route('/api/analytics/<session_id>', methods=['GET', 'OPTIONS'])
def get_analytics(session_id):
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    empty_comp = {'cnn': {'count': 0, 'avg_latency_ms': 0.0, 'fps': 0.0, 'avg_confidence': 0.0},
                  'yolo11': {'count': 0, 'avg_latency_ms': 0.0, 'fps': 0.0, 'avg_confidence': 0.0}}
    database = get_db()
    if database is None:
        return jsonify({'error': 'MongoDB chưa sẵn sàng', 'distribution': {e: 0 for e in EMOTIONS}, 'timeline': [],
                        'total_logs': 0, 'dominant_emotion': None, 'avg_confidence': 0.0, 'avg_latency_ms': 0.0,
                        'summary': {'model_comparison': empty_comp}}), 503
    match_q = {} if not session_id or session_id.lower() == 'all' else {'session_id': session_id}
    dist = {e: 0 for e in EMOTIONS}
    for row in database['prediction_logs'].aggregate([{'$match': match_q}, {'$group': {'_id': '$emotion', 'count': {'$sum': 1}}}]):
        if row.get('_id'):
            dist[row['_id']] = row['count']
    total = sum(dist.values())
    timeline = list(database['prediction_logs'].find(match_q, {'_id': 0, 'timestamp': 1, 'emotion': 1, 'confidence': 1, 'model_used': 1, 'inference_ms': 1}).sort('timestamp', -1).limit(50))
    timeline.reverse()
    avg_conf, avg_lat = 0.0, 0.0
    if total > 0:
        ov = list(database['prediction_logs'].aggregate([{'$match': match_q}, {'$group': {'_id': None, 'c': {'$avg': '$confidence'}, 'l': {'$avg': '$inference_ms'}}}]))
        if ov:
            avg_conf = round(float(ov[0]['c'] or 0), 1)
            avg_lat = round(float(ov[0]['l'] or 0), 2)
        for row in database['prediction_logs'].aggregate([
            {'$match': match_q},
            {'$project': {'confidence': 1, 'inference_ms': 1, 'grp': {'$cond': [{'$regexMatch': {'input': {'$ifNull': ['$model_used', 'cnn']}, 'regex': 'yolo', 'options': 'i'}}, 'yolo11', 'cnn']}}},
            {'$group': {'_id': '$grp', 'count': {'$sum': 1}, 'c': {'$avg': '$confidence'}, 'l': {'$avg': '$inference_ms'}}},
        ]):
            if row['_id'] in empty_comp:
                lat = round(float(row['l'] or 0), 2)
                empty_comp[row['_id']] = {'count': int(row['count']), 'avg_latency_ms': lat, 'fps': round(1000.0 / lat, 1) if lat > 0 else 0.0, 'avg_confidence': round(float(row['c'] or 0), 1)}
    return jsonify({
        'session_id': session_id, 'total_logs': total, 'dominant_emotion': max(dist, key=dist.get) if total > 0 else None,
        'avg_confidence': avg_conf, 'avg_latency_ms': avg_lat,
        'summary': {'total_logs': total, 'avg_confidence': avg_conf, 'model_comparison': empty_comp},
        'distribution': dist, 'timeline': serialize_doc(timeline),
    }), 200

# --- Level 1 API: Ground-Truth Test Dataset ---
def scan_test_dataset():
    root = os.path.join(ROOT_DIR, 'test_dataset')
    samples, counts = [], {e: 0 for e in EMOTIONS}
    if not os.path.isdir(root):
        return samples, counts
    for em in EMOTIONS:
        em_dir = os.path.join(root, em)
        if not os.path.isdir(em_dir):
            continue
        files = sorted(sum([glob.glob(os.path.join(em_dir, ext)) for ext in ('*.jpg', '*.jpeg', '*.png', '*.webp')], []))
        counts[em] = len(files)
        for fp in files:
            samples.append({'id': f'{em}/{os.path.basename(fp)}', 'filename': os.path.basename(fp), 'ground_truth': em, 'path': fp})
    return samples, counts

@app.route('/api/test-dataset', methods=['GET', 'OPTIONS'])
def list_test_dataset():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    samples, counts = scan_test_dataset()
    return jsonify({'total': len(samples), 'counts_by_emotion': counts,
                    'samples': [{k: s[k] for k in ('id', 'filename', 'ground_truth')} for s in samples]}), 200

@app.route('/api/test-dataset/evaluate', methods=['POST', 'OPTIONS'])
def evaluate_test_sample():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    data = request.get_json() or {}
    samples, _ = scan_test_dataset()
    if not samples:
        return jsonify({'error': 'Thư mục test_dataset/ chưa có ảnh kiểm thử.'}), 404
    chosen = next((s for s in samples if s['id'] == data.get('sample_id')), None)
    if chosen is None:
        ef = str(data.get('emotion_filter', 'all')).lower()
        pool = [s for s in samples if s['ground_truth'].lower() == ef] if ef != 'all' else samples
        chosen = random.choice(pool or samples)
    frame = cv2.imdecode(np.fromfile(chosen['path'], dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({'error': f"Không đọc được ảnh {chosen['id']}"}), 500
    ok, buf = cv2.imencode('.jpg', frame)
    img_b64 = 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode() if ok else ''
    gray, gt = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), chosen['ground_truth']

    t0 = time.perf_counter()
    cnn_res = run_cnn_inference(frame, gray)
    c_pred, c_conf = (max(cnn_res, key=lambda x: x['confidence'])['emotion'], max(cnn_res, key=lambda x: x['confidence'])['confidence']) if cnn_res else classify_roi_cnn(gray)
    c_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    y_res = run_yolo11_inference(frame, gray, allow_cropped_fallback=True)
    if y_res is None:
        yolo_eval = {'ready': False, 'note': 'Chưa có models/yolo11_best.pt'}
    else:
        y_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        best_y = max(y_res, key=lambda x: x['confidence']) if y_res else {}
        yp = best_y.get('emotion')
        yolo_eval = {'ready': True, 'predicted': yp, 'confidence': best_y.get('confidence', 0.0), 'is_correct': yp == gt,
                     'inference_ms': y_ms, 'fps': round(1000.0 / y_ms, 1) if y_ms > 0 else 0.0}

    return jsonify({'sample_id': chosen['id'], 'filename': chosen['filename'], 'ground_truth': gt, 'image_data': img_b64,
                    'cnn': {'ready': True, 'predicted': c_pred, 'confidence': c_conf, 'is_correct': c_pred == gt,
                            'inference_ms': c_ms, 'fps': round(1000.0 / c_ms, 1) if c_ms > 0 else 0.0},
                    'yolo11': yolo_eval}), 200

if __name__ == '__main__':
    print("[AI Server] Flask AI & MongoDB API server started at http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
