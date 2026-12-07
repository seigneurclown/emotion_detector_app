# ==========================================================
# YOLO11 REAL-TIME WEBCAM EMOTION DETECTION (Độc lập với Custom CNN)
# Yêu cầu: models/yolo11_best.pt đã được huấn luyện 7 cảm xúc trên AffectNet
# ==========================================================
import os
import time
import cv2
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))


def main():
    best_model_path = os.path.join(ROOT_DIR, 'models', 'yolo11_best.pt')
    if not os.path.exists(best_model_path):
        print("[LỖI] Chưa tìm thấy models/yolo11_best.pt (mô hình YOLOv11 cảm xúc thật).")
        print("Vui lòng chạy notebooks/Train_YOLOv11_AffectNet_Colab.ipynb trên Google Colab")
        print("và chép file yolo11_best.pt vào thư mục models/.")
        return

    model = YOLO(best_model_path)
    task = getattr(model, 'task', 'detect')
    print(f"=== YOLOv11 Real-Time Emotion Webcam (task={task}) | Nhấn 'q' để thoát ===")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không thể mở webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        if task == 'classify':
            res = model(frame, imgsz=224, verbose=False)[0]
            cls_id = int(res.probs.top1)
            conf = float(res.probs.top1conf.item()) * 100.0
            label = f"{model.names[cls_id]} ({conf:.1f}%)"
            annotated = frame.copy()
            cv2.putText(annotated, label, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        else:
            res = model(frame, conf=0.25, imgsz=640, verbose=False)[0]
            annotated = res.plot()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        now = time.time()
        fps = 1.0 / (now - prev_time) if prev_time != 0 else 0.0
        prev_time = now

        cv2.putText(
            annotated,
            f"YOLOv11 | FPS: {fps:.1f} | Latency: {latency_ms:.1f} ms",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
        cv2.imshow("YOLOv11 Emotion Webcam (Press q to exit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
