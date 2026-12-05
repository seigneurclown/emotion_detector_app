# ==========================================================
# YOLO11 REAL-TIME WEBCAM EMOTION & FACE DETECTION
# ==========================================================
import os
import time
import cv2
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def resolve_path(filename, subfolder='models'):
    candidates = [
        os.path.join(subfolder, filename),
        os.path.join('..', subfolder, filename),
        os.path.join(SCRIPT_DIR, '..', subfolder, filename),
        filename
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return os.path.relpath(p)
            except Exception:
                return p
    return filename


def main():
    # Ưu tiên nạp yolo11_best.pt (đã fine-tune 7 cảm xúc), nếu chưa có thì nạp yolo11n.pt
    best_model_path = resolve_path('yolo11_best.pt', 'models')
    base_model_path = resolve_path('yolo11n.pt', 'models')
    model_path = best_model_path if os.path.exists(best_model_path) else base_model_path

    print("==================================================")
    print(f"  YOLO11 Real-Time Webcam Detection ({model_path})")
    print("  Nhấn phím 'q' trên cửa sổ video để thoát.")
    print("==================================================")

    model = YOLO(model_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không thể mở webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không thể đọc frame từ webcam")
            break

        t0 = time.perf_counter()
        results = model(frame, conf=0.25, imgsz=640, verbose=False)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        annotated_frame = results[0].plot()

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time) if prev_time != 0 else 0.0
        prev_time = current_time

        cv2.putText(
            annotated_frame,
            f"YOLO11 | FPS: {fps:.1f} | Latency: {latency_ms:.1f} ms",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2
        )

        cv2.imshow("YOLO11 Real-Time Webcam Detection (Press q to exit)", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
