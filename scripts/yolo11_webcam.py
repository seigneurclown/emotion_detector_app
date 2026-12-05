# ==========================================================
# YOLO11 REAL-TIME WEBCAM DETECTION (Bản gốc từ folder webcam)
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
    model_path = resolve_path('yolo11n.pt', 'models')
    model = YOLO(model_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Cannot read frame")
            break

        results = model(frame, conf=0.25, imgsz=640, verbose=False)
        annotated_frame = results[0].plot()

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
        prev_time = current_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.imshow("YOLO11 Real-Time Webcam Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
