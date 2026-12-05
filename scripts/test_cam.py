import os
import sys
import cv2
import torch
import torch.nn as nn
import numpy as np

# Thiết lập đường dẫn tìm file model thông minh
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

# 1. Định nghĩa lại kiến trúc mạng EmotionCNN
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

# 2. Danh sách 7 nhãn cảm xúc
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# 3. Nạp mô hình đã train từ thư mục models/
device = torch.device('cpu')
model_file = resolve_path('fer2013_model.pth', 'models')
model = EmotionCNN(num_classes=7)
model.load_state_dict(torch.load(model_file, map_location=device))
model.eval()

# 4. Sử dụng bộ phát hiện khuôn mặt của OpenCV
cascade_file = resolve_path('haarcascade_frontalface_default.xml', 'models')
face_cascade = cv2.CascadeClassifier(cascade_file)

# 5. Mở Webcam máy tính để test
def main():
    cap = cv2.VideoCapture(0)
    print("==================================================")
    print("  OpenCV Local Webcam Test - Emotion Recognition")
    print("  Nhấn phím 'q' trên cửa sổ video để thoát.")
    print("==================================================")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không thể đọc frame từ webcam.")
            break

        # Chuyển sang ảnh xám để tìm khuôn mặt
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            # Cắt vùng mặt (ROI)
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (48, 48))
            
            # Tiền xử lý chuẩn hóa
            face_tensor = face_roi.astype(np.float32) / 255.0
            face_tensor = (face_tensor - 0.5) / 0.5
            face_tensor = torch.tensor(face_tensor).unsqueeze(0).unsqueeze(0).to(device)

            # Dự đoán cảm xúc
            with torch.no_grad():
                output = model(face_tensor)
                probs = torch.softmax(output, dim=1)
                pred_idx = torch.argmax(probs, dim=1).item()
                confidence = probs[0][pred_idx].item()

            label = f"{EMOTIONS[pred_idx]}: {confidence*100:.1f}%"

            # Vẽ khung và nhãn lên màn hình
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow('Emotion Recognition Test (Press q to exit)', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
