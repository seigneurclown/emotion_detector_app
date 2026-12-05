# Real-Time Facial Expression Recognition System (Nhóm 10)

> **Hệ thống Web Nhận diện Cảm xúc Khuôn mặt Thời gian thực — Đối chuẩn 2 Mô hình AI: Custom CNN (FER-2013) & YOLOv11 (AffectNet)**  
> **Đồ án Lập trình Ứng dụng 2** — Nhóm 10: *Bùi Minh Huy (2474801030022)* & *Nguyễn Gia Khang (2474801030028)*

---

## 1. Tổng Quan & Tính Năng Chính (3 Cấp Độ)

Hệ thống tích hợp kiến trúc tách rời **2 nhánh mô hình Deep Learning** giúp nhận diện **7 cảm xúc cơ bản** (`Angry`, `Disgust`, `Fear`, `Happy`, `Sad`, `Surprise`, `Neutral`) và đối chuẩn trực tiếp hiệu năng (`ms/frame`, `FPS`, độ tin cậy):

- **Cấp độ 1 — Kiểm thử Offline & Benchmark AI:** Chạy thử nghiệm webcam trực tiếp qua OpenCV (`scripts/test_cam.py`, `webcam_yolo11.py`) và chạy đo kiểm tự động (`benchmark_models.py`) xuất bảng thống kê Latency/FPS/RAM/CPU.
- **Cấp độ 2 — Nhận diện trên Ảnh Tải Lên (Upload Image):** Cho phép tải bất kỳ ảnh nào từ máy tính (`Input Ảnh`), tự động phân tích và cho phép chuyển đổi nóng giữa **Custom CNN** và **YOLOv11** ngay trên cùng một bức ảnh, hỗ trợ chụp & tải ảnh kết quả PNG.
- **Cấp độ 3 — Webcam Realtime & Auto-Log MongoDB:** Mở webcam trực tiếp trên trình duyệt qua `getUserMedia`, vẽ Bounding Box trên HTML5 Canvas không giật lag, bật **Auto-Log DB** lưu tự động dữ liệu phiên (mỗi 2 giây) vào **MongoDB**, kèm Dashboard **History & Analytics** vẽ biểu đồ **Chart.js** (Doughnut, Line Timeline) và bảng đối chuẩn hiệu năng thực tế.

---

## 2. Cấu Trúc Thư Mục Dự Án

```text
emotion_detector_app/
├── models/                                 # Trọng số mô hình AI & cấu hình YOLO
│   ├── fer2013_model.pth                   # Custom CNN (PyTorch - FER-2013)
│   ├── haarcascade_frontalface_default.xml # OpenCV Haar Cascade Face Detector
│   ├── yolo11n.pt                          # YOLOv11 Nano (hoặc yolo11_best.pt sau fine-tune)
│   └── affectnet_emotion.yaml              # Cấu hình 7 lớp cảm xúc chuẩn YOLO
├── backend/                                # Máy chủ AI Python Flask (:5000)
│   ├── app.py                              # REST API: /predict, /api/logs, /api/sessions, /api/analytics, /api/models
│   └── templates/index.html                # Giao diện HTML dự phòng
├── react-emotion-auth-app/                 # Ứng dụng Web React + Vite (:3000) & Auth (:5001)
│   ├── src/pages/EmotionDetector.jsx       # Tab 1: Live Detector (3 cấp độ + đổi Model + Auto-Log + Snapshot)
│   ├── src/pages/HistoryAnalytics.jsx      # Tab 2: Dashboard Chart.js (4 KPI + Doughnut + Line + Bảng đối chuẩn)
│   ├── src/components/                     # Navbar, LoginForm, ProtectedRoute
│   ├── server/                             # Node.js Express + JWT Auth Server (:5001)
│   └── prisma/                             # SQLite Schema & Database (User Auth)
├── scripts/                                # Script huấn luyện, test webcam & benchmark
│   ├── test_cam.py                         # Test OpenCV Webcam với Custom CNN
│   ├── webcam_yolo11.py                    # Test OpenCV Webcam với YOLOv11
│   ├── train_yolo11.py                     # Huấn luyện/fine-tune YOLOv11 -> yolo11_best.pt
│   └── benchmark_models.py                 # Benchmark độc lập CNN vs YOLOv11
├── docs/                                   # Tài liệu kiến trúc & kết quả thực nghiệm
│   ├── TECHSTACK.md                        # Chi tiết công nghệ
│   ├── SYSTEM_ARCHITECTURE.md              # Sơ đồ kiến trúc 4 tầng & Sequence Diagram
│   └── BENCHMARK_REPORT.md                 # Báo cáo kết quả đo benchmark
├── docker-compose.yml                      # Container MongoDB (:27017) & Mongo Express (:8081)
├── benchmark_models.py                     # Wrapper chạy nhanh benchmark từ thư mục gốc
├── app.py                                  # Wrapper khởi chạy nhanh Flask từ thư mục gốc
├── run_all.bat                             # Script khởi động nhanh 1-Click trên Windows
├── TEST_CASES.md                           # Bộ kịch bản kiểm thử toàn diện 3 cấp độ & Edge cases
└── DEMO_SCRIPT.md                          # Kịch bản thuyết trình & Demo 5–7 phút trước hội đồng
```

---

## 3. Yêu Cầu Môi Trường & Cài Đặt

### Yêu cầu tiên quyết
- **Python 3.10+** (khuyến nghị dùng môi trường ảo `.venv`)
- **Node.js 18+** & **npm**
- **Docker Desktop** (để chạy MongoDB & Mongo Express)

### Bước 1: Cài đặt thư viện Python (Backend AI)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install flask flask-cors pymongo torch torchvision opencv-python ultralytics psutil numpy
```

### Bước 2: Cài đặt thư viện Frontend React & Auth Server
```powershell
cd react-emotion-auth-app
npm install
npx prisma generate
npx prisma db push
cd ..
```

---

## 4. Hướng Dẫn Khởi Chạy Hệ Thống

### Bước 1: Khởi chạy Cơ sở dữ liệu MongoDB (Docker Compose)
```powershell
docker-compose up -d
```
- **MongoDB:** `localhost:27017` (Database: `emotion_db`)
- **Mongo Express Web UI:** `http://localhost:8081` (Username: `admin` | Password: `password123`)

### Bước 2: Khởi chạy Flask Backend & React Frontend
- **Cách 1 (Khuyên dùng — 1-Click trên Windows):** Nhấp đúp file **`run_all.bat`** ở thư mục gốc.
- **Cách 2 (Chạy thủ công trên 2 cửa sổ Terminal):**
  ```powershell
  # Terminal 1: Chạy Python Flask AI Server (:5000)
  .\.venv\Scripts\python.exe app.py
  ```
  ```powershell
  # Terminal 2: Chạy React Frontend (:3000) & Node Auth Server (:5001)
  npm run dev
  ```
- Mở trình duyệt truy cập: **`http://localhost:3000`**

---

## 5. Hướng Dẫn Chuyển Đổi Giữa 2 Mô Hình (Custom CNN vs YOLOv11)

1. Đăng nhập tài khoản tại `http://localhost:3000/login` (hoặc đăng ký tài khoản mới).
2. Tại thanh điều khiển trên cùng của tab **Live Detector**, chọn mô hình trong danh sách Dropdown:
   - **`Model 1: Custom CNN (FER-2013)`**: Dùng OpenCV Haar Cascade + PyTorch `fer2013_model.pth` (nhanh, nhẹ trên CPU).
   - **`Model 2: YOLOv11 + Cảm xúc (AffectNet)`**: Dùng Ultralytics `yolo11_best.pt` (tự động fallback `yolo11n.pt` nếu chưa có file fine-tune) — nhận diện ổn định hơn ở góc nghiêng và điều kiện ánh sáng phức tạp.
   - **`Model 3: YOLOv11 Đa vật thể & Cảm xúc`**: Kết hợp nhận diện đồng thời 80 lớp vật thể COCO và 7 cảm xúc khuôn mặt.
3. Hệ thống tự động đo và hiển thị trực tiếp **FPS** và **Inference Latency (`ms/frame`)** cho từng mô hình. Khi bật **Auto-Log DB**, toàn bộ dữ liệu hiệu năng được lưu vào MongoDB để đối chuẩn tự động tại tab **History & Analytics**.

---

## 6. Chạy Benchmark & Tài Liệu Báo Cáo

- **Chạy đo chuẩn độc lập 2 mô hình (sinh `benchmark_results.json` & bảng terminal):**
  ```powershell
  .\.venv\Scripts\python.exe benchmark_models.py --frames 30
  ```
  *(Có thể truyền thư mục ảnh kiểm thử thật bằng tham số `--images-dir path/to/test_images`)*
- **Xem bộ Test Case kiểm thử 3 cấp độ:** [`TEST_CASES.md`](TEST_CASES.md)
- **Xem Kịch bản Demo 5–7 phút & Bảng kết luận CNN vs YOLOv11:** [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md)
- **Xem Sơ đồ Kiến trúc Hệ thống:** [`docs/SYSTEM_ARCHITECTURE.md`](docs/SYSTEM_ARCHITECTURE.md)
