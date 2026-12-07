# Real-Time Facial Expression Recognition System (Nhóm 10)

> **Hệ thống Web Nhận diện Cảm xúc Khuôn mặt Thời gian thực — Tách rời & Đối chuẩn 2 Mô hình AI Độc lập: Custom CNN (FER-2013) vs YOLOv11 (AffectNet)**  
> **Đồ án Lập trình Ứng dụng 2** — Nhóm 10: *Bùi Minh Huy (2474801030022)* & *Nguyễn Gia Khang (2474801030028)*

---

## 1. Tổng Quan & 3 Cấp Độ Kiểm Thử Trên Web

Hệ thống được thiết kế với **2 nhánh mô hình học sâu độc lập hoàn toàn** (tuyệt đối không dùng chung hay fallback chéo) để nhận diện **7 cảm xúc cơ bản** (`Angry`, `Disgust`, `Fear`, `Happy`, `Sad`, `Surprise`, `Neutral`) và đối chuẩn trực tiếp cả **độ chính xác (Accuracy / Macro F1)** lẫn **tốc độ suy luận (`ms/frame`, `FPS`)**:

- **Cấp độ 1 — Kiểm thử Tập Test chưa huấn luyện (Ground Truth Đúng/Sai):**
  - Cho phép lọc theo từng cảm xúc, chọn ảnh cụ thể hoặc bấm **Random Ảnh Test** từ bộ ảnh thật [`test_dataset/`](test_dataset/) (**140 ảnh** = 20 ảnh/lớp × 7 cảm xúc).
  - Chạy song song **Custom CNN** và **YOLOv11**, đối chiếu trực tiếp với **Nhãn thật (Ground Truth)** để chấm **`ĐÚNG` / `SAI`** và thống kê tỷ lệ chính xác cộng dồn ngay trên giao diện Web.
- **Cấp độ 2 — Upload Ảnh Bất Kỳ (`Input Ảnh`):**
  - Tải bất kỳ ảnh chân dung hoặc ảnh nhóm từ máy tính lên Web, tự động chuẩn hóa tỷ lệ hiển thị `640x480` không lệch khung Bounding Box.
  - Hỗ trợ chuyển đổi nóng giữa **Custom CNN** và **YOLOv11** trên cùng một bức ảnh, đồng thời cho phép **Chụp Ảnh & Lưu Log** và tải ảnh kết quả **PNG** đã đóng dấu khung nhận diện.
- **Cấp độ 3 — Webcam Realtime, Auto-Log MongoDB & Analytics Dashboard:**
  - Truy xuất webcam qua `navigator.mediaDevices.getUserMedia`, tăng cường tương phản **CLAHE** giúp dò mặt nhạy kể cả trong điều kiện thiếu sáng, vẽ Bounding Box mượt trên HTML5 Canvas Overlay.
  - Tự động gom lô (**Auto-Log DB**) lưu dữ liệu phiên mỗi 2 giây vào **MongoDB** (`detection_sessions` & `prediction_logs`).
  - Trang **History & Analytics** sử dụng **MongoDB Aggregation Pipeline** + **Chart.js** hiển thị 4 thẻ KPI, Biểu đồ tròn Doughnut (7 cảm xúc), Biểu đồ đường Line Timeline, Bảng đối chuẩn thực tế CNN vs YOLOv11 và 15 bản ghi gần nhất.

---

## 2. Kết Quả Đối Chuẩn Thực Tế (Chạy trên `test_dataset/` — 140 Ảnh Thật)

Số liệu thực nghiệm được đo trực tiếp bằng `python benchmark_models.py` (lưu tại [`benchmark_results.json`](benchmark_results.json) và [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md)):

| Tiêu chí đo thực tế | Mô hình 1: Custom CNN (`models/fer2013_model.pth`) | Mô hình 2: YOLOv11n-Cls (`models/yolo11_best.pt`) |
| :--- | :---: | :---: |
| **Tập dữ liệu huấn luyện** | FER-2013 ($48 \times 48$ Grayscale) | AffectNet ($224 \times 224$ RGB, 25 epochs) |
| **Dung lượng trọng số** | **4.87 MB** | **3.03 MB** |
| **Số lượng tham số (Params)** | **1,274,823** | **1,534,991** (fused) |
| **Accuracy (140 ảnh Test thật)** | **40.71%** | **65.71%** *(61.26% trên 475 ảnh Test AffectNet)* |
| **Macro F1-Score (Test thật)** | **0.3621** | **0.6533** *(0.6078 trên 475 ảnh Test AffectNet)* |
| **Độ trễ TB (Avg Latency)** | **16.97 ms / frame** | **15.08 ms / frame** |
| **Tốc độ xử lý ước tính (FPS)** | **58.9 FPS** | **66.3 FPS** |
| **Mức tiêu thụ RAM (RSS)** | **395.7 MB** | **516.9 MB** |

---

## 3. Cấu Trúc Thư Mục Dự Án

```text
emotion_detector_app/
├── models/                                 # Trọng số mô hình AI & cấu hình
│   ├── fer2013_model.pth                   # Custom CNN (PyTorch - FER-2013)
│   ├── yolo11_best.pt                      # YOLOv11n-Cls cảm xúc thật (AffectNet 7 lớp)
│   ├── haarcascade_frontalface_default.xml # OpenCV Haar Cascade Face Detector
│   └── affectnet_emotion.yaml              # Cấu hình 7 lớp cảm xúc chuẩn YOLO
├── backend/                                # Máy chủ AI Python Flask (:5000)
│   ├── app.py                              # API: /predict, /api/models, /api/test-dataset, /api/logs, /api/sessions, /api/analytics
│   └── templates/index.html                # Giao diện HTML dự phòng
├── react-emotion-auth-app/                 # Ứng dụng Web React + Vite (:3000) & Auth (:5001)
│   ├── src/pages/EmotionDetector.jsx       # Tab 1: Giao diện đủ 3 Cấp độ (Test Dataset, Upload Ảnh, Webcam Realtime)
│   ├── src/pages/HistoryAnalytics.jsx      # Tab 2: Dashboard Chart.js & Bảng đối chuẩn MongoDB
│   ├── src/components/                     # Navbar, LoginForm, ProtectedRoute
│   ├── server/                             # Node.js Express + JWT Auth Server (:5001)
│   └── prisma/                             # SQLite Schema (User Auth)
├── test_dataset/                           # 140 ảnh Test thật chưa huấn luyện (7 thư mục cảm xúc)
├── notebooks/                              # Notebook huấn luyện YOLOv11 trên AffectNet
│   └── Train_YOLOv11_AffectNet_Colab.ipynb
├── scripts/                                # Script test offline, benchmark & tạo báo cáo
│   ├── test_cam.py                         # Test OpenCV Webcam với Custom CNN
│   ├── webcam_yolo11.py                    # Test OpenCV Webcam với YOLOv11 (yolo11_best.pt)
│   ├── train_yolo11.py                     # Script train YOLOv11
│   ├── benchmark_models.py                 # Đo thật Accuracy, Macro F1, Confusion Matrix, Latency, FPS, RAM/CPU
│   └── generate_week15_docs.py             # Tạo file Word báo cáo & biểu đồ đối chuẩn
├── docs/                                   # Tài liệu, Biểu đồ, Báo cáo Word & Slide
│   ├── Bao_Cao_Do_An_Nhom10.docx           # Báo cáo cuối kỳ hoàn chỉnh (A4)
│   ├── SLIDE_THUYET_TRINH.md               # Dàn ý 12 Slide bảo vệ
│   ├── SYSTEM_ARCHITECTURE.md              # Sơ đồ kiến trúc 4 tầng & Sequence Diagram
│   ├── BENCHMARK_REPORT.md                 # Bảng số liệu đối chuẩn thực tế
│   ├── TECHSTACK.md                        # Chi tiết ngăn xếp công nghệ
│   ├── charts/                             # Biểu đồ đối chuẩn & Confusion Matrix CNN / YOLOv11
│   └── training_results_yolo11/            # Kết quả train 25 epochs của YOLOv11
├── Ke_Hoach_Thuc_Hien_Do_An_Nhom10_100.docx# Bảng kế hoạch thực hiện hoàn thành 100% (A4)
├── docker-compose.yml                      # Container MongoDB (:27017) & Mongo Express (:8081)
├── benchmark_models.py                     # Wrapper chạy nhanh benchmark từ thư mục gốc
├── app.py                                  # Wrapper khởi chạy nhanh Flask từ thư mục gốc
├── run_all.bat                             # Script khởi động nhanh 1-Click trên Windows
├── TEST_CASES.md                           # 19 Test Cases kiểm thử 3 cấp độ & Edge cases
└── DEMO_SCRIPT.md                          # Kịch bản thuyết trình & Demo 5–7 phút trước hội đồng
```

---

## 4. Yêu Cầu Môi Trường & Cài Đặt

### Yêu cầu tiên quyết
- **Python 3.10+** (khuyến nghị dùng môi trường ảo `.venv`)
- **Node.js 18+** & **npm**
- **Docker Desktop** (để chạy MongoDB & Mongo Express)

### Bước 1: Cài đặt thư viện Python (Backend AI)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install flask flask-cors pymongo torch torchvision opencv-python ultralytics psutil numpy matplotlib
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

## 5. Hướng Dẫn Khởi Chạy Hệ Thống

### Bước 1: Khởi chạy Cơ sở dữ liệu MongoDB (Docker Compose)
```powershell
docker-compose up -d
```
- **MongoDB:** `localhost:27017` (Database: `emotion_db`)
- **Mongo Express Web UI:** `http://localhost:8081` (Username: `admin` | Password: `password123`)

### Bước 2: Khởi chạy toàn bộ ứng dụng (Flask `:5000` + Auth `:5001` + React `:3000`)
- **Cách 1 (Khuyên dùng — 1-Click trên Windows):** Nhấp đúp file **`run_all.bat`** ở thư mục gốc.
- **Cách 2 (Chạy 1 lệnh duy nhất trong Terminal):**
  ```powershell
  npm run dev
  ```
- Mở trình duyệt truy cập: **`http://localhost:3000`**

---

## 6. Chạy Kiểm Thử Độc Lập & Tài Liệu Báo Cáo

- **Chạy lại Benchmark đo thật trên `test_dataset/` (sinh `benchmark_results.json` & Confusion Matrix):**
  ```powershell
  .\.venv\Scripts\python.exe benchmark_models.py
  ```
- **Kiểm thử Webcam Offline bằng OpenCV:**
  ```powershell
  .\.venv\Scripts\python.exe test_cam.py        # Custom CNN (fer2013_model.pth)
  .\.venv\Scripts\python.exe webcam_yolo11.py   # YOLOv11 (yolo11_best.pt)
  ```
- **Tài liệu đồ án:** [`TEST_CASES.md`](TEST_CASES.md) • [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) • [`docs/SYSTEM_ARCHITECTURE.md`](docs/SYSTEM_ARCHITECTURE.md) • [`docs/SLIDE_THUYET_TRINH.md`](docs/SLIDE_THUYET_TRINH.md)
