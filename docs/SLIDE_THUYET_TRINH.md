# DÀN Ý & NỘI DUNG SLIDE THUYẾT TRÌNH BẢO VỆ ĐỒ ÁN CUỐI KỲ (12 SLIDES)

**Học phần:** Đồ Án Lập Trình Ứng Dụng 2  
**Đề tài:** Xây dựng ứng dụng Web nhận diện cảm xúc khuôn mặt — 2 Dataset (FER-2013 & AffectNet)  
**Nhóm 10:** Bùi Minh Huy (`2474801030022`) & Nguyễn Gia Khang (`2474801030028`)

---

## Slide 1: Trang Bìa (Title Slide)
- **Tiêu đề:** XÂY DỰNG ỨNG DỤNG WEB NHẬN DIỆN CẢM XÚC KHUÔN MẶT THỜI GIAN THỰC
- **Phụ đề:** Đối chuẩn 2 mô hình Deep Learning tách rời: Custom CNN (FER-2013) vs YOLOv11 (AffectNet)
- **Thành viên Nhóm 10:** Bùi Minh Huy (2474801030022) — Nguyễn Gia Khang (2474801030028)

## Slide 2: Đặt Vấn Đề & Mục Tiêu Đề Tài
- **Bối cảnh:** Nhận diện cảm xúc khuôn mặt ứng dụng rộng rãi trong giáo dục trực tuyến, chăm sóc khách hàng, phân tích hành vi người dùng.
- **Vấn đề thực tế:** Các mô hình truyền thống (Haar + CNN) nhẹ nhưng dễ mất dấu khi nghiêng mặt; các mô hình hiện đại (YOLOv11) bền vững nhưng nặng hơn trên CPU.
- **Mục tiêu:** Xây dựng ứng dụng Web Full-Stack hỗ trợ **3 cấp độ kiểm thử**, tích hợp **tách rời 2 mô hình AI** để chuyển đổi trực tiếp và **đối chuẩn hiệu năng thực tế** qua MongoDB Analytics.

## Slide 3: Kiến Trúc Tổng Thể Hệ Thống (4 Tầng)
- *(Chèn sơ đồ từ `docs/SYSTEM_ARCHITECTURE.md`)*
- **Tầng 1 (Client `:3000`):** React 18 + Vite, Dark Mode, `getUserMedia`, HTML5 Canvas Overlay, Chart.js.
- **Tầng 2 (API `:5000` & `:5001`):** Python Flask AI Server (`/predict`, `/api/logs`, `/api/analytics`) + Node.js/Prisma JWT Auth.
- **Tầng 3 (AI Engine):** Nhánh 1 (`Haar Cascade + Custom CNN`) tách rời với Nhánh 2 (`Ultralytics YOLOv11`).
- **Tầng 4 (Database `:27017`):** Docker MongoDB (`detection_sessions`, `prediction_logs`) + Mongo Express (`:8081`) + SQLite (`User`).

## Slide 4: Chuẩn Hóa 2 Bộ Dữ Liệu (FER-2013 & AffectNet)
- **Dataset 1 — FER-2013:** ~35,887 ảnh xám $48 \times 48$ px, 7 lớp cảm xúc (`Angry`, `Disgust`, `Fear`, `Happy`, `Sad`, `Surprise`, `Neutral`), chuẩn hóa Tensor `[-1, 1]`, tăng cường dữ liệu bằng `RandomHorizontalFlip`.
- **Dataset 2 — AffectNet (Định dạng YOLO):** Ảnh màu RGB tự nhiên (*in-the-wild*), độ phân giải $640 \times 640$, cấu hình `affectnet_emotion.yaml` với 7 lớp nhãn và tọa độ bounding box chuẩn hóa.

## Slide 5: Thiết Kế 2 Nhánh Mô Hình AI Tách Rời
- **Nhánh 1 (2-Stage Pipeline — Custom CNN):** OpenCV Haar Cascade cắt vùng mặt ROI $\rightarrow$ Resize $48 \times 48$ Grayscale $\rightarrow$ 3 khối `Conv2D(32/64/128) + BatchNorm2D + ReLU + MaxPool2D` $\rightarrow$ `Dropout + Linear(4608 -> 256 -> 7)` (`fer2013_model.pth`, **4.87 MB**, **1.27M params**).
- **Nhánh 2 (YOLOv11n-Cls — AffectNet):** Kiến trúc tích hợp khối `C3k2` và cơ chế chú ý không gian `C2PSA` huấn luyện độc lập 25 epochs trên ảnh màu AffectNet $224 \times 224$ (`models/yolo11_best.pt`, **3.03 MB**, **1.53M params**).

## Slide 6: Triển Khai 3 Cấp Độ Trên Ứng Dụng Web
- **Cấp độ 1 (Test Offline & Benchmark):** Đánh giá mô hình độc lập, đo Latency/FPS/RAM/CPU qua `benchmark_models.py`.
- **Cấp độ 2 (Upload Ảnh Bất Kỳ):** Nút **`Input Ảnh`** chuẩn hóa tỷ lệ về `640x480` không lệch box, hỗ trợ đổi nóng giữa CNN & YOLOv11 trên cùng 1 ảnh và tải ảnh PNG đóng dấu khung nhận diện.
- **Cấp độ 3 (Webcam Realtime & Auto-Log):** Luồng video `getUserMedia` + cờ khóa chống nghẽn `isSendingRef` + tự động gom lô ghi MongoDB mỗi 2 giây (`insert_many` + `upsert`).

## Slide 7: Lưu Trữ MongoDB & Dashboard Thống Kê (Chart.js)
- **Cấu trúc MongoDB (`emotion_db`):** Tách `detection_sessions` (quản lý phiên) và `prediction_logs` (chuỗi thời gian kèm `model_used`, `inference_ms`).
- **Aggregation Pipeline:** Dùng `$match`, `$group`, `$avg` tính trực tiếp trên Database.
- **Giao diện `History & Analytics`:** 4 thẻ KPI, Biểu đồ tròn Doughnut (7 cảm xúc), Biểu đồ đường Line Timeline (50 log gần nhất), Bảng đối chuẩn thực tế CNN vs YOLOv11.

## Slide 8: Kết Quả Thực Nghiệm & Biểu Đồ So Sánh (CNN vs YOLOv11)
- *(Chèn hình ảnh biểu đồ `docs/charts/benchmark_comparison.png`)*
- Trình bày bảng số liệu thực tế từ `benchmark_results.json`: Model Size, Parameters, Avg Latency (`ms/frame`), P95 Latency, FPS, RAM RSS (`MB`), CPU Usage (`%`), Accuracy & F1-Score.

## Slide 9: Kiểm Thử Hệ Thống (19 Test Cases — Đạt 100%)
- Tóm tắt kết quả từ `TEST_CASES.md`:
  - Cấp độ 1 (3 TC): PASS
  - Cấp độ 2 (4 TC): PASS
  - Cấp độ 3 (5 TC): PASS
  - Ngoại lệ & Biên (7 TC — không có mặt, nhiều người, thiếu sáng, mất kết nối MongoDB, chặn camera, chống nghẽn queue, bảo vệ JWT): PASS.

## Slide 10: Demo Trực Tiếp Sản Phẩm (Live Demo 3 Cấp Độ)
- *(Thực hiện theo đúng kịch bản trong `DEMO_SCRIPT.md`)*:
  1. Upload ảnh & chuyển đổi nóng CNN $\leftrightarrow$ YOLOv11 + Chụp ảnh PNG.
  2. Bật Webcam Realtime + Bật `Auto-Log DB`.
  3. Mở `History & Analytics` + `Mongo Express (:8081)` đối chứng dữ liệu thực.

## Slide 11: Kết Luận & Đánh Giá Ưu / Nhược Điểm
- **Custom CNN (FER-2013):** Nhẹ, ít tốn RAM (**395.7 MB**), tốc độ **58.9 FPS** (`16.97 ms`), đạt **40.71% Accuracy** khi kiểm thử chéo trên ảnh màu tự nhiên AffectNet.
- **YOLOv11 (AffectNet — `yolo11_best.pt`):** Độ chính xác vượt trội **65.71% Accuracy / 0.6533 Macro F1** trên 140 ảnh Test đối chuẩn (**61.26%** trên toàn tập 475 ảnh Test), tốc độ **66.3 FPS** (`15.08 ms`), tiêu tốn RAM cao hơn (**516.9 MB**).

## Slide 12: Hướng Phát Triển & Lời Cảm Ơn
- **Hướng phát triển:** Tăng tốc suy luận bằng ONNX Runtime / TensorRT; hỗ trợ WebRTC cho băng thông thấp; xuất báo cáo phiên ra PDF/Excel tự động.
- **Cảm ơn hội đồng & Hỏi đáp (Q&A).**
