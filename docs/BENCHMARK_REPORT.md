# BÁO CÁO THỰC NGHIỆM & ĐỐI CHUẨN THẬT 2 MÔ HÌNH ĐỘC LẬP (CUSTOM CNN vs YOLOv11)

**Đề tài:** Xây dựng ứng dụng web nhận diện cảm xúc khuôn mặt — 2 Dataset (FER-2013 & AffectNet)  
**Nhóm thực hiện:** Nhóm 10 (Bùi Minh Huy – 2474801030022 | Nguyễn Gia Khang – 2474801030028)  
**Tập kiểm thử đối chuẩn:** `test_dataset/` — **140 ảnh thật chưa huấn luyện** (20 ảnh/lớp × 7 cảm xúc, trích độc lập từ tập Test AffectNet; đồng thời YOLOv11 được kiểm chứng trên toàn bộ tập Test 475 ảnh đạt **61.26% Accuracy / 0.6078 Macro F1**).

---

## 1. Bảng Số Liệu Đo Đạc Thực Tế Trên Cùng Tập Test (`benchmark_results.json`)

| Tiêu chí đo đạc thực tế | Mô hình 1: Custom CNN (`models/fer2013_model.pth`) | Mô hình 2: YOLOv11 (`models/yolo11_best.pt`) | Nhận xét thực nghiệm |
| :--- | :---: | :---: | :--- |
| **Tập dữ liệu huấn luyện** | FER-2013 ($48 \times 48$ Grayscale) | AffectNet ($224 \times 224$ RGB, 25 epochs) | Hai mô hình huấn luyện độc lập hoàn toàn trên 2 dataset |
| **Dung lượng trọng số** | **4.87 MB** | **3.03 MB** | YOLOv11n-cls sau khi strip optimizer nhẹ hơn CNN |
| **Số lượng tham số (Params)** | **1,274,823** | **1,534,991** (fused) | Cả hai đều rất gọn nhẹ (~1.3M – 1.5M tham số) |
| **Accuracy (140 ảnh Test thật)** | **40.71%** | **65.71%** | YOLOv11 chính xác hơn **+25.0%** trên ảnh thực tế |
| **Macro F1-Score (Test thật)** | **0.3621** | **0.6533** | YOLOv11 cải thiện mạnh ở mọi lớp cảm xúc |
| **Độ trễ TB (Avg Latency)** | **16.97 ms / frame** | **15.08 ms / frame** | Đều suy luận rất nhanh trên CPU AMD Ryzen 5 4600H |
| **Tốc độ xử lý ước tính (FPS)** | **58.9 FPS** | **66.3 FPS** | Vượt xa ngưỡng thời gian thực (30 FPS) |
| **Mức tiêu thụ RAM (RSS)** | **395.7 MB** | **516.9 MB** | Custom CNN tiết kiệm RAM hơn ~121 MB |

---

## 2. Minh Chứng Huấn Luyện & Confusion Matrix Thật

- **Biểu đồ quá trình huấn luyện 25 epochs của YOLOv11:** `docs/training_results_yolo11/results.png`
- **Báo cáo đánh giá 475 ảnh Test AffectNet (Accuracy 61.26%, Happy F1 0.9167, Neutral F1 0.8480):** `docs/training_results_yolo11/metrics_yolo11.json`
- **Confusion Matrix thật trên 140 ảnh đối chuẩn:**
  - Custom CNN: `docs/charts/confusion_matrix_cnn.png`
  - YOLOv11: `docs/charts/confusion_matrix_yolo11.png`
- **Biểu đồ cột tổng hợp:** `docs/charts/benchmark_comparison.png`
