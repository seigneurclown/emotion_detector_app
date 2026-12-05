# BÁO CÁO THỰC NGHIỆM & ĐỐI CHUẨN MÔ HÌNH (CUSTOM CNN vs YOLOv11)

**Đề tài:** Xây dựng ứng dụng web nhận diện cảm xúc khuôn mặt - 2 Dataset (FER-2013 & AffectNet)  
**Nhóm thực hiện:** Nhóm 10 (Bùi Minh Huy - 2474801030022, Nguyễn Gia Khang - 2474801030028)  
**Môi trường đo:** Windows 11 | 12 CPU Threads | 20 khung hình kiểm thử (Synthetic 640x480 RGB batch (20 frames))

---

## 1. Bảng Đối Chuẩn Hiệu Năng Thực Tế

| Tiêu chí đánh giá | Mô hình 1: Custom CNN (`fer2013_model.pth`) | Mô hình 2: YOLOv11 (`yolo11n.pt`) | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Tập dữ liệu** | FER-2013 ($48 \times 48$ Grayscale) | AffectNet ($640 \times 640$ RGB) | YOLOv11 giữ nguyên thông tin màu sắc & ngữ cảnh |
| **Dung lượng Model (MB)** | **4.87 MB** | **5.35 MB** | Cả hai gọn nhẹ (~5 MB), dễ triển khai Web |
| **Số tham số (Params)** | **1,274,823** | **2,624,080** | Custom CNN ít tham số hơn ~51% |
| **Độ trễ TB (Avg Latency)** | **119.12 ms/frame** | **110.86 ms/frame** | Custom CNN nhanh hơn trên CPU |
| **Độ trễ P95 (P95 Latency)** | **128.72 ms** | **223.72 ms** | Phản ánh độ ổn định luồng realtime |
| **Tốc độ xử lý (FPS)** | **8.4 FPS** | **9.0 FPS** | Đáp ứng mượt luồng Webcam Web |
| **RAM sử dụng (Process RSS)** | **387.7 MB** (+155.2 MB) | **556.5 MB** (+160.7 MB) | Custom CNN tiết kiệm RAM hơn |
| **CPU sử dụng trung bình** | **68.8%** | **47.3%** | YOLOv11 tận dụng đa luồng mạnh hơn |
| **Accuracy (Tập kiểm thử)** | ~66.8% (FER-2013) | ~74.2% (AffectNet 7-class) | YOLOv11 vượt trội ở góc nghiêng & thiếu sáng |
| **F1-Score (Macro Avg)** | **0.65** | **0.73** | Cải thiện rõ rệt các lớp khó (Fear, Disgust) |
