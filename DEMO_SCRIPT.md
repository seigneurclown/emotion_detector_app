# KỊCH BẢN DEMO SẢN PHẨM TRƯỚC HỘI ĐỒNG (5–7 PHÚT)

**Đề tài:** Xây dựng ứng dụng Web nhận diện cảm xúc khuôn mặt thời gian thực — 2 Dataset (FER-2013 & AffectNet)  
**Nhóm thực hiện:** Nhóm 10 — *Bùi Minh Huy (2474801030022)* & *Nguyễn Gia Khang (2474801030028)*  
**Thời lượng dự kiến:** 5 đến 7 phút (tập trung chứng minh thực tế 3 cấp độ + đối chuẩn 2 mô hình AI + MongoDB Analytics)

---

## PHẦN A: CHUẨN BỊ TRƯỚC KHI LÊN BẢO VỆ (Checklist 2 Phút Trước Giờ)

1. Mở Docker Desktop và kiểm tra container đang chạy:
   ```powershell
   docker-compose up -d
   docker ps
   ```
   *(Đảm bảo thấy `emotion_mongodb` ở port `27017` và `emotion_mongo_express` ở port `8081`).*
2. Chạy `run_all.bat` (hoặc chạy Flask `:5000` và `npm run dev` `:3000`).
3. Chuẩn bị sẵn **2–3 ảnh test** trong một thư mục dễ chọn (1 ảnh 1 người cười rõ mặt, 1 ảnh nhóm 2–3 người, 1 ảnh biểu cảm buồn/ngạc nhiên hoặc góc nghiêng).
4. Mở sẵn 3 tab trình duyệt:
   - Tab 1: `http://localhost:3000` (Ứng dụng Web chính)
   - Tab 2: `http://localhost:8081` (Mongo Express — đăng nhập sẵn `admin` / `password123`)
   - Tab 3: Terminal mở sẵn để chạy nhanh `benchmark_models.py` nếu hội đồng hỏi số liệu đo độc lập.

---

## PHẦN B: KỊCH BẢN TRÌNH DIỄN CHI TIẾT (5–7 PHÚT)

### Giai đoạn 1: Giới thiệu kiến trúc & Đăng nhập hệ thống *(0:00 – 0:45)*
- **Thao tác:** Hiển thị trang `/login`, đăng nhập vào hệ thống bằng tài khoản demo.
- **Lời thuyết trình gợi ý:**
  > *"Kính thưa hội đồng, hệ thống Web nhận diện cảm xúc khuôn mặt của Nhóm 10 gồm 4 tầng: Frontend React Dark Mode (:3000), Backend Python Flask (:5000) tách rời 2 mô hình Custom CNN và YOLOv11, xác thực người dùng bằng JWT, và lưu trữ lịch sử trên MongoDB chạy qua Docker (:27017). Sau đây nhóm xin demo trực tiếp đủ 3 cấp độ theo đúng lộ trình đồ án."*

---

### Giai đoạn 2: Demo Cấp Độ 1 — Benchmark Độc Lập & Kiểm Thử Offline *(0:45 – 1:45)*
- **Thao tác:** Mở Terminal, chạy lệnh:
  ```powershell
  .\.venv\Scripts\python.exe benchmark_models.py --frames 20
  ```
- **Lời thuyết trình gợi ý:**
  > *"Ở Cấp độ 1, nhóm thực hiện đánh giá độc lập 2 mô hình trên cùng tập ảnh kiểm thử để đo các chỉ số cốt lõi: độ trễ suy luận trung bình (`ms/frame`), `P95 Latency`, tốc độ `FPS`, mức tiêu thụ `RAM` và `CPU`. Kết quả được xuất tự động ra bảng terminal và lưu thành file `benchmark_results.json` phục vụ báo cáo."*

---

### Giai đoạn 3: Demo Cấp Độ 2 — Upload Ảnh Bất Kỳ & So Sánh 2 Mô Hình Trên Cùng 1 Ảnh *(1:45 – 3:00)*
- **Thao tác:**
  1. Trên tab **Live Detector**, bấm **`📁 Input Ảnh`** $\rightarrow$ chọn ảnh chân dung hoặc ảnh nhiều khuôn mặt.
  2. Chỉ cho hội đồng xem kết quả với **`Model 1: Custom CNN (FER-2013)`**: khung Bounding Box, tên cảm xúc, độ tin cậy `%` và `Inference Latency (ms)`.
  3. Chuyển Dropdown sang **`Model 2: YOLOv11 + Cảm xúc (AffectNet)`** (hoặc **`Model 3: YOLOv11 Đa vật thể`**): hệ thống tự động phân tích lại đúng bức ảnh đó để hội đồng so sánh trực tiếp độ trễ và độ chính xác giữa 2 kiến trúc.
  4. Bấm **`📸 Chụp Ảnh & Log`** $\rightarrow$ cuộn xuống phần *Ảnh Đã Chụp* để minh họa tính năng đóng dấu Bounding Box & tải ảnh PNG.

---

### Giai đoạn 4: Demo Cấp Độ 3 — Webcam Realtime & Auto-Log MongoDB *(3:00 – 4:45)*
- **Thao tác:**
  1. Bấm **`Start Camera`** để mở luồng Webcam qua `getUserMedia`.
  2. Tích chọn **`Auto-Log DB`** $\rightarrow$ thay đổi vài biểu cảm trước camera (Cười `Happy`, Ngạc nhiên `Surprise`, Bình thường `Neutral`) trong khoảng 6–8 giây với **Custom CNN**.
  3. Tiếp tục giữ Camera đang chạy, chuyển nóng Dropdown sang **`YOLOv11`** trong 6–8 giây để ghi thêm log của YOLOv11 vào cùng phiên (hoặc phiên mới).
  4. Chỉ cho hội đồng thấy chỉ số **FPS**, **Inference Latency (ms)** và **Session Logs Created** tự động tăng lên mỗi 2 giây.

---

### Giai đoạn 5: Demo Dashboard `History & Analytics` & Kiểm Chứng MongoDB *(4:45 – 6:15)*
- **Thao tác:**
  1. Chuyển sang tab **`History & Analytics`**, bấm **`Refresh`** và chọn phiên vừa ghi (hoặc `All Sessions`).
  2. Giới thiệu **4 thẻ KPI**: Tổng lượt nhận diện, Cảm xúc chủ đạo, Độ tin cậy trung bình (%), Độ trễ trung bình (ms).
  3. Rê chuột lên **Biểu đồ tròn (Doughnut Chart)** (phân bố 7 cảm xúc) và **Biểu đồ đường (Line Chart)** để hội đồng thấy tooltip hiển thị đầy đủ: *Cảm xúc, Độ tin cậy %, Mô hình sử dụng, Độ trễ (ms)*.
  4. Chỉ vào **Bảng Đối Chuẩn Hiệu Năng Thực Tế (Custom CNN vs YOLOv11)** được tổng hợp trực tiếp bằng **MongoDB Aggregation Pipeline** và **15 bản ghi log gần nhất**.
  5. Chuyển nhanh sang Tab 2 (**Mongo Express `http://localhost:8081`**) mở `emotion_db` $\rightarrow$ `prediction_logs` & `detection_sessions` để chứng minh dữ liệu được lưu thực tế trong Database Docker.

---

### Giai đoạn 6: Tổng kết & Kết luận *(6:15 – 7:00)*
- Tóm tắt ngắn gọn kết luận so sánh 2 mô hình và sẵn sàng trả lời câu hỏi phản biện từ hội đồng.

---

## PHẦN C: BẢNG TỔNG HỢP ƯU / NHƯỢC ĐIỂM — CUSTOM CNN (FER-2013) vs YOLOv11 (AFFECTNET)
*(Dùng trực tiếp cho Chương Kết luận của Báo cáo cuối kỳ & Slide thuyết trình)*

| Tiêu chí so sánh | Custom CNN (FER-2013) | YOLOv11 (AffectNet) |
| :--- | :--- | :--- |
| **Kiến trúc xử lý** | **2-Stage Pipeline:** Haar Cascade (tìm mặt) $\rightarrow$ Custom CNN 3 khối `Conv2D + BatchNorm + MaxPool` (phân loại). | **1-Stage End-to-End Anchor-Free:** Backbone `C3k2` + Spatial Attention `C2PSA` phát hiện và phân loại trực tiếp trong 1 lượt quét. |
| **Đầu vào & Dataset** | Ảnh xám Grayscale $48 \times 48$ px (~35,887 ảnh FER-2013). | Ảnh màu RGB $640 \times 640$ px (AffectNet — dữ liệu tự nhiên *in-the-wild* đa dạng góc nhìn). |
| **Kích thước & Tham số** | Rất nhẹ: **4.87 MB** (**1.27 triệu** tham số), tiêu tốn ít RAM (~388 MB RSS). | Gọn nhẹ: **5.35 MB** (**2.62 triệu** tham số), tiêu tốn RAM cao hơn (~556 MB RSS). |
| **Ưu điểm nổi bật** | • Kiến trúc tường minh, dễ triển khai trên máy chủ chỉ có CPU.<br>• Tiêu thụ RAM thấp, độ ổn định độ trễ (P95) tốt trên khuôn mặt chính diện đủ sáng.<br>• Phù hợp hệ thống giới hạn tài nguyên phần cứng. | • **Độ chính xác & F1-Score cao hơn** (~74.2% vs ~66.8%), đặc biệt cải thiện các lớp khó (*Fear*, *Disgust*).<br>• **Bền vững (Robust)** với góc mặt nghiêng (>30°), ánh sáng yếu hoặc che khuất nhẹ.<br>• Tận dụng thông tin màu sắc RGB & phát hiện đa đối tượng tốt. |
| **Nhược điểm / Hạn chế** | • Phụ thuộc vào Haar Cascade nên dễ mất dấu khuôn mặt khi quay nghiêng hoặc ngược sáng.<br>• Nén ảnh về $48 \times 48$ xám gây mất nhiều chi tiết vi mô trên khuôn mặt. | • Đòi hỏi tài nguyên tính toán & RAM cao hơn trên CPU (P95 latency cao hơn).<br>• Cần GPU (CUDA) để khai thác tối đa tốc độ $>30$ FPS ở độ phân giải cao. |
| **Khuyến nghị ứng dụng** | Chọn **Custom CNN** cho các thiết bị cấu hình thấp, camera cố định chính diện (điểm danh, phỏng vấn trực tuyến đủ sáng). | Chọn **YOLOv11** cho môi trường thực tế phức tạp, nhiều góc quay, nhiều người (giám sát lớp học, đánh giá trải nghiệm khách hàng tại quầy). |

> **Kết luận chung của Nhóm 10:** Việc thiết kế kiến trúc tách rời và tích hợp song song cả **Custom CNN** và **YOLOv11** trên cùng một nền tảng Web cho phép người dùng đánh giá trực quan sự đánh đổi (trade-off) giữa **tốc độ/tài nguyên** và **độ chính xác/độ bền vững**, đồng thời lựa chọn mô hình tối ưu nhất cho từng bối cảnh triển khai thực tế.
