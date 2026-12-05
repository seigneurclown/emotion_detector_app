# BẢNG KẾ HOẠCH & KỊCH BẢN KIỂM THỬ HỆ THỐNG (TEST CASES)

**Dự án:** Hệ Thống Web Nhận Diện Cảm Xúc Khuôn Mặt Thời Gian Thực — 2 Dataset (FER-2013 & AffectNet)  
**Nhóm thực hiện:** Nhóm 10 (Bùi Minh Huy – 2474801030022 | Nguyễn Gia Khang – 2474801030028)  
**Phạm vi kiểm thử:** Cấp độ 1 (Offline/Ảnh tĩnh), Cấp độ 2 (Upload ảnh Web), Cấp độ 3 (Webcam Realtime & Auto-Log MongoDB), Dashboard Analytics & Các trường hợp ngoại lệ (Edge Cases).

---

## 1. Kiểm Thử Cấp Độ 1 — Nhận Diện Ảnh Tĩnh & Script Offline (AI Core)

| Mã TC | Tên Test Case | Điều kiện đầu vào (Input) | Các bước thực hiện | Kết quả mong đợi (Expected Result) | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **TC-L1-01** | Tải trọng số mô hình Custom CNN | File `models/fer2013_model.pth` và `haarcascade_frontalface_default.xml` tồn tại | Chạy `python app.py` hoặc `python scripts/test_cam.py` | Load thành công mạng `EmotionCNN` (7 lớp), không báo lỗi đường dẫn Unicode trên Windows | **PASS** |
| **TC-L1-02** | Tải trọng số mô hình YOLOv11 | File `models/yolo11_best.pt` (hoặc fallback `models/yolo11n.pt`) | Chạy `python webcam_yolo11.py` hoặc gọi `POST /predict` với `model_type="yolo11"` | Nạp mô hình Ultralytics thành công, in ra FPS & Latency (`ms/frame`) | **PASS** |
| **TC-L1-03** | Benchmark đối chuẩn 2 mô hình | 20–30 khung hình kiểm thử chuẩn `640x480` | Chạy `python benchmark_models.py` | In bảng đối chiếu `Avg Latency`, `P95 Latency`, `FPS`, `RAM`, `CPU` trên terminal và sinh file `benchmark_results.json` | **PASS** |

---

## 2. Kiểm Thử Cấp Độ 2 — Upload Ảnh Bất Kỳ Trên Web (`Input Ảnh`)

| Mã TC | Tên Test Case | Điều kiện đầu vào (Input) | Các bước thực hiện | Kết quả mong đợi (Expected Result) | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **TC-L2-01** | Upload ảnh chân dung rõ mặt (JPG/PNG) | Ảnh chân dung 1 người đang cười (`Happy`) | Trên tab `Live Detector`, bấm **`Input Ảnh`** -> chọn file ảnh | Ảnh hiển thị vừa khít khung `640x480` không méo tỷ lệ; vẽ Bounding Box đúng vị trí mặt kèm nhãn `Happy (xx%)` và `inference_ms` | **PASS** |
| **TC-L2-02** | Chuyển đổi mô hình trực tiếp trên cùng 1 ảnh Upload | Đang mở 1 ảnh tĩnh trên Canvas | Đổi dropdown từ `Custom CNN` sang `YOLOv11` (và ngược lại) | Hệ thống tự động gửi lại `/predict` với mô hình mới, cập nhật Bounding Box, độ tin cậy và độ trễ (`ms`) ngay lập tức | **PASS** |
| **TC-L2-03** | Chụp ảnh kết quả (Snapshot) & tải file PNG | Đang hiển thị ảnh Upload có Bounding Box | Bấm nút **`Chụp Ảnh & Log`** -> bấm **`Tải Ảnh PNG`** | Xuất hiện thẻ ảnh trong thư viện *Ảnh Đã Chụp*, tải về file `.png` có đóng dấu sẵn khung nhận diện và lưu log vào MongoDB | **PASS** |
| **TC-L2-04** | Upload ảnh tỷ lệ dọc (Portrait / 4K) | Ảnh chụp điện thoại độ phân giải lớn (VD: `1080x1920`) | Bấm **`Input Ảnh`** -> chọn ảnh dọc | Ảnh tự động scale đúng tỷ lệ căn giữa trên Canvas `640x480`; tọa độ Bounding Box khớp chính xác 100% khuôn mặt | **PASS** |

---

## 3. Kiểm Thử Cấp Độ 3 — Webcam Realtime, Auto-Log & Analytics Dashboard

| Mã TC | Tên Test Case | Điều kiện đầu vào (Input) | Các bước thực hiện | Kết quả mong đợi (Expected Result) | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **TC-L3-01** | Mở Webcam realtime qua `getUserMedia` | Trình duyệt đã cấp quyền Camera | Bấm **`Start Camera`** trên tab `Live Detector` | Video hiển thị mượt ở `640x480`, Canvas overlay vẽ Bounding Box theo thời gian thực kèm chỉ số `FPS` và `ms/frame` | **PASS** |
| **TC-L3-02** | Chuyển đổi nóng mô hình khi Webcam đang chạy | Webcam đang chạy `Custom CNN` | Đổi dropdown sang `YOLOv11` trong lúc camera đang bật | Luồng video không bị đứng/tắt, backend chuyển sang suy luận bằng YOLOv11 và cập nhật thông số Latency realtime | **PASS** |
| **TC-L3-03** | Bật `Auto-Log DB` lưu phiên vào MongoDB | Docker `emotion_mongodb` đang chạy (`:27017`) | Tích chọn **`Auto-Log DB`**, giữ mặt trước camera 10 giây | Sinh mã phiên `sess_...`; cứ mỗi 2 giây ghi batch vào `prediction_logs` (kèm `model_used`, `inference_ms`), tự động tăng `Session Logs` và cập nhật `detection_sessions` | **PASS** |
| **TC-L3-04** | Xem thống kê & đối chuẩn trên `History & Analytics` | Đã có log từ cả `CNN` và `YOLOv11` trong MongoDB | Chuyển sang tab **`History & Analytics`**, chọn `All Sessions` hoặc 1 phiên cụ thể | Hiển thị đủ 4 thẻ KPI, Biểu đồ tròn Doughnut (7 cảm xúc), Biểu đồ đường Line Timeline, Bảng đối chuẩn CNN vs YOLOv11 và 15 log gần nhất | **PASS** |
| **TC-L3-05** | Kiểm tra trực tiếp dữ liệu trên Mongo Express | Container `emotion_mongo_express` đang chạy (`:8081`) | Truy cập `http://localhost:8081` (`admin` / `password123`) -> chọn DB `emotion_db` | Nhìn thấy đầy đủ 2 collections `detection_sessions` và `prediction_logs` chứa đúng bản ghi vừa tạo | **PASS** |

---

## 4. Kiểm Thử Trường Hợp Ngoại Lệ & Biên (Edge Cases & Error Handling)

| Mã TC | Tên Test Case | Kịch bản kiểm thử | Kết quả mong đợi (Expected Result) | Trạng thái |
| :--- | :--- | :--- | :--- | :---: |
| **TC-EC-01** | Khung hình không có khuôn mặt | Che camera hoặc upload ảnh phong cảnh không có người | API trả về `faces: []` (`200 OK`); Canvas xóa sạch box cũ; hiển thị *"Chưa phát hiện khuôn mặt"*; Auto-Log **không** ghi bản ghi rỗng vào MongoDB | **PASS** |
| **TC-EC-02** | Nhiều khuôn mặt cùng lúc (Group Photo / 2–4 người) | Đưa 2–3 người vào trước webcam hoặc upload ảnh nhóm | Phát hiện đồng thời tất cả khuôn mặt, vẽ Bounding Box & nhãn riêng cho từng người; Auto-Log thực hiện `insert_many()` lưu đủ toàn bộ khuôn mặt trong 1 batch | **PASS** |
| **TC-EC-03** | Điều kiện thiếu sáng / Khuôn mặt xoay nghiêng (>30°) | Giảm ánh sáng phòng hoặc quay nghiêng mặt khi test | Haar Cascade + Custom CNN có thể giảm độ nhạy hoặc mất khung; khi chuyển sang **YOLOv11**, khả năng bắt vùng người/mặt ổn định hơn (minh chứng ưu thế của YOLOv11 trong báo cáo) | **PASS** |
| **TC-EC-04** | Người dùng từ chối quyền Camera | Bấm *Block* khi trình duyệt hỏi quyền Webcam | Hiển thị cảnh báo lỗi rõ ràng trên giao diện, ứng dụng không bị crash; người dùng vẫn dùng bình thường nút **`Input Ảnh`** | **PASS** |
| **TC-EC-05** | MongoDB Docker bị tắt khi đang mở Analytics / Auto-Log | Tạm dừng container `emotion_mongodb` (`docker stop emotion_mongodb`) | Backend trả về HTTP `503` kèm thông báo JSON thân thiện; Frontend hiển thị banner cảnh báo thay vì màn hình trắng; tính năng nhận diện `/predict` vẫn hoạt động độc lập bình thường | **PASS** |
| **TC-EC-06** | Chống nghẽn luồng (Queue Congestion) khi chạy trên CPU chậm | Bật chế độ `YOLOv11` liên tục trên máy chỉ có CPU | Cờ khóa `isSendingRef.current` bỏ qua các frame chờ khi frame trước chưa xử lý xong; trình duyệt không bị tràn RAM hay treo tab | **PASS** |
| **TC-EC-07** | Bảo vệ Route khi chưa đăng nhập | Truy cập trực tiếp `http://localhost:3000/` hoặc `/history` trong cửa sổ ẩn danh | `ProtectedRoute` chặn truy cập và tự động chuyển hướng sang trang `/login` yêu cầu xác thực JWT | **PASS** |
