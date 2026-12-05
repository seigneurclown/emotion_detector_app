# MÔ HÌNH KIẾN TRÚC HỆ THỐNG (SYSTEM ARCHITECTURE)

**Đề tài:** Xây dựng ứng dụng web nhận diện cảm xúc khuôn mặt - 2 Dataset (FER-2013 & AffectNet)  
**Nhóm thực hiện:** Nhóm 10 (Bùi Minh Huy - 2474801030022, Nguyễn Gia Khang - 2474801030028)

---

## 1. Sơ Đồ Kiến Trúc Tổng Thể 4 Tầng (Mermaid Diagram)

```mermaid
flowchart TB
    subgraph Client["TẦNG 1: PRESENTATION LAYER (React 18 + Vite - Port 3000)"]
        Webcam["Webcam API (getUserMedia)"]
        Canvas["HTML5 Canvas Overlay\n(Bounding Box + Nhãn Cảm xúc)"]
        Charts["Dashboard Analytics\n(Chart.js: Doughnut & Line Timeline)"]
        AuthUI["Login / Register UI\n(JWT Bearer Token)"]
    end

    subgraph Backend["TẦNG 2: APPLICATION & API LAYER"]
        Flask["Python Flask AI Server (Port 5000)\n- POST /predict\n- POST /api/logs\n- GET /api/sessions\n- GET /api/analytics/<session_id>\n- GET /api/models"]
        AuthAPI["Node.js / Express Auth Service\n- POST /api/auth/login\n- POST /api/auth/register\n- GET /api/emotion-logs"]
    end

    subgraph AIEngine["TẦNG 3: AI & COMPUTER VISION LAYER (PyTorch & OpenCV)"]
        OpenCV["OpenCV (cv2)\nBase64 Decode & Image Preprocessing"]
        subgraph Model1["Nhánh 1: 2-Stage Pipeline (FER-2013)"]
            Haar["Haar Cascade Classifier\n(haarcascade_frontalface_default.xml)"]
            CNN["Custom EmotionCNN (48x48 Grayscale)\n(fer2013_model.pth - 44.63 ms/frame)"]
        end
        subgraph Model2["Nhánh 2: 1-Stage Pipeline (AffectNet)"]
            YOLO["Ultralytics YOLOv11 (640x640 RGB)\n(yolo11n.pt / yolo11_best.pt - 72.83 ms/frame)"]
        end
    end

    subgraph Storage["TẦNG 4: DATA PERSISTENCE LAYER (Docker & Prisma)"]
        Mongo[("MongoDB Container (Port 27017)\nDatabase: emotion_db\n- detection_sessions\n- prediction_logs")]
        MongoExpress["Mongo Express Web UI\n(Port 8081)"]
        SQLite[("SQLite Database (dev.db)\nPrisma ORM\n- User\n- EmotionLog")]
    end

    Webcam -->|"Trích xuất Frame (150ms)"| Flask
    Flask -->|"Giải mã ảnh"| OpenCV
    OpenCV -->|"model_type = cnn"| Haar
    Haar -->|"Crop ROI 48x48"| CNN
    OpenCV -->|"model_type = yolo11"| YOLO
    CNN -->|"JSON {box, emotion, confidence}"| Canvas
    YOLO -->|"JSON {box, emotion, confidence}"| Canvas
    Canvas -->|"Auto-Log (2s) / Capture"| Flask
    Flask -->|"Batch Insert & Aggregation"| Mongo
    Mongo -->|"Dữ liệu thống kê"| Charts
    Mongo <--> MongoExpress
    AuthUI <-->|"JWT + HttpOnly Cookie"| AuthAPI
    AuthAPI <--> SQLite
```

---

## 2. Sơ Đồ Tuần Tự Luồng Nhận Diện & Lưu Trữ Thời Gian Thực (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    actor User as Người dùng
    participant Web as React Client (:3000)
    participant Flask as Flask AI Server (:5000)
    participant AI as AI Engine (CNN / YOLOv11)
    participant DB as MongoDB (:27017)

    User->>Web: Bật Webcam & Chọn Model (Custom CNN / YOLOv11)
    loop Mỗi 150ms (Real-time Loop)
        Web->>Web: Chụp frame từ <video> sang <canvas> ẩn (Base64 JPEG)
        Web->>Flask: POST /predict { image, model_type }
        Flask->>AI: Giải mã OpenCV & chạy suy luận (CNN hoặc YOLOv11)
        AI-->>Flask: Trả về danh sách khuôn mặt [{ box, emotion, confidence }] + inference_ms
        Flask-->>Web: 200 OK JSON { faces, model_used, inference_ms }
        Web->>Web: Vẽ Bounding Box + Nhãn cảm xúc lên HTML5 Canvas Overlay
    end

    opt Khi bật Auto-Log (mỗi 2 giây) hoặc bấm Capture & Log
        Web->>Flask: POST /api/logs { session_id, user_email, faces }
        Flask->>DB: insert_many() vào prediction_logs & upsert detection_sessions
        DB-->>Flask: Xác nhận lưu thành công
        Flask-->>Web: 201 Created { inserted_count }
    end

    User->>Web: Mở tab History & Analytics
    Web->>Flask: GET /api/analytics/<session_id>
    Flask->>DB: Chạy Aggregation Pipeline ($match, $group, $avg)
    DB-->>Flask: Trả về distribution (7 cảm xúc) + timeline (50 bản ghi)
    Flask-->>Web: 200 OK JSON Analytics
    Web->>Web: Render biểu đồ Doughnut & Line Chart (Chart.js)
```
