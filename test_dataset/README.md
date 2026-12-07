# Thư mục Tập Ảnh Kiểm Thử Chưa Huấn Luyện (`test_dataset/`)

Thư mục này dùng cho cả **Cấp độ 1 trên Web** (chọn/random ảnh Test so sánh Ground Truth Đúng/Sai) và **Script Benchmark thật** (`python benchmark_models.py`).

## Cấu trúc 7 thư mục nhãn chuẩn
```text
test_dataset/
├── Angry/      # Chứa ảnh thật thuộc lớp Angry (từ tập Test chưa huấn luyện)
├── Disgust/    # Chứa ảnh thật thuộc lớp Disgust
├── Fear/       # Chứa ảnh thật thuộc lớp Fear
├── Happy/      # Chứa ảnh thật thuộc lớp Happy
├── Sad/        # Chứa ảnh thật thuộc lớp Sad
├── Surprise/   # Chứa ảnh thật thuộc lớp Surprise
└── Neutral/    # Chứa ảnh thật thuộc lớp Neutral
```

## Cách nạp nhanh 140 ảnh Test thật từ Google Colab
Chạy notebook [`notebooks/Train_YOLOv11_AffectNet_Colab.ipynb`](../notebooks/Train_YOLOv11_AffectNet_Colab.ipynb) và giải nén file `nhom10_yolo11_affectnet_pack.zip` vào thư mục gốc dự án — hệ thống sẽ tự điền đủ cả `models/yolo11_best.pt` và 140 ảnh Test thật (20 ảnh/cảm xúc) vào đúng 7 thư mục trên.
