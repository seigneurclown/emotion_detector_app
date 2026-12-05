# Wrapper chạy nhanh benchmark_models.py từ thư mục gốc
import argparse
from scripts.benchmark_models import run_benchmark

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Benchmark Custom CNN vs YOLOv11')
    parser.add_argument('--frames', type=int, default=30, help='Số khung hình chạy đo kiểm (mặc định: 30)')
    parser.add_argument('--images-dir', type=str, default=None, help='Thư mục chứa ảnh kiểm thử thật (tùy chọn)')
    args = parser.parse_args()
    run_benchmark(num_frames=args.frames, images_dir=args.images_dir)
