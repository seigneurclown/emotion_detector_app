# Wrapper chạy nhanh benchmark thật từ thư mục gốc
import argparse
from scripts.benchmark_models import run_benchmark, DEFAULT_TEST_DIR

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Real Ground-Truth Benchmark: Custom CNN vs YOLOv11')
    parser.add_argument('--test-dir', type=str, default=DEFAULT_TEST_DIR,
                        help='Thư mục chứa 7 thư mục cảm xúc có nhãn thật (mặc định: test_dataset)')
    args = parser.parse_args()
    run_benchmark(test_dir=args.test_dir)
