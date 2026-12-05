"""
Root Entrypoint - Facial Emotion Recognition AI Service
File này là điểm kích hoạt nhanh từ thư mục gốc, chuyển tiếp xử lý tới backend/app.py.
"""
import os
import sys

# Thiết lập đường dẫn import
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from backend.app import app

if __name__ == '__main__':
    print("[AI Server] Starting Flask AI & MongoDB API server at http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)