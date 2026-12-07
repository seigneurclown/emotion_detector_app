# -*- coding: utf-8 -*-
"""Tạo file báo cáo Word chuẩn chỉnh: Bao_Cao_Do_An_2_Nhom_10.docx"""
import os
import sys
import csv
import glob
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(ROOT_DIR, 'docs')
CHARTS_DIR = os.path.join(DOCS_DIR, 'charts')
OUT_PATH = os.path.join(ROOT_DIR, 'Bao_Cao_Do_An_2_Nhom_10.docx')

FONT = 'Times New Roman'
BODY_PT = 13
TABLE_PT = 11
LINE_SPACING = 1.3
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
_counter = {'table': 0, 'figure': 0}


def load_json(path, default=None):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return default


def load_training_summary():
    matches = glob.glob(os.path.join(ROOT_DIR, 'notebooks', '**', 'results.csv'), recursive=True)
    if not matches:
        return None
    with open(matches[0], 'r', encoding='utf-8') as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return None
    acc_key = next((k for k in rows[0] if 'top1' in k), None)
    if not acc_key:
        return None
    accs = [float(r[acc_key]) for r in rows]
    best_idx = max(range(len(accs)), key=lambda i: accs[i])
    return {'epochs': len(rows), 'best_val_acc': accs[best_idx] * 100.0, 'best_epoch': best_idx + 1}


BENCH = load_json(os.path.join(ROOT_DIR, 'benchmark_results.json'))
YOLO_METRICS = load_json(os.path.join(DOCS_DIR, 'training_results_yolo11', 'metrics_yolo11.json'), {})
TRAIN = load_training_summary()
if not BENCH or not BENCH['models']['yolo11'].get('ready'):
    sys.exit('Thiếu benchmark_results.json hoặc chưa có kết quả YOLOv11.')
CNN, YOLO, ENV = BENCH['models']['cnn'], BENCH['models']['yolo11'], BENCH['environment']


def set_run_font(run, size=None, bold=False, italic=False):
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts')) or OxmlElement('w:rFonts')
    if rfonts.getparent() is None:
        rpr.append(rfonts)
    for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        rfonts.set(qn(attr), FONT)
    if size:
        run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)


def setup_document():
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin = Cm(2.0), Cm(2.0), Cm(3.0), Cm(2.0)
    for st_name, sz, b in (('Normal', BODY_PT, False), ('Heading 1', 15, True), ('Heading 2', 14, True), ('Heading 3', 13, True)):
        st = doc.styles[st_name]
        st.font.name = FONT
        st.font.size = Pt(sz)
        st.font.bold = b
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.line_spacing = LINE_SPACING
    return doc


def para(doc, text='', align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False, size=BODY_PT, indent_first=True, after=4):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = LINE_SPACING
    if indent_first and align == WD_ALIGN_PARAGRAPH.JUSTIFY:
        p.paragraph_format.first_line_indent = Cm(1.0)
    if text:
        set_run_font(p.add_run(text), size, bold, italic)
    return p


def bullet(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1.0)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = LINE_SPACING
    set_run_font(p.add_run('- ' + text), BODY_PT)


def heading(doc, text, level):
    h = doc.add_heading(level=level)
    set_run_font(h.add_run(text), {1: 15, 2: 14, 3: 13}[level], bold=True)


def caption(doc, kind, text):
    _counter[kind] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    set_run_font(p.add_run(f'{"Bảng" if kind == "table" else "Hình"} {_counter[kind]}. {text}'), 12, bold=True, italic=(kind == 'figure'))


def make_table(doc, headers, rows, widths_cm, center_cols=()):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_pr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        + ''.join(f'<w:{e} w:val="single" w:sz="4" w:space="0" w:color="000000"/>' for e in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'))
        + '</w:tblBorders>'))
    for i, h in enumerate(headers):
        c = table.rows[0].cells[i]
        c.width = Cm(widths_cm[i])
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="D9D9D9"/>'))
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(h), TABLE_PT, bold=True)
    for r in rows:
        row = table.add_row()
        for i, val in enumerate(r):
            c = row.cells[i]
            c.width = Cm(widths_cm[i])
            c.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            lines = str(val).split('\n')
            for idx, ln in enumerate(lines):
                p = c.paragraphs[0] if idx == 0 else c.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i in center_cols else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.15
                set_run_font(p.add_run(ln), TABLE_PT)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_picture(doc, path, width_cm):
    if os.path.exists(path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(path, width=Cm(width_cm))


def build_architecture_figure(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=180)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
    def box(x, y, w, h, title, lines, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='black', lw=1.1))
        ax.text(x + w / 2, y + h - 3.0, title, ha='center', va='top', fontsize=9.2, fontweight='bold')
        ax.text(x + w / 2, y + h - 8.5, '\n'.join(lines), ha='center', va='top', fontsize=8.0, linespacing=1.3)
    box(2, 74, 96, 22, 'Tầng 1. Giao diện người dùng (React 18 + Vite, cổng 3000)',
        ['Thu hình bằng navigator.mediaDevices.getUserMedia, vẽ khung bằng HTML5 Canvas',
         'Ba cấp độ: Test Dataset, Upload ảnh, Webcam. Biểu đồ Chart.js (History và Analytics)'], '#EDEDED')
    box(2, 48, 96, 22, 'Tầng 2. Máy chủ ứng dụng (Python Flask, cổng 5000)',
        ['RESTful API: /predict, /api/models, /api/test-dataset, /api/logs, /api/sessions, /api/analytics'], '#F7F7F7')
    box(2, 22, 46, 22, 'Tầng 3a. Nhánh Custom CNN', ['Haar Cascade (CLAHE) tìm khuôn mặt', 'Ảnh xám 48x48, fer2013_model.pth'], '#EDEDED')
    box(52, 22, 46, 22, 'Tầng 3b. Nhánh YOLOv11', ['Haar Cascade (CLAHE) tìm khuôn mặt', 'Ảnh màu 224x224, yolo11_best.pt'], '#EDEDED')
    box(2, 1, 96, 17, 'Tầng 4. Lưu trữ dữ liệu (Docker Compose)',
        ['MongoDB (cổng 27017): detection_sessions, prediction_logs. Mongo Express (cổng 8081)'], '#F7F7F7')
    for x in (25, 75):
        ax.add_patch(FancyArrowPatch((x, 48), (x, 44.5), arrowstyle='-|>', mutation_scale=12, lw=1.1, color='black'))
    ax.add_patch(FancyArrowPatch((50, 74), (50, 70.5), arrowstyle='<|-|>', mutation_scale=12, lw=1.1, color='black'))
    ax.add_patch(FancyArrowPatch((50, 22), (50, 18.5), arrowstyle='<|-|>', mutation_scale=12, lw=1.1, color='black'))
    plt.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close()


def build_benchmark_figure(path):
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), dpi=180)
    labels, colors = ['Custom CNN', 'YOLOv11'], ['#555555', '#BBBBBB']
    for ax, vals, title, fmt, ylim in (
        (axes[0], [CNN['accuracy_val'], YOLO['accuracy_val']], 'Accuracy (%)', '{:.2f}', 100),
        (axes[1], [CNN['f1_score'], YOLO['f1_score']], 'Macro F1-score', '{:.4f}', 1.0),
        (axes[2], [CNN['avg_latency_ms'], YOLO['avg_latency_ms']], 'Độ trễ TB (ms/ảnh)', '{:.2f}', max(CNN['avg_latency_ms'], YOLO['avg_latency_ms']) * 1.4),
    ):
        bars = ax.bar(labels, vals, color=colors, edgecolor='black', width=0.5)
        ax.set_title(title, fontsize=10, fontweight='bold'); ax.set_ylim(0, ylim); ax.grid(axis='y', linestyle='--', alpha=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ylim * 0.02, fmt.format(v), ha='center', fontsize=9, fontweight='bold')
    plt.tight_layout(); plt.savefig(path, facecolor='white'); plt.close()


def main():
    doc = setup_document()

    # Trang bìa
    for txt, sz, b, af in [
        ('BÁO CÁO ĐỒ ÁN', 16, True, 4), ('Môn học: ĐỒ ÁN LẬP TRÌNH ỨNG DỤNG 2', 14, True, 40),
        ('ĐỀ TÀI', 14, True, 8), ('XÂY DỰNG ỨNG DỤNG WEB NHẬN DIỆN CẢM XÚC KHUÔN MẶT', 16, True, 4),
        ('Khai thác và so sánh thực nghiệm 2 bộ dữ liệu (FER-2013 và AffectNet / YOLOv11)', 14, True, 55),
        ('Nhóm thực hiện: NHÓM 10', 14, True, 10),
        ('Bùi Minh Huy - MSSV: 2474801030022', 13, False, 4),
        ('Nguyễn Gia Khang - MSSV: 2474801030028', 13, False, 4),
    ]:
        para(doc, txt, WD_ALIGN_PARAGRAPH.CENTER, bold=b, size=sz, indent_first=False, after=af)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # Chương 1
    heading(doc, 'CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI VÀ KẾ HOẠCH THỰC HIỆN (TUẦN 1 - 2)', 1)
    heading(doc, '1.1. Đặt vấn đề và mục tiêu đề tài', 2)
    para(doc, 'Nhận diện cảm xúc khuôn mặt là bài toán phân loại ảnh có nhiều ứng dụng trong giáo dục trực tuyến và phân tích hành vi người dùng. Đề tài xây dựng ứng dụng web nhận diện bảy cảm xúc (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) theo thời gian thực và lựa chọn phương án huấn luyện độc lập hai mô hình (Custom CNN và YOLOv11) trên hai bộ dữ liệu để đối chuẩn thực nghiệm.')
    heading(doc, '1.2. Kiến trúc hệ thống và công nghệ sử dụng', 2)
    arch_png = os.path.join(CHARTS_DIR, 'kien_truc_he_thong.png')
    build_architecture_figure(arch_png)
    add_picture(doc, arch_png, 15.5)
    caption(doc, 'figure', 'Kiến trúc hệ thống bốn tầng tách rời hai nhánh AI')
    caption(doc, 'table', 'Tổng hợp công nghệ sử dụng (Tech Stack)')
    make_table(doc, ['Tầng', 'Công nghệ', 'Vai trò'], [
        ['Frontend', 'React 18, Vite, HTML5 Canvas, Chart.js, getUserMedia', 'Xây dựng giao diện ba cấp độ, vẽ Bounding Box và trực quan hóa biểu đồ'],
        ['Backend', 'Python 3, Flask, Flask-CORS, PyMongo', 'Cung cấp RESTful API suy luận (/predict), ghi log và Aggregation Pipeline'],
        ['AI và CV', 'PyTorch, Ultralytics YOLOv11, OpenCV (Haar Cascade, CLAHE)', 'Chạy độc lập mô hình Custom CNN và YOLOv11n-cls'],
        ['Dữ liệu', 'MongoDB, Mongo Express, Docker Compose', 'Lưu trữ detection_sessions và prediction_logs'],
    ], [3.0, 6.5, 6.5])

    heading(doc, '1.3. Bảng kế hoạch và tiến độ thực hiện 15 tuần', 2)
    caption(doc, 'table', 'Kế hoạch và tiến độ thực hiện đồ án (Nhóm 10)')
    make_table(doc, ['Tuần', 'Nội dung thực hiện', 'Giải pháp kỹ thuật', 'Tiến độ', 'Kết quả', 'Ghi chú'], [
        ['1 - 2', 'Xác định đề tài và lựa chọn kiến trúc hệ thống', '- Khảo sát bài toán bảy cảm xúc.\n- Lựa chọn tách rời hai mô hình trên hai bộ dữ liệu.\n- Lựa chọn Flask, PyTorch, YOLOv11, OpenCV, MongoDB, React.', '100%', 'Tài liệu đặc tả và sơ đồ kiến trúc bốn tầng', 'Hai nhánh suy luận độc lập'],
        ['3 - 4', 'Chuẩn hóa hai bộ dữ liệu', '- Đọc fer2013.csv, chuẩn hóa ảnh xám 48x48 về [-1, 1].\n- Chuẩn hóa AffectNet theo định dạng YOLO bảy lớp.', '100%', 'Hai bộ dữ liệu sạch sẵn sàng huấn luyện', 'Chia riêng tập Test chưa huấn luyện'],
        ['5 - 6', 'Huấn luyện độc lập hai mô hình', '- Xây dựng và huấn luyện Custom CNN trên FER-2013.\n- Huấn luyện YOLOv11n-cls 25 epoch trên AffectNet.', '100%', 'Tệp trọng số fer2013_model.pth và yolo11_best.pt', 'Lưu trọng số và biểu đồ huấn luyện'],
        ['7 - 8', 'Đánh giá Cấp độ 1 và xây dựng giao diện Web', '- Tính Accuracy, Macro F1 trên tập Test.\n- Dựng giao diện React, HTML5 Canvas và bộ chọn mô hình.', '100%', 'Bảng đánh giá Cấp độ 1 và giao diện Web', 'Chuyển đổi linh hoạt giữa hai mô hình'],
        ['9 - 10', 'Xây dựng Backend Flask, MongoDB và Cấp độ 2', '- Cấu hình Docker Compose chạy MongoDB và Mongo Express.\n- Viết RESTful API và chức năng tải ảnh lên (cv2.imdecode).', '100%', 'Backend ổn định và chức năng Upload ảnh', 'Dùng CLAHE tăng độ nhạy tìm mặt'],
        ['11 - 12', 'Tích hợp Cấp độ 3 và cơ chế Auto-Log', '- Truy xuất webcam bằng getUserMedia, nén Base64 JPEG.\n- Gom lô dữ liệu mỗi 2 giây ghi bằng insert_many và upsert.', '100%', 'Nhận diện webcam realtime và Auto-Log', 'Khóa cờ chống nghẽn hàng đợi'],
        ['13 - 14', 'Kiểm thử, thống kê và đối chuẩn hai mô hình', '- Vẽ biểu đồ Doughnut, Line Chart từ Aggregation Pipeline.\n- Chạy benchmark_models.py đo trên 140 ảnh Test thật.', '100%', 'Trang History and Analytics và benchmark_results.json', 'Đo trên cùng cấu hình và tập ảnh'],
        ['15', 'Hoàn thiện báo cáo và kịch bản trình diễn', '- Tổng hợp số liệu thực nghiệm và biểu đồ so sánh.\n- Hoàn thiện báo cáo Word và kịch bản trình diễn ba cấp độ.', '100%', 'Báo cáo Word hoàn chỉnh và sản phẩm Web', 'Đã tinh gọn mã nguồn tối ưu'],
    ], [1.3, 2.9, 5.2, 1.3, 3.0, 2.3], center_cols=(0, 3))

    # Chương 2
    heading(doc, 'CHƯƠNG 2. THU THẬP DỮ LIỆU VÀ HUẤN LUYỆN MÔ HÌNH AI (TUẦN 3 - 6)', 1)
    heading(doc, '2.1. Chuẩn hóa hai bộ dữ liệu', 2)
    bullet(doc, 'Dataset 1 (FER-2013): Gồm khoảng 35.887 mẫu ảnh xám 48x48 trong fer2013.csv, chuẩn hóa tensor về [-1, 1], tăng cường dữ liệu bằng RandomHorizontalFlip, RandomRotation và xử lý mất cân bằng bằng Class Weights.')
    bullet(doc, 'Dataset 2 (AffectNet): Ảnh màu RGB tự nhiên cấu hình trong affectnet_emotion.yaml gồm 2.800 ảnh train, 474 ảnh val và 475 ảnh test (trích 140 ảnh làm test_dataset đối chuẩn).')
    heading(doc, '2.2. Huấn luyện độc lập hai mô hình', 2)
    cnn_params = f'{CNN["parameters"]:,}'.replace(',', '.')
    yolo_params = f'{YOLO["parameters"]:,}'.replace(',', '.')
    bullet(doc, f'Mô hình 1 (Custom CNN - PyTorch): Ba khối Conv2d (32, 64, 128), BatchNorm2d, ReLU, MaxPool2d và tầng Linear phân loại bảy lớp ({cnn_params} tham số, {CNN["size_mb"]} MB), tối ưu Adam và CrossEntropyLoss, xuất fer2013_model.pth.')
    bullet(doc, f'Mô hình 2 (YOLOv11n-cls - Ultralytics): Tinh chỉnh 25 epoch (imgsz 224, batch 64, AdamW) với khối C3k2 và C2PSA ({yolo_params} tham số, {YOLO["size_mb"]} MB), xuất yolo11_best.pt. Trên 475 ảnh tập Test AffectNet đạt Accuracy {YOLO_METRICS.get("accuracy_pct", 61.26):.2f}% và Macro F1 {YOLO_METRICS.get("f1_macro", 0.6078):.4f}.')
    add_picture(doc, os.path.join(DOCS_DIR, 'training_results_yolo11', 'results.png'), 15.0)
    caption(doc, 'figure', 'Quá trình huấn luyện YOLOv11n-cls qua 25 epoch')

    # Chương 3
    heading(doc, 'CHƯƠNG 3. XÂY DỰNG HỆ THỐNG ỨNG DỤNG WEB BA CẤP ĐỘ (TUẦN 7 - 12)', 1)
    heading(doc, '3.1. Giao diện Web Frontend', 2)
    para(doc, 'Giao diện xây dựng bằng React và Vite (Dark Mode) trong EmotionDetector.jsx, sử dụng hai lớp video và HTML5 Canvas chồng khít kích thước 640x480 để vẽ Bounding Box, nhãn cảm xúc và độ tin cậy mà không làm giật luồng hình ảnh, kèm bộ chọn chuyển đổi độc lập giữa Custom CNN và YOLOv11.')
    heading(doc, '3.2. Backend Flask và cơ sở dữ liệu MongoDB', 2)
    para(doc, 'Docker Compose khởi chạy MongoDB (cổng 27017) và Mongo Express (cổng 8081) với hai collection detection_sessions và prediction_logs. Backend Flask (app.py) cung cấp các API: POST /predict (trả về danh sách khuôn mặt, inference_ms, fps), GET /api/models, GET /api/test-dataset, POST /api/test-dataset/evaluate, POST /api/logs (insert_many và update_one upsert), GET /api/sessions và GET /api/analytics/{session_id}.')
    heading(doc, '3.3. Triển khai ba cấp độ nhận diện và cơ chế Auto-Log', 2)
    bullet(doc, 'Cấp độ 1: Gọi /api/test-dataset/evaluate chọn ngẫu nhiên hoặc chỉ định ảnh trong test_dataset (đọc bằng np.fromfile và cv2.imdecode), chạy độc lập hai mô hình và đối chiếu đúng sai với nhãn thật.')
    bullet(doc, 'Cấp độ 2: Đọc ảnh tải lên bằng FileReader, thu phóng giữ nguyên tỷ lệ vào canvas 640x480 và gửi chuỗi Base64 về /predict để suy luận.')
    bullet(doc, 'Cấp độ 3: Thu hình bằng navigator.mediaDevices.getUserMedia, nén JPEG chất lượng 0,6 gửi định kỳ 150 ms kèm cờ khóa isSendingRef chống nghẽn hàng đợi; khi bật Auto-Log, hệ thống gom lô bản ghi mỗi 2 giây gửi về /api/logs.')

    # Chương 4
    heading(doc, 'CHƯƠNG 4. KIỂM THỬ HỆ THỐNG, THỐNG KÊ VÀ SO SÁNH HAI MÔ HÌNH (TUẦN 13 - 15)', 1)
    heading(doc, '4.1. Trực quan hóa thống kê (History and Analytics)', 2)
    para(doc, 'Trang HistoryAnalytics.jsx truy vấn MongoDB Aggregation Pipeline ($match, $group, $avg) để hiển thị bốn thẻ KPI (tổng lượt nhận diện, cảm xúc chủ đạo, độ tin cậy trung bình, độ trễ trung bình), biểu đồ Doughnut phân bố bảy cảm xúc, biểu đồ Line biến thiên độ tin cậy theo thời gian và bảng đối chuẩn hiệu năng giữa hai mô hình.')
    heading(doc, '4.2. Kiểm thử chức năng và ngoại lệ', 2)
    caption(doc, 'table', 'Tổng hợp kết quả kiểm thử ba cấp độ và trường hợp ngoại lệ')
    make_table(doc, ['Mã', 'Nhóm', 'Nội dung kiểm thử', 'Kết quả'], [
        ['TC-01', 'Cấp độ 1', 'Kiểm tra /api/models và /api/test-dataset/evaluate trên ảnh có nhãn thật', 'Đạt'],
        ['TC-02', 'Cấp độ 1', 'Chạy benchmark_models.py trên 140 ảnh Test và xuất benchmark_results.json', 'Đạt'],
        ['TC-03', 'Cấp độ 2', 'Suy luận ảnh chứa một khuôn mặt và nhiều khuôn mặt trên cả CNN và YOLOv11', 'Đạt'],
        ['TC-04', 'Cấp độ 3', 'Nhận diện webcam realtime bằng getUserMedia và ghi Auto-Log vào MongoDB', 'Đạt'],
        ['TC-05', 'Ngoại lệ', 'Khung hình không có mặt trả về danh sách rỗng; ảnh hoặc model_type sai trả mã 400; MongoDB tắt trả mã 503', 'Đạt'],
    ], [1.6, 2.2, 10.2, 2.0], center_cols=(0, 3))

    heading(doc, '4.3. Thực nghiệm đối chuẩn và so sánh hai mô hình', 2)
    para(doc, f'Kết quả đo trên {ENV["test_samples"]} ảnh Test thật (20 ảnh mỗi lớp) trên {ENV["os"]} ({ENV["cpu_cores"]} luồng CPU):')
    caption(doc, 'table', 'So sánh định lượng giữa Custom CNN và YOLOv11')
    make_table(doc, ['Tiêu chí', 'Custom CNN (FER-2013)', 'YOLOv11n-cls (AffectNet)'], [
        ['Tệp trọng số', 'models/fer2013_model.pth', 'models/yolo11_best.pt'],
        ['Dung lượng (MB)', f'{CNN["size_mb"]:.2f}', f'{YOLO["size_mb"]:.2f}'],
        ['Số tham số', cnn_params, yolo_params],
        ['Accuracy (%)', f'{CNN["accuracy_val"]:.2f}%', f'{YOLO["accuracy_val"]:.2f}%'],
        ['Macro F1-score', f'{CNN["f1_score"]:.4f}', f'{YOLO["f1_score"]:.4f}'],
        ['Độ trễ trung bình (ms/frame)', f'{CNN["avg_latency_ms"]:.2f}', f'{YOLO["avg_latency_ms"]:.2f}'],
        ['Tốc độ ước tính (FPS)', f'{CNN["fps"]:.1f}', f'{YOLO["fps"]:.1f}'],
        ['RAM tiến trình (MB)', f'{CNN["ram_rss_mb"]:.1f}', f'{YOLO["ram_rss_mb"]:.1f}'],
    ], [6.0, 5.0, 5.0], center_cols=(1, 2))

    bench_png = os.path.join(CHARTS_DIR, 'so_sanh_hai_mo_hinh.png')
    build_benchmark_figure(bench_png)
    add_picture(doc, bench_png, 15.5)
    caption(doc, 'figure', 'Biểu đồ đối chuẩn Accuracy, Macro F1-score và độ trễ của hai mô hình')
    add_picture(doc, os.path.join(CHARTS_DIR, 'confusion_matrix_cnn.png'), 10.5)
    caption(doc, 'figure', 'Ma trận nhầm lẫn của Custom CNN trên 140 ảnh Test')
    add_picture(doc, os.path.join(CHARTS_DIR, 'confusion_matrix_yolo11.png'), 10.5)
    caption(doc, 'figure', 'Ma trận nhầm lẫn của YOLOv11n-cls trên 140 ảnh Test')

    caption(doc, 'table', 'Ưu điểm và nhược điểm của hai mô hình')
    make_table(doc, ['Mô hình', 'Ưu điểm', 'Nhược điểm'], [
        ['Custom CNN (FER-2013)', f'- Ít tham số ({cnn_params}) và tiết kiệm RAM ({CNN["ram_rss_mb"]:.1f} MB).\n- Tốc độ xử lý nhanh trên CPU.', '- Ảnh xám 48x48 làm giảm độ chính xác khi kiểm thử trên ảnh màu tự nhiên AffectNet.'],
        ['YOLOv11n-cls (AffectNet)', f'- Độ chính xác vượt trội ({YOLO["accuracy_val"]:.2f}% so với {CNN["accuracy_val"]:.2f}%).\n- Tệp trọng số rất nhẹ ({YOLO["size_mb"]:.2f} MB).', f'- Chiếm dụng RAM cao hơn ({YOLO["ram_rss_mb"]:.1f} MB) và cần thư viện Ultralytics.'],
    ], [3.8, 6.2, 6.0])

    heading(doc, '4.4. Kết luận và hướng phát triển', 2)
    para(doc, 'Hệ thống đã hoàn thiện đầy đủ ba cấp độ nhận diện, tách rời hai mô hình độc lập, lưu trữ tự động vào MongoDB và trực quan hóa thống kê. Hướng phát triển tiếp theo là kết hợp thư viện MediaPipe theo dõi ánh mắt và tư thế đầu để đánh giá mức độ tập trung trong học tập trực tuyến, đồng thời tối ưu suy luận bằng ONNX Runtime.')

    doc.save(OUT_PATH)
    print('[OK] Đã xuất báo cáo:', OUT_PATH)


if __name__ == '__main__':
    main()
