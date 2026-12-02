# Pavement Distress AI – Hệ thống Đánh giá Mức độ Hư hỏng Mặt đường & GIS RAMS/PMS

Hệ thống prototype sử dụng kiến trúc **Cascade 2 giai đoạn (Edge–Cloud)** kết hợp **PostgreSQL + PostGIS** và **Deterministic Rule Engine** để tự động phát hiện, định lượng hình học, ánh xạ lý trình Cột Km và phân loại mức độ rủi ro hư hỏng mặt đường (`D00` nứt dọc, `D10` nứt ngang, `D20` nứt lưới/mai rùa, `D40` ổ gà).

---

## 1. Kiến trúc tổng thể

1. **Ingestion & Quality Gate (`ingestion_service.py`)**: Tách khung hình từ video (`MP4`/`MOV`), đồng bộ GPS (`CSV`/`JSON`/`GPX`) theo dấu thời gian và lọc khung hình mờ/lóa (Laplacian Variance & độ sáng).
2. **Stage 1 – Edge Object Detection (`detection_service.py`)**: Chạy mô hình `YOLOv8n FP16 ONNX` (`best_stage1_yolov8n_fp16.onnx`) với ngưỡng tối ưu (`tau_det = 0.38`, `iou_nms = 0.45`) phát hiện 4 nhãn bệnh lý và cắt ROI kèm lề `+15%`.
3. **Spatial Deduplication (`deduplication_service.py`)**: Kết hợp theo dõi đa khung hình **ByteTrack** và truy vấn không gian **PostGIS `ST_DWithin`** (bán kính `2.5m`, cùng loại bệnh lý) để gộp về một `distress_id` duy nhất và giữ khung hình nét nhất.
4. **IPM & Stage 2 Segmentation (`ipm_service.py`, `segmentation_service.py`)**: Duỗi ảnh ROI góc xiên sang mặt phẳng Top-down (`256×256` / `512×512`) bằng ma trận Homography từ `inspection_sessions`, sau đó chạy `DeepLabV3+ ResNet34 FP16 ONNX` sinh Binary Mask và lọc nhiễu hạt nhỏ.
5. **Geometric Quantification (`quantification_service.py`)**: Áp dụng **Zhang-Suen Skeletonization** và **Euclidean Distance Transform** để tính `length_m`, `width_mm`, `area_m2`.
6. **GIS Mapping & Rule Engine (`gis_service.py`, `decision_service.py`)**: Ánh xạ lý trình Cột Km trên `road_segments`, hợp nhất độ tin cậy **Min-weighted Confidence Fusion** và phân loại 4 mức rủi ro (`LOW`, `CONDITIONAL`, `HIGH`, `UNKNOWN`) theo `configs/rules_config.yaml`.

---

## 2. Cấu trúc thư mục dự án

```text
pavement-distress-ai/
├── backend/
│   ├── api/                 # FastAPI routers (sessions, analyze, distresses, map, admin)
│   ├── core/                # Error codes, JSON structured logging, static storage helpers
│   ├── database/            # Re-export ORM models
│   ├── models/
│   │   ├── database.py      # SQLAlchemy + GeoAlchemy2 (7 bảng PostGIS theo Mục 1.5)
│   │   ├── stage1_yolov8n/  # Weights YOLOv8n + model_card.json
│   │   ├── stage2_segmentation/ # DeepLabV3+ ResNet34 FP16 ONNX + model_card.json
│   │   └── ipm_calibration/
│   ├── schemas/             # Pydantic request/response models
│   ├── services/            # 8 services lõi của Cascade Pipeline
│   ├── main.py              # FastAPI Gateway + /static & Frontend serving
│   └── requirements.txt
├── configs/
│   └── rules_config.yaml    # Ngưỡng Rule Engine theo cấp hạng đường & Confidence Gates
├── data/
│   ├── sample_demo/         # Dữ liệu GPS mẫu (sample_ql32.csv)
│   ├── raw/
│   ├── processed/
│   └── test_queries/
├── docker/
│   ├── Dockerfile.backend
│   ├── docker-compose.yml   # postgres-postgis + backend + frontend
│   └── nginx.frontend.conf
├── docs/
│   └── SPEC.md              # Đề cương kỹ thuật dự án
├── experiments/
│   └── exp01_yolov8n/       # Báo cáo, biểu đồ & ngưỡng tối ưu Stage 1
├── frontend/
│   ├── index.html           # Web Dashboard (Screens 1–4) với TailwindCSS & Leaflet
│   ├── admin.html           # Trang quản trị /admin
│   └── js/                  # api.js, app.js, admin.js
├── scripts/
│   └── seed_gis.py          # Script khởi tạo dữ liệu tuyến mẫu QL32 (Hà Nội)
└── tests/                   # Unit tests kiểm thử pipeline & Rule Engine
```

> **Lưu ý về trọng số mô hình:** File `.gitignore` bỏ qua các trọng số `.pt`/`.onnx` có dung lượng $> 10\text{ MB}$ (`best_stage1_yolov8n.onnx` ~12.2 MB và `deeplabv3plus_resnet34_roi_fp16.onnx` ~42.8 MB). Đảm bảo tệp `backend/models/stage2_segmentation/deeplabv3plus_resnet34_roi_fp16.onnx` đã có sẵn trên máy khi chạy Stage 2.

---

## 3. Hướng dẫn khởi chạy bằng Docker Compose (Khuyến nghị)

Yêu cầu: đã cài **Docker** và **Docker Compose**.

### Bước 1: Dựng và khởi chạy toàn bộ cụm container
Từ thư mục gốc `pavement-distress-ai/`:

```bash
docker compose -f docker/docker-compose.yml up -d --build
```

Lệnh trên sẽ khởi động 3 container:
- `postgres-postgis` (`postgis/postgis:15-3.4`) tại cổng `5432`
- `backend` (FastAPI + ONNXRuntime + OpenCV + FFmpeg) tại cổng `8000`
- `frontend` (`nginx:1.27-alpine` phục vụ UI và proxy `/api/`, `/static/`) tại cổng `3000`

Kiểm tra trạng thái các container và API:

```bash
docker compose -f docker/docker-compose.yml ps
curl http://localhost:8000/health
```

### Bước 2: Khởi tạo dữ liệu tuyến đường GIS mẫu QL32 (Hà Nội)

```bash
docker compose -f docker/docker-compose.yml exec backend python scripts/seed_gis.py
```

*(Để reset và nạp lại từ đầu, thêm cờ `--reset`)*:

```bash
docker compose -f docker/docker-compose.yml exec backend python scripts/seed_gis.py --reset
```

### Bước 3: Truy cập giao diện & tài liệu API
- **Web GIS Dashboard (Screens 1–4)**: `http://localhost:3000/` (hoặc `http://localhost:8000/`)
- **Trang Quản trị (`/admin`)**: `http://localhost:3000/admin` (hoặc `http://localhost:8000/admin`)
- **Swagger API Docs**: `http://localhost:8000/docs`

Dừng hệ thống khi không sử dụng:

```bash
docker compose -f docker/docker-compose.yml down
```

---

## 4. Hướng dẫn khởi chạy thủ công (Local Development)

Phù hợp khi phát triển trực tiếp trên máy host (Windows/Linux) với PostgreSQL/PostGIS chạy trong Docker.

### Bước 1: Khởi chạy riêng PostgreSQL + PostGIS

```bash
docker compose -f docker/docker-compose.yml up -d postgres-postgis
```

### Bước 2: Tạo môi trường ảo Python và cài thư viện Backend

Trên **Windows (PowerShell)**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r backend\requirements.txt
```

Trên **Linux / macOS**:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
```

### Bước 3: Cấu hình biến môi trường & Seed dữ liệu GIS QL32

Trên **Windows (PowerShell)**:

```powershell
$env:DATABASE_URL = "postgresql+psycopg2://pavement_user:pavement_pass@localhost:5432/pavement_distress"
$env:PYTHONPATH = (Get-Location).Path
python scripts\seed_gis.py
```

Trên **Linux / macOS**:

```bash
export DATABASE_URL="postgresql+psycopg2://pavement_user:pavement_pass@localhost:5432/pavement_distress"
export PYTHONPATH="$(pwd)"
python scripts/seed_gis.py
```

### Bước 4: Khởi chạy FastAPI Backend (và phục vụ luôn Frontend)

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

FastAPI phục vụ đồng thời API (`/api/v1/*`, `/static/*`, `/docs`) và giao diện Web tại:
- `http://localhost:8000/`
- `http://localhost:8000/admin`

*(Tùy chọn)* Nếu muốn chạy tách riêng Frontend bằng HTTP server tĩnh (lưu ý khi đó hãy truy cập qua FastAPI port `8000` hoặc Nginx port `3000` để các đường dẫn `/api/...` trỏ cùng origin):

```bash
python -m http.server 3000 --directory frontend
```

---

## 5. Kiểm thử nhanh với dữ liệu mẫu `sample_ql32.csv`

1. Mở Dashboard tại `http://localhost:3000/` (hoặc `http://localhost:8000/`).
2. Tại **Screen 1**:
   - Kéo thả một đoạn video mặt đường định dạng `.mp4` / `.mov` (dài khoảng 5–30 giây).
   - Kéo thả tệp GPS mẫu `data/sample_demo/sample_ql32.csv` (tọa độ chạy dọc Quốc lộ 32 từ Cầu Diễn đến Kim Chung, Hà Nội).
   - Chọn tuyến `QL32`, mặt đường `ASPHALT`, preset `Dashcam chuẩn 15°` và nhấn **PHÂN TÍCH TUYẾN ĐƯỜNG**.
3. Theo dõi tiến trình 6 bước trực tiếp tại **Screen 2**, sau đó kiểm tra bản đồ Leaflet và chi tiết Evidence 3 lớp ảnh tại **Screen 3** & **Screen 4**.

---

## 6. Chạy Unit Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
