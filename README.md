# 🏥 ICU Sepsis Early Warning System

![CI](https://github.com/nguyenthanh2911/ICU_Sepsis_Early_Warning_System/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.10-blue?logo=python) ![React](https://img.shields.io/badge/React-18-61DAFB?logo=react) ![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6?logo=typescript) ![TailwindCSS](https://img.shields.io/badge/Tailwind-3.4-06B6D4?logo=tailwindcss) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi) ![Django](https://img.shields.io/badge/Django-5.0-092E20?logo=django) ![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange) ![MLflow](https://img.shields.io/badge/MLflow-2.11-blue?logo=mlflow) ![Docker](https://img.shields.io/badge/Docker--Compose-2496ED?logo=docker) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-4169E1?logo=postgresql) ![Prefect](https://img.shields.io/badge/Prefect-2.19-7B46E6) ![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus) ![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana)

> **Hệ thống MLOps cảnh báo sớm Sepsis trong ICU** — Dự đoán nguy cơ nhiễm khuẩn huyết trước **6 giờ (T+6h)** với benchmark đa mô hình (**XGBoost / LightGBM / CatBoost / Weighted Ensemble**, **105 đặc trưng lâm sàng nhân quả**, **Production v10 LightGBM**: `Test Utility = 0.3771`, `Test AUROC = 0.8209`, `Test AUPRC = 0.0989`), phục vụ real-time qua FastAPI + TreeSHAP, hiển thị trên **React SPA + Nginx reverse proxy**, giám sát drift và tự động retrain.

---

## Mục lục

 1. [Giới thiệu đề tài](#1-gi%E1%BB%9Bi-thi%E1%BB%87u-%C4%91%E1%BB%81-t%C3%A0i)
 2. [Kiến trúc hệ thống](#2-ki%E1%BA%BFn-tr%C3%BAc-h%E1%BB%87-th%E1%BB%91ng)
 3. [Cấu trúc thư mục](#3-c%E1%BA%A5u-tr%C3%BAc-th%C6%B0-m%E1%BB%A5c)
 4. [Công nghệ sử dụng](#4-c%C3%B4ng-ngh%E1%BB%87-s%E1%BB%AD-d%E1%BB%A5ng)
 5. [Dữ liệu](#5-d%E1%BB%AF-li%E1%BB%87u)
 6. [Các dịch vụ (Services)](#6-c%C3%A1c-d%E1%BB%8Bch-v%E1%BB%A5-services)
 7. [Hướng dẫn cài đặt](#7-h%C6%B0%E1%BB%9Bng-d%E1%BA%ABn-c%C3%A0i-%C4%91%E1%BA%B7t)
 8. [Hướng dẫn sử dụng](#8-h%C6%B0%E1%BB%9Bng-d%E1%BA%ABn-s%E1%BB%AD-d%E1%BB%A5ng)
 9. [Quy trình ML Pipeline](#9-quy-tr%C3%ACnh-ml-pipeline)
10. [API Reference](#10-api-reference)
11. [Giám sát & Retrain](#11-gi%C3%A1m-s%C3%A1t--retrain)
12. [Testing](#12-testing)
13. [Kết quả và đánh giá](#13-k%E1%BA%BFt-qu%E1%BA%A3-v%C3%A0-%C4%91%C3%A1nh-gi%C3%A1)

---

## 1. Giới thiệu đề tài

### Bài toán

**Sepsis** (nhiễm khuẩn huyết) là tình trạng đe doạ tính mạng, thường diễn tiến nhanh và cần can thiệp sớm. Trong ICU, nhân viên y tế phải theo dõi liên tục nhiều chỉ số sinh tồn và xét nghiệm (nhịp tim, SpO₂, huyết áp, nhiệt độ, RR, lactate, WBC, …) cho nhiều bệnh nhân cùng lúc, nên dễ bỏ sót các dấu hiệu chuyển nặng khi dữ liệu thay đổi theo thời gian.

Mục tiêu của đề tài là xây dựng hệ thống cảnh báo sớm dựa trên dữ liệu vitals/labs dạng stream để ước lượng **nguy cơ sepsis trong 6 giờ tới (T+6h)** và đồng thời phát hiện **xu hướng xấu nhanh trong \~30 phút gần nhất** để kích hoạt cảnh báo kịp thời.

### Giải pháp

Xây dựng hệ thống **MLOps hoàn chỉnh** theo 3 tầng:

- **🧪 Data & Training (PhysioNet/CinC Challenge 2019 — Multi-Model Benchmark)**: Nạp toàn bộ **40,336 bệnh nhân (1,552,210 giờ ICU)** từ `training_setA` + `training_setB` (`data_pipeline/physionet_loader.py`), chia tập phân tầng theo `(hospital, has_sepsis)` ở cấp `patient_id` (70/15/15); trích xuất **105 đặc trưng lâm sàng nhân quả dùng chung giữa training và serving** (`feature_engineering/physionet_features.py`: 7 vitals + 18 labs cân bằng giữa 2 bệnh viện + 5 demographics gồm `HospAdmTime`/`Unit1`/`Unit2`, rolling 6h & 24h, độ lệch so với nền cá nhân, ΔSOFA 24h, tỷ lệ SpO₂/FiO₂ & BUN/Creatinine, `hours_since_last_<lab>`, tần suất đo 6h/24h; loại bỏ `ICULOS`, `EtCO2`, `BaseExcess`, `HCO3`, `Chloride`); áp dụng **Utility-aligned sample weighting** + làm mượt xác suất **EMA theo thời gian**; huấn luyện & benchmark 4 mô hình trên cùng split (**XGBoost v2**, **LightGBM**, **CatBoost**, **Weighted Ensemble**) kèm kiểm định chéo **Cross-Hospital (`setA → setB`)** trên MLflow, tự động đăng ký model thắng cuộc (**LightGBM Production v10**, `Utility = 0.3771`, `AUROC = 0.8209`, `AUPRC = 0.0989`) lên Production. Dữ liệu synthetic được chuẩn hóa theo schema PhysioNet phục vụ CI/Test và mô phỏng Data Drift.
- **🚀 Serving & Deployment**: **FastAPI ML Service** nhận `POST /vitals` → preprocess → dự đoán risk_score → giải thích **SHAP top-features**; đồng thời tính **SOFA/NEWS2** và **early-warning** (blend rule-based 30 phút gần nhất với risk_score T+6h). Kết quả được lưu vào PostgreSQL (`predictions`) và khi vượt ngưỡng sẽ gửi sang **Alert Service**; **React + TypeScript + Tailwind SPA** (phục vụ qua **Nginx** cổng `8000`, proxy `/api/` sang Django REST API và `/ws/` sang Alert Service) hiển thị dashboard ICU realtime, hỗ trợ Dark/Light mode, toast và âm thanh cảnh báo. Triển khai bằng **Docker Compose** (8 services).
- **📊 Monitoring & Retraining**: Giám sát metrics bằng **Prometheus + Grafana**; phát hiện drift với **Evidently** (so sánh `vital_records` 24h gần nhất với reference parquet) và tự động retrain bằng **Prefect**, promote model khi chất lượng tốt hơn.

### Mục tiêu kỹ thuật

| Chỉ số | Mục tiêu | Ghi chú |
| --- | --- | --- |
| **AUROC (Test)** | &gt; 0.75 (Production) / &gt; 0.70 (Staging) | Register trong `ml/train.py` + ràng buộc generalization gap: Prod `gap<0.12`, Staging `gap<0.18` |
| **Sensitivity** | &gt; 75% | Tính ở threshold mặc định `0.4` trong `ml/evaluate.py` |
| **Specificity** | &gt; 85% | Tính từ confusion matrix trong `ml/evaluate.py` |
| **F1 Score** | &gt; 0.65 | Theo dõi trong MLflow metrics (thr=0.4) |
| **Inference latency** | &lt; 200ms / single row | Metrics Prometheus `inference_seconds` (ML service middleware) |
| **Cảnh báo (end-to-end)** | &lt; 5 phút | `POST /vitals` → Alert Service → WebSocket Django (mục tiêu vận hành) |
| **ML alert lead time** | \~6 giờ | Bài toán T+6h với label `sepsis_in_next_6h` |
| **Early warning window** | \~30 phút history | Rule-based dùng 6 mẫu gần nhất (\~30 phút), blend với `risk_score_t6h`; ngưỡng level: `HIGH>=0.50`, `MEDIUM>=0.25` |
| **Data drift threshold** | Drift score &gt; 0.7 | `monitoring/drift_detector.py` đặt `is_drift = drift_score > 0.7` |
| **Model promotion gap** | New AUROC &gt; Prod + 0.01 | `monitoring/retrain_flow.py` promote nếu tốt hơn Production +0.01 (hoặc chưa có Production) |
| **CV variance** | std_auroc ≤ 0.05 | `ml/models/xgboost_model.py` cảnh báo khi `std_auroc>0.05`; `ml/train.py` tự “tighten” khi `std_auroc>0.08` |
| **Label imbalance ratio** | Thường cao (neg:pos) | Auto bật SMOTE khi `imbalance_ratio>5` (hoặc `--augment`), `sampling_strategy=0.4` |

---

## 2. Kiến trúc hệ thống

![Kiến trúc hệ thống](docs/report/quytrinh.png)

### Luồng dữ liệu chính

```
╔══════════════════════════════════════════════════════════════════╗
║                    ICU SIMULATION (scripts/simulate_realtime.py) ║
║  Đọc từ data/processed/physionet_demo_cohort.csv (20 BN thật)   ║
║  Mỗi step ngủ 10s và gửi concurrent nhiều bệnh nhân             ║
║  Đồng bộ ID: P0001 → P001 để khớp danh sách seed patients       ║
╚══════════════════════════════════════════════════════════════════╝
                           │
                           │ POST /vitals (concurrent.futures, max_workers=20)
                           ▼
╔══════════════════════════════════════════════════════════════════╗
║              FastAPI ML Service — localhost:8001                 ║
║                                                                  ║
║  1️⃣ Validate input (Pydantic VitalRequest)                       ║
║     - heart_rate∈[20,250], spo2∈[50,100], temp∈[30,45], ...     ║
║                                                                  ║
║  2️⃣ Clinical scores (từ raw vitals, không cần preprocess)       ║
║     - calculate_sofa()  (proxy) → SpO2 + Platelet + Bilirubin   ║
║                           + Creatinine + Systolic BP            ║
║     - calculate_news2() → RR + SpO2 + Temp + Systolic BP + HR   ║
║                                                                  ║
║  3️⃣ Preprocess (sklearn Pipeline)                                ║
║     - SimpleImputer(strategy='median') → điền giá trị thiếu      ║
║     - StandardScaler → chuẩn hoá 11 features                     ║
║     - Fallback: fit-on-fly nếu pipeline chưa được fit            ║
║                                                                  ║
║  4️⃣ XGBoost predict_proba → risk_score ∈ [0, 1]                 ║
║     - risk < 0.3  → "LOW"                                       ║
║     - 0.3 – 0.7  → "WARNING"                                    ║
║     - ≥ 0.7      → "CRITICAL" + alert_triggered = true          ║
║                                                                  ║
║  5️⃣ SHAP TreeExplainer → top-5 features (feature + shap_value)  ║
║                                                                  ║
║  6️⃣ EarlyWarningPredictor (rule-based + ML T+6h)                ║
║     - Lưu history ~30 phút (6 records × ~5 phút) để tính:       ║
║       trend_score (xấu đi) + rate_of_change_score + threshold   ║
║     - rule_score = 0.50*threshold + 0.30*trend                  ║
║                    + 0.20*rate_of_change_score                  ║
║     - Blend với ML T+6h: probability = 0.60*risk_score_t6h       ║
║       + 0.40*rule_score (nếu có risk_score_t6h)                 ║
║     - Level: ≥0.50 HIGH, ≥0.25 MEDIUM, còn lại LOW              ║
║     - Response: time_window_minutes=360 (horizon 6 giờ)         ║
║     - → contributing_factors (danh sách yếu tố nguy cơ cụ thể)  ║
║                                                                 ║
║  7️⃣ Lưu vào PostgreSQL (predictions table):                     ║
║     risk_score, risk_level, alert_triggered,                    ║
║     sofa_score, news2_score, inference_time_ms,                 ║
║     raw vitals (HR, BP, SpO2, temp, RR, lactate, wbc, ...),     ║
║     early_warning scores (prob, level, trend, rate_of_change,   ║
║     threshold)                                                  ║
║                                                                 ║
║  8️⃣ Prometheus metrics:                                         ║
║     predictions_total (Counter)                                  ║
║     predictions_by_risk_total{risk_level} (Counter)              ║
║     inference_seconds (Histogram)                                ║
╚══════════════════════════════════════════════════════════════════╝
              │
              │
              ├── risk < 0.3 ────────────────────────────────────── log only
              │
              ├── 0.3 ≤ risk < 0.7 ──────────────────────────────── Dashboard WARNING
              │                                                      (Django hiển thị badge vàng)
              │
              ├── risk ≥ 0.7 ──────────────────────────────────────►
              │                                                      │
              │                                                      ▼
              │                                          ╔══════════════════════════════╗
              │                                          ║  Alert Service — :8002       ║
              │                                          ║  POST /alerts                ║
              │                                          ║  - Nếu đã có pending alert    ║
              │                                          ║    cho cùng patient → update  ║
              │                                          ║  - Nếu chưa → tạo mới         ║
              │                                          ║  - Lưu vào PostgreSQL (alert) ║
              │                                          ║  - Push WebSocket: /ws/all    ║
              │                                          ║  - Prometheus: active_alerts ║
              │                                          ╚══════════════════════════════╝
              │                                                      │
              └── early_warning_level == HIGH (nhưng risk < 0.7) ───►│
                                                                     │
                                                                     ▼
                                                    ┌────────────────────────────────────────┐
                                                    │  Frontend React SPA (Nginx) — :8000    │
                                                    │  Reverse Proxy:                        │
                                                    │   • /api/* → Django API (web:8000)     │
                                                    │   • /ws/*  → Alert WS (:8002/ws/all)   │
                                                    │  Global: Dark/Light, WS duy nhất,      │
                                                    │          Toast + Âm thanh cảnh báo     │
                                                    │                                        │
                                                    │  1. Bệnh nhân ICU (/)                  │
                                                    │  ├── 4 KPI cards bấm lọc nhanh         │
                                                    │  ├── Tìm kiếm, lọc phòng, sắp xếp      │
                                                    │  ├── Sinh hiệu nhanh + SOFA/NEWS2      │
                                                    │  ├── Thanh Risk T+6h + EW% + Poll 10s  │
                                                    │  └── Highlight realtime khi CRITICAL   │
                                                    │                                        │
                                                    │  2. Chi tiết (/patients/:id)           │
                                                    │  ├── Risk Score T+6h + Latency         │
                                                    │  ├── Early Warning (4 thanh + yếu tố)  │
                                                    │  ├── 6 Vitals (kèm MAP) + 5 Lab cards  │
                                                    │  ├── Biểu đồ Risk / Sinh hiệu (24 mốc) │
                                                    │  ├── Top-5 SHAP 2 chiều (Recharts)     │
                                                    │  └── Nút xác nhận cảnh báo tức thì     │
                                                    │                                        │
                                                    │  3. Cảnh báo (/alerts)                 │
                                                    │  ├── 4 thẻ thống kê (/alerts/stats)    │
                                                    │  ├── Tabs all/pending/confirmed + tìm  │
                                                    │  └── Xác nhận kèm tên bác sĩ trực      │
                                                    │                                        │
                                                    │  4. Hệ thống (/system)                 │
                                                    │  ├── Trạng thái ML/Alert/WS/PostgreSQL │
                                                    │  ├── Model version + Test AUROC        │
                                                    │  └── Liên kết MLflow/Grafana/Prometheus│
                                                    └────────────────────────────────────────┘
```

---

## 3. Cấu trúc thư mục

```
CNM/
├── 📄 docker-compose.yml          # Docker Compose: 8 services (postgres, mlflow, prometheus,
│                                  #   grafana, ml_service, alert_service, web, frontend) + icu-network
├── 📄 pytest.ini                  # Pytest config: testpaths=tests, verbose, short traceback
├── 📄 README.md                   # Tài liệu & báo cáo dự án
├── 📄 requirements.txt            # Dependencies Python (FastAPI, Django, XGBoost, MLflow, Evidently, Prefect...)
│
├── 📁 .github/workflows/          # GitHub Actions CI/CD
│   ├── 📄 ci.yml                  # Unit/Integration pytest + Frontend Vite build + Docker smoke test
│   └── 📄 retrain.yml             # Scheduled drift detection & auto-retrain (2 AM hàng ngày)
│
├── 📁 artifacts/                  # Artifacts sinh ra từ quá trình training
│   └── 📄 model_metadata_physionet.json # Metadata kết quả A/B, ngưỡng tối ưu & 45 feature names
│
├── 📁 data/                       # Dữ liệu
│   ├── 📁 physionet2019/          # Bộ dữ liệu gốc PhysioNet 2019 (training_setA & training_setB .psv)
│   ├── 📁 processed/              # Parquet splits (train/val/test), features_train.parquet & demo cohort CSV
│   └── 📁 synthetic/              # Dữ liệu synthetic fallback cho CI/Test
│
├── 📁 data_pipeline/              # Pipeline dữ liệu PhysioNet 2019 & Synthetic
│   ├── 📄 physionet_loader.py     # Đọc song song 40,336 file .psv, split theo (hospital, sepsis), xuất Parquet + cohort demo hold-out
│   ├── 📄 data_generator.py       # Bộ sinh synthetic khớp schema 19 biến PhysioNet + augment_sepsis_patients() (A/B)
│   └── 📄 labeling.py             # create_t6h_labels() & split_by_patient() cho luồng synthetic/CI
│
├── 📁 docs/                       # Tài liệu & ảnh báo cáo
│   ├── 📄 database_schema.sql     # PostgreSQL schema: patients, admissions, vital_records, predictions (19 biến PhysioNet), alerts
│   └── 📁 report/                 # Ảnh giao diện mới (React SPA) & ảnh MLOps (MLflow, Grafana, Prefect...)
│
├── 📁 feature_engineering/        # Trích xuất đặc trưng dùng chung Training & Serving
│   ├── 📄 clinical_scores.py      # calculate_sofa() (0–20), calculate_news2() (0–20), calculate_qsofa() (0–2)
│   └── 📄 physionet_features.py   # 105 đặc trưng causal (7 vitals, 18 labs, HospAdmTime/Unit, rolling 6h/24h, ΔSOFA 24h, MNAR recency — không ICULOS/EtCO2)
│
├── 📁 frontend/                   # 🎨 Frontend React SPA — port 8000 (Nginx)
│   ├── 📄 Dockerfile              # Multi-stage: Node 22 build → Nginx 1.27 Alpine
│   ├── 📄 nginx.conf              # Phục vụ SPA + Reverse proxy /api/ → web:8000, /ws/ → alert_service:8002
│   ├── 📄 package.json            # React 18, TypeScript, Vite 6, Tailwind CSS 3.4, Recharts, Lucide
│   └── 📁 src/
│       ├── 📄 App.tsx             # React Router (/, /patients/:patientId, /alerts, /system)
│       ├── 📁 api/client.ts       # REST API client gọi /api/*
│       ├── 📁 types/icu.ts        # TypeScript interfaces đồng bộ schema backend
│       ├── 📁 context/
│       │   ├── 📄 ThemeContext.tsx # Chuyển đổi Dark mode ICU / Light clinical (lưu localStorage)
│       │   └── 📄 AlertContext.tsx # 1 kết nối WebSocket /ws/all xuyên suốt app + Toast + Âm thanh cảnh báo
│       ├── 📁 components/
│       │   ├── 📄 Layout.tsx      # Navbar, badge cảnh báo, trạng thái WS, đồng hồ, toggle Dark/Light & Sound
│       │   └── 📄 RiskBadge.tsx   # Badge trạng thái CRITICAL / WARNING / STABLE
│       └── 📁 pages/
│           ├── 📄 PatientsPage.tsx      # Danh sách bệnh nhân ICU, 4 KPI cards, tìm kiếm/lọc/sắp xếp
│           ├── 📄 PatientDetailPage.tsx # 6 Vitals (có MAP), 5 Labs, Early Warning, Biểu đồ Risk/Vitals & SHAP
│           ├── 📄 AlertsPage.tsx        # Quản lý cảnh báo, thống kê ngày, xác nhận kèm tên bác sĩ trực
│           └── 📄 SystemPage.tsx        # Giám sát ML/Alert/WS/DB, Model v8 AUROC & liên kết MLOps
│
├── 📁 ml/                         # Machine Learning (Multi-Model Benchmark & Unified TreeSHAP)
│   ├── 📄 early_warning.py        # EarlyWarningPredictor: blend 60% ML T+6h + 40% Rule-based 30 phút
│   ├── 📄 evaluate.py             # PhysioNet Utility Score vectorized, Utility sample weighting, EMA & tối ưu trọng số Ensemble
│   ├── 📄 explain.py              # SepsisExplainer: TreeSHAP thống nhất cho XGBoost, LightGBM, CatBoost & Weighted Ensemble
│   ├── 📄 mlflow_utils.py         # MLflow PyFunc logging/loading đa mô hình + Model Registry Production
│   ├── 📄 train.py                # Benchmark 4 mô hình (XGBoost v2, LightGBM, CatBoost, Weighted Ensemble) + Cross-Hospital A→B
│   └── 📁 models/
│       ├── 📄 xgboost_model.py    # SepsisXGBModel (tree_method="hist", Utility sample weighting)
│       ├── 📄 lightgbm_model.py   # SepsisLGBMModel (leaf-wise GBDT — Production v10)
│       ├── 📄 catboost_model.py   # SepsisCatBoostModel (oblivious trees — tổng quát hóa Cross-Hospital tốt)
│       └── 📄 ensemble_model.py   # SepsisEnsembleModel + SepsisMLflowPyFunc wrapper
│
├── 📁 monitoring/                 # Giám sát & tự động retrain
│   ├── 📄 drift_detector.py       # DriftDetector: Evidently AI DataDriftPreset (drift_score > 0.7)
│   ├── 📄 retrain_flow.py         # Prefect flow: check_drift → run_training → compare_and_promote
│   ├── 📁 grafana/dashboards/
│   │   └── 📄 icu_dashboard.json  # Grafana dashboard JSON
│   └── 📁 prometheus/
│       └── 📄 prometheus.yml      # Scrape config: ml_service:8001 + alert_service:8002, interval 15s
│
├── 📁 scripts/                    # Scripts vận hành & demo
│   ├── 📄 check_health.sh         # Health check 5 services (ML 8001, Alert 8002, Django 8003, SPA 8000, MLflow 5000)
│   ├── 📄 ci_seed_data.py         # CI: tạo reference parquet + seed vital_records cho drift detection
│   ├── 📄 run_demo.sh             # 1-lệnh demo toàn bộ hệ thống
│   ├── 📄 seed_patients.py        # Seed 20 bệnh nhân (tên VN, P001..P020) vào PostgreSQL
│   ├── 📄 setup_db.ps1 / .sh      # Khởi tạo schema PostgreSQL (Windows / Linux)
│   └── 📄 simulate_realtime.py    # Mô phỏng real-time: đọc CSV, 20 workers, POST /vitals mỗi 10s
│
├── 📁 services/                   # Microservices (FastAPI)
│   ├── 📁 alert_service/          # 🚨 Alert Service — port 8002 (REST + CORS + WebSocket Hub + /alerts/stats)
│   └── 📁 ml_service/             # 🤖 ML Service — port 8001 (POST /vitals, /health, /history, /metrics)
│
├── 📁 tests/                      # Pytest — 6 test files, 77 tests (65 unit + 12 integration)
│   ├── 📁 integration/
│   │   └── 📄 test_pipeline.py    # Integration: Generator → Clinical Scores → EarlyWarning + T+6h Labeling
│   └── 📁 unit/
│       ├── 📄 test_api.py         # FastAPI /health & POST /vitals (16 tests, gồm payload thiếu Temp/DBP + 10 labs)
│       ├── 📄 test_features.py    # SOFA, NEWS2, qSOFA clinical scores (15 tests)
│       ├── 📄 test_labeling.py    # T+6h labeling & patient-based split (18 tests)
│       ├── 📄 test_model.py       # SepsisXGBModel predict_proba, speed <200ms, save/load (9 tests)
│       └── 📄 test_physionet.py   # 45 đặc trưng PhysioNet, chống training-serving skew, Utility Score & Augmentation (7 tests)
│
└── 📁 web/                        # ⚙️ Django REST API Backend — port 8003 (internal 8000)
    ├── 📄 Dockerfile              # python:3.10-slim, daphne -b 0.0.0.0 -p 8000 config.asgi:application
    ├── 📄 manage.py               # Django CLI
    ├── 📁 config/                 # settings.py, urls.py, asgi.py, wsgi.py
    └── 📁 dashboard/
        ├── 📄 models.py           # Unmanaged models: Prediction, Alert, Patient
        ├── 📄 api_views.py        # JSON REST API cho SPA (/api/patients/, /api/alerts/, /api/system/health/...)
        └── 📄 urls.py             # Định tuyến API & /health/
```

---

## 4. Công nghệ sử dụng

| Tầng | Công nghệ | Phiên bản | Mục đích sử dụng |
| --- | --- | --- | --- |
| **Frontend SPA** | React + TypeScript | 18.3 / 5.7 | Single Page Application mượt mà, component hóa rõ ràng |
|  | Vite + Tailwind CSS | 6.x / 3.4 | Build tool siêu nhanh + giao diện Dark/Light mode ICU |
|  | Recharts + Lucide | 2.15 / 0.468 | Biểu đồ Risk Score, Sinh hiệu, SHAP 2 chiều & hệ thống icon |
|  | Nginx | 1.27-alpine | Phục vụ static SPA (:8000) + Reverse Proxy `/api/` & `/ws/` |
| **Backend API** | FastAPI + Uvicorn | 0.110 / 0.28 | ML Service (:8001) + Alert Service (:8002, CORS + WebSocket Hub) |
|  | Django + Daphne | 5.0.3 / 4.1 | REST API Gateway & ORM truy vấn PostgreSQL (:8003, nội bộ :8000) |
|  | Pydantic + httpx | 2.6.4 / 0.27 | Validation dữ liệu & giao tiếp HTTP giữa các microservices |
| **Machine Learning** | XGBoost / LightGBM / CatBoost | 2.0.3 / 4.3 / 1.2.5 | Benchmark 4 mô hình (3 GBDT + Weighted Ensemble), Utility sample weighting & EMA |
|  | Scikit-learn | 1.4.1.post1 | Metrics (`roc_auc_score`, `average_precision_score`), `StratifiedKFold` |
|  | SHAP + Joblib | 0.45 / 1.3.2 | TreeExplainer top-5 features & lưu/tải model joblib |
|  | MLflow | 2.11.1 | Experiment Tracking + Model Registry (:5000) |
| **Database** | PostgreSQL + SQLAlchemy | 15 / 2.0.29 | Lưu trữ `patients`, `predictions`, `alerts`, `vital_records`, `admissions` |
| **Monitoring & MLOps** | Prometheus + Grafana | latest | Thu thập & trực quan hóa metrics (:9090, :3000) |
|  | Evidently AI + Prefect | 0.4.16 / 2.19 | Phát hiện data drift 24h & tự động retrain/promote model |
| **Container & CI/CD** | Docker Compose | v2 | 8 services trên bridge network `icu-network` |
|  | Pytest + GitHub Actions | 8.1.1 | 69 tests (unit + integration), build Frontend SPA & smoke test Docker |

### File cấu hình & dependencies

```
📄 requirements.txt                    — Python dependencies (FastAPI, Django, XGBoost, MLflow, Evidently, Prefect...)
📄 frontend/package.json               — Frontend dependencies (React 18, Vite 6, Tailwind 3.4, Recharts, Lucide)
📄 frontend/nginx.conf                 — Reverse proxy /api/ → web:8000 và /ws/ → alert_service:8002
📄 docker-compose.yml                  — 8 services + bridge network `icu-network`
📄 pytest.ini                          — testpaths=tests, verbose, short traceback
📄 monitoring/prometheus/prometheus.yml — scrape interval 15s, targets: ml_service:8001, alert_service:8002
📄 .env / .env.example                 — POSTGRES_USER/PASS/DB, MLFLOW_TRACKING_URI, SECRET_KEY
```

---

## 5. Dữ liệu

### 5.1 Tổng quan

Dự án sử dụng **dữ liệu synthetic** được sinh bởi `data_pipeline/data_generator.py`, mô phỏng sát các chỉ số sinh lý ICU thực tế. Bộ sinh dữ liệu gồm 2 mô hình thành phần:

```
ICUSepsisGenerator (──patients, ──hours, ──interval)
  ├── PhysiologicalModel   → Sinh 6 vitals: heart_rate, systolic_bp, diastolic_bp,
  │                           temperature, spo2, respiratory_rate
  │                         - Dùng baseline riêng (hr_baseline, temp_baseline, spo2_baseline)
  │                         - Severity ramp: onset→onset+12h, factor * severity_scale
  │                         - Noise: ~N(0, σ) với σ riêng cho từng vital
  │                         - Equipment noise: 2% ngẫu nhiên spike mỗi vital
  │
  └── LabResultModel       → Sinh 5 labs: lactate, wbc, creatinine, bilirubin, platelet
                            - Missing labs ngẫu nhiên ~5%
                            - WBC: 80% tăng / 20% giảm (sepsis có thể gây giảm bạch cầu)
```

### 5.2 Tham số sinh dữ liệu

| Tham số | Default | Ý nghĩa |
| --- | --- | --- |
| `--patients` | 20 | Số bệnh nhân ICU mô phỏng |
| `--hours` | 24 | Số giờ theo dõi |
| `--interval` | 5 phút | Chu kỳ lấy mẫu vitals |
| `--output` | `data/synthetic/icu_data_synthetic.csv` | File output |

Thông số đầu ra (mặc định):

- **20 bệnh nhân** × **24 giờ** × **12 mẫu/giờ** = **5.760 records** (với `interval=5` phút)
- **40% sepsis** (8 bệnh nhân), **60% non-sepsis** (12 bệnh nhân)
- Severity distribution: mild 40%, moderate 40%, severe 20%
- Sepsis onset: random trong khoảng giờ **8–18** (giữa ca trực)

### 5.3 Các chỉ số (Features)

| Nhóm | Chỉ số | Kiểu | Khoảng sinh lý |
| --- | --- | --- | --- |
| **Vitals** (6) | `heart_rate` | float | 30–220 bpm |
|  | `systolic_bp` | float | 50–250 mmHg |
|  | `diastolic_bp` | float | 30–150 mmHg |
|  | `temperature` | float | 34.0–42.0 °C |
|  | `spo2` | float | 70–100 % |
|  | `respiratory_rate` | float | 4–60 /min |
| **Labs** (5) | `lactate` | float | 0–20 mmol/L |
|  | `wbc` | float | 0.1–80.0 K/μL |
|  | `creatinine` | float | 0–20 mg/dL |
|  | `bilirubin` | float | 0–50 mg/dL |
|  | `platelet` | float | 1–1000 K/μL |
| **Metadata** | `patient_id` | str | P0001–P0020 |
|  | `timestamp` | datetime | UTC, cách đều interval |
|  | `sepsis_label` | int 0/1 | 1 = patient có sepsis |
|  | `sepsis_onset_hour` | float/NaN | Giờ onset (NaN nếu non-sepsis) |

### 5.4 Confounders (Built-in Overlap)

Để mô phỏng độ phức tạp của dữ liệu ICU thực tế, bộ sinh dữ liệu cố tình thêm các **confounders** gây khó cho mô hình:

| Confounder | Tỉ lệ | Mô tả |
| --- | --- | --- |
| **Bad spikes (non-sepsis)** | 20% BN non-sepsis | Thoáng có vitals xấu giống sepsis (HR cao, SpO₂ thấp) |
| **Recovery period (sepsis)** | 15% BN sepsis | Thoáng có vitals bình thường (HR ổn, hết sốt) |
| **Equipment noise** | 2% / vital | Nhiễu ngẫu nhiên: HR±40, BP±35, SpO₂±8, Temp±1.2°C |
| **Missing labs** | \~5% / lab | Giá trị lab bị thiếu ngẫu nhiên |
| **Age confounder** | &gt; 70 tuổi | Baseline vitals dịch chuyển \~±10% (theo patient, có thể tăng/giảm) |
| **Early normal labs (sepsis)** | 20% BN sepsis | Labs bình thường trong 8h đầu trước khi onset |
| **Mild abnormal labs (non-sepsis)** | 25% BN non-sepsis | Labs hơi bất thường dù không sepsis |

### 5.5 Pipeline dữ liệu

```
data_pipeline/data_generator.py  labeling.py                     split_by_patient()
     │                               │                                │
     ▼                               ▼                                ▼
┌──────────────┐            ┌──────────────────┐            ┌──────────────────┐
│  Synthetic   │──CSV/DF───►│ create_t6h_labels│            │  Train (~60%)    │
│  ICU Data    │            │                  │            │  Val   (~20%)    │
│ (default:    │            │ sepsis_in_next_6h│            │  Test  (~20%)    │
│  5760 rows)  │            │                  │            │                  │
└──────────────┘            │ y[t] = 1 nếu     │            │                  │
                            │ onset ∈ (t, t+6h]│            │ Patient-based     │
                            │ y[t] = 0 còn lại │            │ (no leakage)     │
                            └──────────────────┘            └──────────────────┘
```

Pipeline training (`train.py`) tự động:

1. Load CSV → `create_t6h_labels()` → tạo cột `sepsis_in_next_6h`
2. `split_by_patient()` → chia theo patient_id, giữ tỉ lệ sepsis giữa các tập
3. `SimpleImputer(median)` → điền missing values
4. `StandardScaler` → chuẩn hoá features
5. Auto SMOTE (nếu imbalance ratio &gt; 5) → xử lý mất cân bằng

### 5.6 Label distribution

| Label | Số lượng | Tỉ lệ |
| --- | --- | --- |
| `sepsis_label = 1` (có sepsis) | 2.304 rows (default) | 40% |
| `sepsis_in_next_6h = 1` (positive) | 576 rows (default) | 10% |
| `sepsis_in_next_6h = 0` (negative) | 5.184 rows (default) | 90% |
| **Imbalance ratio** | **9:1** | SMOTE ratio=0.4 |

### 5.7 Database schema

Hệ thống lưu dữ liệu vào **PostgreSQL** với 5 bảng chính (xem `docs/database_schema.sql`):

| Bảng | Mục đích | Số cột | Ghi chú |
| --- | --- | --- | --- |
| `patients` | Thông tin bệnh nhân | 6 | `patient_id` PK, name, age, gender, ward |
| `admissions` | Lịch sử nhập viện | 6 | FK→patients, admitted_at, discharged_at, bed_number |
| `vital_records` | Chỉ số sinh tồn thô | 14 | FK→patients, timestamp, 6 vitals + 5 labs (phục vụ drift detection) |
| `predictions` | Kết quả dự đoán (bảng chính) | 26 | risk_score, level, sofa, news2, 11 raw vitals, 5 early_warning scores |
| `alerts` | Cảnh báo | 12 | alert_id UUID, FK→patients, risk, acknowledged, ack_by |

---

## 6. Hướng dẫn cài đặt

### Yêu cầu

- Docker & Docker Compose >= 2.0
- Git (hoặc tải source dưới dạng ZIP)

### Bước 1 — Clone và cấu hình môi trường

```bash
git clone https://github.com/nguyenthanh2911/ICU_Sepsis_Early_Warning_System.git
cd ICU_Sepsis_Early_Warning_System

cp .env.example .env
# Chỉnh sửa .env nếu cần (DB password, MLflow URI, ...)
```

### Bước 2 — Khởi động toàn bộ hệ thống

```bash
# Khởi động tất cả 8 services
docker compose up -d --build

# (tuỳ chọn) Kiểm tra trạng thái nhanh
docker compose ps
```

Services sẽ chạy tại:

| Service | URL | Ghi chú |
| --- | --- | --- |
| **Frontend React SPA (Nginx)** | http://localhost:8000 | Web UI chính — Danh sách, Chi tiết, Cảnh báo, Hệ thống (proxy `/api/` & `/ws/`) |
| **Django REST API Backend** | http://localhost:8003/health/ | API Gateway & ORM truy vấn PostgreSQL |
| **FastAPI ML Service** | http://localhost:8001/docs | Swagger UI — thử API `/vitals`, `/health`, `/metrics` |
| **FastAPI Alert Service** | http://localhost:8002/docs | Swagger UI — REST Alerts, `/alerts/stats` & WebSocket Hub |
| **MLflow UI** | http://localhost:5000 | Theo dõi thí nghiệm & Model Registry |
| **Grafana** | http://localhost:3000 | Dashboard giám sát (user/pass: `admin`/`admin`) |
| **Prometheus** | http://localhost:9090 | Metrics — PromQL `predictions_total`, `inference_seconds_count`, `active_alerts` |

> **Lưu ý:** Một số endpoint chỉ trả về JSON, không hiển thị giao diện web:
>
> - `http://localhost:8001/health` — kiểm tra ML Service hoạt động (trả về `{"status":"ok"}`)
> - `http://localhost:8002/health` — kiểm tra Alert Service hoạt động
> - `http://localhost:5432` — PostgreSQL (giao thức nhị phân, không phải HTTP). Dùng `psql` hoặc GUI tool (DBeaver, pgAdmin) để kết nối.
> - `http://localhost:9090/targets` — Prometheus targets page, kiểm tra trạng thái scrape

### Bước 3 — Khởi tạo database

```bash
# Khởi tạo bảng trong database
docker compose exec -T postgres sh -c "psql -U sepsis_user -d sepsis_db < /app/docs/database_schema.sql"

# Seed dữ liệu bệnh nhân ban đầu (chạy bên trong container)
docker compose exec -T ml_service python scripts/seed_patients.py
```

### Bước 4 — Chạy demo với Synthetic Data

Toàn bộ các lệnh bên dưới chạy **bên trong Docker** (không cần cài Python trên máy). Sau thay đổi mới nhất, `PYTHONPATH=/app` đã được cấu hình sẵn trong `docker-compose.yml`, nên không cần thêm `-e PYTHONPATH=/app`.

```bash
# Sinh dữ liệu synthetic (chạy trong container)
docker compose exec -T ml_service python -m data_pipeline.data_generator --patients 20 --hours 24 --output data/synthetic/icu_data_synthetic.csv

# Train model T+6h và đăng ký lên MLflow
docker compose exec -T ml_service python -m ml.train --data data/synthetic/icu_data_synthetic.csv --experiment-name "CNM-Sepsis-T6H" --model-name "sepsis_xgboost_t6h" --augment

# Stream dữ liệu vào hệ thống (chạy ngầm mỗi 30 giây để test)
# Mô phỏng 20 bệnh nhân ICU real-time (chạy ngầm, mỗi 10s gửi vitals)
docker compose exec -d ml_service python scripts/simulate_realtime.py

# Mở dashboard: http://localhost:8000
```

---

## 7. Hướng dẫn sử dụng

### Chạy toàn bộ demo một lệnh

```bash
bash scripts/run_demo.sh
```

### Train mô hình (thủ công)

```bash
# Train model T+6h (khuyên dùng)
docker compose exec -T ml_service python -m ml.train \
    --data data/synthetic/icu_data_synthetic.csv \
    --experiment-name "CNM-Sepsis-T6H" \
    --model-name "sepsis_xgboost_t6h" \
    --augment

# Model sẽ tự động thêm label T+6h và log lên MLflow
# Xem kết quả trên MLflow UI: http://localhost:5000
```

### Mô phỏng dữ liệu real-time

```bash
# Chạy mô phỏng 20 bệnh nhân ICU trong 240 bước (mỗi bước 10 giây)
# 10 BN LOW (bình thường), 4 BN WARN (dần xấu), 6 BN HIGH (dần rất xấu)
docker compose exec -d ml_service python scripts/simulate_realtime.py
```

### Chạy test

```bash
# Toàn bộ test suite
docker compose exec -T ml_service pytest tests/ -v

# Chỉ unit test
docker compose exec -T ml_service pytest tests/unit/ -v
```

### Xoá toàn bộ dữ liệu (Reset database)

Lưu ý: Dashboard đang hiển thị dữ liệu từ bảng `predictions`, `alerts` và `patients`.

```bash
docker compose exec -T postgres psql -U sepsis_user -d sepsis_db -c "TRUNCATE TABLE alerts, predictions, vital_records, admissions, patients CASCADE;"
```

Nếu bạn đang chạy `scripts/simulate_realtime.py` thì dữ liệu sẽ được ghi lại ngay sau khi xoá; hãy dừng tiến trình đó trước (`docker compose stop ml_service`), rồi hard refresh Dashboard (`Ctrl+F5`).

---

## 8. Quy trình ML Pipeline

### Tổng quan

Pipeline machine learning gồm **8 bước**, từ sinh dữ liệu synthetic → serving → monitoring, được tổ chức trong các module `data_pipeline/`, `feature_engineering/`, `ml/`:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    DATA & TRAINING PIPELINE                              │
│                                                                         │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────────┐                │
│  │ Step 1   │   │  Step 2      │   │  Step 3          │                │
│  │ Data Gen │──►│ T+6h Label   │──►│ Preprocessing    │                │
│  └──────────┘   └──────────────┘   └──────────────────┘                │
│       │                │                    │                           │
│  data_pipeline/    labeling.py        sklearn Pipeline                  │
│  data_generator.py create_t6h_labels  (SimpleImputer +                 │
│                    + split_by_patient  StandardScaler)                 │
│  (PhysiologicalModel + LabResultModel)                                  │
│       │                │                    │                           │
│       ▼                ▼                    ▼                           │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  Step 4: Clinical Scores                             │               │
│  │  ┌────────────────────────────────────────────────┐  │               │
│  │  │ feature_engineering/clinical_scores.py         │  │               │
│  │  │ ├── calculate_sofa()  (0–20)                   │  │               │
│  │  │ ├── calculate_news2() (0–20)                   │  │               │
│  │  │ └── calculate_qsofa() (0–2)                    │  │               │
│  │  └────────────────────────────────────────────────┘  │               │
│  └──────────────────────────────────────────────────────┘               │
│       │                                                                │
│       ▼                                                                │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  Step 5: Training (train.py)                         │               │
│  │                                                      │               │
│  │  Input : CSV + FEATURE_COLS (11 raw features)        │               │
│  │  Label : sepsis_in_next_6h (T+6h)                    │               │
│  │                                                      │               │
│  │  1. Patient-based split (~60/20/20) — no leakage     │               │
│  │  2. SimpleImputer(median) + StandardScaler fit/trans │               │
│  │  3. Auto SMOTE (ratio=0.4) nếu imbalance_ratio > 5  │               │
│  │  4. 5-fold StratifiedKFold cross-validation          │               │
│  │     → Auto-regularize nếu std_auroc > 0.08           │               │
│  │       (max_depth=3, reg_lambda=3)                    │               │
│  │  5. SepsisXGBModel.fit():                            │               │
│  │     ┌────────────────────────────────────────────┐   │               │
│  │     │ n_estimators=150, max_depth=4, lr=0.05     │   │               │
│  │     │ subsample=0.65, colsample_bytree=0.65      │   │               │
│  │     │ min_child_weight=20, gamma=2               │   │               │
│  │     │ reg_alpha=1, reg_lambda=3, max_delta_step=1│   │               │
│  │     │ scale_pos_weight = neg/pos (auto)          │   │               │
│  │     │ eval_metric=['auc','logloss']              │   │               │
│  │     │ early_stopping_rounds=30                   │   │               │
│  │     └────────────────────────────────────────────┘   │               │
│  │  6. Evaluate → MLflow log → Register model           │               │
│  │     ├── test_auroc > 0.75 & gap(train-test) < 0.12  │               │
│  │     │   → Production                                 │               │
│  │     ├── test_auroc > 0.70 & gap < 0.18  → Staging   │               │
│  │     └── else → Not Registered (quality insufficient) │               │
│  └──────────────────────────────────────────────────────┘               │
│       │                                                                │
│       ▼                                                                │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  Step 6: MLflow Registry (mlflow_utils.py)           │               │
│  │                                                      │               │
│  │  log_training_run() → params + metrics + model       │               │
│  │    + feature_names.json → Tracking Server            │               │
│  │  register_model() → Model Registry (Production/Stag) │               │
│  │  load_production_model_with_metadata()               │               │
│  │    → ML Service loading (prefer Prod → Staging)      │               │
│  │  (model_metadata_physionet.json lưu ngưỡng tối ưu & metrics)│               │
│  └──────────────────────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    INFERENCE PIPELINE (SepsisPredictor)                  │
│                                                                         │
│  POST /vitals                                                           │
│      │                                                                  │
│      ▼                                                                  │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  1️⃣ Validate input (Pydantic VitalRequest)            │               │
│  │     heart_rate ∈ [20,250], spo2 ∈ [50,100], ...      │               │
│  └──────────────────────┬───────────────────────────────┘               │
│                         ▼                                               │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  2️⃣ Clinical scores (từ raw vitals)                   │               │
│  │     calculate_sofa()   → 0–20 (5 thành phần)          │               │
│  │     calculate_news2()  → 0–20 (5 thành phần)          │               │
│  └──────────────────────┬───────────────────────────────┘               │
│                         ▼                                               │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  3️⃣ Preprocess (sklearn Pipeline from joblib)         │               │
│  │     SimpleImputer(median) → StandardScaler           │               │
│  │     Fallback: fit-on-fly nếu pipeline chưa fit        │               │
│  └──────────────────────┬───────────────────────────────┘               │
│                         ▼                                               │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  4️⃣ XGBoost predict_proba → risk_score ∈ [0, 1]      │               │
│  │                                                        │               │
│  │     risk < 0.3    → "LOW"        → log only           │               │
│  │     0.3 – 0.7    → "WARNING"    → Dashboard view      │               │
│  │     ≥ 0.7        → "CRITICAL"   → Alert Service + WS │               │
│  └──────────────────────┬───────────────────────────────┘               │
│                         ▼                                               │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  5️⃣ SHAP TreeExplainer → top-5 features              │               │
│  │     Sắp xếp theo |shap_value| giảm dần, lấy top 5    │               │
│  └──────────────────────┬───────────────────────────────┘               │
│                         ▼                                               │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  6️⃣ EarlyWarningPredictor (rule-based + ML T+6h)     │               │
│  │                                                        │               │
│  │     History: 6 records (mặc định interval 5 phút)      │               │
│  │     time_window_minutes=360 (horizon_hours=6)           │               │
│  │     rule_score = 0.50*threshold + 0.30*trend + 0.20*roc│               │
│  │     probability = 0.60*risk_score_t6h + 0.40*rule_score│               │
│  │       (nếu risk_score_t6h > 0; else = rule_score)      │               │
│  │     level: HIGH (>=0.50) / MEDIUM (>=0.25) / LOW       │               │
│  │     → contributing_factors:                            │               │
│  │       "Lactate cao (4.2 mmol/L)",                      │               │
│  │       "Nhịp tim tăng nhanh (+15 trong 30 phút)",       │               │
│  │       "SpO2 giảm liên tục (97% → 90%)"                │               │
│  └──────────────────────┬───────────────────────────────┘               │
│                         ▼                                               │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  7️⃣ Lưu PostgreSQL (predictions table, 26 cột)        │               │
│  │     risk_score, risk_level, alert_triggered,           │               │
│  │     sofa_score, news2_score, inference_time_ms,       │               │
│  │     6 raw vitals (HR, BP, SpO2, temp, RR),            │               │
│  │     5 labs (lactate, wbc, creat, bili, platelet),     │               │
│  │     5 early_warning scores (prob, level, trend,        │               │
│  │       rate_of_change, threshold)                      │               │
│  │     + id (SERIAL) + created_at                         │               │
│  └──────────────────────┬───────────────────────────────┘               │
│                         ▼                                               │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  8️⃣ Gọi Alert Service:                                │               │
│  │     - sepsis CRITICAL: risk ≥ 0.7                      │               │
│  │     - early_warning: level=HIGH và chưa CRITICAL       │               │
│  └──────────────────────────────────────────────────────┘               │
│                                                                         │
│  Prometheus metrics exposed:                                            │
│    predictions_total (Counter)                                          │
│    predictions_by_risk_total{risk_level} (Counter)                      │
│    inference_seconds (Histogram)                                        │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    MONITORING & RETRAINING                               │
│                                                                         │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  Evidently AI — DataDriftPreset                       │               │
│  │  Reference: data/processed/features_train.parquet     │               │
│  │  Current  : vital_records trong 24h qua (PostgreSQL)  │               │
│  │  Drift score > 0.7 → is_drift = True                  │               │
│  │  Save HTML report: reports/drift/drift_report_*.html   │               │
│  └──────────────────────┬───────────────────────────────┘               │
│                         ▼                                               │
│              ┌──────────────────────┐                                   │
│              │ drift_score > 0.7 ?  │                                   │
│              └──────┬───────┬──────┘                                   │
│                   Yes       No                                          │
│                     │        │                                          │
│                     ▼        │                                          │
│  ┌──────────────────────┐    │                                          │
│  │ Prefect retrain_flow │    │ No retrain                               │
│  │                      │    │                                          │
│  │ 1. run_training()    │    │                                          │
│  │    → train.py subproc│    │                                          │
│  │      với current data│    │                                          │
│  │ 2. compare_and_      │    │                                          │
│  │    promote()         │    │                                          │
│  │    New AUROC > Prod  │    │                                          │
│  │    AUROC + 0.01 ?    │    │                                          │
│  │      Yes → Promote   │    │                                          │
│  │      No  → Keep old  │    │                                          │
│  └──────────────────────┘    │                                          │
│         │                    │                                          │
│         ▼                    ▼                                          │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  Prometheus + Grafana                                │               │
│  │  Scrape: ml_service:8001/metrics, alert_service:8002  │               │
│  │  Grafana dashboard: icu_dashboard.json (port 3000)   │               │
│  └──────────────────────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 9. API Reference

Hệ thống gồm **3 API services**, tất cả đều có Swagger UI tự động tại `/docs`:

| Service | Port | Swagger | Base URL (Docker) |
| --- | --- | --- | --- |
| ML Service (FastAPI) | 8001 | http://localhost:8001/docs | `http://ml_service:8001` |
| Alert Service (FastAPI) | 8002 | http://localhost:8002/docs | `http://alert_service:8002` |
| Django Dashboard | 8000 | — | `http://web:8000` |

---

### 9.1 ML Service — `localhost:8001`

#### `POST /vitals` — Dự đoán nguy cơ Sepsis

Endpoint chính: nhận 11 chỉ số sinh lý, trả về risk score + SHAP + early warning.

**Request** (`VitalRequest` — Pydantic v2 validation):

| Trường | Kiểu | Bắt buộc | Khoảng | Mô tả |
| --- | --- | --- | --- | --- |
| `patient_id` | `str` | ✅ | — | Mã bệnh nhân (VD: P001) |
| `timestamp` | `datetime` | ✅ | — | Thời điểm lấy mẫu (ISO 8601) |
| `heart_rate` | `float` | ✅ | 20–250 | Nhịp tim (bpm) |
| `systolic_bp` | `float` | ✅ | 40–300 | Huyết áp tâm thu (mmHg) |
| `diastolic_bp` | `float` | ✅ | 20–200 | Huyết áp tâm trương (mmHg) |
| `temperature` | `float` | ✅ | 30–45 | Nhiệt độ (°C) |
| `spo2` | `float` | ✅ | 50–100 | Độ bão hoà oxy (%) |
| `respiratory_rate` | `float` | ✅ | 4–60 | Nhịp thở (/phút) |
| `lactate` | `float` | ❌ | — | Lactate (mmol/L) |
| `wbc` | `float` | ❌ | — | Bạch cầu (K/μL) |
| `creatinine` | `float` | ❌ | — | Creatinine (mg/dL) |
| `bilirubin` | `float` | ❌ | — | Bilirubin (mg/dL) |
| `platelet` | `float` | ❌ | — | Tiểu cầu (K/μL) |

**Response** (`PredictionResponse`):

```json
{
  "patient_id": "P001",
  "timestamp": "2024-01-15T08:30:00Z",
  "risk_score": 0.82,
  "risk_level": "CRITICAL",
  "alert_triggered": true,
  "top_features": [
    {"feature": "heart_rate",         "shap_value": 0.31},
    {"feature": "spo2",               "shap_value": 0.24},
    {"feature": "lactate",            "shap_value": 0.19},
    {"feature": "systolic_bp",        "shap_value": 0.12},
    {"feature": "temperature",        "shap_value": 0.08}
  ],
  "sofa_score": 6,
  "news2_score": 9,
  "inference_time_ms": 45.2,
  "early_warning": {
    "early_warning_probability": 0.85,
    "early_warning_level": "HIGH",
    "time_window_minutes": 30,
    "trend_score": 0.42,
    "rate_of_change_score": 0.38,
    "threshold_score": 0.91,
    "contributing_factors": [
      "Nhịp tim cao (124 bpm)",
      "Huyết áp thấp (76 mmHg)",
      "SpO2 thấp (90.0%)",
      "Lactate cao (4.2 mmol/L)"
    ]
  }
}
```

**Response fields:**

| Trường | Kiểu | Mô tả |
| --- | --- | --- |
| `risk_score` | `float` | Xác suất sepsis trong 6h tới (0.0–1.0) |
| `risk_level` | `str` | `LOW` (&lt; 0.3) / `WARNING` (0.3–0.7) / `CRITICAL` (≥ 0.7) |
| `alert_triggered` | `bool` | `true` nếu risk_score ≥ 0.7 |
| `top_features` | `list` | Top-5 SHAP values (feature + shap_value) |
| `sofa_score` | `int` | SOFA score (0–20) từ raw vitals |
| `news2_score` | `int` | NEWS2 score (0–20) từ raw vitals |
| `inference_time_ms` | `float` | Thời gian inference (ms) |
| `early_warning` | `object` | Rule-based warning 30 phút |

**HTTP status codes:**

- `200 OK` — Thành công
- `422 Unprocessable Entity` — Dữ liệu đầu vào không hợp lệ (vượt range, thiếu field)

---

#### `GET /vitals/{patient_id}/history` — Lịch sử vitals + SHAP + early warning

**Response:**

```json
{
  "latest_vitals": {
    "heart_rate": 112,
    "systolic_bp": 88,
    "diastolic_bp": 54,
    "temperature": 39.1,
    "spo2": 93,
    "respiratory_rate": 24,
    "lactate": 4.2,
    "wbc": 15.3,
    "creatinine": 2.1,
    "bilirubin": 3.5,
    "platelet": 120
  },
  "top_features": [
    {"feature": "heart_rate", "shap_value": 0.31},
    {"feature": "spo2", "shap_value": 0.24}
  ],
  "early_warning": {
    "early_warning_probability": 0.85,
    "early_warning_level": "HIGH",
    "trend_score": 0.42,
    "rate_of_change_score": 0.38,
    "threshold_score": 0.91,
    "contributing_factors": ["Nhịp tim cao (124 bpm)"],
    "time_window_minutes": 30
  }
}
```

---

#### `GET /health` — Kiểm tra trạng thái service

```json
{
  "status": "ok",
  "model_version": "1",
  "model_auroc": 0.91,
  "uptime_seconds": 86400.0
}
```

---

#### `GET /metrics` — Prometheus metrics

| Metric | Kiểu | Labels | Mô tả |
| --- | --- | --- | --- |
| `predictions_total` | Counter | — | Tổng số predictions đã thực hiện |
| `predictions_by_risk_total` | Counter | \`risk_level="LOW | WARNING |
| `inference_seconds` | Histogram | — | Latency inference (seconds) |

Middleware ghi `inference_seconds` tự động cho mọi request tới `/vitals`.

---

### 9.2 Alert Service — `localhost:8002`

```
POST  /alerts                        Tạo alert mới (ML Service gọi nội bộ)
GET   /alerts                        Danh sách alerts
GET   /alerts/stats                  Thống kê alerts hôm nay
GET   /health                        Health check
GET   /metrics                       Prometheus metrics
PATCH /alerts/{alert_id}/acknowledge Xác nhận alert (Dashboard gọi)
```

`POST /alerts` — Request body (`AlertCreate`):

```json
{
  "patient_id": "P001",
  "risk_score": 0.82,
  "risk_level": "CRITICAL",
  "alert_type": "sepsis",
  "top_features": [{"feature": "heart_rate", "shap_value": 0.31}],
  "sofa_score": 6,
  "news2_score": 9
}
```

`GET /alerts` — Query params:

| Param | Kiểu | Mặc định | Mô tả |
| --- | --- | --- | --- |
| `patient_id` | `str` | — | Lọc theo bệnh nhân |
| `status` | `str` | `all` | `pending` / `confirmed` / `all` |
| `limit` | `int` | 50 | Tối đa 500 |

**Alert upsert logic:** Nếu đã có pending alert cho cùng patient → update risk_score, features; nếu chưa → tạo mới.

**WebSocket push:** Alert được push real-time tới `ws://localhost:8002/ws/all` và `ws://localhost:8002/ws/{patient_id}` (Frontend SPA kết nối qua Nginx proxy `ws://localhost:8000/ws/all`).

**Prometheus metric:** `active_alerts` (Gauge) — số alert đang pending.

---

### 9.3 Frontend React SPA (`localhost:8000`) & Django REST API (`localhost:8003`)

Nginx trên cổng `8000` phục vụ ứng dụng React SPA và reverse proxy `/api/*` → Django (`web:8000`) và `/ws/*` → Alert Service (`alert_service:8002`):

| Route / Endpoint | Loại | Phương thức | Mô tả |
| --- | --- | --- | --- |
| `/` | SPA Route | GET | Màn hình danh sách bệnh nhân ICU: 4 KPI cards, tìm kiếm, lọc phòng/mức độ, sinh hiệu nhanh |
| `/patients/:patientId` | SPA Route | GET | Chi tiết bệnh nhân: Risk T+6h, Early Warning, 6 Vitals (có MAP), 5 Labs, Biểu đồ Risk/Vitals & SHAP |
| `/alerts` | SPA Route | GET | Trung tâm cảnh báo: 4 thẻ thống kê, lọc trạng thái, xác nhận kèm tên bác sĩ |
| `/system` | SPA Route | GET | Tổng quan MLOps: trạng thái ML/Alert/WS/DB, phiên bản model, AUROC & liên kết công cụ |
| `/api/patients/` | REST API | GET | Danh sách bệnh nhân kèm prediction mới nhất, vitals, SOFA/NEWS2 và summary |
| `/api/patients/{patient_id}/` | REST API | GET | Hồ sơ chi tiết bệnh nhân, 24 mốc lịch sử, vitals, labs, early warning, SHAP & pending alert |
| `/api/alerts/` | REST API | GET | Danh sách cảnh báo (lọc `all`/`pending`/`confirmed`) kèm tên bệnh nhân, phòng & thống kê ngày |
| `/api/alerts/{alert_id}/acknowledge/` | REST API | POST | Xác nhận cảnh báo JSON (`{"ack_by": "..."}`), đồng bộ Alert Service & PostgreSQL |
| `/api/alert-count/` | REST API | GET | Trả về `{"pending": N}` cho badge navbar |
| `/api/system/health/` | REST API | GET | Tổng hợp health của ML Service, Alert Service, Alert stats & thống kê DB |
| `/health/` | REST API | GET | Healthcheck của Django API Backend (`:8003/health/`) |
| `ws://localhost:8000/ws/all` | WebSocket | WS | Kênh đẩy cảnh báo CRITICAL realtime xuyên suốt SPA (qua Nginx proxy tới Alert Service) |

---

## 10. Kết quả và đánh giá

### 10.1 Kết quả mô hình trên PhysioNet/CinC Challenge 2019 (40,336 bệnh nhân)

Đánh giá trên **tập Test hold-out thực tế** (6,050 bệnh nhân, 233,774 giờ ICU, tỷ lệ giờ dương tính **1.79%**, mất cân bằng **~54.6:1**, loại bỏ hoàn toàn `ICULOS` và `EtCO2` để chống shortcut learning):

| Thí nghiệm (MLflow `CNM-Sepsis-PhysioNet2019`) | Test AUROC | Test AUPRC | PhysioNet Utility | F1 | Sensitivity | Specificity | Ngưỡng tối ưu | Kết luận |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Run A — PhysioNet thuần (28,236 BN thật)** | **0.7708** | **0.0714** | **0.2783** | 0.0956 | **58.05%** | 80.74% | 0.550 | ✅ **Thắng cuộc → Production (v9)** |
| **Run B — PhysioNet + Synthetic Augmentation** | 0.7651 | 0.0666 | 0.2613 | **0.1020** | 49.31% | **85.09%** | 0.550 | So sánh A/B trên MLflow |
| **Cross-Hospital (`Train setA → Test setB`)** | **0.7547** | 0.0505 | 0.1797 | 0.0807 | 48.38% | 84.84% | 0.550 | ✅ Khả năng tổng quát hóa đa viện |

**Kết luận thực nghiệm:**
- **Mô hình Production (v9)** vượt mục tiêu AUROC (> 0.75) với khoảng cách Train–Test thấp (`0.8326` vs `0.7708`, gap `0.0618 < 0.12`, không overfit), đạt **AUPRC ~4× baseline ngẫu nhiên (0.0179)** và **PhysioNet 2019 Utility Score = 0.2783**.
- **Kết quả A/B Testing chứng minh bằng thực nghiệm**: trên 1.08 triệu dòng dữ liệu ICU thật, huấn luyện thuần trên dữ liệu thật kết hợp `scale_pos_weight` và native `NaN` handling của XGBoost cho **Utility Score và AUPRC vượt trội** so với việc thêm bản sao augmented; nhờ vậy dữ liệu synthetic được định vị đúng vai trò cho **A/B benchmark, CI/CD tests và mô phỏng Data Drift**.
- **Tổng quát hóa đa bệnh viện**: dù chỉ huấn luyện trên Bệnh viện A (`training_setA`) và kiểm thử hoàn toàn trên Bệnh viện B (`training_setB`), mô hình vẫn giữ **AUROC = 0.7547**, xác nhận mô hình học tín hiệu sinh lý thật thay vì bias cục bộ.

### 10.2 Kết quả hệ thống

| Metric | Kết quả | Mục tiêu | Đánh giá |
| --- | --- | --- | --- |
| **Inference latency (p95)** | \~95ms | &lt; 200ms | ✅ Đạt |
| **Inference latency (p99)** | \~150ms | &lt; 200ms | ✅ Đạt |
| **End-to-end alert latency** | \~2 phút | &lt; 5 phút | ✅ Đạt |
| **Concurrent patients** | ≥ 20 | ≥ 20 | ✅ Đạt (ThreadPool 20 workers) |
| **MLflow Registration** | Staging / Production | — | Auto-register theo ngưỡng AUROC |
| **Data drift detection** | score &gt; 0.7 | 0.7 | ✅ Prefect auto-retrain |
| **Model promotion gap** | +0.01 AUROC | +0.01 | ✅ So sánh tự động |
| **CV 5-fold mean AUROC** | \~0.80 | — | Auto-regularize nếu std &gt; 0.08 |

### 10.3 Phân tích chi tiết

**Confusion Matrix** (test set, threshold = 0.4):

|  | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| **Actual 0** | TN (cao) | FP (thấp) |
| **Actual 1** | FN (thấp) | TP (cao) |

- **TP rate (Sensitivity):** 79% — phát hiện được phần lớn ca sepsis sắp xảy ra
- **FP rate:** 29% — một số cảnh báo giả, chấp nhận được trong môi trường ICU (an toàn hơn bỏ sót)
- **F1 thấp (0.26):** do precision thấp — hệ quả tất yếu của imbalance ratio cao, ưu tiên Sensitivity

**Inference pipeline breakdown:**

| Stage | Thời gian (ms) | % |
| --- | --- | --- |
| Preprocess (imputer + scaler) | \~5ms | 5% |
| Clinical scores (SOFA + NEWS2) | \~2ms | 2% |
| XGBoost predict_proba | \~35ms | 37% |
| SHAP TreeExplainer (top-5) | \~50ms | 53% |
| DB insert + Alert call | \~3ms | 3% |
| **Total** | **\~95ms** | **100%** |

### 10.4 Hạn chế

| Hạn chế | Tác động | Nguyên nhân |
| --- | --- | --- |
| Dữ liệu synthetic | Mô hình chưa đánh giá được trên dữ liệu ICU thật | Chưa tích hợp MIMIC-IV |
| XGBoost thuần | Chưa khai thác time-series dài hạn | Chỉ dùng rolling features thủ công |
| Specificity thấp (71%) | Nhiều cảnh báo giả | Imbalance ratio 9:1, ưu tiên Sensitivity |
| Chu kỳ 5 phút | Chưa hỗ trợ alert tức thời | Phù hợp hardware hiện tại |
| SHAP overhead | \~50% inference time | TreeExplainer chậm hơn predict |
| Thiếu .env.example | Khó clone cho người mới | File cấu hình chưa được commit |

### 10.5 Hướng phát triển

| Hướng | Mô tả | Ưu tiên |
| --- | --- | --- |
| **Tích hợp MIMIC-IV** | Train trên dữ liệu ICU thực, đánh giá generalization | 🔴 Cao |
| **LSTM / Transformer** | Thay thế rolling features bằng mô hình time-series học end-to-end | 🔴 Cao |
| **Threshold tuning** | Tìm threshold tối ưu trên val set để cân bằng Sens/Spec | 🟡 Trung bình |
| **Cost-sensitive learning** | Weight loss function theo chi phí FN &gt; FP trong ICU | 🟡 Trung bình |
| **Rút chu kỳ &lt; 1 phút** | Hạ interval xuống, tối ưu inference throughput | 🟢 Thấp |
| **Ensemble** | Kết hợp XGBoost + LightGBM để tăng AUROC | 🟢 Thấp |
| **Cấu hình mẫu** | Commit `.env.example` với các biến môi trường mặc định | 🟢 Thấp |

---

# CHƯƠNG 1 — PHÂN TÍCH, THIẾT KẾ

## 1.1 Mô tả bài toán

### Bối cảnh lâm sàng

**Sepsis** (nhiễm khuẩn huyết) là hội chứng đe dọa tính mạng xảy ra khi phản ứng của cơ thể với nhiễm trùng gây tổn thương các mô và cơ quan. Đây là một trong những nguyên nhân gây tử vong hàng đầu tại các đơn vị chăm sóc đặc biệt (ICU), với tỉ lệ tử vong lên đến **30–50%** trong các ca nặng.

Phát hiện sớm trong **1–6 giờ đầu** có thể tăng tỉ lệ sống sót lên 80%, nhưng thách thức lớn là:

- Y tá/bác sĩ ICU phải theo dõi **hàng chục chỉ số sinh lý** (nhịp tim, huyết áp, SpO₂, nhiệt độ, nhịp thở, xét nghiệm máu…) liên tục cho **nhiều bệnh nhân cùng lúc**
- Dấu hiệu sepsis giai đoạn đầu **dễ nhầm với các bệnh lý khác**
- Tần suất lấy mẫu thực tế (mỗi 4–8 giờ) có thể **bỏ sót cửa sổ vàng**
- Thiếu công cụ **tổng hợp đa chỉ số** thành một cảnh báo duy nhất, có giải thích

### Bài toán cụ thể

Xây dựng hệ thống **MLOps hoàn chỉnh** có khả năng:

1. **Thu thập tự động** 11 chỉ số sinh lý (6 vitals + 5 labs) từ thiết bị ICU hoặc mô phỏng
2. **Dự đoán nguy cơ sepsis** bằng mô hình XGBoost **trước 6 giờ** so với thời điểm khởi phát (label T+6h)
3. **Cảnh báo sớm** bằng rule-based engine trong **30 phút** tới dựa trên xu hướng vitals
4. **Giải thích kết quả** bằng SHAP — top-5 yếu tố ảnh hưởng nhất
5. **Hiển thị dashboard real-time** + push alert WebSocket đến nhân viên y tế
6. **Tự động phát hiện data drift** và retrain mô hình khi cần

### Đầu vào (Inputs)

| Nhóm | Chỉ số | Nguồn |
| --- | --- | --- |
| **Vitals** (tần số 5 phút) | heart_rate, systolic_bp, diastolic_bp, temperature, spo2, respiratory_rate | Monitor ICU / Simulator |
| **Labs** (tần số thưa) | lactate, wbc, creatinine, bilirubin, platelet | Xét nghiệm máu |
| **Thông tin** | patient_id, timestamp, tuổi, giới tính, phòng | Hồ sơ bệnh nhân |

### Đầu ra (Outputs)

| Thành phần | Mô tả | Định dạng |
| --- | --- | --- |
| **Risk score** | Xác suất sepsis trong 6h tới | float ∈ \[0, 1\] |
| **Risk level** | Phân loại mức nguy hiểm | LOW / WARNING / CRITICAL |
| **Top-5 SHAP** | Đặc trưng ảnh hưởng nhất + giá trị | `[{feature, shap_value}]` |
| **Early warning** | Cảnh báo rule-based 30 phút + contributing factors | object |
| **Alert** | Cảnh báo CRITICAL + push WebSocket | JSON → Dashboard |
| **Dashboard** | Danh sách BN, chi tiết, biểu đồ, alerts | Web UI (Django) |

### Ràng buộc kỹ thuật

| Ràng buộc | Giá trị | Căn cứ |
| --- | --- | --- |
| Chu kỳ dự đoán | 5 phút/lần | Tần số monitor ICU tiêu chuẩn |
| Độ trễ end-to-end | &lt; 5 phút | Từ POST /vitals → WebSocket push |
| ML lead time | &gt; 6 giờ trước sepsis | Label `sepsis_in_next_6h` |
| Rule-based lead time | &gt; 30 phút trước sepsis | `EarlyWarningPredictor` 30 phút history |
| AUROC (Production) | &gt; 0.75 | Ngưỡng register model `train.py` |
| Sensitivity | &gt; 75% | Threshold binary = 0.4 |
| Inference latency | &lt; 200ms / single row | Prometheus `inference_seconds` |
| Data drift threshold | score &gt; 0.7 | Kích hoạt Prefect retrain |
| Số bệnh nhân hỗ trợ | ≥ 20 | ThreadPool 20 workers |

### Stakeholders

| Vai trò | Mối quan tâm chính |
| --- | --- |
| **Y tá ICU** | Dashboard real-time, nhận alert CRITICAL, acknowledge |
| **Bác sĩ ICU** | Risk score, SHAP explain, SOFA/NEWS2, xu hướng vitals |
| **Kỹ sư MLOps** | Training pipeline, MLflow tracking, monitoring drift |
| **Quản trị hệ thống** | Prometheus/Grafana metrics, Docker Compose |

---

## 1.2 Sơ đồ chức năng tổng quát

Hệ thống được chia thành **3 khối chức năng chính**, tương ứng với 3 tầng kiến trúc MLOps:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    HỆ THỐNG ICU SEPSIS EARLY WARNING                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐  │
│  │  [1] QUẢN LÝ      │   │  [2] DỰ ĐOÁN &    │   │  [3] GIÁM SÁT &   │  │
│  │  BỆNH NHÂN        │   │  CẢNH BÁO         │   │  VẬN HÀNH         │  │
│  │  (React SPA)      │   │  (FastAPI + ML)   │   │  (MLOps Pipeline) │  │
│  └───────────────────┘   └───────────────────┘   └───────────────────┘  │
│                                                                         │
│  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐  │
│  │ 1.1 Xem danh sách │   │ 2.1 Thu thập      │   │ 3.1 Sinh dữ liệu  │  │
│  │     bệnh nhân     │   │     vitals (API)  │   │     synthetic     │  │
│  │  (PatientsPage)   │   │  (POST /vitals)   │   │  (data_generator) │  │
│  └───────────────────┘   └───────────────────┘   └───────────────────┘  │
│  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐  │
│  │ 1.2 Xem chi tiết  │   │ 2.2 Tiền xử lý    │   │ 3.2 Tạo label     │  │
│  │     + Vitals/Lab  │   │     + Clinical    │   │     T+6h          │  │
│  │(PatientDetailPage)│   │(Pipeline + SOFA)  │   │  (labeling.py)    │  │
│  └───────────────────┘   └───────────────────┘   └───────────────────┘  │
│  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐  │
│  │ 1.3 Quản lý       │   │ 2.3 Dự đoán       │   │ 3.3 Huấn luyện    │  │
│  │     cảnh báo      │   │     risk score    │   │     mô hình       │  │
│  │  (AlertsPage)     │   │ (XGBoost predict) │   │  (train.py)       │  │
│  └───────────────────┘   └───────────────────┘   └───────────────────┘  │
│  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐  │
│  │ 1.4 Acknowledge   │   │ 2.4 Giải thích    │   │ 3.4 Theo dõi      │  │
│  │     cảnh báo      │   │     SHAP top-5    │   │     thí nghiệm    │  │
│  │  (acknowledge)    │   │  (explain.py)     │   │  (MLflow)         │  │
│  └───────────────────┘   └───────────────────┘   └───────────────────┘  │
│  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐  │
│  │ 1.5 API polling   │   │ 2.5 EarlyWarning  │   │ 3.5 Phát hiện     │  │
│  │  (JSON endpoints) │   │     (rule-based)  │   │     data drift    │  │
│  │                   │   │  (early_warning)  │   │  (drift_detector) │  │
│  └───────────────────┘   └───────────────────┘   └───────────────────┘  │
│  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐  │
│  │                   │   │ 2.6 Gửi cảnh báo  │   │ 3.6 Tự động       │  │
│  │                   │   │     CRITICAL + WS │   │     retrain       │  │
│  │                   │   │  (alert_service)  │   │  (Prefect flow)   │  │
│  └───────────────────┘   └───────────────────┘   └───────────────────┘  │
│  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐  │
│  │                   │   │ 2.7 Lưu kết quả   │   │ 3.7 Theo dõi      │  │
│  │                   │   │    vào PostgreSQL │   │     hệ thống      │  │
│  │                   │   │  (predictions DB) │   │  (Prom+Grafana)   │  │
│  └───────────────────┘   └───────────────────┘   └───────────────────┘  │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│                           CHỨC NĂNG HỆ THỐNG                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  A. Xác thực & Bảo mật   B. CI/CD (GitHub Actions)  C. Container        │
│     ─ (chưa triển khai)     pytest → build → deploy   Docker Compose    │
│                                                         6 services      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 1.3 Biểu đồ trường hợp sử dụng (Use Case)

### Actors

| Actor | Vai trò | Hệ thống tương tác |
| --- | --- | --- |
| **Y tá (Nurse)** | Người dùng chính — theo dõi dashboard, nhận & xác nhận alert | Django Dashboard, WebSocket |
| **Bác sĩ (Doctor)** | Xem risk score, SHAP explain, SOFA/NEWS2 — ra quyết định lâm sàng | Django Dashboard |
| **Admin / Kỹ sư MLOps** | Train/retrain model, theo dõi MLflow, cấu hình hệ thống | MLflow UI, Prefect, Docker |
| **Simulator** | Hệ thống tự động — gửi vitals mô phỏng mỗi 5 phút | FastAPI ML Service |

### Sơ đồ Use Case

```
┌─────────────────────────────────────────────────────────────────────┐
│                    ICU SEPSIS EARLY WARNING SYSTEM                  │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                                                              │   │
│  │  ┌──────────┐    ┌──────────────────────────────────────┐    │   │
│  │  │          │    │ UC01: Xem danh sách bệnh nhân        │    │   │
│  │  │          │    │        (patient_list view)           │    │   │
│  │  │  Y TÁ    │────┼──────────────────────────────────────┤    │   │
│  │  │ (Nurse)  │    │ UC02: Xem risk score real-time       │    │   │
│  │  │          │    │        (stats cards + bảng)          │    │   │
│  │  │          ├────┼──────────────────────────────────────┤    │   │
│  │  └──────────┘    │ UC03: Nhận cảnh báo CRITICAL        │    │   │
│  │       │          │        (WebSocket push, toast)       │    │   │
│  │       │          ├──────────────────────────────────────┤    │   │
│  │       │          │ UC04: Xem giải thích SHAP top-5     │    │   │
│  │       ├──────────┤        (bar chart, feature names)   │    │   │
│  │       │          ├──────────────────────────────────────┤    │   │
│  │       │          │ UC05: Acknowledge alert             │    │   │
│  │       └──────────┤        (POST acknowledge, redirect) │    │   │
│  │                  └──────────────────────────────────────┘    │   │
│  │                                                              │   │
│  │  ┌──────────────┐   ┌──────────────────────────────────────┐ │   │
│  │  │              │   │ UC06: Train / Retrain model          │ │   │
│  │  │  BÁC SĨ /    │───│        (train.py, Prefect flow)     │ │   │
│  │  │  ADMIN       │   ├──────────────────────────────────────┤ │   │
│  │  │              │   │ UC07: Xem báo cáo & metrics         │ │   │
│  │  └──────────────┘   │        (MLflow UI, Grafana)         │ │   │
│  │                     └──────────────────────────────────────┘ │   │
│  │                                                              │   │
│  │  ┌──────────────┐   ┌──────────────────────────────────────┐ │   │
│  │  │              │   │ UC08: Gửi vitals tự động            │ │   │
│  │  │  SIMULATOR   │───│        (simulate_realtime.py)       │ │   │
│  │  │              │   │        POST /vitals mỗi 5 phút     │ │   │
│  │  └──────────────┘   └──────────────────────────────────────┘ │   │
│  │                                                              │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### Mô tả chi tiết các Use Case

| ID | Use Case | Actor | Mô tả | Endpoint / Module |
| --- | --- | --- | --- | --- |
| **UC01** | Xem danh sách bệnh nhân | Y tá | Hiển thị bảng ICU real-time: ID, tên, phòng, risk score bar, mức độ, sort unconfirmed trước | `/` → `patient_list` |
| **UC02** | Xem risk score real-time | Y tá | 4 stats cards (total/critical/warning/stable) + bảng cập nhật qua WebSocket | `/` → `patient_list` |
| **UC03** | Nhận cảnh báo CRITICAL | Y tá | Popup toast real-time khi risk ≥ 0.7, không cần reload trang | WebSocket `ws://:8000/ws/alerts/` |
| **UC04** | Xem giải thích SHAP | Bác sĩ, Y tá | Top-5 features dạng bar chart (heart_rate, lactate, spo2...), SOFA + NEWS2 badges | `/patients/{id}/` → `patient_detail` |
| **UC05** | Acknowledge alert | Y tá | Xác nhận đã xử lý alert, cập nhật Alert Service + Django DB, redirect về dashboard | `POST /alerts/{id}/acknowledge/` |
| **UC06** | Train / Retrain model | Admin, Kỹ sư | Chạy training pipeline (data → label → feature → XGBoost → MLflow), tự động hoặc thủ công | `train.py`, `Prefect retrain_flow` |
| **UC07** | Xem báo cáo & metrics | Admin, Kỹ sư | MLflow UI (params, metrics, model registry), Grafana dashboard (predictions, latency) | MLflow :5000, Grafana :3000 |
| **UC08** | Gửi vitals tự động | Simulator | Đọc CSV, ThreadPool 20 workers, POST /vitals mỗi 10s (mô phỏng 1h), 240 steps | `simulate_realtime.py` |
| **UC09** | Theo dõi hệ thống | Admin, Kỹ sư | Prometheus scrape metrics, Grafana dashboard, health check endpoints | Prometheus :9090, Grafana :3000, `/health` |
| **UC10** | Xem chi tiết bệnh nhân | Bác sĩ, Y tá | Risk score lớn + early warning bars + vitals grid (5 cards) + risk chart (2h) + SHAP chart | `/patients/{id}/` → `patient_detail` |
| **UC11** | Lọc danh sách alerts | Y tá | 3 tabs: all / pending / confirmed, confirm button với optimistic UI | `/alerts/` → `alerts_page` |
| **UC12** | API polling latest risk | Dashboard JS | JSON API trả về risk_score, vitals, early_warning, shap_features cho polling real-time | `/api/patient/{id}/latest/` |

---

## 1.4 Biểu đồ hoạt động

### 1.4.1 Luồng chính: Inference (chu kỳ 5 phút)

```
Simulator / Monitor            FastAPI ML Service            Alert Service          Django Dashboard
      │                              │                          │                        │
      │      1. POST /vitals         │                          │                        │
      │     {patient_id, HR, BP,     │                          │                        │
      │      SpO2, temp, RR, labs}   │                          │                        │
      │─────────────────────────────►│                          │                        │
      │                              │                          │                        │
      │                     ┌────────▼────────┐                  │                        │
      │                     │ 2. Validate     │                  │                        │
      │                     │  Pydantic       │                  │                        │
      │                     │  VitalRequest   │                  │                        │
      │                     │  (range checks) │                  │                        │
      │                     └────────┬────────┘                  │                        │
      │                              │                          │                        │
      │                     ┌────────▼────────┐                  │                        │
      │                     │ 3. Clinical     │                  │                        │
      │                     │  scores         │                  │                        │
      │                     │  SOFA + NEWS2   │                  │                        │
      │                     └────────┬────────┘                  │                        │
      │                              │                          │                        │
      │                     ┌────────▼────────┐                  │                        │
      │                     │ 4. Preprocess   │                  │                        │
      │                     │  Imputer +      │                  │                        │
      │                     │  StandardScaler │                  │                        │
      │                     └────────┬────────┘                  │                        │
      │                              │                          │                        │
      │                     ┌────────▼────────┐                  │                        │
      │                     │ 5. XGBoost      │                  │                        │
      │                     │  predict_proba  │                  │                        │
      │                     │  → risk_score   │                  │                        │
      │                     └────────┬────────┘                  │                        │
      │                              │                          │                        │
      │                     ┌────────▼────────┐                  │                        │
      │                     │ 6. SHAP explain │                  │                        │
      │                     │  TreeExplainer  │                  │                        │
      │                     │  → top-5 feats  │                  │                        │
      │                     └────────┬────────┘                  │                        │
      │                              │                          │                        │
      │                     ┌────────▼────────┐                  │                        │
      │                     │ 7. EarlyWarning │                  │                        │
      │                     │  trend + rate + │                  │                        │
      │                     │  threshold      │                  │                        │
      │                     │  → EW prob      │                  │                        │
      │                     └────────┬────────┘                  │                        │
      │                              │                          │                        │
      │                     ┌────────▼────────┐                  │                        │
      │                     │ 8. Lưu PostgreSQL                 │                        │
      │                     │  predictions table               │                        │
      │                     │  (21 cột)                        │                        │
      │                     └────────┬────────┘                  │                        │
      │                              │                          │                        │
      │                     ┌────────▼────────┐                  │                        │
      │                     │ 9. Kiểm ngưỡng  │                  │                        │
      │                     │  risk_score     │                  │                        │
      │                     └────────┬────────┘                  │                        │
      │                              │                          │                        │
      │              ┌───────────────┼───────────────┐           │                        │
      │              │               │               │           │                        │
      │          < 0.3          0.3 - 0.7         ≥ 0.7         │                        │
      │              │               │               │           │                        │
      │         Log only        Dashboard      ┌──────▼──────┐   │                        │
      │                         WARNING        │ 10. POST    │   │                        │
      │                         badge vàng     │  /alerts    │   │                        │
      │                                         │─ ─ ─ ─ ─ ──►│                        │
      │                                         └──────┬──────┘   │                        │
      │                                                │          │                        │
      │                                     ┌──────────▼──────────┐                        │
      │                                     │ 11. Upsert + lưu DB │                        │
      │                                     │ 12. Push WebSocket  │                        │
      │                                     │ 13. Prometheus      │                        │
      │                                     │  active_alerts++    │                        │
      │                                     └──────────┬──────────┘                        │
      │                                                │  WebSocket                        │
      │                                                │  {alert_id, patient_id,           │
      │                                                │   risk_score, level}              │
      │                                                └───────────────────────────────────►│
      │                                                                                    │
      │                                                                           ┌────────▼────────┐
      │                              ◄──────────── response ─────────────────────│ 14. Hiển thị    │
      │                                {risk_score, risk_level,                   │  CRITICAL alert │
      │                                 top_features, early_warning,              │  + toast + glow │
      │                                 sofa_score, news2_score}                  └────────┬────────┘
      │                                                                                    │
      │                                                                         ┌──────────▼──────────┐
      │                                                                         │ 15. Nurse click     │
      │                                                                         │  Acknowledge        │
      │                                                                         │  → POST /alerts/{id}│
      │                                                                         │  → DB update        │
      │                                                                         │  → highlight xanh   │
      │                                                                         └─────────────────────┘
```

### 1.4.2 Luồng Training

```
data_generator.py                     labeling.py                     train.py
      │                                    │                              │
      │  1. Sinh synthetic data            │                              │
      │  PhysiologicalModel +              │                              │
      │  LabResultModel                    │                              │
      │  → icu_data_synthetic.csv          │                              │
      │   (5760 rows, 20 patients)         │                              │
      └───────────────────────────────────►│                              │
                                           │                              │
                                           │  2. Tạo label T+6h           │
                                           │  create_t6h_labels()          │
                                           │  → sepsis_in_next_6h          │
                                           │                              │
                                           │  3. Patient-based split       │
                                           │  split_by_patient()           │
                                           │  Train 60% / Val 20% /       │
                                           │  Test 20%                     │
                                           └─────────────────────────────►│
                                                                          │
                                                                          │  4. Preprocess Pipeline
                                                                          │  SimpleImputer(median)
                                                                          │  + StandardScaler
                                                                          │  → preprocessor.joblib
                                                                          │
                                                                          │  5. Auto SMOTE (ratio=0.4)
                                                                          │  (nếu imbalance > 5)
                                                                          │
                                                                          │  6. 5-fold StratifiedKFold
                                                                          │  CV diagnostics
                                                                          │  (auto-regularize nếu
                                                                          │   std_auroc > 0.08)
                                                                          │
                                                                          │  7. XGBoost fit
                                                                          │  early_stopping=30
                                                                          │  eval_set=[(X_val, y_val)]
                                                                          │
                                                                          │  8. Evaluate test set
                                                                          │  AUROC, F1, Sens, Spec
                                                                          │
                                                                          │  9. MLflow log
                                                                          │  params + metrics + model
                                                                          │
                                                                          │  10. Register model
                                                                          │  test_auroc > 0.75 ? Prod
                                                                          │  test_auroc > 0.70 ? Stag
                                                                          │  else → Not Registered
```

### 1.4.3 Luồng Retrain (tự động)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Prefect retrain_flow (@flow)                         │
│                                                                         │
│   ┌──────────────────────────┐                                          │
│   │  check_drift()           │                                          │
│   │  ┌────────────────────┐  │                                          │
│   │  │ Evidently AI       │  │                                          │
│   │  │ DataDriftPreset    │  │                                          │
│   │  │ Reference: parquet │  │                                          │
│   │  │ Current: 24h DB    │  │                                          │
│   │  └────────┬───────────┘  │                                          │
│   │           │              │                                          │
│   │     drift_score          │                                          │
│   └──────────┬───────────────┘                                          │
│              │                                                          │
│     ┌────────┴────────┐                                                 │
│     │ drift > 0.7 ?   │                                                 │
│     └──┬──────────┬───┘                                                 │
│      Yes          No                                                    │
│        │           │                                                    │
│        ▼           ▼                                                    │
│  ┌───────────┐  No retrain                                              │
│  │ run_      │  (keep current                                           │
│  │ training()│   model)                                                 │
│  │ ┌───────┐ │                                                          │
│  │ │train.py│ │                                                          │
│  │ │subproc │ │                                                          │
│  │ └───┬───┘ │                                                          │
│  │     │     │                                                          │
│  │  new_auroc│                                                          │
│  └─────┬─────┘                                                          │
│        │                                                                  │
│        ▼                                                                  │
│  ┌──────────────────────────┐                                            │
│  │  compare_and_promote()   │                                            │
│  │  new_auroc > prod_auroc  │                                            │
│  │  + 0.01 ?                │                                            │
│  └──┬──────────────┬────────┘                                            │
│   Yes              No                                                    │
│     │               │                                                    │
│     ▼               ▼                                                    │
│  Promote to      Keep old                                                │
│  Production      model                                                   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 1.5 Biểu đồ trình tự (Sequence Diagram)

### 1.5.1 Luồng Inference CRITICAL (UC02 + UC03)

```
Simulator        FastAPI_ML          PostgreSQL        AlertService       Django_WS         Nurse
    │                 │                  │                  │                 │               │
    │  POST /vitals   │                  │                  │                 │               │
    │  {HR, BP, SpO2, │                  │                  │                 │               │
    │   temp, RR, lab}│                  │                  │                 │               │
    │────────────────►│                  │                  │                 │               │
    │                 │  validate(Pydantic)                 │                 │               │
    │                 │──────────────────►                  │                 │               │
    │                 │◄──── ok ──────────                  │                 │               │
    │                 │                  │                  │                 │               │
    │                 │  calculate_sofa() │                  │                 │               │
    │                 │  calculate_news2()│                  │                 │               │
    │                 │  preprocess()     │                  │                 │               │
    │                 │  predict_proba()  │                  │                 │               │
    │                 │  shap.explain()   │                  │                 │               │
    │                 │  early_warning()  │                  │                 │               │
    │                 │                  │                  │                 │               │
    │                 │  INSERT INTO predictions            │                 │               │
    │                 │  (risk, level, sofa, news2,         │                 │               │
    │                 │   raw vitals, early_warning)        │                 │               │
    │                 │──────────────────►                  │                 │               │
    │                 │◄──── saved ───────                  │                 │               │
    │                 │                  │                  │                 │               │
    │                 │  [risk_score = 0.82 ≥ 0.7]          │                 │               │
    │                 │                  │                  │                 │               │
    │                 │  POST /alerts     │                  │                 │               │
    │                 │  {patient_id, risk, level,           │                 │               │
    │                 │   top_features, sofa, news2}        │                 │               │
    │                 │────────────────────────────────────►│                 │               │
    │                 │                  │                  │                 │               │
    │                 │                  │  upsert pending   │                 │               │
    │                 │                  │──────────────────►                 │               │
    │                 │                  │◄──── saved ───────                 │               │
    │                 │                  │                  │                 │               │
    │                 │                  │  WebSocket push   │                 │               │
    │                 │                  │  {alert_id,       │                 │               │
    │                 │                  │   patient_id,     │                 │               │
    │                 │                  │   risk_score:0.82,│                 │               │
    │                 │                  │   level:CRITICAL} │                 │               │
    │                 │                  │                  │────────────────►│               │
    │                 │                  │                  │                 │               │
    │                 │                  │                  │  CRITICAL toast  │               │
    │                 │                  │                  │  + glow animation               │
    │                 │                  │                  │                 │──────────────►│
    │                 │                  │                  │                 │               │
    │◄─── response────│                  │                  │                 │               │
    │  {risk_score:   │                  │                  │                 │               │
    │   0.82,         │                  │                  │                 │               │
    │   level:CRITICAL,                  │                  │                 │               │
    │   top_features, │                  │                  │                 │               │
    │   early_warning,│                  │                  │                 │               │
    │   sofa:6,       │                  │                  │                 │               │
    │   news2:9}      │                  │                  │                 │               │
    │                 │                  │                  │                 │               │
```

### 1.5.2 Luồng Acknowledge Alert (UC05)

```
Nurse              Django Dashboard        Alert Service           PostgreSQL
  │                       │                      │                     │
  │  Click "Confirm"      │                      │                     │
  │  POST /alerts/{id}/   │                      │                     │
  │  acknowledge/         │                      │                     │
  │──────────────────────►│                      │                     │
  │                       │  PATCH /alerts/{id}/ │                     │
  │                       │  acknowledge         │                     │
  │                       │  {ack_by: dashboard} │                     │
  │                       │─────────────────────►│                     │
  │                       │                      │                     │
  │                       │            ┌─────────▼─────────┐           │
  │                       │            │ UPDATE alerts     │           │
  │                       │            │ SET acknowledged= │           │
  │                       │            │ true, ack_by,     │           │
  │                       │            │ ack_at=NOW()      │           │
  │                       │            │ WHERE alert_id=?  │           │
  │                       │            └─────────┬─────────┘           │
  │                       │                      │                     │
  │                       │◄──── 200 OK ─────────                      │
  │                       │                      │                     │
  │            ┌──────────▼──────────┐           │                     │
  │            │ UPDATE Django DB    │           │                     │
  │            │ Alert.objects.filter│           │                     │
  │            │ .update(acknowledged│           │                     │
  │            │ =True, ...)        │           │                     │
  │            └──────────┬──────────┘           │                     │
  │                       │                      │                     │
  │  Redirect /?confirmed={patient_id}           │                     │
  │◄──── 302 Redirect ────                      │                     │
  │                       │                      │                     │
  │  Dashboard tải lại     │                      │                     │
  │  → row chuyển màu xanh │                      │                     │
  │  → xuống cuối danh sách│                      │                     │
```

### 1.5.3 Luồng Training (UC06)

```
User/Admin         train.py (CLI)          MLflow Tracking       MLflow Registry
    │                    │                      │                     │
    │  python -m ml.train                      │                     │
    │  --data icu_data_synthetic.csv           │                     │
    │  --augment              │                      │                     │
    │───────────────────────►│                      │                     │
    │                        │                      │                     │
    │                        │  create_t6h_labels() │                     │
    │                        │  split_by_patient() │                     │
    │                        │  SimpleImputer()    │                     │
    │                        │  StandardScaler()   │                     │
    │                        │  SMOTE()            │                     │
    │                        │  5-fold CV          │                     │
    │                        │  XGBoost.fit()      │                     │
    │                        │  evaluate_model()   │                     │
    │                        │                      │                     │
    │                        │  log_params()        │                     │
    │                        │  log_metrics()       │                     │
    │                        │  log_model()         │                     │
    │                        │─────────────────────►│                     │
    │                        │                      │                     │
    │                        │                      │  register_model()   │
    │                        │                      │  (if auroc > 0.75)  │
    │                        │                      │────────────────────►│
    │                        │                      │                     │
    │                        │                      │◄── version "1" ────│
    │                        │                      │                     │
    │                        │  Run ID: abc123      │                     │
    │                        │  Test AUROC: 0.827   │                     │
    │                        │  Stage: Production   │                     │
    │◄────── output ─────────                      │                     │
    │                        │                      │                     │
```

### 1.5.4 Luồng Retrain tự động (Prefect)

```
Prefect Scheduler      Evidently AI            Prefect retrain_flow        MLflow
    │                      │                         │                     │
    │  Trigger (cron)      │                         │                     │
    │─────────────────────►│                         │                     │
    │                      │                         │                     │
    │                      │  check_drift() task      │                     │
    │                      │  ┌─────────────────┐    │                     │
    │                      │  │ DataDriftPreset  │    │                     │
    │                      │  │ ref=parquet      │    │                     │
    │                      │  │ cur=PostgreSQL   │    │                     │
    │                      │  └────────┬────────┘    │                     │
    │                      │           │             │                     │
    │                      │  drift_score = 0.82     │                     │
    │                      │◄──── is_drift = True ───                     │
    │                      │                         │                     │
    │                      │  run_training() task     │                     │
    │                      │  python train.py ...    │                     │
    │                      │─────────────────────────►                     │
    │                      │                         │                     │
    │                      │                         │  log + register     │
    │                      │                         │────────────────────►│
    │                      │                         │                     │
    │                      │◄── new_auroc = 0.84 ────                     │
    │                      │                         │                     │
    │                      │  compare_and_promote()  │                     │
    │                      │  0.84 > 0.82 + 0.01 ?   │                     │
    │                      │  Yes → Promote to Prod  │                     │
    │                      │─────────────────────────►                     │
    │                      │                         │  transition to      │
    │                      │                         │  "Production"       │
    │                      │                         │────────────────────►│
    │                      │                         │                     │
    │                      │◄── promoted = True ─────                     │
```

---

## 1.6 Biểu đồ Lớp (Class Diagram)

### 1.6.1 Database Models (PostgreSQL ORM)

```
┌─────────────────────────────┐       ┌──────────────────────────────┐
│          Patient            │       │         Admission            │
├─────────────────────────────┤       ├──────────────────────────────┤
│ - patient_id: str (PK)      │1──────►│ - admission_id: uuid (PK)   │
│ - name: str                 │       │ - patient_id: str (FK)       │
│ - age: int                  │       │ - admitted_at: timestamp     │
│ - gender: str               │       │ - discharged_at: timestamp   │
│ - ward: str                 │       │ - bed_number: str            │
│ - created_at: timestamp     │       │ - status: str                │
├─────────────────────────────┤       └──────────────────────────────┘
│ + get_latest_risk()         │                    │ 1
│ + get_alert_history()       │                    │
└─────────────────────────────┘                    ▼ *
                                       ┌──────────────────────────────┐
                                       │       VitalRecord            │
                                       ├──────────────────────────────┤
                                       │ - record_id: uuid (PK)       │
                                       │ - patient_id: str (FK)       │
                                       │ - timestamp: timestamp       │
                                       │ - heart_rate: float          │
                                       │ - systolic_bp: float         │
                                       │ - diastolic_bp: float        │
                                       │ - temperature: float         │
                                       │ - spo2: float                │
                                       │ - respiratory_rate: float    │
                                       │ - lactate: float?            │
                                       │ - wbc: float?                │
                                       │ - creatinine: float?         │
                                       │ - bilirubin: float?          │
                                       │ - platelet: float?           │
                                       ├──────────────────────────────┤
                                       │ + to_feature_vector()        │
                                       └──────────────────────────────┘
                                                   │ 1
                                                   ▼ *
┌─────────────────────────────┐       ┌──────────────────────────────┐
│       PredictionORM        │       │         AlertORM              │
├─────────────────────────────┤       ├──────────────────────────────┤
│ - id: int (PK, auto)       │       │ - id: int (PK, auto)         │
│ - patient_id: str (FK)     │       │ - alert_id: str (UUID, UK)   │
│ - timestamp: timestamptz   │       │ - patient_id: str (FK)       │
│ - risk_score: float        │       │ - risk_score: float          │
│ - risk_level: str          │       │ - risk_level: str            │
│ - alert_triggered: bool    │       │ - alert_type: str            │
│ - sofa_score: int          │       │ - top_features: JSONB        │
│ - news2_score: int         │       │ - sofa_score: int            │
│ - inference_time_ms: float │       │ - news2_score: int           │
│ - heart_rate: float?       │       │ - created_at: timestamptz    │
│ - systolic_bp: float?      │       │ - acknowledged: bool         │
│ - diastolic_bp: float?     │       │ - ack_by: str?               │
│ - temperature: float?      │       │ - ack_at: timestamptz?       │
│ - spo2: float?             │       └──────────────────────────────┘
│ - respiratory_rate: float? │
│ - lactate: float?          │
│ - wbc: float?              │
│ - creatinine: float?       │
│ - bilirubin: float?        │
│ - platelet: float?         │
│ - early_warning_prob: float?│
│ - early_warning_level: str?│
│ - trend_score: float?      │
│ - rate_of_change: float?   │
│ - threshold_score: float?  │
│ - created_at: timestamptz  │
└─────────────────────────────┘
```

### 1.6.2 ML Service Classes (FastAPI)

```
┌─────────────────────────────────┐
│     SepsisPredictor (Singleton) │
├─────────────────────────────────┤
│ - model: XGBoost | None         │
│ - explainer: SepsisExplainer    │
│ - preprocess_pipeline: Pipeline │
│ - _ew_predictor: EarlyWarning   │
│ - model_name: str               │
│ - model_version: str            │
│ - model_auroc: float            │
│ - _vitals_cache: dict           │
│ - _shap_cache: dict             │
├─────────────────────────────────┤
│ + get_instance() -> Self        │
│ + predict(req: VitalRequest)    │
│     -> PredictionResponse       │
│ + get_history(patient_id)       │
│     -> dict                     │
│ - _load_artifacts()             │
│ - _predict_proba(X) -> np.array │
└─────────────────────────────────┘
         │
         ├──uses───────────────────────────────────────────┐
         ▼                                                 ▼
┌─────────────────────────┐   ┌────────────────────────────────┐
│   SepsisXGBModel        │   │   EarlyWarningPredictor         │
├─────────────────────────┤   ├────────────────────────────────┤
│ - params: dict          │   │ - history: dict[str, deque]    │
│ - model: XGBClassifier  │   │ - maxlen: int = 6              │
├─────────────────────────┤   ├────────────────────────────────┤
│ + fit(X, y, Xv, yv)     │   │ + update(patient_id, vitals)   │
│ + predict_proba(X)      │   │ + predict_early_warning(       │
│ + predict(X, thr=0.4)   │   │     pid, vitals, ml_score)     │
│ + cross_validate(X, y)  │   │     -> dict                    │
│ + save(path) / load()   │   │ - _trend_score(pid) -> float   │
└─────────────────────────┘   │ - _rate_of_change_score(pid)   │
         │                    │ - _threshold_score(vitals)     │
         │                    │ - _get_contributing_factors()  │
         ▼                    └────────────────────────────────┘
┌─────────────────────────┐
│   SepsisExplainer       │
├─────────────────────────┤
│ - model: XGBModel       │
│ - _explainer: TreeExplainer│
├─────────────────────────┤
│ + explain(X_instance,   │
│     feature_names)      │
│     -> list[dict]       │
└─────────────────────────┘
```

### 1.6.3 Pydantic Schemas

```
┌───────────────────────┐     ┌──────────────────────────────┐
│    VitalRequest       │     │     PredictionResponse       │
├───────────────────────┤     ├──────────────────────────────┤
│ + patient_id: str     │     │ + patient_id: str            │
│ + timestamp: datetime │     │ + timestamp: datetime        │
│ + heart_rate: float   │     │ + risk_score: float          │
│   (ge=20, le=250)     │     │ + risk_level: str            │
│ + systolic_bp: float  │     │ + alert_triggered: bool      │
│ + diastolic_bp: float │     │ + top_features: list[Feature]│
│ + temperature: float  │     │ + sofa_score: int            │
│ + spo2: float         │     │ + news2_score: int           │
│ + respiratory_rate:   │     │ + inference_time_ms: float   │
│     float             │     │ + early_warning: EarlyWarn   │
│ + lactate: float?     │     └──────────────────────────────┘
│ + wbc: float?         │
│ + creatinine: float?  │     ┌──────────────────────────────┐
│ + bilirubin: float?   │     │    EarlyWarningResult        │
│ + platelet: float?    │     ├──────────────────────────────┤
└───────────────────────┘     │ + probability: float (0..1)  │
                              │ + level: str (LOW/MED/HIGH)  │
┌───────────────────────┐     │ + time_window_minutes: 30    │
│   FeatureExplanation  │     │ + trend_score: float         │
├───────────────────────┤     │ + rate_of_change_score: float│
│ + feature: str        │     │ + threshold_score: float     │
│ + shap_value: float   │     │ + contributing_factors: list │
└───────────────────────┘     └──────────────────────────────┘
```

### 1.6.4 Django Models (Unmanaged)

```
┌─────────────────────────────┐   ┌──────────────────────────────┐
│  Prediction (Django Model)  │   │  Alert (Django Model)        │
├─────────────────────────────┤   ├──────────────────────────────┤
│  Meta: managed=False        │   │  Meta: managed=False         │
│  db_table = "predictions"   │   │  db_table = "alerts"         │
│                             │   │                              │
│  (16 fields tương tự        │   │  (10 fields tương tự         │
│   PredictionORM)            │   │   AlertORM)                  │
│                             │   │                              │
└─────────────────────────────┘   └──────────────────────────────┘

┌─────────────────────────────┐
│  Patient (Django Model)     │
├─────────────────────────────┤
│  Meta: managed=False        │
│  db_table = "patients"      │
│                             │
│ - patient_id: str (PK)      │
│ - name: str                 │
│ - age: int?                 │
│ - gender: str?              │
│ - ward: str?                │
│ - created_at: datetime?     │
└─────────────────────────────┘
```

---

## 1.7 Biểu đồ luồng dữ liệu (Data Flow Diagram)

### Mức 0 — Context Diagram

```
                         ┌─────────────────────────────────────┐
                         │                                     │
  ┌────────────┐         │       HỆ THỐNG CẢNH BÁO SỚM        │
  │ Simulator  │◄────────┤          ICU SEPSIS                 │
  │ (thiết bị  │  response│        (HỆ THỐNG)                  │
  │  ICU)      │────────►│                                     │
  └────────────┘  vitals │  ┌─────────────────────────────┐    │
                         │  │ 1.0 Xử lý & Dự đoán        │    │
  ┌────────────┐         │  │ 2.0 Cảnh báo & Dashboard   │    │
  │ Y tá /     │◄────────┤  │ 3.0 Giám sát & Retrain     │    │
  │ Bác sĩ     │  alert  │  └─────────────────────────────┘    │
  │ (Nhân viên │────────►│                                     │
  │  y tế)     │ acknowledge│                                   │
  └────────────┘         └─────────────────────────────────────┘
                              │
                              ▼
                         ┌────────────┐
                         │  Admin    │
                         │ (Kỹ sư)  │
                         └────────────┘
```

### Mức 1 — DFD chi tiết

```
                          ┌──────────────────────────────────────────────┐
                          │               DỮ LIỆU NGOẠI                │
                          │                                              │
  ┌────────────┐         │  ┌─────────┐  ┌──────────┐  ┌────────────┐  │
  │ Simulator  │         │  │patients │  │admissions │  │vital_records│  │
  │ (thiết bị) │────────►│  │  (D1)   │  │  (D2)    │  │   (D3)     │  │
  └────────────┘ vitals  │  └─────────┘  └──────────┘  └────────────┘  │
                          └──────────────────────────────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │      1.0             │
                    │  Tiếp nhận &         │
                    │  Kiểm tra vitals     │
                    │  (POST /vitals)      │
                    │  Pydantic Validation │
                    └──────────┬───────────┘
                               │ vitals đã validate
                               ▼
                    ┌──────────────────────┐
                    │      1.1             │
                    │  Clinical Scores     │
                    │  SOFA + NEWS2        │
                    │  (clinical_scores.py) │
                    └──────────┬───────────┘
                               │ scores
                               ▼
                    ┌──────────────────────┐
                    │      1.2             │
                    │  Preprocess Pipeline │
                    │  Imputer + Scaler    │
                    │  (ICUPreprocessor)   │
                    └──────────┬───────────┘
                               │ X_scaled
                               ▼
                    ┌──────────────────────┐
                    │      1.3             │
                    │  XGBoost Predict     │
                    │  predict_proba →     │
                    │  risk_score (0..1)   │
                    │  (SepsisXGBModel)    │
                    └──────────┬───────────┘
                               │ risk_score
                               ▼
                    ┌──────────────────────┐
                    │      1.4             │
                    │  SHAP Explain        │
                    │  TreeExplainer       │
                    │  → top-5 features    │
                    │  (SepsisExplainer)   │
                    └──────────┬───────────┘
                               │ risk + shap
                               ▼
                    ┌──────────────────────┐
                    │      1.5             │
                    │  EarlyWarning        │
                    │  Predictor           │
                    │  (trend+rate+thresh) │
                    │  (EarlyWarningPred)  │
                    └──────────┬───────────┘
                               │ risk + ew
                               ▼
                    ┌──────────────────────┐
                    │      1.6             │
                    │  Lưu PostgreSQL      │
                    │  predictions table   │
                    │  (21 cột)            │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  predictions (D4)    │
                    │  PostgreSQL          │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Kiểm tra ngưỡng     │
                    │  risk_score ≥ 0.7 ?  │
                    └──────────┬───────────┘
                         ┌─────┴─────┐
                      ≥ 0.7       < 0.7
                         │            │
                         ▼            ▼
                    ┌──────────┐  Log only
                    │  2.0     │  (Dashboard
                    │  Alert   │   WARNING
                    │  Service │   nếu ≥0.3)
                    │  :8002   │
                    └────┬─────┘
                         │ alert
                         ▼
                    ┌──────────┐        ┌──────────────────┐
                    │  alerts  │────────│  WebSocket Push   │
                    │  (D5)    │        │ → Django :8000   │
                    │ Postgres │        │ AlertConsumer    │
                    └──────────┘        └────────┬─────────┘
                                                 │
                                                 ▼
                                          ┌──────────────────┐
                                          │  Dashboard       │
                                          │  patient_list    │
                                          │  patient_detail  │
                                          │  alerts_page     │
                                          │  (Django Views)  │
                                          └──────────────────┘
                                                 │
                                    ┌────────────┴────────────┐
                                    │                         │
                                    ▼                         ▼
                             ┌──────────────┐         ┌──────────────┐
                             │  Y tá /      │         │  Acknowledge │
                             │  Bác sĩ     │         │  PATCH /     │
                             │  xem alert   │         │  alerts/{id} │
                             └──────────────┘         └──────────────┘
```

### Mức 2 — DFD Giám sát & Retrain

```
                    ┌───────────────────────────────┐
                    │  reference_data.parquet (D6)  │
                    │  (data/processed/)            │
                    └──────────────┬────────────────┘
                                   │
                                   ▼
                    ┌───────────────────────────────┐
                    │  3.0 Drift Detector           │
                    │  Evidently AI DataDriftPreset │
                    │  ref vs current 24h (D4)     │
                    └──────────────┬────────────────┘
                                   │ drift_score
                                   ▼
                    ┌───────────────────────────────┐
                    │  drift_score > 0.7 ?          │
                    └──────────────┬────────────────┘
                             ┌─────┴─────┐
                          Yes            No
                             │             │
                             ▼             ▼
                    ┌──────────────┐  Keep current
                    │  3.1 Prefect │  model
                    │  retrain_flow│
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  train.py    │
                    │  (subprocess)│
                    └──────┬───────┘
                           │ new model
                           ▼
                    ┌───────────────────────────────┐
                    │  3.2 compare_and_promote()   │
                    │  new_auroc > prod + 0.01 ?  │
                    └──────────────┬────────────────┘
                             ┌─────┴─────┐
                           Yes           No
                             │            │
                             ▼            ▼
                    ┌──────────────┐  Keep
                    │  Promote to  │  current
                    │  Production  │  model
                    └──────────────┘
```

---

## 1.8 Biểu đồ mối quan hệ dữ liệu (ERD)

### Tổng quan

Hệ thống sử dụng **5 bảng PostgreSQL**, trong đó bảng `predictions` là bảng chính lưu toàn bộ kết quả dự đoán (26 cột).

```
┌──────────────────┐       ┌──────────────────────┐       ┌──────────────────────────────┐
│    patients      │       │     admissions        │       │      vital_records           │
├──────────────────┤       ├──────────────────────┤       ├──────────────────────────────┤
│PK patient_id (PK)│1──────│PK admission_id (UUID) │1─────►│PK record_id (UUID)           │
│   name           │       │FK patient_id          │       │FK patient_id                 │
│   age            │       │   admitted_at         │       │   timestamp                  │
│   gender         │       │   discharged_at       │       │   heart_rate                 │
│   ward           │       │   bed_number          │       │   systolic_bp                │
│   created_at     │       │   status              │       │   diastolic_bp               │
└──────────────────┘       └──────────────────────┘       │   temperature                │
                                                          │   spo2                       │
                                                          │   respiratory_rate           │
                                                          │   lactate                    │
                                                          │   wbc                        │
                                                          │   creatinine                 │
                                                          │   bilirubin                  │
                                                          │   platelet                   │
                                                          └──────────────┬───────────────┘
                                                                         │ 1
                                                                         │
                                    ┌────────────────────────────────────┼───────────┐
                                    │                                    │           │
                                    ▼                                    ▼           │
                          ┌──────────────────┐                  ┌──────────────────┐ │
                          │  predictions     │                  │prediction_results│ │
                          │  (BẢNG CHÍNH)    │                  │  (DEPRECATED)   │ │
                          ├──────────────────┤                  ├──────────────────┤ │
                          │PK id (SERIAL)    │                  │PK result_id (UUID)│ │
                          │FK patient_id     │◄─────────────────│FK patient_id     │ │
                          │   timestamp      │                  │   timestamp      │ │
                          │   risk_score     │                  │   risk_score     │ │
                          │   risk_level     │                  │   risk_level     │ │
                          │   alert_triggered│                  │   sofa_score     │ │
                          │   sofa_score     │                  │   news2_score    │ │
                          │   news2_score    │                  │   inference_ms   │ │
                          │   inference_time │                  │   created_at     │ │
                          │------------------│                  └──────────────────┘ │
                          │   (raw vitals)   │                                      │
                          │   heart_rate     │                                      │
                          │   systolic_bp    │                                      │
                          │   diastolic_bp   │                                      │
                          │   temperature    │                                      │
                          │   spo2           │                                      │
                          │   respiratory_rate│                                     │
                          │   lactate        │                                      │
                          │   wbc            │                                      │
                          │   creatinine     │                                      │
                          │   bilirubin      │                                      │
                          │   platelet       │                                      │
                          │------------------│                                      │
                          │   (early warning)│                                      │
                          │   early_warning_ │                                      │
                          │    probability   │                                      │
                          │   early_warning_ │                                      │
                          │    level         │                                      │
                          │   trend_score    │                                      │
                          │   rate_of_change │                                      │
                          │   threshold_score│                                      │
                          │   created_at     │                                      │
                          └──────────────────┘                                      │
                                    │                                               │
                                    │ 1 (có thể có 0..n)                            │
                                    ▼                                               │
                          ┌──────────────────┐                                      │
                          │   alerts         │                                      │
                          ├──────────────────┤                                      │
                          │PK alert_id (UUID)│                                      │
                          │FK patient_id     │◄─────────────────────────────────────┘
                          │   risk_score     │
                          │   risk_level     │
                          │   alert_type     │
                          │   top_features   │  -- JSONB (SHAP features)
                          │   sofa_score     │
                          │   news2_score    │
                          │   created_at     │
                          │   acknowledged   │  -- BOOLEAN DEFAULT FALSE
                          │   ack_by         │  -- VARCHAR(128)
                          │   ack_at         │  -- TIMESTAMPTZ
                          └──────────────────┘
```

### Mối quan hệ chính

| Quan hệ | Kiểu | Giải thích |
| --- | --- | --- |
| patients → admissions | 1:N | Một bệnh nhân có nhiều lần nhập viện |
| patients → vital_records | 1:N | Một bệnh nhân có nhiều bản ghi vitals |
| patients → predictions | 1:N | Một bệnh nhân có nhiều kết quả dự đoán |
| patients → alerts | 1:N | Một bệnh nhân có thể có nhiều cảnh báo |

### Chỉ mục (Indexes)

| Bảng | Index | Cột | Loại |
| --- | --- | --- | --- |
| `vital_records` | `idx_vital_patient_time` | `(patient_id, timestamp DESC)` | B-tree |
| `predictions` | `idx_predictions_patient_time` | `(patient_id, timestamp DESC)` | B-tree |
| `alerts` | `idx_alerts_patient` | `(patient_id, created_at DESC)` | B-tree |
| `alerts` | `idx_alerts_unacked` | `(acknowledged) WHERE acknowledged = FALSE` | Partial |

---

## 1.9 Thiết kế giao diện

Giao diện được xây dựng lại theo kiến trúc **React + TypeScript + Tailwind CSS SPA** (phục vụ qua Nginx reverse proxy), hỗ trợ chuyển đổi **Dark mode ICU / Light clinical**, duy trì 1 kết nối WebSocket toàn cục kèm toast & âm thanh cảnh báo:

### Giao diện 1 — Màn hình theo dõi danh sách bệnh nhân ICU (`/`)

![Danh sách bệnh nhân ICU](docs/report/DanhSachBenhNhan.png)

### Giao diện 2 — Chi tiết bệnh nhân real-time (`/patients/:patientId`)

![Chi tiết bệnh nhân](docs/report/ChiTietBenhNhan.png)

### Giao diện 3 — Trung tâm quản lý cảnh báo (`/alerts`)

![Quản lý cảnh báo](docs/report/QuanLyCanhBao.png)

### Giao diện 4 — Tổng quan hệ thống MLOps (`/system`)

![Tổng quan hệ thống MLOps](docs/report/TongQuanHeThong.png)

---

## 1.10 Thiết kế giải thuật

### 1.10.1 Tổng quan

Hệ thống kết hợp **3 thành phần cốt lõi**: (1) **Clinical Scores & Tiền xử lý** — tính điểm lâm sàng SOFA/NEWS2/qSOFA và chuẩn hóa 11 chỉ số raw (6 vitals + 5 labs), (2) **XGBoost T+6h** — dự đoán nguy cơ sepsis trong 6 giờ tới, (3) **EarlyWarningPredictor** — kết hợp 60% xác suất ML T+6h với 40% rule-based 30 phút (ngưỡng, xu hướng, tốc độ biến đổi). Inference pipeline được tổ chức trong `SepsisPredictor.predict()` tại `services/ml_service/predictor.py`.

### 1.10.2 Giải thuật 1: Clinical Scores (SOFA, NEWS2, qSOFA)

**File:** `feature_engineering/clinical_scores.py`

```
Algorithm: calculate_sofa(pao2_fio2, platelet, bilirubin, map, creatinine)
Input:     pao2_fio2 (mmHg), platelet (K/μL), bilirubin (mg/dL),
           map (mmHg), creatinine (mg/dL)
Output:    SOFA score ∈ [0, 20]

if pao2_fio2 < 100:         resp = 4
elif pao2_fio2 < 200:       resp = 3
elif pao2_fio2 < 300:       resp = 2
elif pao2_fio2 < 400:       resp = 1
else:                       resp = 0

if platelet < 20:            coag = 4
elif platelet < 50:          coag = 3
elif platelet < 100:         coag = 2
elif platelet < 150:         coag = 1
else:                        coag = 0

if bilirubin ≥ 12.0:         liver = 4
elif bilirubin ≥ 6.0:        liver = 3
elif bilirubin ≥ 2.0:        liver = 2
elif bilirubin ≥ 1.2:        liver = 1
else:                        liver = 0

if map < 70:                 cardio = 1    # hoặc có dùng vasopressor
else:                        cardio = 0

if creatinine ≥ 5.0:         renal = 4
elif creatinine ≥ 3.5:       renal = 3
elif creatinine ≥ 2.0:       renal = 2
elif creatinine ≥ 1.2:       renal = 1
else:                        renal = 0

return resp + coag + liver + cardio + renal    # [0, 20]
```

```
Algorithm: calculate_news2(rr, spo2, temperature, systolic_bp, heart_rate)
Input:     rr (/min), spo2 (%), temp (°C), systolic_bp (mmHg), hr (/min)
Output:    NEWS2 score ∈ [0, 20]

RR score:    ≤8→3, 9–11→1, 12–20→0, 21–24→2, ≥25→3
SpO2 score:  ≤91→3, 92–93→2, 94–95→1, ≥96→0
Temp score:  ≤35.0→3, 35.1–36.0→1, 36.1–38.0→0, 38.1–39.0→1, ≥39.1→2
SBP score:   ≤90→3, 91–100→2, 101–110→1, 111–219→0, ≥220→3
HR score:    ≤40→3, 41–50→1, 51–90→0, 91–110→1, 111–130→2, ≥131→3
Consciousness: alert→0, new confusion→3

Return rr_score + spo2_score + temp_score + sbp_score + hr_score + consciousness
```

```
Algorithm: calculate_qsofa(rr, systolic_bp, gcs)
Input:     rr (/min), systolic_bp (mmHg), gcs (3–15)
Output:    qSOFA ∈ [0, 3]

score = 0
if rr ≥ 22:          score += 1
if systolic_bp ≤ 100: score += 1
if gcs < 15:         score += 1
return score
```

### 1.10.3 Giải thuật 2: Gán nhãn T+6h & Chia tập theo Bệnh nhân

**File:** `data_pipeline/labeling.py`

```
Algorithm: create_t6h_labels(df, horizon_hours=6)
Input:     df với patient_id, timestamp, sepsis_onset_hour
Output:    df + cột nhãn nhị phân sepsis_in_next_6h ∈ {0, 1}

1. Sắp xếp dữ liệu theo (patient_id, timestamp) tăng dần
2. Với mỗi bệnh nhân:
   - Nếu không có sepsis (sepsis_onset_hour là NaN) → toàn bộ nhãn = 0
   - Tính số giờ đã trôi qua t từ mốc đầu tiên của bệnh nhân
   - Gán sepsis_in_next_6h = 1 nếu t < onset_hour và t + horizon_hours >= onset_hour
   - Gán 0 cho giai đoạn quá sớm và giai đoạn đã qua onset (tránh data leakage)

Algorithm: split_by_patient(df, test_ratio=0.2, val_ratio=0.2)
- Chia tách train/val/test theo patient_id (mỗi bệnh nhân chỉ thuộc đúng 1 tập)
- Cân bằng tỷ lệ bệnh nhân sepsis / non-sepsis giữa 3 tập
```

### 1.10.4 Giải thuật 3: SepsisXGBModel (XGBoost Training)

**File:** `ml/models/xgboost_model.py`

```
Algorithm: SepsisXGBModel.fit(X_train, y_train, X_val, y_val)
Input:     X_train (n_samples × 11 features raw, sau pipeline),
           y_train (0/1 labels T+6h)
Output:    Trained XGBClassifier

Model architecture:
  params = {
      "n_estimators":         150,
      "max_depth":            4,
      "learning_rate":        0.05,
      "subsample":            0.65,
      "colsample_bytree":     0.65,
      "min_child_weight":     20,
      "gamma":                2,
      "reg_alpha":            1,
      "reg_lambda":           3,
      "max_delta_step":       1,
      "scale_pos_weight":     sum(y == 0) / sum(y == 1),  # auto
      "eval_metric":          ["auc", "logloss"],
      "random_state":         42
  }

Training process:
  1. Khởi tạo XGBClassifier với params
  2. fit(X_train, y_train,
         eval_set=[(X_val, y_val)],
         early_stopping_rounds=30,
         verbose=False)
  3. Chọn best_iteration theo val AUC
  4. Feature importance: gain-based

Threshold tối ưu (trên val set):
  Mặc định: 0.4 (từ bài toán imbalance, ưu tiên Sensitivity)
  val_pred = model.predict_proba(X_val)[:, 1]
  Tìm threshold ∈ [0.2, 0.6] tối đa hoá F1-score
  → threshold ≈ 0.35–0.45 thường đạt Sensitivity > 75%
```

```
Algorithm: cross_validate(X, y, n_splits=5)
Input:     X, y (full training data), n_splits=5
Output:    CV diagnostics dict {mean_auroc, std_auroc, fold_scores}

splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y)):
    X_fold_train, X_fold_val = X[train_idx], X[val_idx]
    y_fold_train, y_fold_val = y[train_idx], y[val_idx]

    model = SepsisXGBModel(params)
    model.fit(X_fold_train, y_fold_train, X_fold_val, y_fold_val)
    preds = model.predict_proba(X_fold_val)

    fold_aurocs[fold] = roc_auc_score(y_fold_val, preds)

# Auto-regularize nếu std_auroc > 0.08
if std_auroc > 0.08:
    params["max_depth"] = 3
    params["reg_lambda"] = 5
    # Re-run CV với params đã tighten

return {"mean_auroc": mean(fold_aurocs),
        "std_auroc": std(fold_aurocs),
        "fold_scores": fold_aurocs}
```

### 1.10.5 Giải thuật 4: EarlyWarningPredictor (Rule-based)

**File:** `ml/early_warning.py`

```
Algorithm: EarlyWarningPredictor.predict_early_warning(pid, vitals, ml_score)
Input:     pid (str), vitals (dict {hr, bp, spo2, ...}), ml_score (float)
           history[pid] = deque[dict] maxlen=6 (30 phút)
Output:    {probability, level, trend_score, rate_of_change_score,
             threshold_score, contributing_factors}

1. Update history:
   history[pid].append(vitals)  # lưu 6 bản ghi gần nhất (~30 phút)

2. trend_score (weight=30%):
   if len(history) >= 2:
       hr_trend = (hr_last - hr_first) / hr_first * 100  # % thay đổi
       # Phân loại trend:
       if hr_trend > 15:   trend_score = 1.0    # tăng nhanh
       elif hr_trend > 8:  trend_score = 0.7
       elif hr_trend > 3:  trend_score = 0.4
       else:               trend_score = 0.0
   else: trend_score = 0.0

3. rate_of_change_score (weight=20%):
   # Đạo hàm bậc 1 của các chỉ số chính
   delta_hr   = hr_last - hr_prev
   delta_spo2 = spo2_prev - spo2_last  # giảm SpO2 = nguy cơ
   delta_bp   = bp_prev - bp_last      # tụt huyết áp = nguy cơ
   rate_of_change_score = min(1.0, (abs(delta_hr)*0.02
                                    + abs(delta_spo2)*0.05
                                    + abs(delta_bp)*0.03))

4. threshold_score (weight=50%):
   # Kiểm tra mức độ gần ngưỡng nguy hiểm lâm sàng
   dangers = 0.0
   if hr_last > 120 or hr_last < 40:    dangers += 0.3
   if spo2_last < 90:                   dangers += 0.3
   if temp_last > 39 or temp_last < 35: dangers += 0.2
   if bp_last < 90:                     dangers += 0.2
   threshold_score = min(1.0, dangers)

5. Tính điểm tổng hợp:
   probability = (trend_score * 0.30 +
                  rate_of_change_score * 0.20 +
                  threshold_score * 0.50)
   # Kết hợp với ML score T+6h
   final_probability = max(probability, ml_score)

6. Phân loại level:
   if final_probability ≥ 0.7:  level = "HIGH"
   elif final_probability ≥ 0.4: level = "MEDIUM"
   else:                         level = "LOW"

7. Xác định contributing_factors (các yếu tố nguy cơ cụ thể):
   factors = []
   if hr_last > 110:
       factors.append(f"Nhịp tim cao ({hr_last:.0f} bpm)")
   if spo2_last < 93:
       factors.append(f"SpO2 thấp ({spo2_last:.1f}%)")
   if bp_last < 90:
       factors.append(f"Huyết áp thấp ({bp_last:.0f} mmHg)")
   if lactate is not None and lactate > 2.0:
       factors.append(f"Lactate cao ({lactate:.1f} mmol/L)")
   if hr_trend > 10:
       factors.append(f"Nhịp tim tăng nhanh (+{hr_trend:.0f}% trong 30ph)")

return {probability: final_probability,
        level: level,
        trend_score, rate_of_change_score, threshold_score,
        contributing_factors: factors}
```

### 1.10.6 Giải thuật 5: SHAP Explainability

**File:** `ml/explain.py`

```
Algorithm: SepsisExplainer.explain(X_instance, feature_names)
Input:     X_instance (np.array, shape=(1, n_features)),
           feature_names (list[str])
Output:    list[{feature: str, shap_value: float}]  (top-5)

1. Khởi tạo SHAP TreeExplainer(model)
   - Sử dụng model đã train (xgboost Booster)
   - TreeExplainer tận dụng cấu trúc cây để tính nhanh

2. Tính SHAP values:
   explainer = shap.TreeExplainer(model.booster)
   shap_values = explainer.shap_values(X_instance)
   # shap_values: array shape (1, n_features)

3. Sắp xếp và lọc top-5:
   feature_shap = list(zip(feature_names, shap_values[0]))
   top_features = sorted(feature_shap,
                         key=lambda x: abs(x[1]),
                         reverse=True)[:5]

4. Định dạng kết quả:
   return [{"feature": name, "shap_value": round(val, 4)}
           for name, val in top_features]

# Lưu ý: SHAP chiếm ~50% thời gian inference (50ms / 95ms total)
# Có thể cache kết quả nếu X_instance không đổi (shap_cache)
```

### 1.10.7 Giải thuật 6: Feature Pipeline dùng chung (Training & Serving)

**File:** `feature_engineering/physionet_features.py` và `services/ml_service/predictor.py`

```
Algorithm: build_physionet_features(df)
Input:     df (19 cột raw: 7 vitals + 10 labs + Age/Gender)
Output:    X (45 đặc trưng causal, giữ NaN gốc cho XGBoost)

Pipeline steps:
  1. forward_fill(limit=2)   # điền thiếu trong 10 phút
  2. KNNImputer(n_neighbors=3, weights="distance")
     # điền labs thiếu dựa trên patients tương tự
  3. IQR clipping → median   # loại outlier
  4. SimpleImputer(strategy="median")
     # điền missing còn sót
  5. StandardScaler()
     # chuẩn hoá: X' = (X - μ) / σ

# Fallback (SepsisPredictor):
# Nếu pipeline chưa được fit (lần đầu chạy),
# fit-on-fly với dữ liệu hiện tại và lưu cache
```

---

## 1.11 Thiết kế Test

### 1.11.1 Tổng quan

Dự án sử dụng **pytest** làm framework kiểm thử chính với **6 file test**, **77 test cases** (65 unit tests + 12 integration tests), kết hợp build kiểm tra TypeScript/Vite cho Frontend SPA trong CI. Cấu hình được định nghĩa trong `pytest.ini`:

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = -v --tb=short
```

### 1.11.2 Chiến lược kiểm thử

| Loại test | Công cụ | File | Số lượng | Phạm vi |
| --- | --- | --- | --- | --- |
| **Unit test** | pytest | `tests/unit/` | 57 tests | Clinical scores, T+6h labeling, XGBoost model, FastAPI ML endpoints |
| **Integration test** | pytest | `tests/integration/` | 12 tests | Pipeline end-to-end: generator → clinical scores → early warning → T+6h split |
| **Frontend build check** | TypeScript + Vite | `frontend/` | CI job | `tsc -b && vite build` kiểm tra strict types & bundle |
| **Docker Smoke test** | Docker Compose | `scripts/check_health.sh` | 5 services | Kiểm tra health ML, Alert, Django API, Frontend SPA, MLflow |

### 1.11.3 Unit Test — `tests/unit/`

**File:** `tests/unit/test_features.py` — Kiểm thử Clinical Scores (15 tests)

```
TestSOFA (6 tests):   normal (0), critical (≥16), returns int, partial missing, boundary SpO2, moderate (10)
TestNEWS2 (6 tests):  normal (0), high risk (≥12), returns int, partial missing, low HR, very low BP
TestQSOFA (3 tests):  zero normal, max 2 (no GCS), returns int
```

**File:** `tests/unit/test_labeling.py` — Kiểm thử Label T+6h

```
Fixtures: sample_data (1 patient × 20 rows, onset=10)

test_t6h_label_non_sepsis()
  Input: patient không sepsis → tất cả labels = 0

test_t6h_label_sepsis_positive()
  Input: sepsis onset=10 → rows trong (onset-6, onset] label=1

test_t6h_label_window_correct()
  Row ở t=onset-6 → label=1 ; Row ở t=onset-6.1 → label=0

test_no_future_leakage()
  3 rows đầu → không có label dương giả

test_split_by_patient_no_overlap()
  3 patients → train/val/test không trùng patient_id
  Tỉ lệ sepsis giữa các sets tương đương
```

**File:** `tests/unit/test_model.py` — Kiểm thử SepsisXGBModel

```
Fixtures: trained_model (fit 50 rows), untrained_model (chưa fit)

test_predict_proba_shape()     → output (3, 2)
test_predict_proba_range()     → all ∈ [0, 1]
test_predict_proba_sums_to_one() → sum ≈ 1.0
test_binary_predict()          → output ∈ {0, 1}
test_inference_under_200ms()   → 100 predictions < 200ms
test_save_and_load()           → save/load → predict giống nhau
test_untrained_raises_error()  → XGBoostError khi predict chưa fit
```

**File:** `tests/unit/test_api.py` — Kiểm thử FastAPI Endpoints (18 tests)

```
Session fixture: app (import 1 lần tránh Prometheus Registry error)
Fixtures: client, client_critical (vitals risk ≥ 0.7)

GET /health:
  test_health_returns_200()
  test_health_has_status_field()     → "status": "ok"
  test_health_has_model_version()
  test_health_has_uptime()

POST /vitals — valid:
  test_valid_payload_returns_200()
  test_response_has_risk_score()
  test_risk_score_in_range()         → [0, 1]
  test_risk_level_valid_values()     → LOW/WARNING/CRITICAL
  test_response_has_sofa_news2()
  test_critical_risk_triggers_alert() → alert_triggered = true
  test_low_risk_no_alert()           → alert_triggered = false

POST /vitals — validation errors:
  test_missing_required_field_returns_422()
  test_heart_rate_out_of_range_returns_422()    → HR=300
  test_spo2_below_minimum_returns_422()         → SpO2=20
  test_temperature_out_of_range_returns_422()   → Temp=50
```

### 1.11.4 Integration Test — `tests/integration/`

**File:** `tests/integration/test_pipeline.py` — Kiểm thử end-to-end pipeline (12 tests)

```
TestClinicalAndEarlyWarningPipeline (2 tests):
  test_clinical_scores_computed_for_all_rows()    # SOFA, NEWS2, qSOFA hợp lệ trên toàn bộ dữ liệu sinh
  test_early_warning_predictor_returns_valid_output() # probability ∈ [0,1], level, horizon 360p, factors

TestGeneratorDataframe (4 tests):
  test_generates_expected_row_count(), test_all_required_columns_present(),
  test_sepsis_label_binary(), test_vitals_in_physiological_range()

TestT6HLabelingIntegration (6 tests):
  test_label_col_exists(), test_has_positive_labels(),
  test_no_leakage_train_val(), test_no_leakage_train_test(),
  test_all_rows_covered(), test_label_binary_values()
```

### 1.11.5 Cách chạy test

```bash
# Toàn bộ test suite (trong Docker)
docker compose exec -T ml_service pytest tests/ -v

# Chỉ unit test
docker compose exec -T ml_service pytest tests/unit/ -v

# Chỉ integration test
docker compose exec -T ml_service pytest tests/integration/ -v

# Kiểm tra build Frontend SPA (TypeScript + Vite)
cd frontend && npm ci && npm run build
```

### 1.11.6 CI/CD Test Pipeline (GitHub Actions)

Xem chi tiết tại `.github/workflows/ci.yml`:
1. **`test`**: chạy `pytest tests/unit/` (kèm coverage) và `pytest tests/integration/` với PostgreSQL service.
2. **`frontend-build`**: cài đặt Node.js 22, chạy `npm ci && npm run build` kiểm tra strict TypeScript và bundle Vite.
3. **`build`**: build toàn bộ 8 Docker images (`docker compose build`) và chạy smoke test với `scripts/check_health.sh`.

---

# CHƯƠNG 2 — HIỆN THỰC

## 2.1 Công nghệ sử dụng

### 2.1.1 Frontend SPA & Web API Backend

| Công nghệ | Vai trò | File liên quan |
| --- | --- | --- |
| **React 18 + TypeScript** | Single Page Application (SPA) giám sát ICU real-time | `frontend/src/App.tsx`, `frontend/src/pages/*` |
| **Vite 6 + Tailwind CSS 3.4** | Build nhanh, hệ thống giao diện Dark ICU / Light clinical | `frontend/vite.config.ts`, `frontend/src/context/ThemeContext.tsx` |
| **Recharts + Lucide React** | Biểu đồ Risk Score, Sinh hiệu, Top-5 SHAP 2 chiều & icons | `frontend/src/pages/PatientDetailPage.tsx` |
| **Nginx 1.27 (Reverse Proxy)** | Phục vụ SPA (:8000), proxy `/api/` → Django và `/ws/` → Alert Service | `frontend/Dockerfile`, `frontend/nginx.conf` |
| **Django 5.0 + Daphne 4.1** | REST API Backend & ORM truy vấn PostgreSQL (:8003, nội bộ :8000) | `web/dashboard/api_views.py`, `web/dashboard/urls.py` |

### 2.1.2 Dữ liệu

| Công nghệ | Vai trò | File liên quan |
| --- | --- | --- |
| **PostgreSQL 15** | Lưu trữ production: `patients`, `predictions`, `alerts`, `vital_records`, `admissions` | `docs/database_schema.sql` |
| **PyArrow / Parquet** | Đọc/ghi tập dữ liệu chuẩn cho Evidently drift detection | `data/processed/features_train.parquet` |
| **Pandas 2.2** | Xử lý DataFrame, gán nhãn T+6h và chia tập theo bệnh nhân | `data_pipeline/labeling.py`, `ml/train.py` |
| **NumPy 1.26** | Tính toán số học, random generation, xử lý mảng | `data_pipeline/data_generator.py` |
| **SQLAlchemy 2.0** | ORM cho FastAPI services (`PredictionORM`, `AlertORM`) | `services/ml_service/main.py`, `services/alert_service/main.py` |

### 2.1.3 Học máy & MLOps

| Công nghệ | Vai trò | File liên quan |
| --- | --- | --- |
| **XGBoost / LightGBM / CatBoost** | Benchmark 4 mô hình (XGBoost v2, LightGBM, CatBoost, Weighted Ensemble) với Utility sample weighting | `ml/models/*` |
| **Scikit-learn 1.4** | Metrics (`AUROC`, `AUPRC`, `F1`), `StratifiedKFold` | `ml/evaluate.py`, `ml/train.py` |
| **SHAP 0.45** | `TreeExplainer` thống nhất cho XGB/LGBM/CatBoost & Weighted Ensemble (top-5 trong 105 đặc trưng) | `ml/explain.py` |
| **Joblib 1.3** | Lưu/tải model cục bộ trong kiểm thử | `ml/models/xgboost_model.py` |
| **MLflow 2.11** | Experiment tracking + Model Registry | `ml/mlflow_utils.py`, `docker-compose.yml` |

### 2.1.4 Framework & Services

| Công nghệ | Vai trò | Port |
| --- | --- | --- |
| **FastAPI 0.110** | ML Service (inference) + Alert Service (REST + WebSocket Hub) | 8001, 8002 |
| **Uvicorn 0.28** | ASGI server cho FastAPI | — |
| **Pydantic v2** | Validation schemas: `VitalRequest`, `PredictionResponse`, `EarlyWarningResult` | `services/ml_service/schemas.py` |
| **httpx 0.27** | Async/Sync HTTP client giao tiếp giữa ML, Alert và Django API | `services/ml_service/main.py`, `web/dashboard/api_views.py` |
| **Prefect 2.19** | Orchestration: `retrain_flow` (`check_drift` → `train` → `promote`) | `monitoring/retrain_flow.py` |
| **Evidently AI 0.4** | `DataDriftPreset` phát hiện data drift 24h | `monitoring/drift_detector.py` |

### 2.1.5 Container & CI/CD

| Công nghệ | Vai trò | File liên quan |
| --- | --- | --- |
| **Docker Compose** | 8 services: `postgres`, `mlflow`, `prometheus`, `grafana`, `ml_service`, `alert_service`, `web`, `frontend` | `docker-compose.yml` |
| **GitHub Actions** | CI/CD: pytest + Frontend build + Docker build & smoke test; scheduled retrain | `.github/workflows/ci.yml`, `.github/workflows/retrain.yml` |
| **Prometheus** | Thu thập metrics: `predictions_total`, `inference_seconds`, `active_alerts` | `monitoring/prometheus/prometheus.yml` |
| **Grafana** | Dashboard trực quan hoá metrics hệ thống | `monitoring/grafana/dashboards/icu_dashboard.json` |
| **pytest 8.1** | Test framework (69 tests, 5 files) | `pytest.ini` |

---

## 2.2 Kết quả đạt được

### 2.2.1 Chức năng nạp dữ liệu PhysioNet 2019 và Benchmark Đa Mô hình (XGBoost / LightGBM / CatBoost / Ensemble)

Hệ thống nạp toàn bộ **40,336 bệnh nhân ICU (1,552,210 giờ)** từ bộ dữ liệu chuẩn quốc tế **PhysioNet/Computing in Cardiology Challenge 2019** (`training_setA` + `training_setB`) thông qua `data_pipeline/physionet_loader.py`, phân chia chặt theo `patient_id` phân tầng theo `(hospital, has_sepsis)` thành **Train (28,236 BN) / Val (6,050 BN) / Test (6,050 BN)** và tách riêng **20 bệnh nhân hold-out thực tế** (`physionet_demo_cohort.csv`) cho mô phỏng realtime.

Module dùng chung `feature_engineering/physionet_features.py` (đảm bảo **zero training–serving skew**) tạo **105 đặc trưng lâm sàng nhân quả**:
- **7 chỉ số sinh tồn (Vitals)**: `heart_rate`, `spo2`, `temperature`, `systolic_bp`, `map`, `diastolic_bp`, `respiratory_rate` (forward-fill giới hạn 6h)
- **18 chỉ số xét nghiệm cân bằng giữa 2 bệnh viện (Labs)**: 10 core labs (`lactate`, `wbc`, `creatinine`, `bilirubin`, `platelet`, `bun`, `glucose`, `potassium`, `hgb`, `hct`) + 8 labs khí máu/điện giải/đông máu (`fio2`, `ph`, `paco2`, `calcium`, `magnesium`, `phosphate`, `ast`, `ptt`), forward-fill giới hạn 24h và giữ nguyên `NaN` gốc cho GBDT
- **5 thông số nhân khẩu & nhập viện**: `age`, `gender`, `hosp_adm_time`, `unit1`, `unit2` (loại bỏ `ICULOS`, `EtCO2`, `BaseExcess`, `HCO3`, `Chloride` để tránh shortcut bệnh viện/truncation)
- **75 đặc trưng dẫn xuất nhân quả**: 6 tỷ lệ lâm sàng (`shock_index`, `modified_shock_index`, `pulse_pressure`, `bun_creatinine_ratio`, `spo2_fio2_ratio`, `hr_temp_ratio`), điểm nặng & **ΔSOFA 24h** theo Sepsis-3 (`sofa_score`, `news2_score`, `qsofa_score`, `sofa_delta_6h`, `sofa_delta_24h`, `news2_delta_6h`), rolling đa khung **6h & 24h** + độ lệch so với nền cá nhân (`dev_baseline`) cho 6 vitals cốt lõi, 5 delta xét nghiệm (`creatinine/wbc/platelet/bun_delta_24h`, `lactate_delta_12h`), và 10 tín hiệu MNAR (`hours_since_last_<lab>`, `vital_obs_count_6h`, `lab_obs_count_24h`).

Áp dụng **Utility-aligned sample weighting** (nhấn mạnh cửa sổ cảnh báo sớm `[-6h, 0h]` với trọng số `10.0`, giảm phạt vùng tiền khởi phát `[-12h, -7h]` xuống `0.2`, hạ trọng số giai đoạn muộn `> +3h` xuống `0.5`) kết hợp **làm mượt xác suất EMA nhân quả**, kết quả benchmark trên cùng tập hold-out Test (**6,050 bệnh nhân, 233,774 giờ**) và kiểm định chéo **Cross-Hospital (`setA → setB`)** trên MLflow (`CNM-Sepsis-PhysioNet2019`):

| Mô hình | Features | Test Utility | Test AUPRC | Test AUROC | Cross-Hosp A→B Utility (AUROC) | Thr / EMA α | Trạng thái |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost v1 (Baseline v9) | 45 | 0.2783 | 0.0714 | 0.7708 | 0.1797 (0.7547) | 0.55 / 1.00 | Bản cũ |
| **XGBoost v2** | 105 | 0.3767 | **0.0994** | 0.8223 | 0.2490 (0.7811) | 0.18 / 0.70 | Benchmark |
| **LightGBM** | 105 | **0.3771** | 0.0989 | 0.8209 | 0.2315 (0.7782) | 0.17 / 0.50 | **Production v10** |
| **CatBoost** | 105 | 0.3717 | 0.0961 | 0.8218 | 0.2641 (0.7863) | 0.19 / 0.50 | Benchmark |
| **Weighted Ensemble (XGB+LGBM+Cat)** | 105 | 0.3754 | 0.0977 | **0.8225** | **0.2653 (0.7924)** | 0.18 / 0.35 | Benchmark |

- **Bước nhảy tổng thể so với bản v9**: Test Utility tăng **+0.0988 (+35.5%)**, Test AUPRC tăng **+39.2%**, Test AUROC tăng **+0.0517**, và Cross-Hospital A→B Utility tăng **+0.0856 (+47.6%)**.
- **LightGBM (Version 10)** đạt Test Utility cao nhất (`0.3771`) và được tự động đóng gói bằng **MLflow PyFunc** lên **Production stage** kèm giải thích **TreeSHAP** thời gian thực. **Weighted Ensemble** đạt đỉnh về Test AUROC (`0.8225`) và khả năng tổng quát hóa xuyên bệnh viện (`A→B Utility = 0.2653`, `AUROC = 0.7924`).

![MLflowExperimentList](docs/report/MLflowExperimentList.png)
![ModelRegistry](docs/report/ModelRegistry.png)
![TrainingMetrics](docs/report/TrainingMetrics.png)

### 2.2.2 Chức năng dự đoán real-time (FastAPI ML Service)

FastAPI ML Service tại `http://localhost:8001` nhận vitals qua `POST /vitals`, thực hiện pipeline 8 bước trong `SepsisPredictor.predict()` (`services/ml_service/predictor.py`):

| Bước | Xử lý | Thời gian | File |
| --- | --- | --- | --- |
| 1 | Validate Pydantic (range checks) | ~1ms | `services/ml_service/schemas.py` |
| 2 | Clinical scores SOFA + NEWS2 | ~2ms | `feature_engineering/clinical_scores.py` |
| 3 | Feature Engineering 105 biến causal (buffer 48h) | ~4ms | `feature_engineering/physionet_features.py` |
| 4 | GBDT / Ensemble `predict_proba` + làm mượt EMA | ~25ms | `ml/models/*`, `services/ml_service/predictor.py` |
| 5 | Unified `TreeExplainer` SHAP top-5 | ~40ms | `ml/explain.py` |
| 6 | `EarlyWarningPredictor` (60% ML + 40% Rule-based 30p) | ~2ms | `ml/early_warning.py` |
| 7 | Lưu PostgreSQL `predictions` (26 cột) | ~3ms | `services/ml_service/main.py` |
| 8 | Gọi Alert Service nếu `risk >= 0.7` hoặc `early_warning == HIGH` | — | `services/ml_service/main.py` |

Kết quả trả về gồm: `risk_score`, `risk_level` (`LOW`/`WARNING`/`CRITICAL`), `alert_triggered`, top-5 SHAP features, `sofa_score`, `news2_score`, `inference_time_ms`, và `early_warning` (`probability`, `level`, `trend_score`, `rate_of_change_score`, `threshold_score`, `contributing_factors`).

Các endpoint bổ sung:

- `GET /health` — trạng thái service, model version, model AUROC, uptime
- `GET /vitals/{patient_id}/history` — cache vitals mới nhất + SHAP + early warning
- `GET /metrics` — Prometheus metrics (`predictions_total`, `predictions_by_risk_total`, `inference_seconds`)

![Swagger UI /docs](docs/report/service.png)
![Response mẫu với risk score và SHAP features](docs/report/SHAPfeatures.png)

### 2.2.3 Chức năng Dashboard React SPA và cảnh báo real-time

Giao diện mới tại `http://localhost:8000` được xây dựng bằng **React 18 + TypeScript + Tailwind CSS + Recharts**, đóng gói qua **Nginx reverse proxy** (`/api/*` → Django REST API, `/ws/*` → Alert Service WebSocket Hub), mang lại trải nghiệm Single Page Application mượt mà không cần tải lại trang:

| Màn hình | Đường dẫn | Chức năng chính |
| --- | --- | --- |
| **Danh sách bệnh nhân ICU** | `/` | 4 KPI cards bấm lọc nhanh, tìm kiếm theo mã/tên, lọc theo phòng ICU, sắp xếp theo mức ưu tiên/SOFA/NEWS2, hiển thị sinh hiệu trực tiếp và thanh Risk T+6h, tự cập nhật mỗi 10s |
| **Chi tiết bệnh nhân** | `/patients/:patientId` | Risk Score T+6h + latency, Early Warning (4 thanh + danh sách yếu tố nguy cơ lâm sàng), lưới 6 sinh hiệu (kèm MAP) + 5 chỉ số xét nghiệm Lab, biểu đồ 24 mốc chuyển tab Risk/Sinh hiệu, biểu đồ Top-5 SHAP 2 chiều và nút xác nhận cảnh báo |
| **Trung tâm cảnh báo** | `/alerts` | 4 thẻ thống kê từ `/alerts/stats`, lọc `Tất cả / Chờ xử lý / Đã xác nhận`, nhập tên bác sĩ xác nhận và xác nhận tức thì |
| **Tổng quan hệ thống** | `/system` | Giám sát trực tuyến ML Service, Alert Service, WebSocket, PostgreSQL; hiển thị Model version, Test AUROC và liên kết nhanh tới MLflow, Grafana, Prometheus |

**Tính năng toàn cục xuyên suốt SPA:**
- Duy trì **1 kết nối WebSocket duy nhất** (`ws://localhost:8000/ws/all`): khi `risk >= 0.7` hoặc `early_warning == HIGH`, hệ thống bật **toast cảnh báo + âm thanh Web Audio API** (có nút bật/tắt trên thanh điều hướng) và cập nhật badge cảnh báo dù người dùng đang ở bất kỳ màn hình nào.
- Hỗ trợ **chuyển đổi Dark mode ICU / Light clinical** tức thì và lưu tùy chọn người dùng trên `localStorage`.

![Danh sách bệnh nhân ICU](docs/report/DanhSachBenhNhan.png)
![Chi tiết bệnh nhân](docs/report/ChiTietBenhNhan.png)
![Trung tâm quản lý cảnh báo](docs/report/QuanLyCanhBao.png)
![Tổng quan hệ thống MLOps](docs/report/TongQuanHeThong.png)

### 2.2.4 Chức năng monitoring và tự động retrain

Hệ thống giám sát được tổ chức qua **3 tầng**:

**Tầng 1 — Prometheus + Grafana (System Metrics)**

- Prometheus scrape targets: `ml_service:8001/metrics`, `alert_service:8002/metrics` (interval 15s)
- Metrics thu thập: `predictions_total` (Counter), `predictions_by_risk_total{risk_level}` (Counter), `inference_seconds` (Histogram), `active_alerts` (Gauge)
- Grafana dashboard pre-configured (`icu_dashboard.json`) hiển thị: prediction throughput, latency distribution, risk level distribution, active alerts
- Health check: `scripts/check_health.sh` kiểm tra 5 services (ML 8001, Alert 8002, Django API 8003, Frontend SPA 8000, MLflow 5000)

**Tầng 2 — Evidently AI (Data Drift Detection)**

- `monitoring/drift_detector.py`: So sánh phân phối dữ liệu reference (`data/processed/features_train.parquet`) vs current 24h (PostgreSQL `vital_records`)
- Sử dụng `DataDriftPreset` (PSI-based) với threshold `drift_score > 0.7`
- Lưu HTML report: `reports/drift/drift_YYYYMMDD_*.html`

**Tầng 3 — Prefect (Auto Retrain Pipeline)**

- `monitoring/retrain_flow.py`: Prefect flow gồm 3 tasks:
  1. **check_drift()** → gọi `DriftDetector`, nếu `drift > 0.7` thì trigger retrain
  2. **run_training()** → subprocess `python -m ml.train` với current data
  3. **compare_and_promote()** → `new_auroc > production_auroc + 0.01` → promote lên Production, ngược lại giữ model cũ

![Grafana dashboard metrics](docs/report/GrafanaDashboardMetrics.png)
![Prefect flow run history](docs/report/PrefectFlowRunHistory.png)