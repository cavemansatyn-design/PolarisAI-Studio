# Polaris AI Studio

> **End-to-End Local Machine Learning Experimentation Platform** for Dataset Exploration, Benchmarking, Explainability, and Model Deployment.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-16-black.svg)](https://nextjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Polaris AI Studio** is a production-grade, **100% offline** ML platform — a lightweight local alternative to MLflow, Weights & Biases, Azure ML Studio, and AutoML tools. Upload a dataset, profile it, train a dozen models, benchmark them with animated visualizations, explain predictions with SHAP, deploy the best model as a REST API, and export a PDF report — all on your machine. No cloud. No API keys. No external databases.

<p align="center">
  <img src="assets/screenshots/home.png" alt="Polaris AI Studio — Home dashboard with comic-book UI" width="900" />
  <br />
  <em>Home dashboard — Vol. 1 Local Edition with dataset profiling, AutoML, benchmarking, explainability, and deployment modules.</em>
</p>

---

## Table of Contents

1. [Vision](#vision)
2. [Features](#features)
3. [Quick Start](#quick-start)
4. [Architecture](#architecture)
5. [Project Structure](#project-structure)
6. [Technology Stack](#technology-stack)
7. [End-to-End Workflow](#end-to-end-workflow)
8. [Machine Learning Pipeline](#machine-learning-pipeline)
9. [Dataset Profiling](#dataset-profiling)
10. [Preprocessing Pipeline](#preprocessing-pipeline)
11. [Model Registry](#model-registry)
12. [Hyperparameter Tuning (Optuna)](#hyperparameter-tuning-optuna)
13. [Benchmark Methodology](#benchmark-methodology)
14. [Metrics Reference](#metrics-reference)
15. [Explainability (SHAP)](#explainability-shap)
16. [Model Deployment](#model-deployment)
17. [PDF Reports](#pdf-reports)
18. [Database Schema](#database-schema)
19. [REST API Reference](#rest-api-reference)
20. [Frontend Guide](#frontend-guide)
21. [Configuration](#configuration)
22. [Docker Deployment](#docker-deployment)
23. [Testing](#testing)
24. [Study Guide — How to Learn This Codebase](#study-guide--how-to-learn-this-codebase)
25. [Design Decisions](#design-decisions)
26. [Security Notes](#security-notes)
27. [Performance Notes](#performance-notes)
28. [Troubleshooting](#troubleshooting)
29. [FAQ](#faq)
30. [Roadmap](#roadmap)
31. [Known Limitations](#known-limitations)
32. [Contributing](#contributing)
33. [License](#license)

---

## Vision

Machine learning experimentation should not require a cloud account, a credit card, or a DevOps team. Polaris AI Studio brings the full ML lifecycle — from raw CSV to deployed REST endpoint — onto a single developer machine.

The project is designed to demonstrate expertise in:

- Machine Learning Engineering
- MLOps fundamentals
- Backend Engineering (FastAPI, clean architecture)
- Frontend Engineering (Next.js, data visualization)
- System Design (layered services, repository pattern)
- API Design (REST, OpenAPI)
- Explainable AI (SHAP)
- Experiment Tracking (SQLite metadata + artifact storage)

---

## Features

| Module | What It Does | Key Files |
|--------|--------------|-----------|
| **Dataset Profiling** | Auto EDA, column typing, health/quality scores, correlations, recommendations | `profiling_service.py`, `dataset_service.py` |
| **AutoML Training** | Trains 9–12 models with sklearn pipelines, persists `.joblib` artifacts | `training_service.py`, `model_registry.py` |
| **Hyperparameter Tuning** | Optuna search with cross-validation (single-model mode) | `tuning_service.py` |
| **Benchmarking** | Ranks models, assigns medals, highlights fastest/most accurate/best balanced | `benchmark_service.py` |
| **Explainability** | SHAP global/local importance + natural language summaries | `explainability_service.py` |
| **Deployment** | One-click REST endpoints with latency tracking | `deployment_service.py` |
| **PDF Reports** | ReportLab experiment reports with leaderboard tables | `report_service.py` |
| **Experiment History** | SQLite-backed metadata for datasets, experiments, runs, deployments | `db_models.py`, repositories |

---

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 20+
- npm

### 1. Backend

```bash
cd backend
python -m venv .venv

# Windows
.\.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (separate terminal)

```bash
cd frontend
npm install
npm run dev
```

### 3. Open the app

| URL | Purpose |
|-----|---------|
| http://localhost:3000 | Web UI |
| http://localhost:8000/docs | Swagger API docs |
| http://localhost:8000/api/v1/health | Health check |

### First workflow

1. **Datasets** → Upload a CSV with a target column (e.g. `churn`)
2. **Experiments** → Create experiment, select dataset + target → training starts in background
3. Wait for status `completed` → view benchmark race chart and leaderboard
4. **Models** → Click **Explain** for SHAP, **Deploy** for REST endpoint
5. **Playground** → Test predictions interactively
6. **Reports** → Generate PDF

---

## Architecture

Polaris AI Studio is a **monorepo** with a FastAPI backend and Next.js frontend communicating over REST. All ML artifacts live on disk; metadata lives in SQLite.

```mermaid
graph TB
    subgraph Client["Browser :3000"]
        UI[Next.js Comic UI]
        RQ[TanStack React Query]
        Charts[Recharts Visualizations]
    end

    subgraph API["FastAPI :8000"]
        Routes[API Routes]
        Schemas[Pydantic Schemas]
        Services[Service Layer]
        Repos[Repository Layer]
    end

    subgraph ML["ML Engine"]
        Profile[Profiler]
        Preprocess[Preprocessor]
        Train[Training Engine]
        Bench[Benchmark Engine]
        SHAP[Explainability]
    end

    subgraph Storage["Local Storage"]
        SQLite[(SQLite polaris.db)]
        DS[datasets/]
        MD[models/*.joblib]
        RP[reports/*.pdf]
        LG[logs/polaris.log]
    end

    UI --> RQ --> Routes
    Routes --> Schemas --> Services --> Repos --> SQLite
    Services --> ML
    ML --> DS
    ML --> MD
    Services --> RP
```

### Layer responsibilities

| Layer | Location | Responsibility |
|-------|----------|----------------|
| **API Routes** | `backend/app/api/routes/` | HTTP handling, validation, dependency injection |
| **Schemas** | `backend/app/schemas/` | Pydantic request/response models |
| **Services** | `backend/app/services/` | Business logic, ML orchestration |
| **Repositories** | `backend/app/repositories/` | Database CRUD |
| **Models** | `backend/app/models/` | SQLAlchemy ORM |
| **Core** | `backend/app/core/` | Config, logging, DB, exceptions |

See also: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Project Structure

```
polaris-ai-studio/
├── README.md                          # This file
├── LICENSE                            # MIT
├── docker-compose.yml                 # Container orchestration
├── docs/
│   └── ARCHITECTURE.md                # Architecture diagrams
├── assets/
│   └── screenshots/
│       └── home.png                   # UI screenshot
│
├── backend/                           # Python FastAPI application
│   ├── app/
│   │   ├── main.py                    # FastAPI entry point, CORS, lifespan
│   │   ├── api/
│   │   │   ├── router.py              # Mounts all routes under /api/v1
│   │   │   └── routes/
│   │   │       ├── health.py          # GET /health
│   │   │       ├── auth.py            # POST /auth/register, /auth/login
│   │   │       ├── datasets.py        # Upload, list, profile, delete
│   │   │       ├── experiments.py     # Create, runs, benchmark, explain
│   │   │       ├── deployments.py     # Deploy, predict, undeploy
│   │   │       └── reports.py         # Generate PDF, download
│   │   ├── core/
│   │   │   ├── config.py              # POLARIS_* settings, path resolution
│   │   │   ├── database.py            # SQLAlchemy engine, init_db()
│   │   │   ├── logging.py             # File + console logging
│   │   │   ├── exceptions.py          # Custom exception hierarchy
│   │   │   └── exceptions_handlers.py # FastAPI error handlers
│   │   ├── models/db_models.py        # User, Dataset, Experiment, ModelRun, Deployment, Report
│   │   ├── schemas/__init__.py        # All Pydantic schemas
│   │   ├── repositories/              # Data access layer
│   │   └── services/                  # ML + business logic (see below)
│   ├── tests/                         # PyTest suite
│   ├── datasets/                      # Uploaded dataset files (runtime)
│   ├── models/                        # Serialized .joblib artifacts (runtime)
│   ├── experiments/                   # Experiment artifact dirs (runtime)
│   ├── reports/                       # Generated PDFs (runtime)
│   ├── logs/                          # polaris.log (runtime)
│   ├── data/                          # polaris.db SQLite (runtime)
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
│
└── frontend/                          # Next.js 16 + TypeScript
    └── src/
        ├── app/                         # App Router pages
        │   ├── page.tsx                 # Home / landing
        │   ├── datasets/page.tsx
        │   ├── experiments/page.tsx
        │   ├── models/page.tsx
        │   ├── deployments/page.tsx
        │   ├── playground/page.tsx
        │   ├── reports/page.tsx
        │   └── settings/page.tsx
        ├── components/
        │   ├── layout/                  # AppShell, NavPanel, InsightsPanel, PageHeader
        │   ├── charts/                  # Recharts benchmark visualizations
        │   ├── ui/                      # Button, Card, Badge, EmptyState, Loading
        │   └── providers.tsx            # React Query provider
        └── lib/
            ├── api.ts                   # Axios client + typed API helpers
            └── utils.ts                 # cn(), formatBytes(), medalEmoji()
```

### Backend services map

| Service | File | Purpose |
|---------|------|---------|
| `DatasetService` | `dataset_service.py` | Upload, parse, store, profile, delete datasets |
| `DatasetProfiler` | `profiling_service.py` | EDA, column typing, task detection, health scores |
| `PreprocessingPipelineBuilder` | `preprocessing_service.py` | sklearn ColumnTransformer pipeline |
| `TrainingEngine` | `training_service.py` | Train models, compute metrics, save joblib |
| `TuningService` | `tuning_service.py` | Optuna hyperparameter optimization |
| `BenchmarkEngine` | `benchmark_service.py` | Rank, medal, highlight categories |
| `ExperimentService` | `experiment_service.py` | End-to-end experiment orchestration |
| `ExplainabilityService` | `explainability_service.py` | SHAP explanations |
| `DeploymentService` | `deployment_service.py` | Model serving via REST |
| `ReportService` | `report_service.py` | PDF generation via ReportLab |

---

## Technology Stack

### Backend

| Package | Purpose |
|---------|---------|
| FastAPI + Uvicorn | Async REST API |
| Pydantic + pydantic-settings | Validation and configuration |
| SQLAlchemy | ORM + SQLite |
| pandas, numpy | Data manipulation |
| scikit-learn | ML models + preprocessing |
| XGBoost, LightGBM, CatBoost | Gradient boosting |
| Optuna | Hyperparameter tuning |
| SHAP | Explainability |
| ReportLab | PDF reports |
| joblib | Model serialization |
| psutil | Memory monitoring |
| pytest | Testing |

### Frontend

| Package | Purpose |
|---------|---------|
| Next.js 16 (App Router) | React framework |
| TypeScript | Type safety |
| Tailwind CSS v4 | Styling |
| Framer Motion | Animations |
| TanStack React Query | Server state / caching |
| Axios | HTTP client |
| Recharts | Charts (leaderboard, race, scatter) |
| React Hook Form + Zod | Form validation |
| Lucide React | Icons |

### Storage

| Store | Contents |
|-------|----------|
| SQLite (`data/polaris.db`) | Metadata: datasets, experiments, runs, deployments, reports |
| `datasets/` | Raw uploaded files (CSV, JSON, Parquet, XLSX) |
| `models/` | `.joblib` pipeline artifacts |
| `reports/` | Generated PDF files |
| `logs/` | Application logs |

---

## End-to-End Workflow

```mermaid
sequenceDiagram
    actor User
    participant UI as Next.js UI
    participant API as FastAPI
    participant DS as DatasetService
    participant EXP as ExperimentService
    participant ML as TrainingEngine
    participant BENCH as BenchmarkEngine

    User->>UI: Upload CSV + target column
    UI->>API: POST /datasets/upload
    API->>DS: upload() + profile()
    DS-->>UI: Dataset + health score

    User->>UI: Create experiment
    UI->>API: POST /experiments
    API->>EXP: create() + background run
    EXP->>ML: train_all()
    ML-->>EXP: model runs + metrics
    EXP->>BENCH: benchmark()
    BENCH-->>EXP: ranked leaderboard
    EXP-->>UI: status: completed (polled)

    User->>UI: View benchmark / explain / deploy
    UI->>API: GET benchmark, explain, POST deploy
```

---

## Machine Learning Pipeline

```mermaid
flowchart LR
    A[Upload Dataset] --> B[Profile & EDA]
    B --> C[Detect Task Type]
    C --> D[Build Preprocessor]
    D --> E{Optuna Tuning?}
    E -->|Yes, 1 model| F[Hyperparameter Search]
    E -->|No| G[Train All Models]
    F --> G
    G --> H[Compute Metrics]
    H --> I[Benchmark & Rank]
    I --> J[SHAP Explain]
    J --> K[Deploy REST API]
    K --> L[Generate PDF Report]
```

### Experiment lifecycle states

| Status | Meaning |
|--------|---------|
| `pending` | Experiment created, training not started |
| `running` | Background task training models |
| `completed` | All models trained, benchmark computed |
| `failed` | Unrecoverable error (stored in `config_json.error`) |

---

## Dataset Profiling

**File:** `backend/app/services/profiling_service.py`

When a dataset is uploaded, `DatasetProfiler.profile()` automatically computes:

### Column type detection

| Type | Detection Rule |
|------|----------------|
| `id` | All values unique AND more than 10 rows |
| `datetime` | pandas datetime dtype |
| `text` | String dtype with average length > 20 chars |
| `categorical` | Object dtype, OR integer with ≤20 unique values and low cardinality ratio (<5%) |
| `continuous` | Numeric dtype (default for numbers) |

### Task type inference

| Target Pattern | Task Type |
|----------------|-----------|
| Non-numeric, 2 classes | `binary_classification` |
| Non-numeric, 3+ classes | `multiclass_classification` |
| Numeric, exactly 2 unique | `binary_classification` |
| Numeric, 3–20 unique | `multiclass_classification` |
| Numeric, many unique | `regression` |

### Health & quality scores

Starting from 100, penalties applied for:

- Missing values (up to −30)
- Duplicate rows (up to −15)
- Small dataset <100 rows (−10)
- Constant columns (−3 each)

**Output:** `profile_json` stored on the `Dataset` record with columns, correlations, recommendations.

---

## Preprocessing Pipeline

**File:** `backend/app/services/preprocessing_service.py`

Built as a sklearn `Pipeline`:

```
[Preprocessor ColumnTransformer] → [Model Estimator]
```

| Column Group | Steps |
|--------------|-------|
| **Continuous** | `SimpleImputer(median)` → `RobustScaler()` |
| **Categorical + Text** | `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")` |
| **ID columns** | Dropped |
| **Datetime columns** | Dropped |

Train/test split: **80/20** with stratification for classification (`random_state=42`).

Artifacts saved as:

```python
joblib.dump({
    "pipeline": sklearn_pipeline,
    "metadata": preprocessing_metadata,
    "task_type": "binary_classification",
    "target": "churn"
}, "models/{experiment_id}/{run_id}_{model_name}.joblib")
```

---

## Model Registry

**File:** `backend/app/services/model_registry.py`

### Classification models (up to 12)

| Key | Algorithm |
|-----|-----------|
| `logistic_regression` | LogisticRegression |
| `decision_tree` | DecisionTreeClassifier |
| `random_forest` | RandomForestClassifier (100 trees) |
| `extra_trees` | ExtraTreesClassifier |
| `gradient_boosting` | GradientBoostingClassifier |
| `svm` | SVC (probability=True) |
| `knn` | KNeighborsClassifier |
| `naive_bayes` | GaussianNB |
| `mlp` | MLPClassifier |
| `xgboost` | XGBClassifier (if installed) |
| `lightgbm` | LGBMClassifier (if installed) |
| `catboost` | CatBoostClassifier (if installed) |

### Regression models (up to 11)

Same set minus `logistic_regression`, `naive_bayes`; adds `linear_regression`.

---

## Hyperparameter Tuning (Optuna)

**File:** `backend/app/services/tuning_service.py`

Enabled when `enable_tuning=true` and **exactly one model** is specified.

| Model | Search Space |
|-------|-------------|
| `random_forest` | n_estimators, max_depth, min_samples_split |
| `gradient_boosting` | n_estimators, learning_rate, max_depth |
| `xgboost` | n_estimators, max_depth, learning_rate, subsample |
| `lightgbm` | n_estimators, num_leaves, learning_rate |
| `mlp` | hidden_size, alpha |
| `svm` | C, gamma |
| `knn` | n_neighbors |

Default: **50 trials**, maximize CV score (`f1_weighted` or `r2`).

---

## Benchmark Methodology

**File:** `backend/app/services/benchmark_service.py`

After all models train, `BenchmarkEngine.benchmark()` runs automatically.

### Ranking

Models ranked by **primary metric** (descending):

- Classification → **F1 (weighted)**
- Regression → **R²**

Medals assigned: 🥇 gold (rank 1), 🥈 silver (rank 2), 🥉 bronze (rank 3).

### Highlight categories

| Highlight | Selection Criteria | Implementation |
|-----------|-------------------|----------------|
| **Most Accurate** | Highest `primary_metric` | `max(metrics.primary_metric)` |
| **Fastest** | Lowest `training_time_sec` | `min(training_time_sec)` |
| **Best Latency** | Lowest `inference_time_ms` | `min(inference_time_ms)` |
| **Smallest Model** | Lowest `model_size_bytes` | `min(model_size_bytes)` |
| **Best Memory** | Lowest `memory_usage_mb` | `min(metrics.memory_usage_mb)` |
| **Best Balanced** | `0.7 × accuracy + 0.3 × (1/training_time)` | Weighted composite score |

### Performance measurements

| Metric | How Measured | Code Location |
|--------|-------------|---------------|
| Training time | `time.perf_counter()` around `pipeline.fit()` | `training_service.py` |
| Inference time | 100-run average on up to 100 test samples | `metrics_service.measure_inference_time()` |
| Model size | `os.path.getsize(artifact_path)` | `training_service.py` |
| Memory usage | `psutil` RSS delta during training | `metrics_service.get_memory_usage_mb()` |
| CV mean/std | `sklearn.cross_val_score()` with k folds | `metrics_service.compute_metrics()` |

---

## Metrics Reference

**File:** `backend/app/services/metrics_service.py`

### Classification metrics

| Metric | Formula | Why It Matters |
|--------|---------|----------------|
| **Accuracy** | (TP + TN) / Total | Overall correctness; misleading on imbalanced data |
| **Precision** | TP / (TP + FP) | How many predicted positives are correct |
| **Recall** | TP / (TP + FN) | How many actual positives were found |
| **F1** | 2 × (P × R) / (P + R) | Harmonic mean — **primary ranking metric** |
| **ROC AUC** | Area under ROC curve | Threshold-independent discrimination |
| **Log Loss** | −Σ y·log(p) | Probability calibration quality |
| **Confusion Matrix** | Per-class TP/FP/TN/FN counts | Error pattern analysis |

### Regression metrics

| Metric | Formula | Why It Matters |
|--------|---------|----------------|
| **MAE** | mean(\|y − ŷ\|) | Average error in original units |
| **MSE** | mean((y − ŷ)²) | Penalizes large errors |
| **RMSE** | √MSE | Same units as target |
| **R²** | 1 − SS_res / SS_tot | Variance explained — **primary ranking metric** |
| **Adjusted R²** | Penalizes extra features | Prevents overfitting inflation |
| **MAPE** | mean(\|y − ŷ\| / \|y\|) | Scale-independent percentage error |
| **Median AE** | median(\|y − ŷ\|) | Robust to outliers |
| **Explained Variance** | 1 − Var(y − ŷ) / Var(y) | Fraction of variance explained |

---

## Explainability (SHAP)

**File:** `backend/app/services/explainability_service.py`  
**Endpoint:** `GET /api/v1/experiments/{id}/explain/{run_id}`

1. Loads the saved joblib pipeline
2. Takes up to 100 samples from the dataset (excluding target)
3. Computes SHAP values via `shap.Explainer` (falls back to `KernelExplainer`)
4. Returns:
   - **Global importance** — mean |SHAP| per feature
   - **Local explanation** — SHAP values for a specific row
   - **Natural language** — e.g. *"The model predicts Class A primarily because Income contributed positively..."*

---

## Model Deployment

**File:** `backend/app/services/deployment_service.py`

### Deploy

```http
POST /api/v1/deployments
Content-Type: application/json

{
  "name": "customer_churn",
  "model_run_id": "<run-uuid>"
}
```

Creates endpoint: `POST /api/v1/deployments/predict/customer_churn`

### Predict

```http
POST /api/v1/deployments/predict/customer_churn
Content-Type: application/json

{
  "features": {
    "age": 35,
    "income": 75000,
    "city": "NYC"
  }
}
```

**Response:**

```json
{
  "prediction": 0,
  "probabilities": {"0": 0.82, "1": 0.18},
  "confidence": 0.82,
  "latency_ms": 4.231,
  "version": "1.0.0",
  "model_name": "random_forest"
}
```

Models are cached in an in-memory dict (`_deployed_models`) and reloaded from disk on restart if needed.

---

## PDF Reports

**File:** `backend/app/services/report_service.py`

Generated via ReportLab with sections:

1. Cover (title, timestamp)
2. Dataset Summary (rows, columns, health score, task type)
3. Benchmark Leaderboard (top 15 models)
4. Benchmark Highlights
5. Recommendations (from dataset profile)

```http
POST /api/v1/reports/generate
{"experiment_id": "<uuid>", "title": "Optional custom title"}

GET /api/v1/reports/{report_id}/download
```

---

## Database Schema

```mermaid
erDiagram
    Dataset ||--o{ Experiment : has
    Experiment ||--o{ ModelRun : produces
    Experiment ||--o{ Report : generates
    ModelRun ||--o| Deployment : deployed_as

    Dataset {
        string id PK
        string name
        string filename
        string file_path
        int row_count
        int column_count
        string task_type
        string target_column
        json profile_json
        float health_score
    }

    Experiment {
        string id PK
        string name
        string dataset_id FK
        string status
        json config_json
    }

    ModelRun {
        string id PK
        string experiment_id FK
        string model_name
        string status
        json metrics_json
        string artifact_path
        float training_time_sec
        float inference_time_ms
        int rank
        string medal
    }

    Deployment {
        string id PK
        string name UK
        string model_run_id FK
        string endpoint_path
        string status
        int request_count
        float avg_latency_ms
    }
```

All tables include `created_at` and `updated_at` timestamps.

---

## REST API Reference

**Base URL:** `http://localhost:8000/api/v1`

### Health

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Returns `{status, version, environment}` |

### Auth (scaffold — not enforced)

| Method | Path | Body |
|--------|------|------|
| POST | `/auth/register` | `{email, password}` |
| POST | `/auth/login` | `{email, password}` → `{access_token}` |

### Datasets

| Method | Path | Description |
|--------|------|-------------|
| POST | `/datasets/upload` | Multipart: `file`, `name`, `target_column?` |
| GET | `/datasets` | List all datasets |
| GET | `/datasets/{id}` | Dataset detail with profile |
| GET | `/datasets/{id}/profile` | Full profile response |
| DELETE | `/datasets/{id}` | Delete dataset + file |

### Experiments

| Method | Path | Description |
|--------|------|-------------|
| POST | `/experiments` | Create + start background training |
| GET | `/experiments` | List experiments |
| GET | `/experiments/{id}` | Experiment detail |
| GET | `/experiments/{id}/runs` | All model runs |
| GET | `/experiments/{id}/benchmark` | Leaderboard + highlights |
| GET | `/experiments/{id}/explain/{run_id}` | SHAP explanations |

**Create experiment body:**

```json
{
  "name": "Churn Benchmark",
  "dataset_id": "<uuid>",
  "target_column": "churn",
  "description": "Optional",
  "models": null,
  "enable_tuning": false,
  "tuning_trials": 50
}
```

### Deployments

| Method | Path | Description |
|--------|------|-------------|
| POST | `/deployments` | Deploy model run |
| GET | `/deployments` | List deployments |
| GET | `/deployments/{id}` | Deployment detail |
| POST | `/deployments/predict/{name}` | Run inference |
| DELETE | `/deployments/{name}` | Deactivate deployment |

### Reports

| Method | Path | Description |
|--------|------|-------------|
| POST | `/reports/generate` | Generate PDF |
| GET | `/reports/{id}/download` | Download PDF file |

---

## Frontend Guide

### UI design

The interface uses a **dry, print-inspired comic book** aesthetic:

- Muted CMYK palette (dusty blue, ochre, brick red — no neon)
- Ben-Day halftone dot backgrounds
- Thick ink borders with offset drop shadows
- Comic Neue + Bangers typography
- Layered panel cards with stacked depth
- Chunky press-down buttons

### Three-panel layout

| Panel | Component | Purpose |
|-------|-----------|---------|
| **Left** | `NavPanel` | Navigation + offline mode badge |
| **Center** | Page content | Main workspace |
| **Right** | `InsightsPanel` | Experiment status, tips, highlights (xl screens) |

### Pages

| Route | File | Features |
|-------|------|----------|
| `/` | `page.tsx` | Hero panel, feature cards (#01–#05) |
| `/datasets` | `datasets/page.tsx` | Drag-drop upload, profile view, health badge |
| `/experiments` | `experiments/page.tsx` | Create experiment, race chart, leaderboard table |
| `/models` | `models/page.tsx` | Run metrics, SHAP explain, inline deploy |
| `/deployments` | `deployments/page.tsx` | Active endpoints, curl example |
| `/playground` | `playground/page.tsx` | JSON input → prediction output |
| `/reports` | `reports/page.tsx` | Generate + download PDF |
| `/settings` | `settings/page.tsx` | Backend health, env reference |

### API client

All frontend API calls go through `frontend/src/lib/api.ts` (Axios + React Query).

Environment variable: `NEXT_PUBLIC_API_URL=http://localhost:8000`

---

## Configuration

### Backend (`POLARIS_*` prefix)

| Variable | Default | Description |
|----------|---------|-------------|
| `POLARIS_ENV` | `development` | Environment name |
| `POLARIS_DEBUG` | `true` | SQLAlchemy echo + debug logging |
| `POLARIS_DATABASE_URL` | `sqlite:///./data/polaris.db` | Auto-resolved to absolute path |
| `POLARIS_CORS_ORIGINS` | `http://localhost:3000` | Allowed CORS origins |
| `POLARIS_SECRET_KEY` | dev default | JWT signing key |
| `POLARIS_DEFAULT_CV_FOLDS` | `5` | Cross-validation folds |
| `POLARIS_DEFAULT_OPTUNA_TRIALS` | `50` | Optuna trial count |
| `POLARIS_RANDOM_STATE` | `42` | ML reproducibility seed |

Copy `backend/.env.example` → `backend/.env`

### Frontend

| Variable | Default | Description |
|----------|---------|-------------|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend base URL |

---

## Docker Deployment

```bash
docker-compose up --build
```

Services:
- **backend** → port 8000
- **frontend** → port 3000

Volumes mount `datasets/`, `models/`, `reports/`, `logs/` from host. SQLite stored in named volume `polaris-db`.

> **Note:** For production Docker use, ensure `next.config.ts` sets `output: 'standalone'` and update the healthcheck path to `/api/v1/health`.

---

## Testing

### Backend

```bash
cd backend
pytest tests/ -v
```

| Test File | Tests | Coverage |
|-----------|-------|----------|
| `test_health.py` | Health + root endpoints | API startup |
| `test_ml_services.py` | Profiling, preprocessing, benchmark | Core ML logic |

### Frontend

```bash
cd frontend
npm run lint
npm run build    # TypeScript + production build check
```

---

## Study Guide — How to Learn This Codebase

Follow this order to understand every part of the project:

### Phase 1 — Foundation (30 min)

1. Read `backend/app/main.py` — app creation, CORS, lifespan
2. Read `backend/app/core/config.py` — all settings and path resolution
3. Read `backend/app/core/database.py` — SQLAlchemy setup
4. Read `backend/app/models/db_models.py` — all database tables
5. Read `frontend/src/app/layout.tsx` + `globals.css` — UI theme

### Phase 2 — Data ingestion (45 min)

6. Read `backend/app/services/profiling_service.py` — how EDA works
7. Read `backend/app/services/dataset_service.py` — upload flow
8. Read `backend/app/api/routes/datasets.py` — HTTP layer
9. Read `frontend/src/app/datasets/page.tsx` — UI for upload

### Phase 3 — ML pipeline (1 hour)

10. Read `backend/app/services/preprocessing_service.py` — feature engineering
11. Read `backend/app/services/model_registry.py` — available algorithms
12. Read `backend/app/services/training_service.py` — training loop
13. Read `backend/app/services/metrics_service.py` — all metrics
14. Read `backend/app/services/benchmark_service.py` — ranking logic
15. Read `backend/app/services/experiment_service.py` — orchestration

### Phase 4 — Advanced features (45 min)

16. Read `backend/app/services/tuning_service.py` — Optuna integration
17. Read `backend/app/services/explainability_service.py` — SHAP
18. Read `backend/app/services/deployment_service.py` — serving
19. Read `backend/app/services/report_service.py` — PDF generation

### Phase 5 — Frontend (45 min)

20. Read `frontend/src/lib/api.ts` — all API calls
21. Read `frontend/src/components/layout/app-shell.tsx` — 3-panel layout
22. Read `frontend/src/app/experiments/page.tsx` — benchmark UI
23. Read `frontend/src/components/charts/benchmark-charts.tsx` — visualizations

### Phase 6 — Tests & architecture (30 min)

24. Read `backend/tests/` — what's tested and what's not
25. Read `docs/ARCHITECTURE.md` — system diagrams

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **SQLite over PostgreSQL** | Zero-config, fully offline, no external dependencies |
| **joblib artifacts** | Standard sklearn serialization, portable and debuggable |
| **BackgroundTasks over Celery** | Simpler for local dev; upgrade path exists for production |
| **Repository pattern** | Clean separation between data access and business logic |
| **In-memory deployment cache** | Fast inference; lazy reload from disk on restart |
| **Comic book UI** | Distinctive portfolio identity; dry print aesthetic vs generic dashboards |
| **F1 / R² as primary metric** | Standard, interpretable ranking for classification/regression |
| **Absolute SQLite paths** | Required for Windows compatibility (paths with spaces) |

---

## Security Notes

- All data stays **local** — no telemetry, no external API calls during ML operations
- JWT auth scaffold exists but is **not enforced** on ML endpoints (local dev default)
- Change `POLARIS_SECRET_KEY` if enabling auth in shared environments
- Uploaded files stored on disk — validate inputs in production deployments
- No rate limiting on prediction endpoints

---

## Performance Notes

- Models train **sequentially** (one at a time) — not parallelized
- SHAP KernelExplainer fallback is slow on large datasets (>1000 rows)
- Frontend polls experiment status every **3 seconds** while running
- Inference benchmark uses up to 100 samples, averaged over 100 runs
- XGBoost/LightGBM/CatBoost add significant install size (~200MB+)

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `unable to open database file` | Ensure `backend/data/` exists; use latest code (absolute path fix) |
| Frontend shows unhealthy backend | Start backend first: `uvicorn app.main:app --reload --port 8000` |
| CORS errors | Check `POLARIS_CORS_ORIGINS` includes `http://localhost:3000` |
| Experiment stuck on `running` | Check backend terminal for errors; large datasets take time |
| SHAP explain fails | Model may not support SHAP Explainer; KernelExplainer fallback is slower |
| Upload fails | Supported formats: `.csv`, `.json`, `.parquet`, `.xlsx` |
| Port in use | Change port: `--port 8001` and update `NEXT_PUBLIC_API_URL` |

---

## FAQ

**Q: Does this require a GPU?**  
A: No. All models run on CPU. PyTorch is installed but only sklearn MLP is used currently.

**Q: Can I train specific models only?**  
A: Pass a `models` array in the experiment create body, e.g. `"models": ["random_forest", "xgboost"]`.

**Q: How large can datasets be?**  
A: Limited by available RAM. Default max upload config is 100MB (not yet enforced in code).

**Q: Does it work fully offline?**  
A: Yes, after `pip install` and `npm install`. No runtime network calls.

**Q: Can I use this for production?**  
A: It's designed as a local experimentation platform and portfolio project. For production, add auth enforcement, migration system, async job queue, and input validation hardening.

**Q: How do I add a custom model?**  
A: Add a factory lambda to `CLASSIFICATION_MODELS` or `REGRESSION_MODELS` in `model_registry.py`.

---

## Roadmap

- [ ] PyTorch MLP training path
- [ ] Parallel model training and Optuna optimization
- [ ] Model import/export (ONNX)
- [ ] WebSocket streaming for training progress
- [ ] Alembic database migrations
- [ ] Frontend model picker in experiment form
- [ ] Embedded chart images in PDF reports
- [ ] Integration test suite with sample datasets
- [ ] Auth enforcement middleware
- [ ] Upload size validation

---

## Known Limitations

- Background training uses FastAPI `BackgroundTasks` (single-process)
- Optuna tuning only works with exactly one selected model
- Auth login does not verify password hash (scaffold only)
- PDF reports contain tables only — no chart images
- Datetime columns are dropped during preprocessing
- Deployment cache is in-memory (reloaded on predict after restart)
- No list-reports endpoint (generate + download by ID only)
- `PerformanceRadarChart` component exists but is not used in any page

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make changes with tests where applicable
4. Run `pytest tests/ -v` and `npm run build`
5. Open a pull request with a clear description

---

## License

MIT License — see [LICENSE](LICENSE).

---

<p align="center">
  Built for ML engineers who want the full pipeline on their own machine.<br />
  <strong>Polaris AI Studio</strong> — Vol. 1 · Local Edition
</p>
