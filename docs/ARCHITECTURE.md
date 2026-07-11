# Polaris AI Studio — Architecture

> End-to-End Local Machine Learning Experimentation Platform

## System Overview

Polaris AI Studio is a monorepo with a **FastAPI backend** and **Next.js frontend**, communicating over REST. All data, models, and artifacts are stored locally on disk with SQLite for metadata.

```mermaid
graph TB
    subgraph Frontend["Next.js Frontend :3000"]
        UI[Comic UI Shell]
        RQ[React Query]
        Charts[Recharts Visualizations]
    end

    subgraph Backend["FastAPI Backend :8000"]
        API[REST API Layer]
        SVC[Service Layer]
        REPO[Repository Layer]
        ML[ML Engine]
    end

    subgraph Storage["Local Storage"]
        SQLite[(SQLite DB)]
        DS[datasets/]
        MD[models/]
        EX[experiments/]
        RP[reports/]
    end

    UI --> RQ --> API
    API --> SVC --> REPO --> SQLite
    SVC --> ML
    ML --> DS
    ML --> MD
    SVC --> RP
```

## Folder Structure

```
polaris-ai-studio/
├── backend/                    # Python FastAPI application
│   ├── app/
│   │   ├── api/                # HTTP route handlers
│   │   │   └── routes/         # Domain-specific endpoints
│   │   ├── core/               # Config, DB, logging, exceptions
│   │   ├── models/             # SQLAlchemy ORM models
│   │   ├── schemas/            # Pydantic request/response schemas
│   │   ├── repositories/       # Data access layer
│   │   ├── services/           # Business logic & ML engines
│   │   └── main.py             # Application entry point
│   ├── tests/                  # PyTest suite
│   ├── datasets/               # Uploaded dataset files
│   ├── models/                 # Serialized model artifacts (.joblib)
│   ├── experiments/            # Experiment artifacts
│   ├── reports/                # Generated PDF reports
│   └── logs/                   # Application logs
├── frontend/                   # Next.js TypeScript application
│   └── src/
│       ├── app/                # App Router pages
│       ├── components/         # React components
│       │   ├── layout/         # Three-panel shell
│       │   ├── ui/             # shadcn/ui primitives
│       │   └── charts/         # Recharts visualizations
│       ├── lib/                  # API client, utils, theme
│       └── hooks/                # Custom React hooks
├── assets/                     # Static illustrations & textures
├── docs/                       # Architecture & design docs
└── docker-compose.yml          # Container orchestration
```

## Layer Responsibilities

| Layer | Responsibility |
|-------|---------------|
| **API Routes** | HTTP validation, dependency injection, response serialization |
| **Services** | Business logic, ML pipeline orchestration |
| **Repositories** | CRUD operations against SQLite |
| **Schemas** | Pydantic models for type-safe I/O |
| **Core** | Cross-cutting concerns (config, logging, exceptions) |

## ML Pipeline

```mermaid
flowchart LR
    A[Upload Dataset] --> B[Profile & EDA]
    B --> C[Detect Task Type]
    C --> D[Build Preprocessor]
    D --> E[Train Models]
    E --> F{Optuna Tuning?}
    F -->|Yes| G[Hyperparameter Search]
    F -->|No| H[Benchmark All Models]
    G --> H
    H --> I[Rank & Medal]
    I --> J[SHAP Explainability]
    J --> K[Deploy Best Model]
    K --> L[Generate PDF Report]
```

## Experiment Lifecycle

1. **Create** — User selects dataset, target column, models
2. **Run** — Background task trains all models
3. **Benchmark** — Automatic ranking by accuracy, speed, memory
4. **Explain** — SHAP global/local explanations
5. **Deploy** — One-click REST endpoint
6. **Report** — PDF with full experiment summary

## Database Schema

| Table | Purpose |
|-------|---------|
| `users` | Auth scaffold (local JWT) |
| `datasets` | Uploaded dataset metadata + profile JSON |
| `experiments` | Experiment config and status |
| `model_runs` | Individual model training results |
| `deployments` | Active model endpoints |
| `reports` | Generated PDF report records |

## Design Decisions

- **SQLite over PostgreSQL** — Zero-config local deployment, no external dependencies
- **Joblib artifacts** — Standard sklearn serialization, portable and debuggable
- **Background tasks** — FastAPI BackgroundTasks for async training (upgradeable to Celery)
- **Repository pattern** — Clean separation between data access and business logic
- **Comic UI theme** — Distinctive visual identity for portfolio differentiation
