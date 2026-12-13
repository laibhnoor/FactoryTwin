# FactoryTwin AI: Predictive Maintenance & Remaining Useful Life Engine

FactoryTwin AI predicts **when industrial machines will fail**, explains **why**, and recommends **when to schedule maintenance**. It's trained on NASA's C-MAPSS turbofan engine run-to-failure dataset.

![dashboard](docs/dashboard.png)

## What it does

| Question | How | Result (FD001 test set, 100 engines) |
|---|---|---|
| How many cycles until failure? | 5 models compared (Random Forest, XGBoost, LightGBM, LSTM, 1D-CNN) + ensemble | RMSE **15.7** cycles (ensemble), 16.2 (LSTM) |
| How confident is the model? | MC-Dropout LSTM + conformal calibration | 90% intervals, 87% empirical coverage |
| Why does it think so? | SHAP (exact TreeSHAP via XGBoost) | T50 LPT temperature, HPC pressure, bypass ratio drive predictions |
| Is the machine behaving abnormally? | Autoencoder trained on healthy data → health index | 20/20 engines flagged ~50 cycles before failure, 0 false alarms |
| What should we do? | Risk tiers on the *lower* RUL bound | 33/33 engines needing maintenance caught, 16/16 critical |

## Architecture

```
NASA C-MAPSS ─► Kaggle notebooks (training, MLflow tracking) ─► saved models (backend/models)
                                                                      │
                              FastAPI backend (backend/app) ◄─────────┘
                                │  /api/fleet  /api/engines/{id}  /api/predict  /api/config
                                ▼
                              React dashboard (frontend/)
```

## Project structure

```
factorytwin/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI endpoints
│   │   └── ml.py            # loads models, runs the full prediction pipeline
│   ├── models/              # trained artefacts exported from the Kaggle notebooks
│   ├── data/                # NASA test engines used as the demo "fleet"
│   ├── tests/test_api.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── api.js
│   │   └── components/      # FleetTable, EngineDetail, ModelPanel
│   ├── package.json
│   ├── nginx.conf
│   └── Dockerfile
├── notebooks/               # put your two Kaggle notebooks here
└── docker-compose.yml
```

## Run locally (development)

Requirements: **Python 3.10–3.12** and **Node.js 18+**.

**Terminal 1: backend**
```bash
cd backend
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Check http://localhost:8000/docs for the interactive API docs.

**Terminal 2: frontend**
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173.

**Tests**
```bash
cd backend
pytest -q
```

## Run with Docker

```bash
docker compose up --build
```
- Dashboard: http://localhost:3000
- API docs: http://localhost:8000/docs

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/fleet` | Every engine: RUL, 90% interval, status, health index, top SHAP drivers |
| GET | `/api/engines/{id}` | One engine with full history (RUL over time, health index, sensors) |
| POST | `/api/predict` | Predict for a **new** engine from its raw sensor history |
| GET | `/api/config` | Sensors, thresholds, maintenance policy, model comparison |

Example `/api/predict` body (one object per cycle, at least 1):
```json
{ "engine_id": 7, "readings": [ {"cycle": 1, "os1": -0.0007, "os2": -0.0004, "os3": 100.0,
  "s1": 518.67, "s2": 641.82, "s3": 1589.7, "s4": 1400.6, "s5": 14.62, "s6": 21.61, "s7": 554.36,
  "s8": 2388.06, "s9": 9046.19, "s10": 1.3, "s11": 47.47, "s12": 521.66, "s13": 2388.02, "s14": 8138.62,
  "s15": 8.4195, "s16": 0.03, "s17": 392, "s18": 2388, "s19": 100.0, "s20": 39.06, "s21": 23.419} ] }
```

## Using your own trained models

Copy these files from your Kaggle notebook outputs into `backend/models/`, replacing the existing ones:

| File | From |
|---|---|
| `preprocessing_FD001.joblib`, `xgb_FD001.json`, `lstm_FD001.pt`, `results_FD001.csv` | Notebook 1 output |
| `autoencoder_FD001.pt`, `decision_config_FD001.joblib` | Notebook 2 output |

## Maintenance policy

| Status | Rule |
|---|---|
| CRITICAL | RUL lower bound ≤ 20 cycles: maintain now |
| WARNING | RUL lower bound ≤ 50: maintain within (lower bound − 10) cycles |
| WATCH | Health-index alarm while RUL is still high: inspect |
| HEALTHY | Otherwise |

## Tech stack
Python · Pandas · NumPy · scikit-learn · XGBoost · LightGBM · PyTorch · SHAP · MLflow · FastAPI · React · Recharts · Docker

## Dataset
Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.* NASA Ames Prognostics Data Repository.
