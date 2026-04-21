# timeseries-foundation-forecaster

Fine-tunes Amazon Chronos (a time series foundation model) on your own data and wraps it in a production-ready FastAPI service with confidence intervals, anomaly flags, and a live Recharts dashboard.

> Foundation models for time series are one of the hottest areas in ML right now. Most tutorials stop at inference. This project shows fine-tuning, serving, and monitoring — the full production loop.

---

## What It Does

1. **Fine-tunes Chronos-T5** on your CSV time series data in under 10 minutes on a single GPU
2. **Serves forecasts** via a FastAPI endpoint with configurable horizon and confidence intervals
3. **Flags anomalies** — points outside the predicted confidence band are marked automatically
4. **Live dashboard** — React + Recharts UI showing historical data, forecast, and anomaly markers
5. **Grafana-ready** — exposes a `/metrics` endpoint in Prometheus format for ops monitoring

---

## Example Output

```json
{
  "series": "daily_revenue",
  "forecast_horizon": 14,
  "forecasts": [
    {"date": "2025-09-01", "predicted": 142300.0, "lower_80": 128400.0, "upper_80": 156200.0},
    {"date": "2025-09-02", "predicted": 139800.0, "lower_80": 125100.0, "upper_80": 154500.0}
  ],
  "anomalies_in_history": [
    {"date": "2025-08-14", "actual": 98200.0, "predicted": 141000.0, "z_score": -3.2}
  ]
}
```

---

## Features

- **Chronos-T5-Small** fine-tuning with HuggingFace Trainer (swap for Large with one config change)
- **Zero-shot baseline** — compare fine-tuned vs zero-shot Chronos on your data
- **Multi-series support** — forecast multiple series in one request
- **Confidence intervals** — 80% and 95% prediction intervals via Monte Carlo sampling
- **Anomaly detection** — z-score flagging against predicted distribution
- **Prometheus metrics** — `forecast_latency_seconds`, `anomaly_count_total`, request counts

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Foundation Model | Amazon Chronos-T5 (HuggingFace) |
| Fine-tuning | HuggingFace Trainer, PyTorch |
| Serving | FastAPI, Uvicorn |
| Frontend | React 18, Recharts |
| Monitoring | Prometheus (`prometheus-fastapi-instrumentator`) |

---

## Getting Started

### Prerequisites
- Python 3.11+, PyTorch 2.1+
- GPU recommended for fine-tuning (CPU works for inference)
- Node.js 18+

### 1. Install

```bash
git clone https://github.com/mlakshmisunekha/timeseries-foundation-forecaster.git
cd timeseries-foundation-forecaster
pip install -r requirements.txt
```

### 2. Prepare your data

Your CSV should have a `date` column and one or more value columns:

```csv
date,revenue,units_sold
2024-01-01,142300,4821
2024-01-02,139800,4710
```

### 3. Fine-tune

```bash
python src/finetune.py --data data/your_series.csv --target revenue --epochs 10 --output models/chronos-finetuned
```

### 4. Serve

```bash
python src/serve.py --model models/chronos-finetuned
# API at http://localhost:8000
```

### 5. Dashboard

```bash
cd dashboard && npm install && npm start
```

---

## API Reference

### `POST /forecast`

```json
{
  "series": [142300, 139800, 151200, 148900],
  "horizon": 14,
  "confidence_levels": [80, 95]
}
```

### `GET /metrics`
Prometheus-format metrics for Grafana scraping.

---

## Project Structure

```
timeseries-foundation-forecaster/
├── src/
│   ├── finetune.py          # Chronos fine-tuning with HuggingFace Trainer
│   ├── serve.py             # FastAPI inference server
│   ├── forecaster.py        # Chronos wrapper: inference + confidence intervals
│   ├── anomaly.py           # Anomaly detection against forecast distribution
│   └── metrics.py           # Prometheus metrics definitions
├── dashboard/
│   └── src/
│       ├── App.jsx
│       └── components/
│           └── ForecastChart.jsx
├── tests/
│   └── test_forecaster.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## Author

**Lakshmi Sunekha Matlaparthi** · [github.com/mlakshmisunekha](https://github.com/mlakshmisunekha)  
M.S. Computer Science, University of Dayton · Double Certificate: Autonomous Systems & Data Science
