# MLOps Batch Job — Rolling Mean Signal Pipeline

A minimal MLOps-style batch job that computes a binary trading signal from OHLCV data.  
Demonstrates **reproducibility**, **observability**, and **deployment readiness**.

---

## Project Structure

```
.
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md
```

---

## Local Run

### Prerequisites
- Python 3.9+
- pip

### Setup

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The final metrics JSON is printed to **stdout** and written to `metrics.json`.  
Detailed logs are written to `run.log`.

---

## Docker Build & Run

```bash
# Build
docker build -t mlops-task .

# Run
docker run --rm mlops-task
```

- Exit code `0` → success  
- Exit code `1` → pipeline error (check stdout for error JSON)

---

## Configuration (`config.yaml`)

| Key       | Type   | Description                        |
|-----------|--------|------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility |
| `window`  | int    | Rolling mean window size           |
| `version` | string | Pipeline version tag               |

---

## Pipeline Logic

1. **Load & validate config** — checks required keys and types  
2. **Load & validate data** — handles missing file, bad CSV, missing `close` column  
3. **Rolling mean** — computed with `min_periods=window`; first `window-1` rows produce NaN and are excluded from signal computation  
4. **Binary signal** — `signal = 1` if `close > rolling_mean`, else `0`  
5. **Metrics + timing** — writes structured JSON with `rows_processed`, `signal_rate`, `latency_ms`

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 44,
  "seed": 42,
  "status": "success"
}
```

> **Note:** `rows_processed` is 9996 (not 10000) because the first 4 warm-up rows (window=5, so window-1=4) have no rolling mean and are excluded from signal computation, as documented in the pipeline logic above.

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Data error: Required column 'close' not found."
}
```

---

## Reproducibility

Results are fully deterministic given the same `config.yaml` and `data.csv`.  
The seed is applied via `numpy.random.seed(seed)` at job start.
