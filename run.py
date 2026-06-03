"""
MLOps Batch Job: Rolling Mean Signal Pipeline
Usage: python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    return parser.parse_args()


# ─── LOGGING SETUP ────────────────────────────────────────────────────────────

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler (stderr, so stdout stays clean for JSON)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ─── OUTPUT HELPERS ───────────────────────────────────────────────────────────

def write_metrics(path: str, payload: dict, logger: logging.Logger):
    try:
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info("Metrics written to %s", path)
    except OSError as e:
        logger.error("Failed to write metrics file: %s", e)
        sys.exit(2)


def exit_error(path: str, version: str, message: str, logger: logging.Logger):
    logger.error("Job failed: %s", message)
    payload = {
        "version": version,
        "status": "error",
        "error_message": message,
    }
    write_metrics(path, payload, logger)
    print(json.dumps(payload, indent=2))   # always print to stdout
    sys.exit(1)


# ─── CONFIG VALIDATION ────────────────────────────────────────────────────────

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}

def load_config(config_path: str, logger: logging.Logger) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not valid YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    if not isinstance(cfg["seed"], int):
        raise TypeError(f"'seed' must be an integer, got {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError("'version' must be a non-empty string.")

    logger.info(
        "Config loaded — version=%s | seed=%d | window=%d",
        cfg["version"], cfg["seed"], cfg["window"]
    )
    return cfg


# ─── DATA LOADING & VALIDATION ────────────────────────────────────────────────

def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except pd.errors.EmptyDataError:
        raise ValueError("Input CSV is empty.")
    except pd.errors.ParserError as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df.empty:
        raise ValueError("Input CSV has no data rows.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    # Coerce close to numeric; drop non-parseable rows with a warning
    original_len = len(df)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    dropped = original_len - len(df)
    if dropped:
        logger.warning("Dropped %d rows with non-numeric 'close' values.", dropped)

    if df.empty:
        raise ValueError("No valid numeric 'close' values found in input.")

    logger.info("Dataset loaded — %d rows, columns: %s", len(df), list(df.columns))
    return df.reset_index(drop=True)


# ─── PIPELINE ─────────────────────────────────────────────────────────────────

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """
    Rolling mean with min_periods=window.
    First (window-1) rows will be NaN and are excluded from signal computation.
    """
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    nan_count = rolling_mean.isna().sum()
    logger.info(
        "Rolling mean computed — window=%d | NaN warm-up rows=%d",
        window, nan_count
    )
    return rolling_mean


def generate_signal(df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal stays NaN, not counted).
    """
    signal = np.where(
        rolling_mean.notna(),
        (df["close"] > rolling_mean).astype(int),
        np.nan
    )
    signal = pd.Series(signal, index=df.index)
    valid_signals = signal.dropna()
    logger.info(
        "Signals generated — valid=%d | signal_1_count=%d | signal_0_count=%d",
        len(valid_signals),
        int((valid_signals == 1).sum()),
        int((valid_signals == 0).sum()),
    )
    return signal


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    logger = setup_logging(args.log_file)

    version = "unknown"   # fallback for error payloads before config is read
    start_ts = time.perf_counter()

    logger.info("=" * 60)
    logger.info("Job started")
    logger.info("  input   : %s", args.input)
    logger.info("  config  : %s", args.config)
    logger.info("  output  : %s", args.output)
    logger.info("  log-file: %s", args.log_file)
    logger.info("=" * 60)

    # ── 1. Config ──────────────────────────────────────────────────────────────
    try:
        cfg = load_config(args.config, logger)
    except Exception as e:
        logger.exception("Config validation failed")
        exit_error(args.output, version, f"Config error: {e}", logger)

    version = cfg["version"]
    seed    = cfg["seed"]
    window  = cfg["window"]

    np.random.seed(seed)
    logger.info("NumPy random seed set to %d", seed)

    # ── 2. Data ────────────────────────────────────────────────────────────────
    try:
        df = load_data(args.input, logger)
    except Exception as e:
        logger.exception("Data loading failed")
        exit_error(args.output, version, f"Data error: {e}", logger)

    # ── 3. Rolling mean ────────────────────────────────────────────────────────
    logger.info("Computing rolling mean (window=%d) ...", window)
    try:
        rolling_mean = compute_rolling_mean(df, window, logger)
    except Exception as e:
        logger.exception("Rolling mean computation failed")
        exit_error(args.output, version, f"Processing error: {e}", logger)

    # ── 4. Signal ──────────────────────────────────────────────────────────────
    logger.info("Generating binary signals ...")
    try:
        signal = generate_signal(df, rolling_mean, logger)
    except Exception as e:
        logger.exception("Signal generation failed")
        exit_error(args.output, version, f"Signal error: {e}", logger)

    # ── 5. Metrics ─────────────────────────────────────────────────────────────
    elapsed_ms = (time.perf_counter() - start_ts) * 1000

    valid_signal = signal.dropna()
    rows_processed = len(valid_signal)
    signal_rate = float(round(valid_signal.mean(), 4))
    latency_ms = int(round(elapsed_ms))

    logger.info("Metrics summary:")
    logger.info("  rows_processed : %d", rows_processed)
    logger.info("  signal_rate    : %.4f", signal_rate)
    logger.info("  latency_ms     : %d", latency_ms)
    logger.info("  seed           : %d", seed)
    logger.info("  version        : %s", version)

    metrics = {
        "version":        version,
        "rows_processed": rows_processed,
        "metric":         "signal_rate",
        "value":          signal_rate,
        "latency_ms":     latency_ms,
        "seed":           seed,
        "status":         "success",
    }

    write_metrics(args.output, metrics, logger)
    print(json.dumps(metrics, indent=2))   # required: print to stdout

    logger.info("Job completed successfully.")
    logger.info("=" * 60)
    sys.exit(0)


if __name__ == "__main__":
    main()
