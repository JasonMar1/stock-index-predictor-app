"""
train.py
--------
Full training pipeline:
  1. Download historical data via yfinance for all 4 indices
  2. Build monthly features
  3. Build sequences with train/val split
  4. Train ConditionalLSTM
  5. Save model + scaler + metadata

Called from the Streamlit app's Training page, or standalone via:
    python train.py
"""

import numpy as np
import pandas as pd

from features import (
    INDEX_ORDER, FEATURE_COLUMNS, SEQUENCE_LENGTH,
    fetch_and_build, build_sequences
)
from model import train_model, save_model

TRAIN_START = "2006-01-01"
TRAIN_END   = "2019-11-30"
VAL_START   = "2019-12-01"
VAL_END     = "2022-08-31"


def run_training(progress_callback=None, status_callback=None):
    """
    Main training entry point.

    progress_callback(epoch, total, train_loss, val_loss) → called each epoch
    status_callback(message: str)                          → called for status updates
    """

    def status(msg):
        if status_callback:
            status_callback(msg)
        else:
            print(msg)

    # ── 1. Fetch & build features for all indices ────────────────────────────
    all_dfs = []
    for index_name in INDEX_ORDER:
        status(f"Downloading {index_name}...")
        df = fetch_and_build(index_name, period="max")
        all_dfs.append(df)
        status(f"  {index_name}: {len(df)} monthly rows after feature engineering")

    # ── 2. Split each index into train / val ─────────────────────────────────
    X_tr_list,  y_tr_list,  idx_tr_list  = [], [], []
    X_val_list, y_val_list, idx_val_list = [], [], []

    scalers = {}  # one fitted StandardScaler per index, keyed by index name

    for df in all_dfs:
        index_name = df["Index"].iloc[0]
        df_train = df[(df.index >= TRAIN_START) & (df.index <= TRAIN_END)]
        df_val   = df[(df.index >= VAL_START)   & (df.index <= VAL_END)]

        if len(df_train) < SEQUENCE_LENGTH + 1:
            status(f" Skipping {df['Index'].iloc[0]} — not enough train rows")
            continue

        # Build sequences
        X_tr, dates_tr, idx_tr, scaler = build_sequences(df_train, scaler=None, fit_scaler=True)
        scalers[index_name] = scaler

        # Build labels: log return of the NEXT month
        # We align by taking log returns starting at position SEQUENCE_LENGTH+1
        log_rets = df_train["Log_Returns"].values
        # sequence i covers rows [i:i+SEQ], label is row i+SEQ
        y_tr = log_rets[SEQUENCE_LENGTH: SEQUENCE_LENGTH + len(X_tr)]

        # Trim to same length (build_sequences already aligns but double-check)
        min_len = min(len(X_tr), len(y_tr))
        X_tr, idx_tr, y_tr = X_tr[:min_len], idx_tr[:min_len], y_tr[:min_len]

        X_tr_list.append(X_tr)
        y_tr_list.append(y_tr)
        idx_tr_list.append(idx_tr)

        # Validation — prepend last SEQ rows of train for continuity
        if len(df_val) >= SEQUENCE_LENGTH + 1:
            df_val_ext = pd.concat([df_train.iloc[-SEQUENCE_LENGTH:], df_val])
            X_v, _, idx_v, _ = build_sequences(df_val_ext, scaler=scalers[index_name], fit_scaler=False)

            log_rets_v = df_val_ext["Log_Returns"].values
            y_v = log_rets_v[SEQUENCE_LENGTH : SEQUENCE_LENGTH + len(X_v)]
            min_v = min(len(X_v), len(y_v))
            X_v, idx_v, y_v = X_v[:min_v], idx_v[:min_v], y_v[:min_v]

            if len(X_v) > 0:
                X_val_list.append(X_v)
                y_val_list.append(y_v)
                idx_val_list.append(idx_v)

    # ── 3. Concatenate across all indices ────────────────────────────────────
    X_train   = np.concatenate(X_tr_list,  axis=0).astype(np.float32)
    y_train   = np.concatenate(y_tr_list,  axis=0).astype(np.float32)
    idx_train = np.concatenate(idx_tr_list, axis=0).astype(np.int64)

    X_val   = np.concatenate(X_val_list,   axis=0).astype(np.float32)
    y_val   = np.concatenate(y_val_list,   axis=0).astype(np.float32)
    idx_val = np.concatenate(idx_val_list, axis=0).astype(np.int64)

    status(f"Training set : {len(X_train)} sequences across {len(INDEX_ORDER)} indices")
    status(f"Validation set: {len(X_val)} sequences")

    # ── 4. Train ─────────────────────────────────────────────────────────────
    status("Training Conditional LSTM...")
    model = train_model(
        X_train, y_train, idx_train,
        X_val,   y_val,   idx_val,
        progress_callback=progress_callback,
    )

    # ── 5. Save ───────────────────────────────────────────────────────────────
    meta = {
        "train_start":      TRAIN_START,
        "train_end":        TRAIN_END,
        "val_start":        VAL_START,
        "val_end":          VAL_END,
        "feature_columns":  FEATURE_COLUMNS,
        "sequence_length":  SEQUENCE_LENGTH,
        "index_order":      INDEX_ORDER,
        "input_size":       len(FEATURE_COLUMNS),
    }
    save_model(model, scalers, meta)
    status("Model saved successfully.")
    return model, scalers, meta


if __name__ == "__main__":
    run_training()
