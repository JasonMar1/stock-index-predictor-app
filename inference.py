"""
For each of the 4 indices:
  1. Download recent monthly data via yfinance
  2. Build features using the same logic as training
  3. Extract the latest sequence
  4. Run through the trained ConditionalLSTM
  5. Return predicted log return + current price + implied % move
"""

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from features import (
    INDEX_ORDER, FEATURE_COLUMNS,
    fetch_and_build, get_latest_sequence,
)
from model import load_model, predict, model_exists

PRETTY_NAMES = {
    "DJA":  "Dow Jones Composite",
    "GSPC": "S&P 500",
    "IXIC": "NASDAQ Composite",
    "NYA":  "NYSE Composite",
}


def run_inference() -> pd.DataFrame:
    """
    Returns a DataFrame with one row per index:
        Index | Pretty_Name | Predicted_Log_Return | Current_Price | Predicted_Pct_Move | Signal | As_Of_Date
    """
    if not model_exists():
        raise FileNotFoundError("No trained model found. Please train the model first.")

    model, scalers, meta = load_model(input_size=len(FEATURE_COLUMNS))

    rows = []
    for index_name in INDEX_ORDER:
        df = fetch_and_build(index_name, period="5y")

        X, index_ids, last_date, adj_close = get_latest_sequence(df, scalers[index_name])

        pred_log_return = float(predict(model, X, index_ids)[0])
        pred_pct_move   = (np.exp(pred_log_return) - 1) * 100
        predicting_month = (last_date + relativedelta(months=1)).to_period("M").to_timestamp("M")

        rows.append({
            "Index":                index_name,
            "Pretty_Name":          PRETTY_NAMES[index_name],
            "Predicted_Log_Return": pred_log_return,
            "Current_Price":        round(adj_close, 2),
            "Predicted_Pct_Move":   round(pred_pct_move, 3),
            "Signal":               "BUY" if pred_log_return > 0 else "HOLD/SELL",
            "As_Of_Date":           last_date,
            "Predicting_Month":     predicting_month
        })

    return pd.DataFrame(rows)
