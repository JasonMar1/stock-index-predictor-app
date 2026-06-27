"""
portfolio_state.py
------------------
Persists portfolio state and trade history between app sessions.
Uses a simple JSON file in the portfolio/ directory.
"""

import json
import os
from datetime import datetime
from typing import List

from strategy import Portfolio, TradeAction

PORTFOLIO_DIR  = os.path.join(os.path.dirname(__file__), "portfolio")
STATE_FILE     = os.path.join(PORTFOLIO_DIR, "state.json")
HISTORY_FILE   = os.path.join(PORTFOLIO_DIR, "history.json")


def _ensure_dir():
    os.makedirs(PORTFOLIO_DIR, exist_ok=True)


# ── Portfolio state ───────────────────────────────────────────────────────────

def save_portfolio(portfolio: Portfolio):
    _ensure_dir()
    with open(STATE_FILE, "w") as f:
        json.dump(portfolio.to_dict(), f, indent=2)


def load_portfolio() -> Portfolio:
    if not os.path.exists(STATE_FILE):
        return Portfolio()   # fresh $100k portfolio
    with open(STATE_FILE) as f:
        data = json.load(f)
        # Backfill cost_basis for state files saved before this field was added
        if "cost_basis" not in data:
            data["cost_basis"] = {k: 0.0 for k in data.get("positions", {})}
        return Portfolio.from_dict(data)


def reset_portfolio():
    if os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)


# ── Trade history ─────────────────────────────────────────────────────────────

def append_trade_history(actions: List[TradeAction], period_date: str, strategy: str, portfolio_value: float):
    _ensure_dir()
    history = load_trade_history()
    for a in actions:
        history.append({
            "date":            period_date,
            "strategy":        strategy,
            "portfolio_value": round(portfolio_value, 2),
            "action":          a.action,
            "index":           a.index,
            "shares":          a.shares,
            "price":           round(a.price, 2),
            "value":           round(a.value, 2),
            "fee":             round(a.fee, 4),
            "reason":          a.reason,
        })
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2, default=str)


def load_trade_history() -> list:
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE) as f:
        return json.load(f)


def portfolio_value_history() -> list:
    """Returns list of {date, portfolio_value} deduplicated by date (latest entry per date)."""
    history = load_trade_history()
    seen = {}
    for row in history:
        seen[row["date"]] = row["portfolio_value"]
    return [{"date": d, "portfolio_value": v} for d, v in sorted(seen.items())]
