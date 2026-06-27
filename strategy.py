"""
strategy.py
-----------
Exact port of the 3 backtesting strategies, adapted for live use.

Key difference from backtesting scripts:
  - No loop over historical dates — we run ONE decision per period
  - Portfolio state (cash + positions) is passed in and returned, 
    so the caller (Streamlit app) can persist it between sessions
  - Returns a structured list of trade actions for display in the UI
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np
import pandas as pd

TRANSACTION_FEE   = 0.001   # 0.1% per trade
STARTING_CASH = 100_000.00

# Greek capital gains tax on index fund / ETF profits
# For realistic projection display only — does not affect portfolio cash
TAX_RATE_GREECE = 0.15   # 15% flat on capital gains

CASH_FRACTION = {
    "fixed_percentage": 0.50,
    "hybrid":           0.75,
    "full_rebalancing": 1.00,   # deploys everything
}

STRATEGY_LABELS = {
    "full_rebalancing": "Full Rebalancing",
    "fixed_percentage": "Fixed Percentage (50%)",
    "hybrid":           "Hybrid (75%)",
}

STRATEGY_DESCRIPTIONS = {
    "full_rebalancing": (
        "Every month, sell **everything** and reinvest **100% of capital** equally "
        "among indices predicted to rise. Maximum responsiveness, highest turnover."
    ),
    "fixed_percentage": (
        "Sell only indices predicted to fall. Deploy **50% of available cash** equally "
        "among predicted winners. Always keeps a 50% cash buffer. Most conservative."
    ),
    "hybrid": (
        "Sell **half** of positions in indices predicted to fall. Deploy **75% of available cash** "
        "among predicted winners, adding to existing positions. Balanced approach."
    ),
}


@dataclass
class Portfolio:
    cash: float = STARTING_CASH
    # cost_basis tracks average buy price per index for P&L and tax calculation
    cost_basis: Dict[str, float] = field(default_factory=lambda: {
        "DJA": 0.0, "GSPC": 0.0, "IXIC": 0.0, "NYA": 0.0
    })
    positions: Dict[str, float] = field(default_factory=lambda: {
        "DJA": 0.0, "GSPC": 0.0, "IXIC": 0.0, "NYA": 0.0
    })

    def total_value(self, prices: Dict[str, float]) -> float:
        equity = sum(shares * prices.get(idx, 0) for idx, shares in self.positions.items())
        return self.cash + equity

    def to_dict(self) -> dict:
        return {
            "cash": self.cash,
            "positions": dict(self.positions),
            "cost_basis": dict(self.cost_basis),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Portfolio":
        p = cls(cash=d["cash"])
        p.positions  = d.get("positions",  {"DJA": 0.0, "GSPC": 0.0, "IXIC": 0.0, "NYA": 0.0})
        p.cost_basis = d.get("cost_basis", {"DJA": 0.0, "GSPC": 0.0, "IXIC": 0.0, "NYA": 0.0})
        return p


@dataclass
class TradeAction:
    action: str        # BUY | SELL | SELL_HALF | HOLD
    index: str
    shares: float
    price: float
    value: float
    fee: float
    realized_pnl: float   # only meaningful on sells
    reason: str


def _buy_index(idx: str, allocation: float, price: float,
               portfolio: Portfolio) -> TradeAction | None:
    """Buy as many whole shares as allocation allows. Updates portfolio in place."""
    if price <= 0 or allocation <= 0:
        return None
    adjusted = allocation / (1 + TRANSACTION_FEE)
    shares   = math.floor(adjusted / price)
    if shares <= 0:
        return None
    cost  = shares * price
    fee   = cost * TRANSACTION_FEE
    spent = cost + fee
    if spent > portfolio.cash:
        return None

    # Update average cost basis
    prev_shares = portfolio.positions[idx]
    prev_basis  = portfolio.cost_basis[idx]
    new_shares  = prev_shares + shares
    portfolio.cost_basis[idx] = (
        (prev_basis * prev_shares + cost) / new_shares if new_shares > 0 else 0
    )
    portfolio.positions[idx] = new_shares
    portfolio.cash -= spent
    return TradeAction(
        action="BUY", index=idx, shares=shares,
        price=price, value=cost, fee=fee, realized_pnl=0.0,
        reason=f"Predicted return > 0",
    )


def _sell_shares(idx: str, shares: float, price: float,
                 portfolio: Portfolio, reason: str, action_label: str) -> TradeAction | None:
    if shares <= 0 or price <= 0:
        return None
    value = shares * price
    fee   = value * TRANSACTION_FEE
    gain  = (price - portfolio.cost_basis[idx]) * shares
    portfolio.cash += value - fee
    portfolio.positions[idx] -= shares
    if portfolio.positions[idx] <= 0:
        portfolio.positions[idx] = 0.0
        portfolio.cost_basis[idx] = 0.0
    return TradeAction(
        action=action_label, index=idx, shares=shares,
        price=price, value=value, fee=fee, realized_pnl=gain,
        reason=reason,
    )


def _deploy_cash(selected: List[str], prices: Dict[str, float],
                 pred_map: Dict[str, float], cash_fraction: float,
                 portfolio: Portfolio) -> List[TradeAction]:
    """
    Single buy pass — exact thesis logic.
    allocation = (cash * cash_fraction) / N  for each selected index.
    floor() to whole shares. Rounding remainder stays as cash (no second sweep).
    """
    actions = []
    if not selected or portfolio.cash <= 0:
        return actions

    allocation_per_index = (portfolio.cash * cash_fraction) / len(selected)

    for idx in selected:
        a = _buy_index(idx, allocation_per_index, prices[idx], portfolio)
        if a:
            a.reason = f"Predicted return > 0 ({pred_map[idx]:+.4f})"
            actions.append(a)

    return actions


def apply_strategy(
    strategy: str,
    predictions: pd.DataFrame,
    portfolio: Portfolio,
) -> tuple:
    """
    Execute one rebalancing step. Mutates portfolio in place, returns
    (updated_portfolio, List[TradeAction]).
    """
    if strategy not in CASH_FRACTION:
        raise ValueError(f"Unknown strategy: {strategy}")

    prices   = dict(zip(predictions["Index"], predictions["Current_Price"]))
    pred_map = dict(zip(predictions["Index"], predictions["Predicted_Log_Return"]))

    selected     = [i for i, r in pred_map.items() if r > 0]
    not_selected = [i for i in portfolio.positions if i not in selected]

    actions: List[TradeAction] = []

    # ── SELL PHASE ────────────────────────────────────────────────────────────
    if strategy == "full_rebalancing":
        for idx, shares in list(portfolio.positions.items()):
            if shares > 0:
                a = _sell_shares(idx, shares, prices[idx], portfolio,
                                 "Full rebalancing — liquidate all", "SELL")
                if a:
                    actions.append(a)

    elif strategy == "fixed_percentage":
        for idx in not_selected:
            shares = portfolio.positions[idx]
            if shares > 0:
                a = _sell_shares(idx, shares, prices[idx], portfolio,
                                 "Predicted ≤ 0 — full exit", "SELL")
                if a:
                    actions.append(a)

    elif strategy == "hybrid":
        for idx in not_selected:
            shares = portfolio.positions[idx]
            if shares > 0:
                half = math.floor(shares / 2)
                if half > 0:
                    a = _sell_shares(idx, half, prices[idx], portfolio,
                                     "Predicted ≤ 0 — 50% exit", "SELL_HALF")
                    if a:
                        actions.append(a)

    # ── BUY PHASE ─────────────────────────────────────────────────────────────
    buy_actions = _deploy_cash(
        selected, prices, pred_map,
        CASH_FRACTION[strategy], portfolio,
    )
    actions.extend(buy_actions)

    # ── HOLD (untouched positions) ─────────────────────────────────────────────
    acted = {a.index for a in actions}
    for idx in portfolio.positions:
        if idx not in acted:
            actions.append(TradeAction(
                action="HOLD", index=idx,
                shares=portfolio.positions[idx],
                price=prices.get(idx, 0),
                value=portfolio.positions[idx] * prices.get(idx, 0),
                fee=0.0, realized_pnl=0.0,
                reason="No trade this period",
            ))

    return portfolio, actions


# ── Next-month projection ──────────────────────────────────────────────────────

def project_next_month(
    portfolio: Portfolio,
    predictions: pd.DataFrame,
) -> dict:
    """
    Given the current portfolio and this month's predictions, estimates what
    the portfolio will look like at end of next month if predictions materialise.

    Returns a dict with per-index breakdown and totals.
    """
    prices   = dict(zip(predictions["Index"], predictions["Current_Price"]))
    pred_map = dict(zip(predictions["Index"], predictions["Predicted_Log_Return"]))
    pct_map  = dict(zip(predictions["Index"], predictions["Predicted_Pct_Move"]))

    rows = []
    total_projected_equity = 0.0
    total_current_equity   = 0.0
    total_gross_gain       = 0.0
    total_tax              = 0.0

    for idx, shares in portfolio.positions.items():
        current_price     = prices.get(idx, 0.0)
        current_value     = shares * current_price
        pred_log_ret      = pred_map.get(idx, 0.0)
        pred_pct          = pct_map.get(idx, 0.0)
        projected_price   = current_price * math.exp(pred_log_ret)
        projected_value   = shares * projected_price

        gross_gain        = projected_value - current_value
        basis             = portfolio.cost_basis.get(idx, 0.0)
        total_unrealized_if_sold = (projected_price - basis) * shares if basis > 0 else gross_gain
        tax_if_sold       = max(0.0, total_unrealized_if_sold * TAX_RATE_GREECE) if shares > 0 else 0.0
        net_gain_after_tax = gross_gain - tax_if_sold

        total_projected_equity += projected_value
        total_current_equity   += current_value
        total_gross_gain       += gross_gain
        total_tax              += tax_if_sold

        rows.append({
            "Index":              idx,
            "Shares":             shares,
            "Current Price":      current_price,
            "Projected Price":    projected_price,
            "Current Value":      current_value,
            "Projected Value":    projected_value,
            "Predicted Move":     pred_pct,
            "Gross Gain":         gross_gain,
            "Tax if Sold (15%)":  tax_if_sold,
            "Net Gain After Tax": net_gain_after_tax,
            "Signal":             predictions.loc[predictions["Index"] == idx, "Signal"].values[0] if idx in predictions["Index"].values else "—",
        })

    current_total  = portfolio.cash + total_current_equity
    projected_total = portfolio.cash + total_projected_equity

    return {
        "rows":              rows,
        "cash":              portfolio.cash,
        "current_equity":    total_current_equity,
        "projected_equity":  total_projected_equity,
        "current_total":     current_total,
        "projected_total":   projected_total,
        "gross_gain":        total_gross_gain,
        "total_tax":         total_tax,
        "net_gain_after_tax": total_gross_gain - total_tax,
        "projected_return_pct": (projected_total - current_total) / current_total * 100 if current_total > 0 else 0,
    }

