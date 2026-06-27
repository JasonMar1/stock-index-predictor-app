import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="Stock Index Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

from model import model_exists, load_model
from inference import run_inference, PRETTY_NAMES
from strategy import (
    apply_strategy, project_next_month, Portfolio,
    STRATEGY_LABELS, STRATEGY_DESCRIPTIONS, CASH_FRACTION, TAX_RATE_GREECE,
)
from portfolio_state import (
    save_portfolio, load_portfolio, reset_portfolio,
    append_trade_history, load_trade_history, portfolio_value_history,
)
from train import run_training

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #1e2127; border-radius: 10px;
    padding: 18px 22px; margin-bottom: 10px; border: 1px solid #2e3440;
}
.proj-card {
    background: #1a2230; border-radius: 10px;
    padding: 16px 20px; margin-bottom: 8px; border: 1px solid #2a3f5f;
}
.buy-signal   { color: #00c853; font-weight: 700; font-size: 1.1rem; }
.sell-signal  { color: #ff5252; font-weight: 700; font-size: 1.1rem; }
.pos-value    { color: #00c853; }
.neg-value    { color: #ff5252; }
.neutral      { color: #9e9e9e; }
div[data-testid="stSidebar"] { background: #161b22; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Stock Index Predictor")
    st.markdown("*Conditional LSTM · Monthly*")
    st.divider()
    page = st.radio(
        "Navigate",
        ["Dashboard", "Train Model", "Predict & Trade", "Performance"],
        label_visibility="collapsed",
    )
    st.divider()
    model_ready = model_exists()
    if model_ready:
        st.success("✅ Prediction Model is trained")
    else:
        st.warning("⚠️ No Prediction Model trained — Train First")
    portfolio = load_portfolio()
    st.markdown(f"**Cash:** ${portfolio.cash:,.2f}")
    st.markdown(f"**Positions:** {sum(1 for v in portfolio.positions.values() if v > 0)} active")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.title("Dashboard")

    portfolio = load_portfolio()
    history   = load_trade_history()
    pv_hist   = portfolio_value_history()


    if pv_hist:
        current_value  = pv_hist[-1]["portfolio_value"]
        total_return   = (current_value - 100_000) / 100_000 * 100
        n_trades       = sum(1 for h in history if h["action"] in ("BUY","SELL","SELL_HALF"))
        last_date      = history[-1]["date"] if history else "—"
    else:
        current_value = portfolio.cash
        total_return  = 0.0
        n_trades      = 0
        last_date     = "—"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Portfolio Value", f"${current_value:,.2f}")
    c2.metric("Total Return",    f"{total_return:+.2f}%")
    c3.metric("Available Cash",  f"${portfolio.cash:,.2f}")
    c4.metric("Total Trades",    str(n_trades))

    st.divider()

    if pv_hist:
        st.subheader("Portfolio Value Over Time")
        df_pv = pd.DataFrame(pv_hist)
        df_pv["date"] = pd.to_datetime(df_pv["date"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_pv["date"], y=df_pv["portfolio_value"],
            mode="lines+markers", name="Portfolio",
            line=dict(color="#00c853", width=2),
            fill="tozeroy", fillcolor="rgba(0,200,83,0.07)",
        ))
        fig.add_hline(y=100_000, line_dash="dash", line_color="#9e9e9e", annotation_text="Starting $100k")
        fig.update_layout(template="plotly_dark", height=320,
                          margin=dict(l=0,r=0,t=10,b=0),
                          xaxis_title="Date", yaxis_title="Value ($)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No portfolio history yet. Run your first prediction on the **Predict & Trade** page.")

    st.subheader("Current Positions")
    pos_rows = [{"Index": idx, "Name": PRETTY_NAMES.get(idx, idx), "Shares": shares}
                for idx, shares in portfolio.positions.items()]
    st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — TRAIN MODEL PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Train Model":
    st.title("Train Model")
    st.markdown("""
    Downloads historical monthly data for **DJA, GSPC, IXIC, NYA** via Yahoo Finance,
    engineers features, and trains the **Conditional LSTM**.

    | Split | Period |
    |---|---|
    | Training | Jan 2006 → Nov 2019 |
    | Validation | Dec 2019 → Aug 2022 |
    """)

    if model_exists():
        st.success("A trained model already exists. You can retrain to refresh it.")

    if st.button("Train Model", type="primary"):
        status_box   = st.empty()
        progress_bar = st.progress(0)
        epoch_text   = st.empty()
        loss_chart   = st.empty()
        train_losses, val_losses = [], []

        def status_cb(msg):   status_box.info(msg)
        def progress_cb(epoch, total, t, v):
            progress_bar.progress(int(epoch / total * 100))
            epoch_text.markdown(f"Epoch **{epoch}/{total}** — train: `{t:.6f}` val: `{v:.6f}`")
            train_losses.append(t); val_losses.append(v)
            if len(train_losses) > 1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=train_losses, name="Train", line=dict(color="#00c853")))
                fig.add_trace(go.Scatter(y=val_losses,   name="Val",   line=dict(color="#ff5252")))
                fig.update_layout(template="plotly_dark", height=220,
                                  margin=dict(l=0,r=0,t=10,b=0),
                                  xaxis_title="Epoch", yaxis_title="MAE Loss")
                loss_chart.plotly_chart(fig, use_container_width=True)

        try:
            run_training(progress_callback=progress_cb, status_callback=status_cb)
            st.success("✅ Model trained and saved!")
            st.balloons()
        except Exception as e:
            st.error(f"Training failed: {e}")
            raise


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — PREDICT & TRADE PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Predict & Trade":
    st.title("Predict & Trade")

    if not model_exists():
        st.error("No trained model found. Go to **Train Model** first.")
        st.stop()

    # ── 1. Strategy ───────────────────────────────────────────────────────────
    st.subheader("1. Choose Your Strategy")
    strategy_key = st.radio(
        "Strategy", list(STRATEGY_LABELS.keys()),
        format_func=lambda k: STRATEGY_LABELS[k],
        horizontal=True, label_visibility="collapsed",
    )
    st.markdown(STRATEGY_DESCRIPTIONS[strategy_key])
    st.divider()

    # ── 2. Predictions ────────────────────────────────────────────────────────
    st.subheader("2. This Month's Predictions")
    col1, _ = st.columns([1, 3])
    with col1:
        run_pred = st.button("Run Prediction", type="primary", use_container_width=True)

    if run_pred:
        with st.spinner("Fetching live data and running inference..."):
            try:
                preds = run_inference()
                st.session_state["last_predictions"] = preds
            except Exception as e:
                st.error(f"Inference failed: {e}")
                st.stop()

    if "last_predictions" not in st.session_state:
        st.info("Click **Run Prediction** to fetch live data and generate signals.")
        st.stop()

    preds = st.session_state["last_predictions"]

    # ── Prediction cards ──────────────────────────────────────────────────────
    cols = st.columns(4)
    for i, row in preds.iterrows():
        with cols[i]:
            is_buy  = row["Signal"] == "BUY"
            sig_cls = "buy-signal" if is_buy else "sell-signal"
            arrow   = "▲" if is_buy else "▼"
            pct_col = "#00c853" if row["Predicted_Pct_Move"] >= 0 else "#ff5252"
            st.markdown(f"""
            <div class="metric-card">
                <strong style="font-size:1.1rem; color:#ffffff">{row['Index']}</strong><br>
                <small class="neutral">{row['Pretty_Name']}</small><br><br>
                <span class="{sig_cls}">{arrow} {row['Signal']}</span><br>
                <span style="font-size:0.85rem; color:#ffffff">Log return: <code>{row['Predicted_Log_Return']:.4f}</code></span><br>
                <span style="color:{pct_col}; font-size:1.15rem"><b>{row['Predicted_Pct_Move']:+.2f}%</b></span><br>
                <small class="neutral">Current price: ${row['Current_Price']:,.2f}</small><br>
                <small class="neutral">Data through: {str(row['As_Of_Date'])[:10]}</small><br>
                <small style="color:#ffd740">Predicting: {str(row['Predicting_Month'])[:7]}</small> 
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # ── 3. Portfolio projection ───────────────────────────────────────────────
    st.subheader("3. Next-Month Portfolio Projection")
    st.markdown(
        f"*Based on current positions + model predictions. "
        f"Tax shown = Greek capital gains rate ({TAX_RATE_GREECE*100:.0f}%) applied to total unrealised gain at projected price.*"
    )

    portfolio = load_portfolio()
    prices    = dict(zip(preds["Index"], preds["Current_Price"]))

    proj = project_next_month(portfolio, preds)

    # Top-line projection KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    ret_color = "normal" if proj["projected_return_pct"] >= 0 else "inverse"
    k1.metric("Current Portfolio",   f"${proj['current_total']:,.2f}")
    k2.metric("Projected Portfolio", f"${proj['projected_total']:,.2f}",
              delta=f"{proj['projected_return_pct']:+.2f}%")
    k3.metric("Gross Gain (equity)", f"${proj['gross_gain']:+,.2f}")
    k4.metric(f"Tax if Sold ({TAX_RATE_GREECE*100:.0f}%)", f"${proj['total_tax']:,.2f}")
    k5.metric("Net Gain After Tax",  f"${proj['net_gain_after_tax']:+,.2f}")

    # Per-index projection cards
    proj_cols = st.columns(4)
    for i, row in enumerate(proj["rows"]):
        with proj_cols[i]:
            gain_col  = "#00c853" if row["Gross Gain"] >= 0 else "#ff5252"
            sig_col   = "#00c853" if row["Signal"] == "BUY" else ("#ff5252" if row["Signal"] == "HOLD/SELL" else "#9e9e9e")
            has_pos   = row["Shares"] > 0
            st.markdown(f"""
            <div class="proj-card">
                <strong style="color:#ffffff">{row['Index']}</strong>
                <span style="float:right; color:{sig_col}; font-size:0.8rem">{row['Signal']}</span><br>
                <small class="neutral">{row['Shares']:.0f} shares held</small><br><br>
                <table style="width:100%; font-size:0.82rem; color:#ccc">
                  <tr><td>Current price</td><td style="text-align:right">${row['Current Price']:,.2f}</td></tr>
                  <tr><td>Projected price</td><td style="text-align:right; color:{gain_col}">${row['Projected Price']:,.2f}</td></tr>
                  <tr><td>Current value</td><td style="text-align:right">${row['Current Value']:,.2f}</td></tr>
                  <tr><td>Projected value</td><td style="text-align:right; color:{gain_col}">${row['Projected Value']:,.2f}</td></tr>
                  <tr><td>Gross gain</td><td style="text-align:right; color:{gain_col}">${row['Gross Gain']:+,.2f}</td></tr>
                  <tr><td>Tax if sold</td><td style="text-align:right; color:#ffd740">${row['Tax if Sold (15%)']:,.2f}</td></tr>
                  <tr><td><b>Net gain</b></td><td style="text-align:right; color:{gain_col}"><b>${row['Net Gain After Tax']:+,.2f}</b></td></tr>
                  <tr><td>Predicted move</td><td style="text-align:right; color:{gain_col}"><b>{row['Predicted Move']:+.2f}%</b></td></tr>
                </table>
                {"" if has_pos else '<br><small class="neutral"><i>No position held</i></small>'}
            </div>
            """, unsafe_allow_html=True)

    # Projected portfolio bar chart
    st.markdown("")
    held_indices = [r["Index"] for r in proj["rows"] if r["Shares"] > 0]
    if held_indices:
        fig_proj = go.Figure()
        fig_proj.add_trace(go.Bar(
            x=[r["Index"] for r in proj["rows"]],
            y=[r["Current Value"] for r in proj["rows"]],
            name="Current Value",
            marker_color="#4a9eff",
        ))
        fig_proj.add_trace(go.Bar(
            x=[r["Index"] for r in proj["rows"]],
            y=[r["Projected Value"] for r in proj["rows"]],
            name="Projected Value",
            marker_color="#00c853",
        ))
        fig_proj.update_layout(
            template="plotly_dark", barmode="group", height=280,
            margin=dict(l=0,r=0,t=10,b=0),
            xaxis_title="Index", yaxis_title="Value ($)",
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig_proj, use_container_width=True)

    st.divider()

    # ── 4. Execute trades ─────────────────────────────────────────────────────
    st.subheader("4. Execute Trade Decisions")

    current_pv = portfolio.total_value(prices)
    col1, col2, col3 = st.columns(3)
    col1.metric("Cash Before Trade",      f"${portfolio.cash:,.2f}")
    col2.metric("Portfolio Value Before", f"${current_pv:,.2f}")
    col3.metric("Strategy",               STRATEGY_LABELS[strategy_key])

    # Show what will happen before committing
    with st.expander("Preview trades before executing"):
        buy_signals  = preds[preds["Signal"] == "BUY"]["Index"].tolist()
        sell_signals = preds[preds["Signal"] == "HOLD/SELL"]["Index"].tolist()
        if buy_signals:
            st.markdown(f"**Will BUY:** {', '.join(buy_signals)}")
        if sell_signals:
            st.markdown(f"**Will SELL / REDUCE:** {', '.join(sell_signals)}")
        cash_frac = CASH_FRACTION[strategy_key]
        st.markdown(f"**Cash to deploy:** {cash_frac*100:.0f}% of available cash = **${portfolio.cash * cash_frac:,.2f}**")
        if buy_signals:
            per_idx = (portfolio.cash * cash_frac) / len(buy_signals)
            st.markdown(f"**Allocation per index:** ~${per_idx:,.2f}")
            st.markdown(
                f"*Note: exact shares are floored to whole numbers. "
                f"Some cash may remain when the remaining allocation is smaller than the price of one share.*"
            )

    col_exec, col_reset = st.columns([1, 4])
    with col_exec:
        execute = st.button("Execute Trades", type="primary", use_container_width=True)
    with col_reset:
        if st.button("Reset Portfolio to $100k"):
            reset_portfolio()
            st.success("Portfolio reset to $100,000 cash.")
            st.rerun()

    if execute:
        portfolio, actions = apply_strategy(strategy_key, preds, portfolio)
        new_value = portfolio.total_value(prices)
        save_portfolio(portfolio)

        period_date = str(preds["As_Of_Date"].iloc[0].date())
        append_trade_history(actions, period_date, strategy_key, new_value)

        st.success(f"Trades executed! New portfolio value: **${new_value:,.2f}**")
        st.divider()

        # Trade actions table
        st.subheader("Trade Actions")
        action_rows = [{
            "Action": a.action, "Index": a.index,
            "Shares": int(a.shares), "Price": f"${a.price:,.2f}",
            "Value": f"${a.value:,.2f}", "Fee": f"${a.fee:.2f}",
            "Realised P&L": f"${a.realized_pnl:+,.2f}" if a.action in ("SELL","SELL_HALF") else "—",
            "Reason": a.reason,
        } for a in actions]

        def colour_action(val):
            return {
                "BUY": "color: #00c853", "SELL": "color: #ff5252",
                "SELL_HALF": "color: #ff8a65", "HOLD": "color: #9e9e9e",
            }.get(val, "")

        st.dataframe(
            pd.DataFrame(action_rows).style.map(colour_action, subset=["Action"]),
            use_container_width=True, hide_index=True,
        )

        # Updated positions
        st.subheader("Updated Portfolio")
        pos_rows = [{
            "Index": idx, "Name": PRETTY_NAMES.get(idx, idx),
            "Shares": int(portfolio.positions[idx]),
            "Price": f"${prices.get(idx,0):,.2f}",
            "Value": f"${portfolio.positions[idx] * prices.get(idx,0):,.2f}",
            "Avg Cost": f"${portfolio.cost_basis.get(idx,0):,.2f}" if portfolio.positions[idx] > 0 else "—",
            "Unrealised P&L": f"${(prices.get(idx,0) - portfolio.cost_basis.get(idx,0)) * portfolio.positions[idx]:+,.2f}" if portfolio.positions[idx] > 0 else "—",
        } for idx in portfolio.positions]
        st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Remaining Cash",       f"${portfolio.cash:,.2f}")
        c2.metric("Total Portfolio Value", f"${new_value:,.2f}")
        c3.metric("Cash % of Portfolio",  f"{portfolio.cash/new_value*100:.1f}%")

        # Cash utilisation explained
        if portfolio.cash > 1000:
            deployed = current_pv * CASH_FRACTION[strategy_key]
            remaining_pct = portfolio.cash / new_value * 100
            st.info(
                f"ℹ️ **Why is there remaining cash?** "
                f"Indices like GSPC (${prices.get('GSPC',0):,.0f}/share) and IXIC (${prices.get('IXIC',0):,.0f}/share) "
                f"have high per-share prices. Since only whole shares can be bought, the fractional remainder "
                f"of each allocation stays as cash."
            )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — PERFORMANCE PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Performance":
    st.title("Performance")

    history = load_trade_history()
    pv_hist = portfolio_value_history()

    if not pv_hist:
        st.info("No performance data yet. Execute some trades on the **Predict & Trade** page.")
        st.stop()

    st.subheader("Portfolio Value Over Time")
    df_pv = pd.DataFrame(pv_hist)
    df_pv["date"] = pd.to_datetime(df_pv["date"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_pv["date"], y=df_pv["portfolio_value"],
        mode="lines+markers", name="Portfolio Value",
        line=dict(color="#00c853", width=2),
        fill="tozeroy", fillcolor="rgba(0,200,83,0.07)",
    ))
    fig.add_hline(y=100_000, line_dash="dash", line_color="#9e9e9e", annotation_text="Starting $100k")
    fig.update_layout(template="plotly_dark", height=350,
                      margin=dict(l=0,r=0,t=10,b=0),
                      xaxis_title="Date", yaxis_title="Portfolio Value ($)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Performance Metrics")
    values = df_pv["portfolio_value"].values
    rets   = pd.Series(values).pct_change().dropna()

    if len(rets) >= 2:
        ppy   = 12
        rf    = 0.01
        ann_r = rets.mean() * ppy
        ann_v = rets.std()  * np.sqrt(ppy)
        sr    = (ann_r - rf) / ann_v if ann_v > 0 else np.nan
        neg   = rets[rets < 0]
        dd    = np.sqrt((neg**2).mean()) * np.sqrt(ppy) if len(neg) > 0 else np.nan
        so    = (ann_r - rf) / dd if dd and dd > 0 else np.nan
        mdd   = ((pd.Series(values) - pd.Series(values).cummax()) / pd.Series(values).cummax()).min()
        tot   = (values[-1] - 100_000) / 100_000

        m1,m2,m3,m4,m5 = st.columns(5)
        m1.metric("Total Return",  f"{tot:+.2%}")
        m2.metric("Ann. Return",   f"{ann_r:+.2%}")
        m3.metric("Sharpe Ratio",  f"{sr:.2f}"  if not np.isnan(sr) else "—")
        m4.metric("Sortino Ratio", f"{so:.2f}"  if not np.isnan(so) else "—")
        m5.metric("Max Drawdown",  f"{mdd:.2%}")
    else:
        st.info("Need at least 2 periods for metrics.")

    st.divider()
    st.subheader("Full Trade Log")
    df_hist = pd.DataFrame(history)
    if not df_hist.empty:
        cols_show = ["date","strategy","action","index","shares","price","value","fee","reason"]
        cols_show = [c for c in cols_show if c in df_hist.columns]
        df_show = df_hist[cols_show].copy()
        df_show.columns = [c.title().replace("_"," ") for c in df_show.columns]

        def colour_action(val):
            return {"BUY":"color: #00c853","SELL":"color: #ff5252",
                    "SELL_HALF":"color: #ff8a65","HOLD":"color: #9e9e9e"}.get(val,"")

        st.dataframe(df_show.style.map(colour_action, subset=["Action"]),
                     use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download Trade Log (CSV)",
                           data=df_show.to_csv(index=False),
                           file_name="trade_history.csv", mime="text/csv")
