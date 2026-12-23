import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Nifty 50 Stock Risk & Return Dashboard", layout="wide")

STOCKS = pd.DataFrame([
    {"Ticker": "RELIANCE.NS", "Company": "Reliance Industries", "Sector": "Energy & Retail", "Is_Benchmark": "No"},
    {"Ticker": "TCS.NS", "Company": "Tata Consultancy Services", "Sector": "IT", "Is_Benchmark": "No"},
    {"Ticker": "INFY.NS", "Company": "Infosys", "Sector": "IT", "Is_Benchmark": "No"},
    {"Ticker": "HDFCBANK.NS", "Company": "HDFC Bank", "Sector": "Banking", "Is_Benchmark": "No"},
    {"Ticker": "ICICIBANK.NS", "Company": "ICICI Bank", "Sector": "Banking", "Is_Benchmark": "No"},
    {"Ticker": "M&M.NS", "Company": "Mahindra & Mahindra", "Sector": "Auto", "Is_Benchmark": "No"},
    {"Ticker": "SUNPHARMA.NS", "Company": "Sun Pharma", "Sector": "Pharma", "Is_Benchmark": "No"},
    {"Ticker": "ITC.NS", "Company": "ITC Limited", "Sector": "FMCG", "Is_Benchmark": "No"},
    {"Ticker": "BHARTIARTL.NS", "Company": "Bharti Airtel", "Sector": "Telecom", "Is_Benchmark": "No"},
    {"Ticker": "LT.NS", "Company": "Larsen & Toubro", "Sector": "Infrastructure", "Is_Benchmark": "No"},
    {"Ticker": "^NSEI", "Company": "Nifty 50 Index", "Sector": "Benchmark", "Is_Benchmark": "Yes"},
])

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def build_metrics(close_df: pd.DataFrame) -> pd.DataFrame:
    nifty_ret = close_df["^NSEI"].pct_change()
    rows = []
    for col in close_df.columns:
        s = close_df[col].dropna()
        ret = s.pct_change()
        temp = pd.DataFrame({
            "Date": s.index,
            "Ticker": col,
            "Close": s.values,
            "Daily_Return": ret.values,
            "SMA_50": s.rolling(50).mean().values,
            "SMA_200": s.rolling(200).mean().values,
            "RSI_14": compute_rsi(s, 14).values,
            "Rolling_Vol_21d": (ret.rolling(21).std() * np.sqrt(252)).values,
        })
        temp["Peak"] = temp["Close"].cummax()
        temp["Drawdown"] = (temp["Close"] / temp["Peak"]) - 1
        temp["Corr_Nifty_60d"] = temp["Daily_Return"].rolling(60).corr(nifty_ret.reindex(s.index))
        rows.append(temp)
    return pd.concat(rows, ignore_index=True).dropna(subset=["Daily_Return"])

def generate_fallback_prices() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start="2021-01-01", end=pd.Timestamp.today().normalize())
    n = len(dates)
    market_shocks = rng.normal(0.0005, 0.009, n)
    configs = {
        "^NSEI": (14000, 1.00, 0.004),
        "RELIANCE.NS": (980, 1.15, 0.011),
        "TCS.NS": (2900, 0.85, 0.010),
        "INFY.NS": (1260, 0.95, 0.012),
        "HDFCBANK.NS": (1420, 1.05, 0.010),
        "ICICIBANK.NS": (540, 1.20, 0.011),
        "M&M.NS": (750, 1.25, 0.014),
        "SUNPHARMA.NS": (590, 0.65, 0.011),
        "ITC.NS": (210, 0.60, 0.009),
        "BHARTIARTL.NS": (520, 0.90, 0.011),
        "LT.NS": (1320, 1.15, 0.012),
    }
    data = {}
    for ticker, (start_px, beta, idio_vol) in configs.items():
        daily_ret = beta * market_shocks + rng.normal(0.0002, idio_vol, n)
        data[ticker] = start_px * np.cumprod(1 + daily_ret)
    return pd.DataFrame(data, index=dates)

@st.cache_data(ttl=3600)
def load_market_data():
    tickers = STOCKS["Ticker"].tolist()
    try:
        raw = yf.download(tickers, start="2021-01-01", auto_adjust=True, threads=False, progress=False)["Close"]
        if raw.empty or raw.dropna(how="all").empty:
            raise ValueError("Empty response from Yahoo Finance")
        return build_metrics(raw), "Live Yahoo Finance NSE Data"
    except Exception as exc:
        fallback_close = generate_fallback_prices()
        return build_metrics(fallback_close), f"Offline Backup Dataset ({type(exc).__name__})"

prices, data_source = load_market_data()
df_all = prices.merge(STOCKS, on="Ticker").sort_values(["Ticker", "Date"])

st.title("Nifty 50 Stock Price Change, Risk & Portfolio Simulator")
st.info(f"Data Source: **{data_source}**")

# Sidebar Controls
st.sidebar.header("Dashboard Filters")
admin_pin = st.sidebar.text_input("Admin PIN (Live Fetch)", type="password", help="Enter PIN to force fresh Yahoo Finance download")
if admin_pin == "2026":
    if st.sidebar.button("Retry Live Download"):
        st.cache_data.clear()
        st.rerun()
else:
    st.sidebar.caption("Showing cached/live market data.")

min_date, max_date = df_all["Date"].min().date(), df_all["Date"].max().date()


min_date, max_date = df_all["Date"].min().date(), df_all["Date"].max().date()
date_range = st.sidebar.date_input("Select Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
if len(date_range) == 2:
    df_all = df_all[(df_all["Date"].dt.date >= date_range[0]) & (df_all["Date"].dt.date <= date_range[1])]

# 1-Click Sector Filter (always keeps Nifty 50 Index for Beta & Benchmark comparisons)
available_sectors = sorted(STOCKS[STOCKS["Is_Benchmark"] == "No"]["Sector"].unique().tolist())
selected_sectors = st.sidebar.multiselect(
    "Filter by Sector",
    options=available_sectors,
    default=available_sectors,
    help="Filters stocks across all tabs while keeping Nifty 50 Index as the benchmark.",
)

if not selected_sectors:
    st.warning("Please select at least one sector in the sidebar.")
    st.stop()

df = df_all[(df_all["Sector"].isin(selected_sectors)) | (df_all["Is_Benchmark"] == "Yes")].copy()

selected_company = st.sidebar.selectbox("Focus Stock / Index (Tab 1)", df["Company"].unique())
risk_free_rate = st.sidebar.slider("Risk-Free Rate (%)", 4.0, 9.0, 6.5, 0.5) / 100

# Summary Scorecard
nifty_df = df[df["Ticker"] == "^NSEI"].set_index("Date")["Daily_Return"]
summary_rows = []
for ticker, grp in df.groupby("Ticker"):
    grp = grp.sort_values("Date")
    total_ret = (grp["Close"].iloc[-1] / grp["Close"].iloc[0]) - 1
    days = (grp["Date"].iloc[-1] - grp["Date"].iloc[0]).days
    cagr = (1 + total_ret) ** (365.25 / max(days, 1)) - 1
    ann_vol = grp["Daily_Return"].std() * np.sqrt(252)
    sharpe = (cagr - risk_free_rate) / ann_vol if ann_vol > 0 else 0
    aligned = pd.concat([grp.set_index("Date")["Daily_Return"], nifty_df], axis=1).dropna()
    aligned.columns = ["stock", "nifty"]
    beta = aligned["stock"].cov(aligned["nifty"]) / aligned["nifty"].var() if len(aligned) > 10 else np.nan
    pct_from_52w = (grp["Close"].iloc[-1] / grp["Close"].tail(252).max()) - 1

    summary_rows.append({
        "Company": grp["Company"].iloc[0],
        "Sector": grp["Sector"].iloc[0],
        "Latest Close (₹)": round(grp["Close"].iloc[-1], 2),
        "Total Return (%)": round(total_ret * 100, 2),
        "CAGR (%)": round(cagr * 100, 2),
        "Ann. Volatility (%)": round(ann_vol * 100, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Beta vs Nifty": round(beta, 2),
        "Max Drawdown (%)": round(grp["Drawdown"].min() * 100, 2),
        "From 52W High (%)": round(pct_from_52w * 100, 2),
    })

summary_df = pd.DataFrame(summary_rows)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Single Stock & RSI",
    "2. Portfolio Risk & Correlation",
    "3. What-If ₹ Portfolio & SIP Simulator",
    "4. Strategy Backtester"
])

with tab1:
    sub = df[df["Company"] == selected_company].sort_values("Date")
    latest = sub.iloc[-1]
    regime = "Bullish (50 > 200 SMA)" if pd.notna(latest["SMA_200"]) and latest["SMA_50"] > latest["SMA_200"] else "Bearish / Neutral"
    rsi_val = latest["RSI_14"]
    rsi_tag = "Overbought (>70)" if rsi_val > 70 else ("Oversold (<30)" if rsi_val < 30 else "Neutral (30-70)")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Latest Close", f"₹{latest['Close']:,.2f}", f"{latest['Daily_Return']*100:.2f}%")
    c2.metric("14-Day RSI", f"{rsi_val:.1f}" if pd.notna(rsi_val) else "N/A", rsi_tag)
    c3.metric("Max Drawdown", f"{sub['Drawdown'].min()*100:.2f}%")
    c4.metric("21d Volatility", f"{latest['Rolling_Vol_21d']*100:.2f}%" if pd.notna(latest["Rolling_Vol_21d"]) else "N/A")
    c5.metric("Trend Regime", regime)

    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=sub["Date"], y=sub["Close"], name="Close"))
    fig_price.add_trace(go.Scatter(x=sub["Date"], y=sub["SMA_50"], name="50-Day SMA"))
    fig_price.add_trace(go.Scatter(x=sub["Date"], y=sub["SMA_200"], name="200-Day SMA"))
    fig_price.update_layout(title=f"{selected_company} — Price & Moving Averages", height=380)
    st.plotly_chart(fig_price, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_dd = px.area(sub, x="Date", y="Drawdown", title=f"{selected_company} — Drawdown from Peak")
        fig_dd.update_yaxes(tickformat=".0%")
        fig_dd.update_layout(height=300)
        st.plotly_chart(fig_dd, use_container_width=True)
    with col_b:
        fig_rsi = px.line(sub, x="Date", y="RSI_14", title=f"{selected_company} — 14-Day RSI Momentum")
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
        fig_rsi.update_layout(height=300, yaxis_range=[0, 100])
        st.plotly_chart(fig_rsi, use_container_width=True)

with tab2:
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
    st.download_button(
        label="Download Risk Scorecard (CSV)",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="nifty50_risk_scorecard.csv",
        mime="text/csv",
    )
    col1, col2 = st.columns(2)
    with col1:
        fig_scatter = px.scatter(summary_df, x="Ann. Volatility (%)", y="CAGR (%)", color="Sector", text="Company", title="Risk vs. Return")
        fig_scatter.update_traces(textposition="top center")
        st.plotly_chart(fig_scatter, use_container_width=True)
    with col2:
        corr = df.pivot(index="Date", columns="Company", values="Daily_Return").corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Return Correlation"), use_container_width=True)

with tab3:
    st.subheader("What-If Portfolio Backtester (Equal-Weight Basket vs. Nifty 50)")
    filtered_non_bench = df[df["Is_Benchmark"] == "No"]["Company"].unique().tolist()
    chosen_stocks = st.multiselect("Pick Stocks for Your Custom Basket", filtered_non_bench, default=filtered_non_bench[:3])
    col_in1, col_in2 = st.columns(2)
    lump_sum = col_in1.number_input("Initial Lump Sum Investment (₹)", min_value=5000, max_value=10000000, value=100000, step=5000)
    monthly_sip = col_in2.number_input("Additional Monthly SIP (₹)", min_value=0, max_value=500000, value=5000, step=1000)

    if chosen_stocks:
        pivot_ret = df.pivot(index="Date", columns="Company", values="Daily_Return").dropna()
        basket_ret = pivot_ret[chosen_stocks].mean(axis=1)
        bench_ret = pivot_ret["Nifty 50 Index"]

        is_month_start = basket_ret.index.to_series().dt.to_period("M").ne(
            basket_ret.index.to_series().dt.to_period("M").shift(1)
        )
        is_month_start.iloc[0] = False

        basket_val, bench_val, invested_val = [], [], []
        b_curr, n_curr, inv_curr = float(lump_sum), float(lump_sum), float(lump_sum)

        for r_b, r_n, add_sip in zip(basket_ret, bench_ret, is_month_start):
            if add_sip and monthly_sip > 0:
                b_curr += monthly_sip
                n_curr += monthly_sip
                inv_curr += monthly_sip
            b_curr *= (1 + r_b)
            n_curr *= (1 + r_n)
            basket_val.append(b_curr)
            bench_val.append(n_curr)
            invested_val.append(inv_curr)

        sim_df = pd.DataFrame({
            "Date": basket_ret.index,
            "Your Custom Basket (₹)": basket_val,
            "Nifty 50 Benchmark (₹)": bench_val,
            "Total Cash Invested (₹)": invested_val,
        })

        k1, k2, k3 = st.columns(3)
        k1.metric("Total Cash Invested", f"₹{inv_curr:,.0f}")
        k2.metric("Custom Basket Final Value", f"₹{b_curr:,.0f}", f"{((b_curr / inv_curr) - 1)*100:.1f}% vs Cash")
        k3.metric("Nifty 50 Final Value", f"₹{n_curr:,.0f}", f"{((b_curr - n_curr) / n_curr)*100:+.1f}% vs Nifty")

        fig_sim = px.line(
            sim_df,
            x="Date",
            y=["Your Custom Basket (₹)", "Nifty 50 Benchmark (₹)", "Total Cash Invested (₹)"],
            title="Wealth Growth Comparison: Custom Stock Basket vs. Nifty 50",
        )
        st.plotly_chart(fig_sim, use_container_width=True)
    else:
        st.warning("Select at least one stock above to run the simulation.")

with tab4:
    try:
        st.subheader("🎯 Offline Trading Strategy Backtester (With Stop-Loss & Win Rate)")
        st.caption("Apne saved offline data par strategies + Stop-Loss test karein — koi live API call nahi hogi.")

        # 1. Stock, Strategy, aur Capital Controls
        col_s1, col_s2, col_s3 = st.columns(3)

        with col_s1:
            companies_list = df["Company"].dropna().unique().tolist()
            default_idx = companies_list.index(selected_company) if selected_company in companies_list else 0
            bt_company = st.selectbox("Company Chunein", companies_list, index=default_idx, key="bt_comp")

        with col_s2:
            strategy_type = st.selectbox(
                "Strategy Chunein",
                ["RSI Mean Reversion (RSI_14)", "SMA Crossover (Fast vs Slow SMA)"],
                key="bt_strat"
            )

        with col_s3:
            initial_cap = st.number_input("Initial Capital (₹)", min_value=10000, value=100000, step=10000, key="bt_cap")

        # Selected company ka clean data nikalna
        bt_df = df[df["Company"] == bt_company].sort_values("Date").copy().reset_index(drop=True)
        bt_df["Raw_Signal"] = 0

        # 2. Strategy Rules & Stop-Loss Slider
        if "RSI" in strategy_type:
            c_p1, c_p2, c_p3 = st.columns(3)
            buy_rsi = c_p1.slider("Buy Jab 14-Day RSI Niche Ho (<)", 15, 45, 30, key="bt_buy_rsi")
            sell_rsi = c_p2.slider("Sell Jab 14-Day RSI Upar Ho (>)", 55, 85, 70, key="bt_sell_rsi")
            stop_loss_pct = c_p3.slider("Stop-Loss % (0 = Off)", 0.0, 20.0, 5.0, step=0.5, key="bt_sl_rsi")

            bt_df.loc[bt_df["RSI_14"] < buy_rsi, "Raw_Signal"] = 1
            bt_df.loc[bt_df["RSI_14"] > sell_rsi, "Raw_Signal"] = -1

        else:
            c_p1, c_p2, c_p3 = st.columns(3)
            short_win = c_p1.slider("Fast SMA (Days)", 5, 50, 20, key="bt_fast_sma")
            long_win = c_p2.slider("Slow SMA (Days)", 20, 200, 50, key="bt_slow_sma")
            stop_loss_pct = c_p3.slider("Stop-Loss % (0 = Off)", 0.0, 20.0, 5.0, step=0.5, key="bt_sl_sma")

            bt_df["Fast_SMA"] = bt_df["Close"].rolling(window=short_win).mean()
            bt_df["Slow_SMA"] = bt_df["Close"].rolling(window=long_win).mean()

            bt_df.loc[bt_df["Fast_SMA"] > bt_df["Slow_SMA"], "Raw_Signal"] = 1
            bt_df.loc[bt_df["Fast_SMA"] < bt_df["Slow_SMA"], "Raw_Signal"] = -1

        # 3. Trade Simulation Loop (Entry, Exit, Stop-Loss, aur Win/Loss track karne ke liye)
        positions = []
        exit_reasons = []
        trade_returns = []  # Har completed trade ka profit/loss % store karega
        in_trade = False
        entry_price = 0.0

        for i in range(len(bt_df)):
            price = bt_df.loc[i, "Close"]
            sig = bt_df.loc[i, "Raw_Signal"]
            reason = ""

            if not in_trade:
                if sig == 1:
                    in_trade = True
                    entry_price = price
                    reason = "BUY"
            else:
                sl_triggered = (stop_loss_pct > 0) and (price <= entry_price * (1 - stop_loss_pct / 100.0))
                if sl_triggered:
                    trade_returns.append((price - entry_price) / entry_price)
                    in_trade = False
                    entry_price = 0.0
                    reason = "STOP_LOSS"
                elif sig == -1:
                    trade_returns.append((price - entry_price) / entry_price)
                    in_trade = False
                    entry_price = 0.0
                    reason = "SELL"

            positions.append(1 if in_trade else 0)
            exit_reasons.append(reason)

        bt_df["Position"] = positions
        bt_df["Action"] = exit_reasons

        # Win Rate % Calculation
        total_closed_trades = len(trade_returns)
        winning_trades = sum(1 for r in trade_returns if r > 0)
        win_rate_pct = (winning_trades / total_closed_trades * 100) if total_closed_trades > 0 else 0.0

        # 4. Returns Calculation (Next-day execution to avoid look-ahead bias)
        bt_df["Market_Return"] = bt_df["Close"].pct_change().fillna(0)
        bt_df["Strategy_Return"] = bt_df["Market_Return"] * bt_df["Position"].shift(1).fillna(0)

        bt_df["Buy_Hold_Value"] = initial_cap * (1 + bt_df["Market_Return"]).cumprod()
        bt_df["Strategy_Value"] = initial_cap * (1 + bt_df["Strategy_Return"]).cumprod()

        buys = bt_df[bt_df["Action"] == "BUY"]
        sells = bt_df[bt_df["Action"] == "SELL"]
        sl_hits = bt_df[bt_df["Action"] == "STOP_LOSS"]

        # 5. Performance Scorecard (Ab 5 Columns ke saath)
        final_strat = bt_df["Strategy_Value"].iloc[-1]
        final_bh = bt_df["Buy_Hold_Value"].iloc[-1]
        strat_ret_pct = ((final_strat - initial_cap) / initial_cap) * 100
        bh_ret_pct = ((final_bh - initial_cap) / initial_cap) * 100
        strat_dd = ((bt_df["Strategy_Value"] / bt_df["Strategy_Value"].cummax()) - 1).min() * 100

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Strategy Final Value", f"₹{final_strat:,.0f}", f"{strat_ret_pct:.2f}%")
        m2.metric("Buy & Hold Value", f"₹{final_bh:,.0f}", f"{bh_ret_pct:.2f}%")
        m3.metric("Win Rate %", f"{win_rate_pct:.1f}%", f"{winning_trades}/{total_closed_trades} Wins")
        m4.metric("Strategy Max Drawdown", f"{strat_dd:.2f}%")
        m5.metric("Buys / Sells / SL", f"{len(buys)} / {len(sells)} / {len(sl_hits)}")

        # 6. Equity Curve Chart
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=bt_df["Date"], y=bt_df["Strategy_Value"], name="Strategy Portfolio (₹)", line=dict(color="#00CC96", width=2.5)))
        fig_eq.add_trace(go.Scatter(x=bt_df["Date"], y=bt_df["Buy_Hold_Value"], name="Buy & Hold (₹)", line=dict(color="#636EFA", width=2, dash="dash")))
        fig_eq.update_layout(title=f"{bt_company}: Strategy (SL: {stop_loss_pct}%) vs Buy & Hold", xaxis_title="Date", yaxis_title="Portfolio Value (₹)", hovermode="x unified")
        st.plotly_chart(fig_eq, use_container_width=True)

        # 7. Buy, Sell & Stop-Loss Signal Chart
        fig_sig = go.Figure()
        fig_sig.add_trace(go.Scatter(x=bt_df["Date"], y=bt_df["Close"], name="Close Price", line=dict(color="lightgray", width=1.5)))
        fig_sig.add_trace(go.Scatter(x=buys["Date"], y=buys["Close"], mode="markers", name="BUY Signal", marker=dict(symbol="triangle-up", size=11, color="green")))
        fig_sig.add_trace(go.Scatter(x=sells["Date"], y=sells["Close"], mode="markers", name="SELL Signal", marker=dict(symbol="triangle-down", size=11, color="red")))
        fig_sig.add_trace(go.Scatter(x=sl_hits["Date"], y=sl_hits["Close"], mode="markers", name="Stop-Loss Exit", marker=dict(symbol="x", size=11, color="orange")))
        fig_sig.update_layout(title=f"{bt_company}: Historical Buy, Sell & Stop-Loss Markers", xaxis_title="Date", yaxis_title="Price (₹)", hovermode="x unified")
        st.plotly_chart(fig_sig, use_container_width=True)

    except Exception as e:
        st.error(f"Strategy Backtester mein ek minor issue aaya: {e}")



