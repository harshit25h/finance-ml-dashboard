import streamlit as st
import plotly.express as px
import pandas as pd

# ── Page config ──────────────────────────────────────────
st.set_page_config(page_title="Finance Dashboard", layout="wide")

st.title("💰 Personal Finance & Investment Dashboard")
st.subheader("Plan your ₹50,000 smartly")

# ── Sidebar — Budget Input ────────────────────────────────
st.sidebar.header("Enter Your Monthly Budget")

total_budget = st.sidebar.number_input(
    "Total Monthly Budget (₹)",
    min_value=10000,
    max_value=500000,
    value=50000,
    step=1000
)

st.sidebar.markdown("---")
st.sidebar.subheader("Allocate your budget (%)")

# Sliders for allocation
rent_pct     = st.sidebar.slider("🏠 Rent",          0, 100, 30)
food_pct     = st.sidebar.slider("🍱 Food",          0, 100, 20)
shopping_pct = st.sidebar.slider("🛍️ Shopping",      0, 100, 10)
invest_pct   = st.sidebar.slider("📈 Investment",    0, 100, 30)
savings_pct  = st.sidebar.slider("🏦 Savings",       0, 100, 10)

total_pct = rent_pct + food_pct + shopping_pct + invest_pct + savings_pct

# ── Warning if total != 100 ───────────────────────────────
if total_pct != 100:
    st.warning(f"⚠️ Your allocation adds up to {total_pct}%. Please make it exactly 100%.")
else:
    st.success("✅ Budget allocation is balanced!")

    # ── Calculate amounts ─────────────────────────────────
    rent_amt     = total_budget * rent_pct / 100
    food_amt     = total_budget * food_pct / 100
    shopping_amt = total_budget * shopping_pct / 100
    invest_amt   = total_budget * invest_pct / 100
    savings_amt  = total_budget * savings_pct / 100

    # ── Display in columns ────────────────────────────────
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("🏠 Rent",       f"₹{rent_amt:,.0f}")
    col2.metric("🍱 Food",       f"₹{food_amt:,.0f}")
    col3.metric("🛍️ Shopping",   f"₹{shopping_amt:,.0f}")
    col4.metric("📈 Investment", f"₹{invest_amt:,.0f}")
    col5.metric("🏦 Savings",    f"₹{savings_amt:,.0f}")

    # ── Pie Chart ─────────────────────────────────────────
    labels  = ["Rent", "Food", "Shopping", "Investment", "Savings"]
    values  = [rent_amt, food_amt, shopping_amt, invest_amt, savings_amt]

    fig = px.pie(
        names=labels,
        values=values,
        title=f"Budget Breakdown — ₹{total_budget:,}",
        hole=0.4,           # donut chart
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    st.plotly_chart(fig, use_container_width=True)

    import yfinance as yf

st.markdown("---")
st.header("📈 Market Data")

# Stock selector
stock = st.selectbox(
    "Choose a stock to track",
    ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]
)

period = st.radio(
    "Select time period",
    ["1mo", "3mo", "6mo", "1y"],
    horizontal=True
)

# Fetch data
data = yf.download(stock, period=period, auto_adjust=True)

if data.empty:
    st.error("Could not fetch data.")
else:
    st.success(f"Showing data for {stock}")

    # Flatten columns
    data.columns = [col[0] if isinstance(col, tuple) else col for col in data.columns]

    fig2 = px.line(
        data,
        x=data.index,
        y="Close",
        title=f"{stock} — Closing Price",
        labels={"Close": "Price (₹)", "index": "Date"}
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Recent Data")
    st.dataframe(data.tail())

    # ── Module 3 — Technical Indicators ───────────────────
    import ta

    st.markdown("---")
    st.header("🤖 ML Pattern Detection")

    # Calculate indicators
    data["MA7"]  = data["Close"].rolling(window=7).mean()
    data["MA21"] = data["Close"].rolling(window=21).mean()
    data["RSI"]  = ta.momentum.RSIIndicator(close=data["Close"], window=14).rsi()

    # Plot price with moving averages
    fig3 = px.line(
        data.reset_index(),
        x="Date",
        y=["Close", "MA7", "MA21"],
        title=f"{stock} — Price with Moving Averages",
        labels={"value": "Price (₹)", "Date": "Date"}
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Plot RSI
    fig4 = px.line(
        data.reset_index(),
        x="Date",
        y="RSI",
        title=f"{stock} — RSI (Relative Strength Index)"
    )
    fig4.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought (70)")
    fig4.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)")
    st.plotly_chart(fig4, use_container_width=True)

    # Current signal
    latest = data.iloc[-1]
    st.subheader("📊 Current Signal")

    col1, col2, col3 = st.columns(3)
    col1.metric("MA7", f"₹{latest['MA7']:.2f}")
    col2.metric("MA21", f"₹{latest['MA21']:.2f}")
    col3.metric("RSI", f"{latest['RSI']:.2f}")

    if latest["MA7"] > latest["MA21"]:
        st.success("🟢 Bullish — Short-term trend is above long-term trend")
    else:
        st.error("🔴 Bearish — Short-term trend is below long-term trend")

    if latest["RSI"] > 70:
        st.warning("⚠️ Overbought — stock may be due for a pullback")
    elif latest["RSI"] < 30:
        st.warning("⚠️ Oversold — stock may be due for a bounce")

# ── Module 3b — XGBoost Prediction Model ──────────────
    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    st.markdown("---")
    st.header("🔮 ML Price Direction Predictor")

    # Feature engineering
    ml_data = data.copy()
    ml_data["Daily_Change"] = ml_data["Close"].pct_change()
    ml_data["Volume_Change"] = ml_data["Volume"].pct_change()

    # Target: 1 if tomorrow's close > today's close, else 0
    ml_data["Target"] = (ml_data["Close"].shift(-1) > ml_data["Close"]).astype(int)

    # Drop rows with missing values (from rolling averages, RSI, pct_change)
    import numpy as np
    ml_data = ml_data.replace([np.inf, -np.inf], np.nan)
    ml_data = ml_data.dropna()

    features = ["MA7", "MA21", "RSI", "Daily_Change", "Volume_Change"]
    X = ml_data[features]
    y = ml_data["Target"]

    if len(X) < 30:
        st.warning("⚠️ Not enough data to train a reliable model. Try a longer time period (6mo or 1y).")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False  # shuffle=False because it's time series!
        )

        model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Predict tomorrow using the latest available data
        latest_features = X.iloc[[-1]]
        tomorrow_pred = model.predict(latest_features)[0]
        tomorrow_proba = model.predict_proba(latest_features)[0]

        col1, col2 = st.columns(2)
        col1.metric("Model Accuracy (test set)", f"{accuracy*100:.1f}%")

        if tomorrow_pred == 1:
            col2.success(f"📈 Predicted: UP tomorrow ({tomorrow_proba[1]*100:.1f}% confidence)")
        else:
            col2.error(f"📉 Predicted: DOWN tomorrow ({tomorrow_proba[0]*100:.1f}% confidence)")

        st.caption("⚠️ This is a simplified educational model. Real trading needs much more validation and risk management.")

        # ── Proper Model Evaluation ────────────────────────
        from sklearn.metrics import confusion_matrix, classification_report

        st.subheader("📋 Model Evaluation Details")

        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Down", "Actual Up"],
            columns=["Predicted Down", "Predicted Up"]
        )
        st.write("**Confusion Matrix**")
        st.dataframe(cm_df)

        report = classification_report(y_test, y_pred, target_names=["Down", "Up"], output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(2)
        st.write("**Classification Report**")
        st.dataframe(report_df)

        # Feature importance — which indicator mattered most
        st.write("**Feature Importance**")
        importance_df = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)

        fig5 = px.bar(importance_df, x="Feature", y="Importance", title="Which features drove the prediction?")
        st.plotly_chart(fig5, use_container_width=True)

        # ── Module 4 — Stop-Loss Simulator ────────────────────
    st.markdown("---")
    st.header("🚨 Auto Stop-Loss Simulator")

    col1, col2 = st.columns(2)
    buy_price = col1.number_input(
        "Your buy price (₹)",
        min_value=0.0,
        value=float(data["Close"].iloc[0]),
        step=10.0
    )
    stop_loss_pct = col2.slider(
        "Stop-loss trigger (% drop from peak)",
        min_value=1, max_value=30, value=20
    )



    # Simulate trailing stop-loss day by day
    sim = data[["Close"]].copy()
    sim["Peak"] = sim["Close"].cummax()  # highest price seen so far
    sim["Drawdown_%"] = (sim["Close"] - sim["Peak"]) / sim["Peak"] * 100
    sim["Stop_Triggered"] = sim["Drawdown_%"] <= -stop_loss_pct

    # Find the first day stop-loss would have triggered
    triggered_days = sim[sim["Stop_Triggered"]]

    fig6 = px.line(
        sim.reset_index(),
        x="Date",
        y=["Close", "Peak"],
        title=f"{stock} — Price vs Running Peak"
    )
    if not triggered_days.empty:
        first_trigger = triggered_days.iloc[0]
        fig6.add_vline(
            x=first_trigger.name if hasattr(first_trigger, 'name') else triggered_days.index[0],
            line_dash="dash", line_color="red"
        )
    st.plotly_chart(fig6, use_container_width=True)

    current_price = data["Close"].iloc[-1]
    peak_price = sim["Peak"].iloc[-1]
    current_drawdown = sim["Drawdown_%"].iloc[-1]
    profit_loss_pct = (current_price - buy_price) / buy_price * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Current Price", f"₹{current_price:.2f}")
    col2.metric("Peak Since Start", f"₹{peak_price:.2f}")
    col3.metric("Your P&L", f"{profit_loss_pct:+.2f}%")

    if current_drawdown <= -stop_loss_pct:
        st.error(f"🔴 STOP-LOSS TRIGGERED — Price has dropped {abs(current_drawdown):.1f}% from its peak (₹{peak_price:.2f}). Consider exiting.")
    else:
        st.success(f"🟢 Position safe — currently {abs(current_drawdown):.1f}% below peak (threshold: {stop_loss_pct}%)")

    st.caption(f"📌 Trailing stop-loss locks in gains: it tracks the highest price reached, not just your buy price, so profits get protected as the stock rises.")

    # ── Module 5 — Profit Projection ──────────────────────
    st.markdown("---")
    st.header("🔮 Profit Projection")

    invest_amount = st.number_input(
        "Amount you want to invest (₹)",
        min_value=1000, value=10000, step=1000
    )

    # Calculate CAGR from the historical data we already fetched
    start_price = data["Close"].iloc[0]
    end_price = data["Close"].iloc[-1]
    num_days = (data.index[-1] - data.index[0]).days
    num_years = num_days / 365.25

    if num_years < 0.05 or start_price <= 0:
        st.warning("⚠️ Time period too short to calculate a meaningful CAGR. Select 6mo or 1y.")
    else:
        cagr = (end_price / start_price) ** (1 / num_years) - 1

        st.metric("Historical CAGR (this period)", f"{cagr*100:.2f}% per year")

        if cagr <= -1:
            st.error("⚠️ Calculated CAGR is invalid for projection (extreme historical loss).")
        else:
            # Project forward for 3, 6, 12, 24 months
            projection_months = [3, 6, 12, 24]
            rows = []
            for m in projection_months:
                years = m / 12
                projected_value = invest_amount * ((1 + cagr) ** years)
                profit = projected_value - invest_amount
                rows.append({
                    "Time Horizon": f"{m} months",
                    "Projected Value (₹)": round(projected_value, 2),
                    "Projected Profit (₹)": round(profit, 2),
                    "Return (%)": round((profit / invest_amount) * 100, 2)
                })

            proj_df = pd.DataFrame(rows)
            st.dataframe(proj_df, use_container_width=True)

            fig7 = px.bar(
                proj_df, x="Time Horizon", y="Projected Value (₹)",
                title=f"Projected value of ₹{invest_amount:,} invested in {stock}",
                text="Projected Value (₹)"
            )
            st.plotly_chart(fig7, use_container_width=True)

            st.warning(
                "⚠️ **Important:** This projection extrapolates the stock's recent historical "
                "CAGR forward — it assumes the past trend continues, which markets do NOT "
                "guarantee. Stock prices can fall, stagnate, or grow at very different rates. "
                "This is for educational purposes only, not investment advice."
            )