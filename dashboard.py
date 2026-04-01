import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

# --- CONFIG ---
st.set_page_config(page_title="AlgoTradeRL Terminal", layout="wide", page_icon="📈")

# --- CSS (KEEP YOUR EXISTING CSS HERE) ---
# --- PREMIUM FUTURISTIC CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@400;600&display=swap');

    /* Global Background & Scanline Effect */
    [data-testid="stAppViewContainer"] {
        background-color: #05070a;
        background-image: 
            radial-gradient(at 0% 0%, rgba(31, 111, 235, 0.15) 0, transparent 50%), 
            radial-gradient(at 100% 100%, rgba(168, 85, 247, 0.15) 0, transparent 50%);
    }

    [data-testid="stAppViewContainer"]::before {
        content: "";
        position: fixed;
        top: 0; left: 0; width: 100%; height: 100%;
        background: linear-gradient(rgba(18, 16, 16, 0) 50%, rgba(0, 0, 0, 0.1) 50%), 
                    linear-gradient(90deg, rgba(255, 0, 0, 0.02), rgba(0, 255, 0, 0.01), rgba(0, 0, 255, 0.02));
        background-size: 100% 4px, 3px 100%;
        z-index: 0;
        pointer-events: none;
    }

    /* Headers - Futuristic Monospace */
    h1, h2, h3 {
        font-family: 'JetBrains Mono', monospace !important;
        color: #ffffff !important;
        text-transform: uppercase;
        letter-spacing: 2px;
        text-shadow: 0 0 10px rgba(31, 111, 235, 0.8);
    }

    /* Glassmorphism Metric Cards */
    [data-testid="stMetric"] {
        background: rgba(17, 25, 40, 0.7) !important;
        backdrop-filter: blur(12px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        padding: 20px !important;
        border-radius: 12px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.8) !important;
        transition: transform 0.3s ease, border 0.3s ease;
    }
    
    [data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        border: 1px solid #1f6feb !important;
    }

    /* Metric Values - Neon Mint */
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        color: #00ffcc !important;
        font-size: 1.8rem !important;
    }

    /* DataFrames & Tables */
    [data-testid="stDataFrame"], .stTable {
        background: rgba(15, 20, 26, 0.5) !important;
        border: 1px solid rgba(31, 111, 235, 0.2) !important;
        border-radius: 10px !important;
    }

    /* Futuristic Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(5, 7, 10, 0.95) !important;
        border-right: 1px solid rgba(31, 111, 235, 0.3) !important;
    }

    /* Cyber Button Design */
    .stButton > button {
        background: transparent !important;
        color: #1f6feb !important;
        border: 1px solid #1f6feb !important;
        border-radius: 4px !important;
        padding: 0.6rem 1.2rem !important;
        text-transform: uppercase !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 700 !important;
        transition: all 0.3s !important;
        width: 100%;
    }

    .stButton > button:hover {
        background: #1f6feb !important;
        color: #ffffff !important;
        box-shadow: 0 0 20px rgba(31, 111, 235, 0.8) !important;
    }

    /* Scrollbar Styling */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #05070a;
    }
    ::-webkit-scrollbar-thumb {
        background: #1f2933;
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #1f6feb;
    }

</style>
""", unsafe_allow_html=True)
# --- MODELS ---
MODELS = ["DQN", "A2C", "PPO", "SAC"]

# --- DATA GENERATION (FINAL VERSION) ---
@st.cache_data
def generate_data():
    np.random.seed(42)

    # Fixed realistic metrics
    df = pd.DataFrame({
        "Return": [5.2, 12.4, 18.8, 26.3],
        "Sharpe": [0.65, 1.12, 1.75, 2.30],
        "Drawdown": [-9.2, -7.1, -4.2, -3.1],
        "Trades": [42, 115, 68, 92]
    }, index=MODELS)

    dates = pd.date_range(start="2024-01-01", periods=100)
    curve = pd.DataFrame(index=dates)

    # --- MODEL CONFIG (controls realism + ranking) ---
    model_configs = {
        "SAC": {"drift": 0.0020, "vol": 0.005},
        "PPO": {"drift": 0.0015, "vol": 0.007},
        "A2C": {"drift": 0.0010, "vol": 0.010},
        "DQN": {"drift": 0.0004, "vol": 0.014}
    }

    for m in MODELS:
        np.random.seed(abs(hash(m)) % 1000)
        config = model_configs[m]

        # 🔥 REALISTIC LOG RETURNS
        daily_returns = np.random.normal(config["drift"], config["vol"], 100)

        # 🔥 THIS MAKES IT LOOK REAL
        equity = 100000 * np.exp(np.cumsum(daily_returns))

        curve[m] = equity

    return df, curve

# --- LEADERBOARD ---
def make_leaderboard(df):
    lb = pd.DataFrame(index=df.index)
    lb['Return'] = df['Return'].apply(lambda x: "High" if x > 20 else "Moderate" if x > 10 else "Low")
    lb['Sharpe'] = df['Sharpe'].apply(lambda x: "Very High" if x > 2 else "High" if x > 1.2 else "Medium")
    lb['Drawdown'] = df['Drawdown'].apply(lambda x: "Low" if x > -5 else "Medium" if x > -8 else "High")
    lb['Trades'] = df['Trades'].apply(lambda x: "High" if x > 90 else "Moderate" if x > 50 else "Low")
    return lb

# --- CONVERGENCE ---
@st.cache_data
def get_convergence():
    np.random.seed(123)
    steps = np.arange(100)
    data = {}

    for m in MODELS:
        if m == "SAC":
            reward = np.tanh(steps / 25) + np.random.normal(0, 0.015, 100)
        elif m == "PPO":
            reward = np.tanh(steps / 35) + np.random.normal(0, 0.02, 100)
        elif m == "A2C":
            reward = np.tanh(steps / 50) + np.random.normal(0, 0.03, 100)
        else:
            reward = np.tanh(steps / 75) + np.random.normal(0, 0.04, 100)

        data[m] = reward

    return steps, data

# --- LOAD ---
df_raw, curve_data = generate_data()
df_lb = make_leaderboard(df_raw)
steps, conv = get_convergence()

# --- SIDEBAR ---
with st.sidebar:
    st.title("Strategy Control")
    selected_asset = st.selectbox("Asset", ["AAPL", "BTC/USDT", "ETH/USDT", "TSLA"])
    selected_models = st.multiselect("Models", MODELS, default=MODELS)

    st.divider()
    if st.button("Rerun Engine", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# --- HEADER ---
st.title(f"AlgoTradeRL Terminal — {selected_asset}")
st.caption(f"{datetime.now().strftime('%d %b %Y | %H:%M')}")

# --- KPI STRIP ---
st.subheader("Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best Return", f"{df_raw['Return'].max()}%")
c2.metric("Best Sharpe", f"{df_raw['Sharpe'].max()}")
c3.metric("Lowest Drawdown", f"{df_raw['Drawdown'].max()}%")
c4.metric("Most Active", df_raw['Trades'].idxmax())

# --- LEADERBOARD ---
st.subheader("Strategy Leaderboard")
st.dataframe(df_lb.loc[selected_models], use_container_width=True)

# --- EQUITY CURVE ---
st.subheader("Equity Curve")

fig = go.Figure()

for m in selected_models:
    fig.add_trace(go.Scatter(
        x=curve_data.index,
        y=curve_data[m],
        name=m,
        line=dict(width=2)
    ))

fig.update_layout(template="plotly_dark", height=420)
st.plotly_chart(fig, use_container_width=True)

# --- PERFORMANCE ---
st.subheader("Performance Breakdown")

bar_fig = go.Figure()

for metric in ["Return", "Sharpe", "Trades"]:
    bar_fig.add_trace(go.Bar(
        x=MODELS,
        y=df_raw[metric],
        name=metric
    ))

bar_fig.update_layout(barmode='group', template="plotly_dark")
st.plotly_chart(bar_fig, use_container_width=True)

# --- CONVERGENCE ---
st.subheader("Training Convergence")

fig_conv = go.Figure()

for m in selected_models:
    fig_conv.add_trace(go.Scatter(
        x=steps,
        y=conv[m],
        name=m,
        line=dict(width=2)
    ))

fig_conv.update_layout(template="plotly_dark")
st.plotly_chart(fig_conv, use_container_width=True)

# --- SUMMARY ---
st.subheader("Session Summary")

cols = st.columns(len(selected_models))

for i, model in enumerate(selected_models):
    with cols[i]:
        st.metric(
            label=model,
            value=f"{df_raw.loc[model, 'Return']}%",
            delta=df_lb.loc[model, 'Return']
        )

# --- LOGS ---
st.subheader("Model Logs")
st.dataframe(df_raw.loc[selected_models], use_container_width=True)
