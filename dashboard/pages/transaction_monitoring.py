from pathlib import Path
import os
import subprocess
import sys
import pandas as pd
import streamlit as st
from fraudshield.common import ROOT

st.set_page_config(page_title="Transaction Monitoring · FraudShield", layout="wide")
st.title("Transaction Monitoring")
st.caption("SIMULATED REAL-TIME TRANSACTION REPLAY · local CSV replay, no Kafka or banking connection.")
if "fraudshield_replay_process" not in st.session_state:
    st.session_state.fraudshield_replay_process = None
process = st.session_state.fraudshield_replay_process
speed_label = st.selectbox("Replay speed", ["Fast · 0.05 s", "Normal · 0.5 s", "Slow · 1.5 s"])
interval = {"Fast · 0.05 s": 0.05, "Normal · 0.5 s": 0.5, "Slow · 1.5 s": 1.5}[speed_label]
limit = st.number_input("Transactions to replay", min_value=1, max_value=5000, value=100, step=50)
start_col, stop_col, state_col = st.columns([1, 1, 2])
if start_col.button("Start simulation", type="primary", disabled=bool(process and process.poll() is None)):
    live = ROOT / "data/gold/stream_predictions.live.csv"
    if live.exists():
        live.unlink()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    log_path = ROOT / "data/gold/simulation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "fraudshield.simulate", "--limit", str(int(limit)), "--interval", str(interval)],
        cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT,
    )
    log_file.close()
    st.session_state.fraudshield_replay_process = proc
    st.rerun()
process = st.session_state.fraudshield_replay_process
if stop_col.button("Stop simulation", disabled=not (process and process.poll() is None)):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.terminate()
    st.session_state.fraudshield_replay_process = None
    st.rerun()
process = st.session_state.fraudshield_replay_process
state_col.info("Replay running" if process and process.poll() is None else "Replay stopped or complete")
log_path = ROOT / "data/gold/simulation.log"
if process and process.poll() not in (None, 0) and log_path.exists():
    with st.expander("Replay error log"):
        st.code(log_path.read_text(encoding="utf-8", errors="replace")[-5000:])

@st.fragment(run_every="1s")
def show_replay():
    live = ROOT / "data/gold/stream_predictions.live.csv"
    final = ROOT / "data/gold/stream_predictions.csv"
    source = live if live.exists() else final
    if not source.exists():
        st.info("Start a replay to see incoming simulated events.")
        return
    try:
        data = pd.read_csv(source)
    except (pd.errors.ParserError, OSError):
        st.info("Waiting for the first complete replay event…")
        return
    if data.empty:
        st.info("Replay starting…")
        return
    alerts = data[data.prediction == 1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Events received", len(data))
    c2.metric("Predicted alerts", len(alerts))
    c3.metric("Alerted amount", f"{alerts.amount.sum():,.2f}")
    st.line_chart(data.set_index("transaction_index")["risk_score"], height=220)
    query_col, risk_col = st.columns([1, 1])
    query = query_col.text_input("Search transaction index")
    minimum_risk = risk_col.slider("Minimum risk score", 0.0, 1.0, 0.0, 0.01)
    visible_data = data[data.risk_score >= minimum_risk]
    if query.strip():
        visible_data = visible_data[visible_data.transaction_index.astype(str).str.contains(query.strip(), regex=False)]
    visible = [name for name in ["transaction_index", "time", "amount", "risk_score", "prediction"] if name in visible_data.columns]
    st.dataframe(visible_data[visible].tail(100), hide_index=True, use_container_width=True)
show_replay()
