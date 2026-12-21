import io
import pandas as pd
import streamlit as st
from fraudshield.history import list_predictions, update_investigation

st.set_page_config(page_title="Prediction History · FraudShield", layout="wide")
st.title("Prediction History")
rows = list_predictions(limit=5000)
if not rows:
    st.info("Aucune prédiction individuelle enregistrée. Utilisez AI Fraud Detection.")
else:
    df = pd.DataFrame(rows)
    q = st.text_input("Search by prediction ID")
    status = st.selectbox("Investigation status", ["All", "New", "Reviewed", "Confirmed fraud", "False positive"])
    predicted = st.selectbox("Predicted status", ["All", "Suspicious", "Normal"])
    minimum = st.slider("Minimum fraud probability", 0.0, 1.0, 0.0, 0.01)
    sort_order = st.selectbox("Timestamp order", ["Newest first", "Oldest first"])
    if q:
        df = df[df.prediction_id.str.contains(q.strip(), case=False, regex=False)]
    if status != "All":
        df = df[df.investigation_status == status]
    if predicted == "Suspicious":
        df = df[df.prediction == 1]
    elif predicted == "Normal":
        df = df[df.prediction == 0]
    df = df[df.probability >= minimum].sort_values("predicted_at_utc", ascending=(sort_order == "Oldest first"))
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("Export filtered history (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "fraudshield_prediction_history.csv", "text/csv")
    if not df.empty:
        chosen = st.selectbox("Prediction to update", df.prediction_id.tolist())
        current = df[df.prediction_id == chosen].iloc[0]
        with st.form("investigation_update"):
            new_status = st.selectbox("Status", ["New", "Reviewed", "Confirmed fraud", "False positive"], index=["New", "Reviewed", "Confirmed fraud", "False positive"].index(current.investigation_status))
            notes = st.text_area("Analyst notes", value=current.analyst_notes)
            if st.form_submit_button("Save investigation status"):
                update_investigation(chosen, new_status, notes)
                st.success("Investigation record updated.")
                st.rerun()
    st.caption("Investigation outcomes are analyst-entered history and are not the original model target.")
