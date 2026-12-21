import pandas as pd
import streamlit as st
from fraudshield.history import list_predictions, update_investigation

st.set_page_config(page_title="Alerts & Investigations · FraudShield", layout="wide")
st.title("Alerts & Investigations")
st.caption("Alertes de modèle à examiner. Aucune prédiction n’est automatiquement considérée comme une fraude confirmée.")
rows = [item for item in list_predictions(limit=5000) if item["prediction"] == 1]
if not rows:
    st.info("Aucune alerte issue des prédictions individuelles enregistrées.")
else:
    df = pd.DataFrame(rows).sort_values("probability", ascending=False)
    df["severity"] = df.probability.map(lambda p: "High" if p >= 0.75 else ("Attention" if p >= 0.4 else "Review"))
    st.dataframe(df[["prediction_id", "predicted_at_utc", "amount", "probability", "severity", "threshold", "model_name", "investigation_status", "analyst_notes"]], hide_index=True, use_container_width=True)
    prediction_id = st.selectbox("Review alert", df.prediction_id.tolist())
    selected = df[df.prediction_id == prediction_id].iloc[0]
    with st.form("review_alert"):
        status = st.selectbox("Investigation result", ["Reviewed", "Confirmed fraud", "False positive"])
        note = st.text_area("Analyst note", value=selected.analyst_notes)
        if st.form_submit_button("Save review"):
            update_investigation(prediction_id, status, note)
            st.success("Review saved.")
            st.rerun()
