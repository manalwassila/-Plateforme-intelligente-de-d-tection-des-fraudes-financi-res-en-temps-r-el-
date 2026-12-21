from pathlib import Path
import pandas as pd
import json
import streamlit as st
from fraudshield.inference import REQUIRED_FEATURES, get_model_explanation, load_inference_engine, predict_transaction
from fraudshield.history import save_prediction

ROOT = Path(__file__).resolve().parents[2]
st.set_page_config(page_title="AI Fraud Detection · FraudShield", page_icon="🛡️", layout="wide")
st.title("AI FRAUD DETECTION")
st.caption("Analyse individuelle par le pipeline Spark entraîné. Une alerte est une prédiction à examiner, pas une fraude confirmée.")

mode = st.radio("Mode d’entrée", ["Dataset Sample", "Manual Input"], horizontal=True)
sample_path = ROOT / "data/silver/transactions.csv"
samples = None
if mode == "Dataset Sample":
    if not sample_path.exists():
        st.warning("Silver n’est pas prêt. Lancez `python -m fraudshield.prepare`.")
    else:
        metadata_path = ROOT / "data/silver/metadata.json"
        if metadata_path.exists():
            source_info = json.loads(metadata_path.read_text(encoding="utf-8"))
            if source_info.get("source_type") == "synthetic_demo":
                st.warning("Dataset Sample currently comes from the synthetic demo, not Kaggle.")
            else:
                st.info(f"Dataset Sample source: {source_info.get('source_file')}")
        samples = pd.read_csv(sample_path)
        # Label is deliberately removed before any transaction is presented to inference.
        samples = samples.drop(columns=["label", "Class"], errors="ignore")
        if not set(REQUIRED_FEATURES).issubset(samples.columns):
            st.error("Silver ne contient pas exactement le schéma attendu. Relancez prepare avec le dataset Kaggle complet.")
            samples = None

if mode == "Manual Input" and st.button("Reset manual fields"):
    st.session_state["manual_Time"] = 120.0
    st.session_state["manual_Amount"] = 2500.0
    for name in REQUIRED_FEATURES[2:]:
        st.session_state[f"manual_{name}"] = "-1.35" if name == "V1" else ("0.45" if name == "V2" else "")
    st.rerun()

with st.form("transaction_form"):
    if mode == "Dataset Sample" and samples is not None:
        sample_index = st.selectbox("Transaction préparée", range(len(samples)), format_func=lambda i: f"Échantillon {i} · montant {float(samples.iloc[i]['Amount']):.2f}")
        values = {name: float(samples.iloc[sample_index][name]) for name in REQUIRED_FEATURES}
        st.dataframe(pd.DataFrame([values]), hide_index=True, use_container_width=True)
    elif mode == "Manual Input":
        st.markdown("#### Informations transaction")
        a, b = st.columns(2)
        values = {"Time": a.number_input("Time", min_value=0.0, value=120.0, key="manual_Time"), "Amount": b.number_input("Amount", min_value=0.0, value=2500.0, key="manual_Amount")}
        st.markdown("#### Composantes PCA V1–V28")
        st.info("V3–V28 sont requis. Saisissez-les explicitement; aucune valeur PCA manquante n’est remplacée par zéro.")
        columns = st.columns(4)
        for i, name in enumerate(REQUIRED_FEATURES[2:], start=1):
            initial = "-1.35" if name == "V1" else ("0.45" if name == "V2" else "")
            values[name] = columns[(i - 1) % 4].text_input(name, value=initial, key=f"manual_{name}")
    else:
        values = {}
    analyze = st.form_submit_button("Analyze Transaction", type="primary", disabled=(mode == "Dataset Sample" and samples is None))

if analyze:
    if mode == "Manual Input":
        try:
            values = {name: (float(value) if isinstance(value, str) else float(value)) for name, value in values.items()}
        except ValueError:
            st.error("Tous les champs V1–V28 doivent contenir un nombre valide.")
            st.stop()
    try:
        with st.spinner("Chargement du modèle et analyse…"):
            engine = load_inference_engine()
            result = predict_transaction(engine, values)
            explanation = get_model_explanation(engine, values)
            prediction_id = save_prediction(values["Amount"], result, mode)
        st.session_state["fraudshield_last_result"] = (result, explanation, prediction_id, values["Amount"])
    except Exception as exc:
        st.error(f"Analyse impossible : {exc}")

if "fraudshield_last_result" in st.session_state:
    result, explanation, prediction_id, amount = st.session_state["fraudshield_last_result"]
    suspicious = result["prediction"] == 1
    st.divider()
    st.subheader("Résultat de l’analyse")
    probability_col, threshold_col, model_col, amount_col = st.columns(4)
    probability_col.metric("Probabilité de fraude", f"{result['probability']:.1%}")
    threshold_col.metric("Seuil de décision", f"{result['threshold']:.1%}")
    model_col.metric("Modèle", result["model_name"])
    amount_col.metric("Montant", f"{amount:,.2f}")
    st.progress(min(1.0, max(0.0, result["probability"])), text="Score du modèle")
    if suspicious:
        st.error(f"ALERTE — transaction à examiner · risque {result['risk_level']}")
    else:
        st.success("Prédiction normale selon le seuil configuré")
    st.caption(f"ID {prediction_id} · version {result['model_version']} · une alerte n’est pas une confirmation de fraude.")
    with st.expander("Explicabilité du modèle", expanded=True):
        st.markdown(f"**Importance globale :** {explanation['global_method']}")
        st.dataframe(pd.DataFrame(explanation["global_importance"]), hide_index=True)
        st.markdown("**Sensibilité locale :** variation du score si une variable est remplacée seule par sa moyenne Silver. Ce n’est pas une attribution causale.")
        st.dataframe(pd.DataFrame(explanation["local_sensitivity"]), hide_index=True)
        st.caption(explanation["note"])
