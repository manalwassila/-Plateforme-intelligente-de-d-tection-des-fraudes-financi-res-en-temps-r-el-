import json
import pandas as pd
import streamlit as st
from fraudshield.common import ROOT

st.set_page_config(page_title="Data Insights · FraudShield", layout="wide")
st.title("Data Insights")
metadata_path = ROOT / "data/silver/metadata.json"
silver_path = ROOT / "data/silver/transactions.csv"
if not metadata_path.exists() or not silver_path.exists():
    st.info("Préparez d’abord les données avec `python -m fraudshield.prepare`.")
else:
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    a, b, c = st.columns(3)
    a.metric("Source rows", f"{meta.get('source_rows', meta.get('row_count', 0)):,}")
    b.metric("Prepared rows", f"{meta.get('row_count', 0):,}")
    c.metric("Duplicates removed", f"{meta.get('duplicate_rows_removed', 0):,}")
    st.write(f"Source : **{meta['source_file']}** · type : **{meta['source_type']}** · SHA-256 : `{meta['source_sha256'][:16]}…`")
    st.write(f"Valeurs manquantes dans la source : {meta.get('rows_with_missing_values', 'not recorded')}")
    distribution = pd.Series(meta.get("class_distribution", {}), dtype="int64")
    distribution.index = ["Legitimate" if str(label) == "0" else "Fraud" for label in distribution.index]
    st.subheader("Class imbalance")
    st.bar_chart(distribution)
    st.caption("La colonne Class est utilisée comme cible pendant l’entraînement et n’est jamais incluse comme variable d’inférence.")
    st.subheader("Prepared feature distributions")
    sample = pd.read_csv(silver_path, nrows=5000).drop(columns=["label"], errors="ignore")
    feature = st.selectbox("Feature", sample.columns.tolist(), index=sample.columns.tolist().index("Amount") if "Amount" in sample.columns else 0)
    st.dataframe(sample[feature].describe().to_frame("Summary"), use_container_width=True)
    st.caption("L’aperçu est limité aux 5 000 premières lignes pour garder le dashboard réactif.")
