from pathlib import Path
import hashlib
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="FraudShield", layout="wide")
st.title("FraudShield")
st.caption(
    "Surveillance pédagogique de transactions. Les montants restent dans les unités du dataset; "
    "une alerte est une prédiction, pas une fraude confirmée."
)

silver_metadata_path = ROOT / "data/silver/metadata.json"
metrics_path = ROOT / "data/gold/metrics.json"
predictions_path = ROOT / "data/gold/stream_predictions.csv"
silver_path = ROOT / "data/silver/transactions.csv"
public_source = ROOT / "data/bronze/creditcard.csv"
demo_source = ROOT / "data/bronze/demo_transactions.csv"


@st.cache_data(show_spinner=False)
def file_sha256(path, modified_ns, file_size):
    source_path = Path(path)
    stat = source_path.stat()
    if stat.st_mtime_ns != modified_ns or stat.st_size != file_size:
        return ""
    digest = hashlib.sha256()
    with source_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


silver_metadata = (
    json.loads(silver_metadata_path.read_text(encoding="utf-8"))
    if silver_metadata_path.exists()
    else None
)
metrics = (
    json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics_path.exists()
    else None
)
current_source = public_source if public_source.exists() else demo_source

silver_is_current = bool(
    silver_metadata
    and silver_path.exists()
    and current_source.exists()
    and silver_metadata.get("source_file") == current_source.name
    and silver_metadata.get("source_sha256")
    == file_sha256(
        str(current_source),
        current_source.stat().st_mtime_ns,
        current_source.stat().st_size,
    )
    and silver_metadata.get("silver_sha256")
    == file_sha256(
        str(silver_path),
        silver_path.stat().st_mtime_ns,
        silver_path.stat().st_size,
    )
)
metrics_match_silver = bool(
    metrics
    and silver_metadata
    and silver_is_current
    and metrics.get("silver_run_id") == silver_metadata.get("silver_run_id")
    and metrics.get("source_sha256") == silver_metadata.get("source_sha256")
)

if not silver_is_current:
    st.warning(
        "Les données Silver ne correspondent pas à la source actuelle. "
        "Relancez prepare puis train avant d’interpréter les résultats."
    )
elif silver_metadata["source_type"] == "synthetic_demo":
    st.warning(
        f"Source : jeu de démonstration synthétique "
        f"({silver_metadata['row_count']:,} lignes). Ces mesures ne sont pas réalistes."
    )
else:
    st.info(
        f"Source publique : {silver_metadata['source_file']} · "
        f"{silver_metadata['row_count']:,} transactions · "
        f"{silver_metadata['feature_count']} variables."
    )

if metrics and not metrics_match_silver:
    st.warning(
        "Les métriques correspondent à une ancienne préparation Silver. "
        "Relancez prepare puis train."
    )

surveillance_tab, evaluation_tab = st.tabs(
    ["Surveillance du flux", "Évaluation du modèle"]
)

with surveillance_tab:
    st.subheader("Rejeu simulé")
    if not predictions_path.exists():
        st.info("Aucun rejeu disponible. Exécutez d’abord python -m fraudshield.simulate.")
    elif not metrics_match_silver:
        st.warning(
            "Le rejeu est masqué car ses métriques ne correspondent pas aux données courantes. "
            "Relancez train puis simulate."
        )
    else:
        df = pd.read_csv(predictions_path)
        run_columns = [
            "silver_run_id",
            "training_run_id",
            "simulation_run_id",
            "simulated_at_utc",
        ]
        value_columns = ["transaction_index", "amount", "risk_score", "prediction"]
        missing_columns = sorted(
            (set(run_columns) | set(value_columns)) - set(df.columns)
        )
        if missing_columns:
            st.error(
                "Le fichier de rejeu ne contient pas les colonnes attendues : "
                + ", ".join(missing_columns)
            )
        else:
            predictions_match_metrics = (
                not df.empty
                and df[run_columns].notna().all().all()
                and df["silver_run_id"].eq(metrics["silver_run_id"]).all()
                and df["training_run_id"].eq(metrics["training_run_id"]).all()
                and df["simulation_run_id"].nunique() == 1
            )
            if not predictions_match_metrics:
                st.warning(
                    "Les prédictions ne correspondent pas au dernier entraînement. "
                    "Relancez python -m fraudshield.simulate."
                )
            else:
                numeric_columns = [
                    "transaction_index",
                    "amount",
                    "risk_score",
                    "prediction",
                ]
                df[numeric_columns] = df[numeric_columns].apply(
                    pd.to_numeric, errors="coerce"
                )
                valid_values = (
                    df[numeric_columns].notna().all().all()
                    and df["prediction"].isin([0, 1]).all()
                    and df["risk_score"].between(0, 1).all()
                )
                if not valid_values:
                    st.error(
                        "Le rejeu contient des valeurs manquantes ou invalides "
                        "pour les scores ou les prédictions."
                    )
                else:
                    chosen_metric = next(
                        (item for item in metrics["results"] if item["model"] == metrics["chosen"]),
                        {},
                    )
                    trained_threshold = float(
                        metrics.get("chosen_threshold", chosen_metric.get("threshold", 0.5))
                    )
                    display_threshold = st.slider(
                        "Seuil d’alerte pour explorer le rejeu",
                        min_value=0.05,
                        max_value=0.95,
                        value=min(0.95, max(0.05, trained_threshold)),
                        step=0.05,
                        help=(
                            "Modifie uniquement les alertes affichées dans cet onglet. "
                            "Les métriques du test restent celles du seuil choisi sur validation."
                        ),
                    )
                    df["display_prediction"] = (df["risk_score"] >= display_threshold).astype(int)
                    alerts = df[df["display_prediction"] == 1]
                    alert_rate = len(alerts) / len(df)
                    amount_flagged = alerts["amount"].sum()
                    volume_col, alert_col, rate_col, amount_col = st.columns(4)
                    volume_col.metric("Transactions rejouées", f"{len(df):,}")
                    alert_col.metric("Alertes prédites", f"{len(alerts):,}")
                    rate_col.metric("Part du lot signalée", f"{alert_rate:.1%}")
                    amount_col.metric(
                        "Montant associé aux alertes", f"{amount_flagged:,.2f}"
                    )
                    st.caption(
                        f"Rejeu {df['simulation_run_id'].iloc[0]} · "
                        f"{df['simulated_at_utc'].iloc[0]} UTC · "
                        f"modèle retenu : {metrics['chosen']} · "
                        f"seuil affiché : {display_threshold:.2f} · "
                        f"seuil validé : {trained_threshold:.2f}."
                    )

                    band_labels = [
                        "0–10 %",
                        "10–25 %",
                        "25–50 %",
                        "50–75 %",
                        "75–100 %",
                    ]
                    risk_bands = pd.cut(
                        df["risk_score"],
                        bins=[0, 0.10, 0.25, 0.50, 0.75, 1.0],
                        labels=band_labels,
                        include_lowest=True,
                    )
                    band_counts = (
                        risk_bands.value_counts(sort=False)
                        .reindex(band_labels, fill_value=0)
                        .to_frame("Transactions")
                    )

                    chart_col, alert_table_col = st.columns([1, 1.35])
                    with chart_col:
                        st.markdown("#### Répartition des scores de risque")
                        st.bar_chart(band_counts, height=260)
                        st.caption(
                            "Tranches de score calculées sur le lot rejoué, "
                            "et non sur l’ensemble du dataset."
                        )
                    with alert_table_col:
                        st.markdown("#### Alertes à examiner")
                        if alerts.empty:
                            st.info(
                                f"Aucune alerte dans ces {len(df)} transactions. "
                                "Cela ne résume pas l’évaluation du modèle : "
                                "consultez l’onglet « Évaluation du modèle »."
                            )
                        else:
                            alert_view = alerts[
                                ["transaction_index", "amount", "risk_score"]
                            ].sort_values("risk_score", ascending=False)
                            st.dataframe(
                                alert_view.head(20),
                                hide_index=True,
                                use_container_width=True,
                            )

                    st.markdown("#### Transactions les plus risquées du lot")
                    top_risk = df.nlargest(
                        min(10, len(df)), "risk_score"
                    )[["transaction_index", "amount", "risk_score", "display_prediction"]]
                    top_risk = top_risk.rename(
                        columns={
                            "transaction_index": "Index",
                            "amount": "Montant",
                            "risk_score": "Score de risque",
                            "display_prediction": "Alerte au seuil affiché",
                        }
                    )
                    top_risk["Alerte au seuil affiché"] = top_risk["Alerte au seuil affiché"].map(
                        {0: "Non", 1: "Oui"}
                    )
                    st.dataframe(
                        top_risk,
                        hide_index=True,
                        use_container_width=True,
                    )

with evaluation_tab:
    st.subheader("Comparaison sur le jeu de test")
    if not metrics:
        st.info("Aucune évaluation disponible. Exécutez python -m fraudshield.train.")
    elif not metrics_match_silver:
        st.warning("Cette évaluation est obsolète et n’est pas affichée.")
    else:
        chosen_result = next(
            (
                result
                for result in metrics["results"]
                if result["model"] == metrics["chosen"]
            ),
            None,
        )
        if chosen_result is None:
            st.error("Le modèle retenu n’apparaît pas dans les résultats.")
        else:
            st.caption(
                f"Run {metrics['training_run_id']} · "
                f"{metrics['trained_at_utc']} UTC · "
                f"{metrics['train_rows']:,} lignes d’entraînement · "
                f"{metrics['test_rows']:,} lignes de test."
            )
            if metrics["source_type"] == "synthetic_demo":
                st.warning(
                    "Métriques issues du jeu synthétique de démonstration : "
                    "elles ne décrivent pas une performance réaliste."
                )

            fraud_count = (
                chosen_result["true_positives"]
                + chosen_result["false_negatives"]
            )
            precision_col, recall_col, f1_col, accuracy_col, roc_col, pr_col = st.columns(6)
            precision_col.metric(
                "Précision",
                f"{chosen_result['precision']:.1%}",
                help="Parmi les transactions signalées, part des fraudes du test.",
            )
            recall_col.metric(
                "Rappel",
                f"{chosen_result['recall']:.1%}",
                help="Parmi les fraudes du test, part détectée par le modèle.",
            )
            f1_col.metric(
                "F1-score",
                f"{chosen_result['f1']:.1%}",
                help="Moyenne harmonique de la précision et du rappel.",
            )
            accuracy_col.metric("Accuracy", f"{chosen_result.get('accuracy', 0):.1%}")
            roc_col.metric("ROC-AUC", f"{chosen_result.get('roc_auc', 0):.3f}")
            pr_col.metric("PR-AUC", f"{chosen_result.get('pr_auc', 0):.3f}")
            st.caption(
                f"Les fraudes représentent {fraud_count / metrics['test_rows']:.2%} "
                "du jeu de test : la classe est fortement déséquilibrée."
            )

            comparison = pd.DataFrame(
                [
                    {
                        "Modèle": result["model"],
                        "Précision": result["precision"],
                        "Rappel": result["recall"],
                        "F1-score": result["f1"],
                        "ROC-AUC": result.get("roc_auc", 0.0),
                        "PR-AUC": result.get("pr_auc", 0.0),
                    }
                    for result in metrics["results"]
                ]
            )
            comparison_table = comparison.copy()
            for column in ("Précision", "Rappel", "F1-score"):
                comparison_table[column] = comparison_table[column].map(
                    lambda value: f"{value:.1%}"
                )
            comparison_col, matrix_col = st.columns([1.2, 1])
            with comparison_col:
                st.markdown("#### Scores des modèles")
                st.bar_chart(comparison.set_index("Modèle"), height=280)
                st.dataframe(
                    comparison_table,
                    hide_index=True,
                    use_container_width=True,
                )
            with matrix_col:
                st.markdown(f"#### Matrice — {metrics['chosen']}")
                confusion = pd.DataFrame(
                    [
                        [
                            chosen_result["true_negatives"],
                            chosen_result["false_positives"],
                        ],
                        [
                            chosen_result["false_negatives"],
                            chosen_result["true_positives"],
                        ],
                    ],
                    index=["Réel légitime", "Réel fraude"],
                    columns=["Prédit légitime", "Prédit fraude"],
                )
                st.dataframe(confusion, use_container_width=True)
                st.caption(
                    f"Pondération utilisée pour la classe fraude à l’entraînement : "
                    f"{metrics['fraud_class_weight']:.1f}×."
                )
            if "roc_curve" in chosen_result and "pr_curve" in chosen_result:
                roc_plot, pr_plot = st.columns(2)
                with roc_plot:
                    st.markdown("#### ROC curve")
                    st.line_chart(pd.DataFrame(chosen_result["roc_curve"]).set_index("fpr"), height=240)
                with pr_plot:
                    st.markdown("#### Precision–Recall curve")
                    st.line_chart(pd.DataFrame(chosen_result["pr_curve"]).set_index("recall"), height=240)
            st.caption(
                "Les métriques sont mesurées sur le split de test tenu à l’écart. "
                "La matrice montre les prédictions (colonnes) comparées aux classes réelles (lignes)."
            )
