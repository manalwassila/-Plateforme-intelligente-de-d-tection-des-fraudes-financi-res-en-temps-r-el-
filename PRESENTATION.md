# Trame orale — FraudShield

1. **Problème (30 s)** — Les fraudes sont rares ; le modèle sert à prioriser des transactions à examiner, pas à prendre seul une décision bancaire.
2. **Données et architecture (1 min)** — Présenter le dataset public anonymisé ou le fallback synthétique, puis `Bronze → PySpark → Silver → modèle → Gold → Streamlit`.
3. **Préparation (1 min)** — Expliquer le nettoyage, la conversion numérique et la séparation de `Class` en cible `label`, jamais en variable explicative.
4. **Modèles et mesure (1 min)** — Comparer Logistic Regression et Random Forest. Montrer les précisions, rappels, F1 et matrices de confusion réellement produits ; préciser la source et la taille du test.
5. **Démonstration (1 min)** — Lancer préparation, entraînement, rejeu du test puis présenter le volume, les alertes prédites, les montants signalés et le risque estimé.
6. **Limites (30 s)** — Les exemples synthétiques sont artificiels ; un petit nombre de fraudes rend l’évaluation fragile. Le rejeu est simulé, sans Kafka ni décision de production.

**Commandes de la démo :** suivre les commandes de lancement du [README](./README.md). Ne citer que les métriques du `metrics.json` correspondant au run affiché.
