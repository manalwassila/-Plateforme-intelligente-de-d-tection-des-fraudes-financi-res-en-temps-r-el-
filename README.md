# FraudShield — prototype pédagogique

Prototype local de détection de transactions potentiellement frauduleuses. Il montre la préparation PySpark, les couches Bronze/Silver/Gold, une comparaison de modèles, un rejeu simulé et un dashboard Streamlit. Ce n’est ni un système bancaire ni un service temps réel.

## Architecture

```text
CSV public Credit Card Fraud Detection
   ou démo synthétique locale (fallback)
        ↓
Bronze : CSV source → PySpark : validation/nettoyage
        ↓
Silver : CSV numérique + métadonnées et empreintes
        ↓
Logistic Regression / Random Forest → test séparé
        ↓
Gold : métriques + scores du rejeu
        ↓
Streamlit : volumes, alertes prédites, montants, métriques
```

Le dataset public est pris en priorité s’il existe sous `data/bronze/creditcard.csv`. Sinon, le projet utilise `data/bronze/demo_transactions.csv`. `Class` est convertie en `label` et exclue des variables explicatives. Les données sont séparées en entraînement, validation et test, de façon stratifiée. La pondération calculée sur l’entraînement compense le déséquilibre. Chaque modèle choisit son seuil de décision sur validation en maximisant le F1 ; la validation choisit aussi le modèle retenu (Logistic Regression en cas d’égalité). Précision, rappel, F1 et matrice de confusion sont ensuite calculés sur le test tenu à l’écart, qui ne sert ni au choix du seuil ni au choix du modèle.

Les partitions d’entraînement et de test doivent chacune contenir les deux classes. Il faut donc au moins deux exemples par classe ; avec très peu de fraudes, le split peut rester impossible ou les métriques seront trop fragiles pour conclure. Ajoutez des exemples de fraude ou utilisez le dataset public avant d’interpréter un résultat.

## Prérequis — Windows

- Python 3.11 (testé avec 3.11.9).
- JDK 17 (Java 17 doit être accessible dans `PATH`).
- PowerShell.

Dans une nouvelle fenêtre PowerShell, placez-vous à la racine du projet et sélectionnez le Java 17 trouvé dans `PATH`. Cela corrige aussi un `JAVA_HOME` périmé pointant vers un autre JDK :

```powershell
Set-Location "C:\Users\manal\Documents\Codex\2026-12-21\agis-comme-un-encadrant-technique-sp\outputs\fraudshield"
py -3.11 --version
java -version
$javaExe = (Get-Command java).Source
$env:JAVA_HOME = Split-Path (Split-Path $javaExe -Parent) -Parent
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
& "$env:JAVA_HOME\bin\java.exe" -version
```

Vérifiez que les deux commandes Java affichent **17**. PySpark se base sur `JAVA_HOME`, qui peut différer du Java affiché par `java -version`.

## Installation

À exécuter dans le même terminal :

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

Les versions sont épinglées dans `requirements.txt` : PySpark 3.5.5, Streamlit 1.41.1 et pandas 2.2.3. Aucun broker ni service cloud n’est requis. Sous Windows, l’écriture native du PipelineModel Spark peut aussi nécessiter `winutils.exe` compatible Hadoop 3.3.4 ; voir Dépannage.

## Données

Pour générer le fallback reproductible :

```powershell
python scripts/generate_demo.py
```

Le script produit 400 transactions **entièrement synthétiques**, sans données personnelles. Ce jeu est volontairement facile à séparer et sert uniquement à montrer le fonctionnement du pipeline ; ses résultats ne représentent pas une performance réaliste.

Pour le dataset public, téléchargez `creditcard.csv` depuis [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) et placez-le dans `data/bronze/creditcard.csv`. Un compte Kaggle peut être nécessaire. Le CSV public est anonymisé ; il n’est pas livré avec ce projet.

## Exécution complète

Après installation et sélection du JDK 17, exécutez ces commandes dans l’ordre :

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts/generate_demo.py
python -m fraudshield.prepare
python -m fraudshield.train
python -m fraudshield.simulate
streamlit run dashboard/app.py
```

Pour préférer le CSV public, placez-le d’abord dans Bronze ; il sera prioritaire sur le fichier de démo. Pour voir ses résultats, relancez ensuite toute la chaîne à partir de `prepare`.

Le dashboard est normalement disponible sur `http://localhost:8501`. Les pages Streamlit comprennent l’overview/évaluation, le monitoring avec Start/Stop et vitesse du rejeu simulé, la prédiction individuelle, l’investigation des alertes, l’historique exportable et les insights de données. La page d’inférence a deux modes : échantillon Silver sans `label`, ou saisie manuelle de Time, Amount et V1–V28. Les prédictions manuelles sont enregistrées en SQLite sans cible `Class`. Les identifiants de run servent à masquer les artefacts devenus obsolètes.

### Sorties

- `data/bronze/` : CSV source ; le petit `demo_transactions.csv` est conservé dans le projet.
- `data/silver/transactions.csv` : données numériques nettoyées, avec la cible `label`.
- `data/silver/metadata.json` : nom et empreinte SHA-256 de Bronze, empreinte Silver, nombre de lignes/colonnes, identifiant et horodatage UTC de préparation.
- `data/gold/metrics.json` : source, identifiants de run, partitions, précision, rappel, F1, accuracy, ROC-AUC, PR-AUC, seuil et points des courbes des deux modèles.
- `data/gold/stream_predictions.csv` : scores de risque, alertes binaires prédites et identifiants du rejeu/entraînement/préparation.
- `data/gold/models/fraud_pipeline/` : pipeline Spark ajusté complet ; `model_metadata.json` contient version, hash de source, schéma, seuil et modèle choisi.
- `data/gold/prediction_history.sqlite` : historique et annotations d’investigation des prédictions manuelles, sans étiquette vraie.

## Ce qui est réel et ce qui est simulé

- **Implémenté :** lecture locale du CSV, préparation et validation numériques PySpark, sauvegarde CSV locale des couches, pondération de classes, split stratifié, comparaison et métriques, suivi d’empreintes/runs, scoring avec PySpark et affichage Streamlit.
- **Simulation pédagogique :** `simulate` charge le pipeline Spark persisté et rejoue une à 100 lignes du test tenu à l’écart. La page Monitoring démarre/arrête le rejeu et ajuste son délai ; aucun message Kafka n’arrive réellement en continu.
- **Alerte ≠ fraude confirmée :** le dashboard compte les prédictions positives. Il n’affiche pas ces prédictions comme des fraudes avérées. Le « montant signalé » est exprimé dans les unités du CSV, sans devise ajoutée.
- **Limite de démonstration :** le jeu synthétique est artificiel ; les mesures doivent être lues avec la source et la taille du test, et ne prouvent pas la qualité du modèle sur de vraies transactions.

## Vérification

Avec l’environnement activé et `PYTHONPATH` défini :

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src\fraudshield dashboard\app.py tests
```

Les tests vérifient l’exclusion de la cible, la séparation des classes, le rejet d’un jeu trop petit, la pondération et le rendu Streamlit via `AppTest`.

## Dépannage

- **Java ou `JAVA_HOME` incompatible :** vérifiez le JDK avec `& "$env:JAVA_HOME\bin\java.exe" -version`, puis réexécutez les commandes de sélection Java 17 ci-dessus dans le même terminal.
- **`NativeIO$Windows.access0` lors d’un accès local :** le projet configure `RawLocalFileSystem`, puis conserve Silver et Gold en CSV écrits par Python. Relancez `prepare` après avoir corrigé `JAVA_HOME`. Le système de fichiers brut ne vérifie pas les sommes de contrôle Hadoop.
- **Avertissement `winutils.exe` absent :** la préparation CSV peut fonctionner sans cet outil, mais la persistance du PipelineModel peut échouer sous Windows. Suivez l’étape ci-dessous si `train` réclame `HADOOP_HOME`.
- **Persistance du PipelineModel :** PySpark 3.5.5 embarque Hadoop 3.3.4. Si `train` échoue en réclamant `HADOOP_HOME`/`winutils.exe`, placez `winutils.exe` dans `C:\hadoop\bin` à partir d’un build Windows explicitement compatible Hadoop 3.3.4 (par exemple le répertoire `hadoop-3.3.4/bin` de [cdarlint/winutils](https://github.com/cdarlint/winutils/tree/master/hadoop-3.3.4/bin)), puis définissez dans le même terminal : `$env:HADOOP_HOME = "C:\hadoop"; $env:Path = "$env:HADOOP_HOME\bin;$env:Path"`. N’utilisez pas un binaire d’une autre version Hadoop. Cette dépendance est nécessaire à la persistance Spark sur Windows ; la lecture/écriture des CSV Silver reste en Python.
- **Métriques ou rejeu « anciens » :** suivez `generate_demo` (si nécessaire), `prepare`, `train`, puis `simulate`. Les empreintes et identifiants empêchent le dashboard de mélanger les sorties de runs différents.
- **Split invalide ou métriques fragiles :** il faut au moins deux lignes de chaque classe pour avoir la fraude en entraînement et en test ; un test contenant très peu de fraudes ne permet pas une conclusion fiable.

## Présentation orale

Consultez la courte [trame de présentation](./PRESENTATION.md). Ne présentez que les valeurs mesurées affichées par le run sélectionné et indiquez toujours si elles viennent du jeu synthétique ou du dataset public.
