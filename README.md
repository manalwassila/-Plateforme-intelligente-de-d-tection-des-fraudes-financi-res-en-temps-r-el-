# FraudShield — prototype pédagogique

Prototype local de détection de transactions potentiellement frauduleuses. Il montre la préparation PySpark, les couches Bronze/Silver/Gold, une comparaison de modèles, un rejeu d’événements persistés dans SQLite et une interface web Flask personnalisée en HTML/CSS/JavaScript. La source reste un rejeu local : ce n’est ni un système bancaire ni un service temps réel connecté.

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
SQLite : runs + événements reçus                 CSV : export du rejeu
        ↓
Flask + HTML/CSS/JavaScript : volumes, alertes prédites, montants et métriques
```

Le dataset public est pris en priorité s’il existe sous `data/bronze/creditcard.csv`. Sinon, le projet utilise `data/bronze/demo_transactions.csv`. `Class` est convertie en `label` et exclue des variables explicatives. Par défaut, `train` découpe chronologiquement la colonne `Time` en entraînement (70 %), validation (15 %) et test (15 %) ; le mode stratifié reste disponible avec `--split-strategy stratified` pour comparaison. La pondération est calculée uniquement sur l’entraînement. Chaque modèle choisit son seuil sur validation en maximisant le F1 ; validation choisit aussi le modèle retenu (Logistic Regression en cas d’égalité). Les métriques finales sont calculées sur le test tenu à l’écart. `simulate` rejoue ensuite les transactions une par une : chaque score est écrit dans SQLite avec les identifiants de provenance, et un CSV reste disponible comme export.

Les trois partitions doivent contenir les deux classes. Le split temporel échoue explicitement si une classe manque dans une période ; il ne revient pas silencieusement au split aléatoire. Avec très peu de fraudes, même un split valide donne des métriques trop fragiles pour conclure.

Un backtest distinct, `python -m fraudshield.backtest --folds 3`, mesure aussi la stabilité du modèle retenu sur trois fenêtres futures successives. Il réentraîne le même type de modèle sur une fenêtre d’entraînement qui s’agrandit, choisit le seuil sur la validation immédiatement précédente, puis évalue sur le test suivant. Le test d’une période rejoint l’historique disponible aux périodes ultérieures, comme si ses étiquettes étaient connues avant le prochain réentraînement. Les résultats par période et leurs plages sont enregistrés séparément dans `data/gold/temporal_backtest.json`; le modèle de production existant n’est pas remplacé. Ce suivi des métriques peut signaler une instabilité de performance, mais ne calcule pas une dérive des variables (PSI ou autre).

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

Les versions sont épinglées dans `requirements.txt` : PySpark 3.5.5, pandas 2.2.3 et Flask 3.1.3. Aucun broker ni service cloud n’est requis. L’interface est une application web locale; le navigateur communique avec Flask, qui appelle les modules PySpark existants et SQLite. Pour enregistrer un `PipelineModel`, la voie recommandée est WSL2/Linux : l’écriture ML de Spark utilise Hadoop `FileSystem`, qui n’est pas équivalent aux écritures CSV effectuées par Python et qui peut réclamer `winutils.exe` sous Windows.

### WSL2 (recommandé pour l’entraînement et la persistance)

Dans PowerShell administrateur, installez WSL2 avec `wsl --install -d Ubuntu`, puis redémarrez si Windows le demande. Si la commande est refusée (`Wsl/E_ACCESSDENIED`), WSL doit être activé par l’administrateur de la machine ; utilisez alors un environnement Linux autorisé. Dans Ubuntu, placez le dépôt dans le système de fichiers Linux (par exemple `~/fraudshield`, pas `/mnt/c`) et installez Java 17 et Python 3.11 :

```bash
sudo apt update
sudo apt install -y openjdk-17-jdk
# Si uv n’est pas déjà installé :
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
cd ~/fraudshield
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
java -version
python --version
export PYTHONPATH="$PWD/src"
```

Les versions utilisées pour la validation de ce parcours étaient `uv 0.14.0`, Python `3.11.18` et OpenJDK `17.0.21.1`. Vérifiez que `java -version` affiche Java 17. Sur Linux, `common.py` conserve le `LocalFileSystem` Hadoop par défaut : la surcharge `RawLocalFileSystem` est réservée à Windows pour contourner les vérifications ACL de `NativeIO`. Ne forcez pas cette surcharge sous Linux ; le chargement du modèle Spark attend le système de fichiers local Hadoop normal.

Copiez `creditcard.csv` dans `data/bronze/`, ou exécutez `python scripts/generate_demo.py` si vous n’avez pas le dataset public. Les CSV et modèles restent dans le système de fichiers Linux de WSL ; lancez également le dashboard depuis Ubuntu. Aucune donnée source n’est modifiée par l’entraînement.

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
python -m fraudshield.train --split-strategy temporal
python -m fraudshield.backtest --folds 3
python -m fraudshield.simulate
python dashboard\app.py
```

### Ubuntu / WSL2

Depuis `~/fraudshield`, après activation de `.venv` et définition de `JAVA_HOME` et `PYTHONPATH` :

```bash
# À faire seulement si creditcard.csv n’est pas présent dans data/bronze/
python scripts/generate_demo.py
python -m fraudshield.prepare
python -m fraudshield.train --split-strategy temporal
python -m fraudshield.backtest --folds 3
python -m fraudshield.simulate --limit 5000 --interval 0
python dashboard/app.py
```

Le dataset public est prioritaire s’il est déjà présent ; générer le fallback ne le remplace pas. Ouvrez ensuite `http://127.0.0.1:5000` dans votre navigateur.

Pour préférer le CSV public, placez-le d’abord dans Bronze ; il sera prioritaire sur le fichier de démo. Pour voir ses résultats, relancez ensuite toute la chaîne à partir de `prepare`.

L’interface est disponible sur `http://127.0.0.1:5000`. Elle comprend une vue d’ensemble, le suivi du rejeu, la prédiction individuelle, la revue des alertes, l’historique exportable et l’exploration des données. Le frontend est une petite application web responsive, conçue avec HTML/CSS/JavaScript natif (palette claire, navigation bleu nuit, cartes et tableaux adaptés au mobile); les routes Flask servent les pages et les données JSON. Le rejeu actualise son état par interrogation périodique locale. La prédiction accepte un échantillon Silver sans cible ou une saisie des 30 variables. Les prédictions sont enregistrées en SQLite sans cible `Class`. Les identifiants de run servent à masquer les artefacts devenus obsolètes.

Capture de la console Flask responsive, issue du rejeu public documenté ci-dessous :

![Vue d’ensemble FraudShield avec 5 000 transactions rejouées et 7 alertes prédites](docs/images/fraudshield-dashboard.png)

Sous WSL, ouvrez `http://localhost:5000` depuis Windows; l’application écoute uniquement sur l’interface locale par défaut et n’est pas exposée au réseau.

### Sorties

- `data/bronze/` : CSV source ; le petit `demo_transactions.csv` est conservé dans le projet.
- `data/silver/transactions.csv` : données numériques nettoyées, avec la cible `label`.
- `data/silver/metadata.json` : nom et empreinte SHA-256 de Bronze, empreinte Silver, nombre de lignes/colonnes, identifiant et horodatage UTC de préparation.
- `data/gold/metrics.json` : source, identifiants de run, partitions, précision, rappel, F1, intervalles de Wilson pour les nouveaux entraînements, accuracy, ROC-AUC, PR-AUC, seuil et points des courbes des deux modèles.
- `data/gold/temporal_backtest.json` : métriques et intervalles par fenêtre chronologique, plages de stabilité et provenance Silver/modèle du backtest.
- `data/gold/stream_predictions.csv` : scores de risque, alertes binaires prédites et identifiants du rejeu/entraînement/préparation.
- `data/gold/models/fraud_pipeline/` : pipeline Spark ajusté complet ; `model_metadata.json` contient version, hash de source, schéma, seuil et modèle choisi.
- `data/gold/prediction_history.sqlite` : historique des prédictions individuelles, tables `simulation_runs` / `stream_events` pour les événements simulés, `stream_event_reviews` et `prediction_reviews` pour conserver les transitions de revue. Aucune étiquette vraie n’est stockée dans les événements de rejeu ou d’inférence.

## Ce qui est réel et ce qui est simulé

- **Implémenté :** lecture locale du CSV, préparation et validation numériques PySpark, sauvegarde CSV locale des couches, pondération de classes, split temporel par défaut (split stratifié optionnel), comparaison et métriques, backtest temporel à fenêtres expansives, suivi d’empreintes/runs, scoring avec PySpark, persistance SQLite et interface web Flask personnalisée (HTML, CSS et JavaScript natifs).
- **Simulation pédagogique :** `simulate` charge le pipeline Spark persisté et rejoue une à 5 000 lignes du test tenu à l’écart. Chaque événement est validé et enregistré par transaction dans SQLite; le run conserve son statut, son nombre traité et ses identifiants Silver/modèle. La page de surveillance interroge l’API Flask, démarre/arrête le rejeu et ajuste son délai. Le CSV est un export; aucun message Kafka n’arrive réellement en continu.
- **Infrastructure volontairement légère :** Docker Desktop n’est pas intégré à la distribution WSL utilisée pour ce run. Kafka et PostgreSQL ne sont donc pas installés; SQLite est fourni avec Python et fonctionne sans service externe. Le serveur Flask de développement écoute par défaut sur l’interface locale, sans authentification : ne l’exposez pas à un réseau partagé. Ce stockage mono-machine est pédagogique, pas une configuration de production.
- **Alerte ≠ fraude confirmée :** le dashboard compte les prédictions positives. Il n’affiche pas ces prédictions comme des fraudes avérées. Le « montant signalé » est exprimé dans les unités du CSV, sans devise ajoutée.
- **Revue des alertes :** les pages de revue listent les alertes des rejeux et les prédictions individuelles. Chaque soumission ajoute une entrée d’historique avec l’ancien/nouveau statut et l’heure UTC. « Confirmed fraud » est une saisie manuelle de démonstration ; elle ne vient pas d’une vérité terrain ni d’une vérification bancaire. Il n’y a ni authentification ni identité de réviseur ; le journal est local et peut être modifié directement dans SQLite.
- **Limite de démonstration :** le jeu synthétique est artificiel ; les mesures doivent être lues avec la source et la taille du test, et ne prouvent pas la qualité du modèle sur de vraies transactions.

## Vérification

Avec l’environnement activé et `PYTHONPATH` défini :

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src\fraudshield dashboard\app.py tests
```

Les tests vérifient l’exclusion de la cible, la séparation des classes, le rejet d’un jeu trop petit, la pondération, la persistance et les journaux de revue, la migration SQLite et les routes Flask via son client de test.

Sous Ubuntu/WSL, les commandes équivalentes sont :

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q src/fraudshield dashboard/app.py tests
```

Le 22 décembre 2026, la suite Ubuntu a exécuté **44 tests : tous passés**. PySpark a affiché des avertissements non bloquants sur la bibliothèque native Hadoop, les ports Spark UI déjà occupés et les sockets locaux. Les tests de l’interface utilisent le client Flask; une validation navigateur a aussi vérifié les vues, le backtest multi-périodes, une prédiction individuelle réelle et l’arrêt du polling après la fin d’un rejeu.

### Préparation, entraînement, chargement et simulation

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m fraudshield.prepare
python -m fraudshield.train
python -m fraudshield.backtest --folds 3
Test-Path data\gold\models\fraud_pipeline\metadata
Get-Content data\gold\models\model_metadata.json
python -m fraudshield.simulate --limit 5000 --interval 0
```

Le pipeline persisté inclut `VectorAssembler`, `StandardScaler` et le classificateur retenu. `train` écrit d’abord dans un chemin temporaire ; les métadonnées et `metrics.json` ne sont promues qu’après une sauvegarde Spark terminée. `inference` recharge le modèle existant et valide les identifiants Silver, le hash source et les 30 colonnes. Il ne réentraîne jamais le classificateur. `simulate` relit la stratégie et les bornes enregistrées par `train` pour rejouer exactement le split de test tenu à l’écart, sans `label`, vérifie son nombre de lignes puis persiste chaque événement dans `stream_events`. Le CSV est promu après génération complète. `simulation_runs` indique si le rejeu est terminé ou interrompu et combien d’événements ont été reçus.

### Stabilité sur plusieurs périodes

Le backtest public exécuté le 22 décembre 2026 (`be402cd05b86401d97600a08e3f6ecac`) a réentraîné le Random Forest sélectionné par le run de référence sur trois périodes de test successives. Pour chaque fenêtre, le seuil est choisi uniquement sur la validation précédente. `Time` est une durée relative au dataset, pas une date.

| Période | Test `Time` (exclusif → inclusif) | Lignes / fraudes | Seuil | Précision | Rappel | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84 692 → 120 393 | 28 373 / 80 | 0.55 | 0.8714 | 0.7625 | 0.8133 | 0.7755 |
| 2 | 132 906 → 145 234 | 28 373 / 33 | 0.60 | 1.0000 | 0.7576 | 0.8621 | 0.7978 |
| 3 | 157 631 → 172 792 | 28 372 / 22 | 0.60 | 0.6400 | 0.7273 | 0.6809 | 0.5463 |

Sur ces trois périodes, le F1 moyen non pondéré est **0.7854** (minimum 0.6809, maximum 0.8621, écart 0.1812). Le rappel varie moins : 0.7273–0.7625. En revanche, la PR-AUC tombe à 0.5463 dans la dernière fenêtre contre 0.7755 et 0.7978 dans les deux premières. Le taux de fraude baisse aussi d’environ 0,28 % à 0,08 %; la prévalence influence la PR-AUC et explique potentiellement une partie de cette baisse. C’est un signal de performance temporel à examiner, pas une preuve de dérive des variables ni une garantie de performance future. Les périodes n’ont que 22 à 80 fraudes; les intervalles sont donc larges, particulièrement en période 3. La moyenne résume les périodes à poids égal et n’est pas une métrique globale recalculée sur toutes les lignes.

Chaque test antérieur devient une partie de l’historique d’entraînement de la période suivante. Cette évaluation suppose donc que les étiquettes des transactions précédentes sont disponibles avant le réentraînement. Le backtest réentraîne les modèles en mémoire et ne change ni `metrics.json`, ni le pipeline sauvegardé. Le dashboard compare ces résultats seulement si l’identifiant et l’empreinte Silver correspondent encore aux données courantes.

### Résultats effectivement mesurés — dataset public

Ces nombres viennent du `creditcard.csv` public, pas du jeu synthétique. Ils décrivent le run chronologique enregistré dans `data/gold/metrics.json` le 22 décembre 2026 à 12:21 UTC. `Time` est le temps relatif du dataset, pas une date calendaire :

| Étape | Mesure observée |
|---|---:|
| Silver après nettoyage | 283 726 transactions |
| Doublons supprimés | 1 081 |
| Classes Silver | 473 fraudes, 283 253 transactions légitimes |
| Split temporel train / validation / test | 198 609 / 42 560 / 42 557 |
| Bornes temporelles | train jusqu’à 132 906 ; validation jusqu’à 151 320 |
| Fraudes train / validation / test | 366 / 55 / 52 |
| Modèle retenu sur validation | Random Forest, seuil 0.60 |
| Random Forest — précision / rappel / F1 | 0.9024 / 0.7115 / 0.7957 |
| Random Forest — IC 95 % de Wilson, précision | 77,5–96,1 % |
| Random Forest — IC 95 % de Wilson, rappel | 57,7–81,7 % |
| Random Forest — ROC-AUC / PR-AUC | 0.9395 / 0.7229 |
| Logistic Regression — précision / rappel / F1 | 0.4301 / 0.7692 / 0.5517 |
| Logistic Regression — ROC-AUC / PR-AUC | 0.9771 / 0.7040 |

Sur validation, le F1 était 0.8485 pour Random Forest et 0.4974 pour Logistic Regression ; c’est pourquoi Random Forest a été retenu. Sur le test Random Forest, la matrice de confusion était : 37 vrais positifs, 4 faux positifs, 15 faux négatifs et 42 501 vrais négatifs. Le test a servi uniquement à mesurer les résultats. Malgré ces scores, le fort déséquilibre de classes et les variables anonymisées imposent de ne pas interpréter ce run comme une garantie de performance en production.

Les intervalles de Wilson à 95 % sont calculés à partir des comptes du test : 37 détections parmi 41 alertes prédites pour la précision, et 37 parmi 52 fraudes réelles pour le rappel. Leur largeur rend visible l’incertitude associée au faible nombre d’exemples positifs. Ils supposent des observations binomiales et ne mesurent pas la dérive ni la dépendance temporelle; il faut donc les lire comme une indication, pas comme une validation sur plusieurs périodes. Le dashboard les calcule aussi pour les anciens `metrics.json` à partir de la matrice de confusion; les prochains entraînements enregistrent directement les bornes.

Les variables `V1` à `V28` sont des composantes anonymisées obtenues par PCA ; elles n’ont pas d’interprétation métier directe dans ce prototype.

Le rejeu corrigé réutilise exactement le split temporel de test enregistré par `train`. Lors de la validation de bout en bout du 22 décembre 2026, `python -m fraudshield.simulate --limit 5000 --interval 0` a persisté 5 000 événements dans le run courant `8587dc98df1a420e851dbb00f675ae08`, associé à Silver `3593649d0b23412ea2f2ab700b7d76c8` et au modèle `1e82531bc31249a2b27ec7e1ef6d9455`. Au seuil 0.60, 7 transactions ont été signalées par le modèle, pour un montant total de 62.74 unités du dataset. La première alerte était à l’index 1321, avec un score de 0.874404 et un montant de 0.01. Ce sont des prédictions, pas des fraudes confirmées ni une mesure supplémentaire de performance du modèle.

Exemple réel de ligne produite dans `stream_predictions.csv` par le run courant :

```csv
transaction_index,time,amount,risk_score,prediction,threshold,silver_run_id,training_run_id,simulation_run_id,simulated_at_utc
0,151321.0,39.97,0.022368,0,0.60,3593649d0b23412ea2f2ab700b7d76c8,1e82531bc31249a2b27ec7e1ef6d9455,8587dc98df1a420e851dbb00f675ae08,2026-12-22T14:16:05Z
```

Une prédiction individuelle a également été réalisée depuis l’interface Flask avec un échantillon du dataset public : montant `378.66`, score `0.050827` (environ 5.1 %), classe prédite `0` au seuil 0.60, Random Forest, version `1e82531bc31249a2b27ec7e1ef6d9455`. L’enregistrement le plus récent de cette validation (2026-12-22 13:32:16 UTC) porte l’ID `3fa0bca975a24ce8bd5bc919e3a81987` et le statut d’investigation `New`; il a été retrouvé dans `prediction_history.sqlite`. Il s’agit d’une prédiction enregistrée, pas d’une confirmation de fraude.

## Dépannage

- **Java ou `JAVA_HOME` incompatible :** vérifiez le JDK avec `& "$env:JAVA_HOME\bin\java.exe" -version`, puis réexécutez les commandes de sélection Java 17 ci-dessus dans le même terminal.
- **`NativeIO$Windows.access0` lors d’un accès local :** le projet configure `RawLocalFileSystem`, puis conserve Silver et Gold en CSV écrits par Python. Relancez `prepare` après avoir corrigé `JAVA_HOME`. Le système de fichiers brut ne vérifie pas les sommes de contrôle Hadoop.
- **Avertissement `winutils.exe` absent / sauvegarde du PipelineModel :** `train` utilise le writer ML de Spark/Hadoop, qui appelle les opérations du Hadoop `FileSystem`. `RawLocalFileSystem` ne remplace pas ce writer et ne garantit donc pas la persistance Windows. Utilisez WSL2/Linux avec les commandes ci-dessus. La configuration native Windows est possible uniquement avec un `winutils.exe` obtenu et validé auprès d’une source de confiance, correspondant exactement à Hadoop 3.3.4 (version embarquée par PySpark 3.5.5), et configuré via `HADOOP_HOME`; ce projet ne télécharge ni ne fournit ce binaire. Une simple copie de répertoire du modèle ou une sérialisation Python ne constitue pas un remplacement compatible de `PipelineModel.load`.
- **Métriques ou rejeu « anciens » :** suivez `generate_demo` (si nécessaire), `prepare`, `train`, puis `simulate`. Les empreintes et identifiants empêchent le dashboard de mélanger les sorties de runs différents.
- **Split invalide ou métriques fragiles :** le split temporel exige les deux classes dans train, validation et test. S’il échoue, vérifiez la couverture des fraudes dans chaque période ; ne choisissez le split stratifié que pour une comparaison pédagogique. Un test avec très peu de fraudes ne permet pas une conclusion fiable.

## Présentation orale

Consultez la courte [trame de présentation](./PRESENTATION.md). Ne présentez que les valeurs mesurées affichées par le run sélectionné et indiquez toujours si elles viennent du jeu synthétique ou du dataset public.
