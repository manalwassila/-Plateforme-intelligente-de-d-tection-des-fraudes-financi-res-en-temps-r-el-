import math

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F


def wilson_interval(successes, trials, z=1.959963984540054):
    """Return a 95% Wilson interval for a binomial proportion."""
    if (
        isinstance(successes, bool)
        or not isinstance(successes, int)
        or isinstance(trials, bool)
        or not isinstance(trials, int)
        or successes < 0
        or trials < 0
        or successes > trials
    ):
        raise ValueError("successes et trials doivent être des entiers cohérents.")
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z <= 0:
        raise ValueError("z doit être un nombre fini strictement positif.")
    if trials == 0:
        return None

    proportion = successes / trials
    z_squared = z**2
    denominator = 1 + z_squared / trials
    center = (proportion + z_squared / (2 * trials)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / trials
            + z_squared / (4 * trials**2)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def stratified_train_test_split(frame, seed=42):
    class_counts = {
        int(row["label"]): row["count"]
        for row in frame.groupBy("label").count().collect()
    }
    insufficient = {
        label: class_counts.get(label, 0)
        for label in (0, 1)
        if class_counts.get(label, 0) < 2
    }
    if insufficient:
        detail = ", ".join(f"Class {label}: {count}" for label, count in insufficient.items())
        raise ValueError(
            "Évaluation impossible : il faut au moins deux exemples de chaque classe "
            f"pour placer chacun dans l’entraînement et le test ({detail})."
        )

    train_parts, test_parts = [], []
    for label in (0.0, 1.0):
        train_part, test_part = (
            frame.filter(F.col("label") == label).randomSplit([0.8, 0.2], seed=seed)
        )
        train_parts.append(train_part)
        test_parts.append(test_part)
    train = train_parts[0].unionByName(train_parts[1])
    test = test_parts[0].unionByName(test_parts[1])

    for partition_name, partition in (("entraînement", train), ("test", test)):
        labels = {
            int(row["label"])
            for row in partition.select("label").distinct().collect()
        }
        if labels != {0, 1}:
            raise ValueError(
                f"Split invalide : la partition {partition_name} ne contient pas les deux classes. "
                "Ajoutez des exemples de fraude ou relancez avec un jeu plus équilibré."
            )
    return train, test


def temporal_train_validation_test_split(frame, time_column="Time"):
    """Split chronologically into 70% train, 15% validation, and 15% test."""
    if time_column not in frame.columns:
        raise ValueError(
            f"Split temporel impossible : colonne temporelle absente ({time_column})."
        )

    train_end, validation_end = frame.approxQuantile(
        time_column, [0.70, 0.85], 0.0
    )
    if train_end >= validation_end:
        raise ValueError(
            "Split temporel impossible : les bornes train/validation sont identiques. "
            "Utilisez davantage de valeurs temporelles distinctes."
        )

    time_value = F.col(time_column)
    train = frame.filter(time_value <= F.lit(train_end))
    validation = frame.filter(
        (time_value > F.lit(train_end)) & (time_value <= F.lit(validation_end))
    )
    test = frame.filter(time_value > F.lit(validation_end))

    partition_counts = {}
    for partition_name, partition in (
        ("entraînement", train),
        ("validation", validation),
        ("test", test),
    ):
        counts = {
            int(row["label"]): int(row["count"])
            for row in partition.groupBy("label").count().collect()
        }
        partition_counts[partition_name] = counts
        if counts.get(0, 0) == 0 or counts.get(1, 0) == 0:
            detail = ", ".join(
                f"classe {label}: {counts.get(label, 0)}" for label in (0, 1)
            )
            raise ValueError(
                f"Split temporel invalide : la partition {partition_name} doit "
                f"contenir les deux classes ({detail})."
            )

    return train, validation, test, {
        "time_column": time_column,
        "time_cutoffs": {
            "training_end_inclusive": float(train_end),
            "validation_end_inclusive": float(validation_end),
        },
        "partition_class_counts": {
            name: {str(label): count for label, count in counts.items()}
            for name, counts in partition_counts.items()
        },
    }


def rolling_temporal_splits(
    frame,
    folds=3,
    initial_train_fraction=0.4,
    time_column="Time",
):
    """Create expanding-window train/validation/test splits in chronological order."""
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError("Le nombre de périodes doit être un entier supérieur ou égal à 2.")
    if (
        isinstance(initial_train_fraction, bool)
        or not isinstance(initial_train_fraction, (int, float))
        or not math.isfinite(initial_train_fraction)
        or not 0 < initial_train_fraction < 1
    ):
        raise ValueError("La fraction initiale d’entraînement doit être comprise entre 0 et 1.")
    if time_column not in frame.columns:
        raise ValueError(
            f"Backtest temporel impossible : colonne temporelle absente ({time_column})."
        )

    period_fraction = (1 - initial_train_fraction) / (2 * folds)
    probabilities = [
        initial_train_fraction + period_fraction * index
        for index in range(2 * folds + 1)
    ]
    cutoffs = frame.approxQuantile(time_column, probabilities, 0.0)
    if len(cutoffs) != len(probabilities) or any(
        earlier >= later for earlier, later in zip(cutoffs, cutoffs[1:])
    ):
        raise ValueError(
            "Backtest temporel impossible : les périodes ne peuvent pas être séparées "
            "par des bornes temporelles distinctes. Réduisez le nombre de périodes."
        )

    time_value = F.col(time_column)
    periods = []
    for index in range(folds):
        train_end = float(cutoffs[2 * index])
        validation_end = float(cutoffs[2 * index + 1])
        test_end = float(cutoffs[2 * index + 2])
        train = frame.filter(time_value <= F.lit(train_end))
        validation = frame.filter(
            (time_value > F.lit(train_end))
            & (time_value <= F.lit(validation_end))
        )
        test = frame.filter(
            (time_value > F.lit(validation_end))
            & (time_value <= F.lit(test_end))
        )

        partition_rows = {}
        partition_class_counts = {}
        for name, partition in (
            ("training", train),
            ("validation", validation),
            ("test", test),
        ):
            counts = {
                int(row["label"]): int(row["count"])
                for row in partition.groupBy("label").count().collect()
            }
            if counts.get(0, 0) == 0 or counts.get(1, 0) == 0:
                raise ValueError(
                    f"Backtest temporel invalide : la période {index + 1}, "
                    f"partition {name}, doit contenir les deux classes "
                    f"(classe 0: {counts.get(0, 0)}, classe 1: {counts.get(1, 0)})."
                )
            partition_class_counts[name] = {
                str(label): count for label, count in counts.items()
            }
            partition_rows[name] = sum(counts.values())

        periods.append(
            {
                "training": train,
                "validation": validation,
                "test": test,
                "metadata": {
                    "period": index + 1,
                    "time_column": time_column,
                    "training_end_inclusive": train_end,
                    "validation_end_inclusive": validation_end,
                    "test_end_inclusive": test_end,
                    "test_start_exclusive": validation_end,
                    "partition_rows": partition_rows,
                    "partition_class_counts": partition_class_counts,
                },
            }
        )
    return periods


def held_out_test_partition(frame, split_strategy, split_metadata):
    if split_strategy == "stratified":
        _, test = stratified_train_test_split(frame)
        return test
    if split_strategy != "temporal":
        raise ValueError(f"Stratégie de split inconnue dans les métriques : {split_strategy}")
    if not isinstance(split_metadata, dict):
        raise ValueError("Métadonnées du split temporel absentes ; relancez train.")

    time_column = split_metadata.get("time_column")
    cutoffs = split_metadata.get("time_cutoffs")
    if not isinstance(time_column, str) or time_column not in frame.columns:
        raise ValueError("Colonne temporelle absente des données ; relancez train.")
    if not isinstance(cutoffs, dict):
        raise ValueError("Bornes du split temporel absentes ; relancez train.")
    try:
        training_end = float(cutoffs["training_end_inclusive"])
        validation_end = float(cutoffs["validation_end_inclusive"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Bornes du split temporel invalides ; relancez train.") from None
    if (
        not math.isfinite(training_end)
        or not math.isfinite(validation_end)
        or training_end >= validation_end
    ):
        raise ValueError("Bornes du split temporel invalides ; relancez train.")

    return frame.filter(F.col(time_column) > F.lit(validation_end))


def choose_f1_threshold(scored_validation):
    """Select a probability threshold on validation rows, never on the test set."""
    rows = scored_validation.select("label", "probability").collect()
    if not rows or not any(float(row.label) == 1.0 for row in rows):
        raise ValueError("La validation doit contenir au moins une fraude.")
    candidates = [i / 100 for i in range(5, 96, 5)]
    best = (0.5, -1.0)
    for threshold in candidates:
        tp = sum(float(row.label) == 1.0 and float(row.probability[1]) >= threshold for row in rows)
        fp = sum(float(row.label) == 0.0 and float(row.probability[1]) >= threshold for row in rows)
        fn = sum(float(row.label) == 1.0 and float(row.probability[1]) < threshold for row in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        # Prefer the higher threshold on ties to limit unnecessary alerts.
        if f1 > best[1] or (f1 == best[1] and threshold > best[0]):
            best = (threshold, f1)
    return best


def add_class_weights(frame):
    counts = {
        int(row["label"]): row["count"]
        for row in frame.groupBy("label").count().collect()
    }
    if counts.get(0, 0) == 0 or counts.get(1, 0) == 0:
        raise ValueError("Il faut au moins une transaction légitime et une fraude.")

    fraud_weight = counts[0] / counts[1]
    weighted = frame.withColumn(
        "classWeight",
        F.when(F.col("label") == 1.0, F.lit(fraud_weight)).otherwise(F.lit(1.0)),
    )
    return weighted, fraud_weight, counts


def feature_columns(frame):
    return [
        name
        for name in frame.columns
        if name not in ("Class", "label", "classWeight")
    ]


def build_pipeline(name, feature_cols):
    classifiers = {
        "Logistic Regression": LogisticRegression(
            labelCol="label",
            featuresCol="features",
            weightCol="classWeight",
            maxIter=50,
        ),
        "Random Forest": RandomForestClassifier(
            labelCol="label",
            featuresCol="features",
            weightCol="classWeight",
            numTrees=40,
            maxDepth=8,
            seed=42,
        ),
    }
    if name not in classifiers:
        raise ValueError(f"Modèle inconnu : {name}")

    return Pipeline(stages=[
        VectorAssembler(
            inputCols=feature_cols,
            outputCol="rawFeatures",
            handleInvalid="skip",
        ),
        StandardScaler(
            inputCol="rawFeatures",
            outputCol="features",
            withMean=True,
            withStd=True,
        ),
        classifiers[name],
    ])
