from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F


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
