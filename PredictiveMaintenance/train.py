"""
Train the three prediction models on the AI4I 2020 dataset and save them.
    RUN Below in terminal
    python train.py

It builds the features and the single-label target, trains Random Forest, Decision Tree and
XGBoost, and saves the fitted models into the models/ folder so the strategies can load them at runtime.

Note on the metric: the dataset is very imbalanced and the RNF (random failure)
class is, by definition, not predictable from the sensor features.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json

import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, f1_score, recall_score

from src.preprocessing import load_dataset, build_features, build_target
from src.core.events import FailureMode
from src.paths import DATA_PATH, MODEL_DIR, METRICS_PATH

TARGET_NAMES = [m.name for m in FailureMode]   # NORMAL, TWF, HDF, PWF, OSF, RNF


def anomaly_recall(y_true, y_pred):

    # RASD FR-9: TWF/HDF/PWF/OSF versus NORMAL, with RNF excluded"

    keep = (y_true != FailureMode.RNF.value)
    true_bin = (y_true[keep] != FailureMode.NORMAL.value).astype(int)
    pred_bin = (y_pred[keep] != FailureMode.NORMAL.value).astype(int)
    return recall_score(true_bin, pred_bin, zero_division=0)


def get_models():
    # Return the model name, file name and predictor for each strategy.
        
    models = [
        ("RandomForest", "random_forest.joblib",
         RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                random_state=42)),
        ("DecisionTree", "decision_tree.joblib",
         DecisionTreeClassifier(max_depth=10, class_weight="balanced",
                                random_state=42)),
    ]

    try:
        from xgboost import XGBClassifier
        models.append(
            ("XGBoost", "xgboost.joblib",
             XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                           subsample=0.9, eval_metric="mlogloss",
                           random_state=42))
        )

    except ImportError:
        print("xgboost is not installed.")
    return models


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_dataset(DATA_PATH)
    X = build_features(df)
    y = build_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("training rows: %d, test rows: %d" % (len(X_train), len(X_test)))
    print("")

    metrics = {}
    for name, file_name, model in get_models():

        # Fitting and prediction
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # The considered matrix
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        weighted_f1 = f1_score(y_test, y_pred, average="weighted")
        rec = anomaly_recall(y_test, y_pred)

        metrics[name] = round(float(rec), 3)

        print("=" * 60)
        print("Model: %s" % name)
        print("anomaly recall (RNF excluded, FR-9): %.3f   [target 0.90]" % rec)
        print("macro F1: %.3f   weighted F1: %.3f" % (macro_f1, weighted_f1))


        print(classification_report(
            y_test, y_pred,
            labels=[m.value for m in FailureMode],
            target_names=TARGET_NAMES,
            zero_division=0,
        ))

        path = os.path.join(MODEL_DIR, file_name)
        joblib.dump(model, path)
        print("saved model to %s" % path)
        print("")

    # Save the hold-out anomaly recall per model to show in the footer (RASD FR-9 / NFR-1).
    with open(METRICS_PATH, "w") as f:
        json.dump({"anomaly_recall": metrics}, f, indent=2)
    print("saved metrics to %s" % METRICS_PATH)


if __name__ == "__main__":
    main()
