import pandas as pd
import numpy as np
import joblib
import os
import logging

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "age", "sex", "bp_systolic", "cholesterol",
    "fasting_blood_sugar", "max_heart_rate",
    "exercise_angina", "chest_pain_type",
    "st_depression", "resting_ecg"
]

UCI_COLS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]


def load_uci(path="data/heart.csv"):
    """Load and map UCI heart disease dataset to our feature schema."""
    df = pd.read_csv(path, header=None, names=UCI_COLS, na_values="?")
    df = df.dropna()
    df["bp_systolic"]         = df["trestbps"]
    df["cholesterol"]         = df["chol"]
    df["fasting_blood_sugar"] = df["fbs"]
    df["max_heart_rate"]      = df["thalach"]
    df["exercise_angina"]     = df["exang"]
    df["chest_pain_type"]     = df["cp"]
    df["st_depression"]       = df["oldpeak"]
    df["resting_ecg"]         = df["restecg"]
    df["heart_disease"]       = (df["target"] > 0).astype(int)
    return df[FEATURE_COLS + ["heart_disease"]]


def load_final(path="data/final_cardiology_dataset.csv"):
    """Load the merged final dataset if available."""
    df = pd.read_csv(path)
    # Map column names if using 6-feature schema
    rename_map = {
        "glucose": "fasting_blood_sugar",
        "smoking": "exercise_angina",
    }
    df = df.rename(columns=rename_map)
    # Add missing columns with default 0
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    df = df.rename(columns={"heart_disease": "heart_disease"})
    return df[FEATURE_COLS + ["heart_disease"]]


def train():
    # ── Load data ──────────────────────────────────────────────────────────────
    df = None

    if os.path.exists("data/final_cardiology_dataset.csv"):
        logger.info("Loading final_cardiology_dataset.csv...")
        try:
            df = load_final("data/final_cardiology_dataset.csv")
            logger.info(f"Loaded {len(df)} rows from final dataset")
        except Exception as e:
            logger.warning(f"Could not load final dataset: {e}")

    if df is None and os.path.exists("data/heart.csv"):
        logger.info("Falling back to UCI heart.csv...")
        df = load_uci("data/heart.csv")
        logger.info(f"Loaded {len(df)} rows from UCI dataset")

    if df is None:
        logger.critical("❌ No data file found. Place heart.csv or final_cardiology_dataset.csv in data/")
        raise SystemExit(1)

    logger.info(f"Heart Disease: {df['heart_disease'].sum()} | Healthy: {(df['heart_disease']==0).sum()}")

    X = df[FEATURE_COLS]
    y = df["heart_disease"]

    # ── Split ──────────────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Pipeline ───────────────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf",     rf)
    ])

    model = CalibratedClassifierCV(
        estimator=pipeline,
        method="isotonic",
        cv=5
    )

    # ── Train ──────────────────────────────────────────────────────────────────
    logger.info("Training model...")
    model.fit(X_train, y_train)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    logger.info("\nClassification Report:\n" +
                classification_report(y_test, y_pred,
                                      target_names=["No Heart Disease", "Heart Disease"]))
    logger.info(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    logger.info(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    # ── Save ───────────────────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)

    # FIX: Save under BOTH names so app.py finds it regardless
    joblib.dump(model, "models/cardiology_model.pkl")
    joblib.dump(model, "models/cardio_model.pkl")
    logger.info("✅ Model saved to models/cardiology_model.pkl and models/cardio_model.pkl")

    # Save feature list alongside model for reference
    import json
    with open("models/features.json", "w") as f:
        json.dump(FEATURE_COLS, f)
    logger.info("✅ Feature list saved to models/features.json")


if __name__ == "__main__":
    train()