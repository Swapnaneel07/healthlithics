import os
import json
import logging
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, f1_score

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class FullPipeline:
    def __init__(self, scaler, model, feature_cols):
        self.scaler       = scaler
        self.model        = model
        self.feature_cols = feature_cols

    def _engineer(self, X):
        X = X.copy()
        if "age_hr_ratio" not in X.columns:
            X["age_hr_ratio"] = X["age"] / (X["max_heart_rate"] + 1)
        if "bp_age" not in X.columns:
            X["bp_age"] = X["bp_systolic"] * X["age"]
        if "chol_age" not in X.columns:
            X["chol_age"] = X["cholesterol"] * X["age"]
        for col in self.feature_cols:
            if col not in X.columns:
                X[col] = 0
        return X[self.feature_cols]

    def predict(self, X):
        return self.model.predict(self.scaler.transform(self._engineer(X)))

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(self._engineer(X)))

FEATURE_COLS = [
    "age", "sex", "bp_systolic", "cholesterol",
    "fasting_blood_sugar", "max_heart_rate",
    "exercise_angina", "chest_pain_type",
    "st_depression", "resting_ecg",
    "age_hr_ratio", "bp_age", "chol_age"
]

UCI_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal", "target"
]


def add_engineered_features(df):
    df["age_hr_ratio"] = df["age"] / (df["max_heart_rate"] + 1)
    df["bp_age"]       = df["bp_systolic"] * df["age"]
    df["chol_age"]     = df["cholesterol"] * df["age"]
    return df


def load_data():
    df = None

    if os.path.exists("data/final_cardiology_dataset.csv"):
        df = pd.read_csv("data/final_cardiology_dataset.csv")
        df = df.rename(columns={"glucose": "fasting_blood_sugar", "smoking": "exercise_angina"})
        base_cols = [
            "age", "sex", "bp_systolic", "cholesterol",
            "fasting_blood_sugar", "max_heart_rate",
            "exercise_angina", "chest_pain_type",
            "st_depression", "resting_ecg"
        ]
        for col in base_cols:
            if col not in df.columns:
                df[col] = 0
        df = add_engineered_features(df)
        df = df[FEATURE_COLS + ["heart_disease"]]
        logger.info(f"Loaded {len(df)} rows from final_cardiology_dataset.csv")

    elif os.path.exists("data/heart.csv"):
        df = pd.read_csv("data/heart.csv", header=None, names=UCI_COLS, na_values="?").dropna()
        df["bp_systolic"]         = df["trestbps"]
        df["cholesterol"]         = df["chol"]
        df["fasting_blood_sugar"] = df["fbs"]
        df["max_heart_rate"]      = df["thalach"]
        df["exercise_angina"]     = df["exang"]
        df["chest_pain_type"]     = df["cp"]
        df["st_depression"]       = df["oldpeak"]
        df["resting_ecg"]         = df["restecg"]
        df["heart_disease"]       = (df["target"] > 0).astype(int)
        df = add_engineered_features(df)
        df = df[FEATURE_COLS + ["heart_disease"]]
        logger.info(f"Loaded {len(df)} rows from heart.csv")

    else:
        logger.critical("No data file found in data/ folder!")
        raise SystemExit(1)

    before = len(df)
    df = df.dropna()
    if before != len(df):
        logger.info(f"Dropped {before - len(df)} rows with missing values")

    return df


def check_balance(y):
    counts = y.value_counts()
    total  = len(y)
    ratio  = counts.min() / counts.max()

    logger.info(f"No Heart Disease : {counts.get(0, 0)} ({counts.get(0,0)/total*100:.1f}%)")
    logger.info(f"Heart Disease    : {counts.get(1, 0)} ({counts.get(1,0)/total*100:.1f}%)")
    logger.info(f"Balance ratio    : {ratio:.2f}")

    use_smote = ratio < 0.75
    logger.info("SMOTE will be applied" if use_smote else "Dataset is balanced — SMOTE not needed")

    return use_smote


def apply_smote(X_train, y_train):
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42, k_neighbors=5)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        logger.info(f"SMOTE applied: {len(X_train)} → {len(X_res)} training samples")
        return X_res, y_res
    except ImportError:
        logger.warning("imbalanced-learn not installed. Run: pip install imbalanced-learn")
        return X_train, y_train


def tune_xgboost(X_train, y_train):
    try:
        from xgboost import XGBClassifier
    except ImportError:
        logger.critical("XGBoost not installed. Run: pip install xgboost")
        raise SystemExit(1)

    logger.info("Tuning XGBoost with RandomizedSearchCV (50 iterations)...")

    param_dist = {
        'n_estimators':     [100, 200, 300, 400, 500],
        'max_depth':        [3, 4, 5, 6, 7, 8],
        'learning_rate':    [0.01, 0.05, 0.1, 0.15, 0.2],
        'subsample':        [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'min_child_weight': [1, 2, 3, 5],
        'gamma':            [0, 0.1, 0.2, 0.3, 0.5],
        'reg_alpha':        [0, 0.01, 0.1, 0.5],
        'reg_lambda':       [0.5, 1.0, 1.5, 2.0],
    }

    xgb = XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False,
        n_jobs=-1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        xgb,
        param_distributions=param_dist,
        n_iter=50,
        scoring='roc_auc',
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    logger.info(f"Best ROC-AUC (CV): {search.best_score_:.4f}")
    logger.info(f"Best parameters: {search.best_params_}")

    return search.best_estimator_, search.best_params_


def train():
    logger.info("=" * 60)
    logger.info("  HEALITHICS — OPTIMIZED MODEL TRAINING")
    logger.info("=" * 60)

    df = load_data()
    X  = df[FEATURE_COLS]
    y  = df["heart_disease"]
    logger.info(f"Dataset shape: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    logger.info(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    use_smote = check_balance(y_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    if use_smote:
        X_train_scaled, y_train = apply_smote(X_train_scaled, y_train)

    best_xgb, best_params = tune_xgboost(X_train_scaled, y_train)

    logger.info("Calibrating model probabilities...")
    cv_calib = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    calibrated_model = CalibratedClassifierCV(best_xgb, method='isotonic', cv=cv_calib)
    calibrated_model.fit(X_train_scaled, y_train)
    logger.info("Calibration complete")

    y_pred  = calibrated_model.predict(X_test_scaled)
    y_proba = calibrated_model.predict_proba(X_test_scaled)[:, 1]

    accuracy    = accuracy_score(y_test, y_pred)
    roc_auc     = roc_auc_score(y_test, y_proba)
    f1          = f1_score(y_test, y_pred)
    cm          = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    logger.info("Running 10-fold cross-validation...")
    from xgboost import XGBClassifier
    cv_model  = XGBClassifier(**best_params, random_state=42, eval_metric='logloss', use_label_encoder=False)
    cv_scores = cross_val_score(cv_model, X_train_scaled, y_train, cv=10, scoring='accuracy')

    logger.info("=" * 60)
    logger.info("  FINAL MODEL PERFORMANCE")
    logger.info("=" * 60)
    logger.info(f"  Accuracy         : {accuracy*100:.2f}%")
    logger.info(f"  ROC-AUC Score    : {roc_auc:.4f}")
    logger.info(f"  F1 Score         : {f1:.4f}")
    logger.info(f"  Sensitivity      : {sensitivity*100:.2f}%")
    logger.info(f"  Specificity      : {specificity*100:.2f}%")
    logger.info(f"  CV Accuracy      : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    logger.info(f"  True Negative    : {tn}")
    logger.info(f"  False Positive   : {fp}")
    logger.info(f"  False Negative   : {fn}")
    logger.info(f"  True Positive    : {tp}")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=["No Heart Disease", "Heart Disease"]))
    logger.info("=" * 60)

    final_model = FullPipeline(scaler, calibrated_model, FEATURE_COLS)

    os.makedirs("models", exist_ok=True)
    joblib.dump(final_model, "models/cardiology_model.pkl")
    joblib.dump(final_model, "models/cardio_model.pkl")
    json.dump(FEATURE_COLS, open("models/features.json", "w"))
    logger.info("Model saved → models/cardiology_model.pkl")
    logger.info("Model saved → models/cardio_model.pkl")
    logger.info("Features saved → models/features.json")

    report = f"""HEALITHICS — MODEL TRAINING REPORT
====================================
Date           : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Algorithm      : XGBoost + RandomizedSearchCV + Isotonic Calibration
SMOTE Applied  : {use_smote}

PERFORMANCE METRICS
--------------------
Accuracy       : {accuracy*100:.2f}%
ROC-AUC        : {roc_auc:.4f}
F1 Score       : {f1:.4f}
Sensitivity    : {sensitivity*100:.2f}%
Specificity    : {specificity*100:.2f}%
CV Accuracy    : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%

CONFUSION MATRIX
-----------------
True Negative  : {tn}
False Positive : {fp}
False Negative : {fn}
True Positive  : {tp}

BEST HYPERPARAMETERS
---------------------
{json.dumps(best_params, indent=2)}

CLASSIFICATION REPORT
----------------------
{classification_report(y_test, y_pred, target_names=["No Heart Disease", "Heart Disease"])}
"""

    with open("models/training_report.txt", "w") as f:
        f.write(report)
    logger.info("Training report saved → models/training_report.txt")
    logger.info("Training complete! Restart app.py to use the new model.")
    logger.info("=" * 60)


if __name__ == "__main__":
    train()