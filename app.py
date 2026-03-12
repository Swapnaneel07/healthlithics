import os
import logging
import uuid
import numpy as np
import pandas as pd
import joblib
from math import radians
from datetime import datetime

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError

from severity_engine import classify_severity
from report_generator import generate_medical_report

# ── FullPipeline must be defined here so joblib can unpickle the model ────────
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# ── Load model ────────────────────────────────────────────────────────────────
# FIX #1: Try both model filenames (old and new pipeline)
MODEL_PATHS = ["models/cardiology_model.pkl", "models/cardio_model.pkl"]
model = None
for path in MODEL_PATHS:
    if os.path.exists(path):
        try:
            model = joblib.load(path)
            logger.info(f"✅ Model loaded from {path}")
            break
        except Exception as e:
            logger.error(f"Failed to load model from {path}: {e}")

if model is None:
    logger.critical("❌ No model found. Run train_cardiology_model.py first.")
    raise SystemExit(1)

# ── Load hospitals ────────────────────────────────────────────────────────────
try:
    hospitals_df = pd.read_csv("data/hospital.csv")
    logger.info(f"✅ Loaded {len(hospitals_df)} hospitals.")
except FileNotFoundError:
    logger.warning("⚠️  data/hospital.csv not found. Hospital finder disabled.")
    hospitals_df = pd.DataFrame()

geolocator = Nominatim(user_agent="healithics_cardio_app/1.0")
API_PREFIX = "/api/v1"

# ── Feature schema ────────────────────────────────────────────────────────────
# Base features sent from frontend (engineered ones computed automatically)
EXPECTED_FEATURES = [
    "age", "sex", "bp_systolic", "cholesterol", "fasting_blood_sugar",
    "max_heart_rate", "exercise_angina", "chest_pain_type",
    "st_depression", "resting_ecg"
]
ENGINEERED_FEATURES = {"age_hr_ratio", "bp_age", "chol_age"}
logger.info(f"✅ Using features: {EXPECTED_FEATURES}")

# ── Validation ranges ─────────────────────────────────────────────────────────
FEATURE_VALIDATION = {
    "age":                 (0,   120),
    "sex":                 (0,   1),
    "bp_systolic":         (50,  300),
    "cholesterol":         (0,   600),
    "fasting_blood_sugar": (0,   1),
    "glucose":             (0,   1),
    "smoking":             (0,   1),
    "max_heart_rate":      (60,  220),
    "exercise_angina":     (0,   1),
    "chest_pain_type":     (1,   4),
    "st_depression":       (0,   10),
    "resting_ecg":         (0,   2),
}


def validate_payload(payload):
    errors = []
    for feature in EXPECTED_FEATURES:
        if feature in ENGINEERED_FEATURES:
            continue  # computed automatically, not from user input
        if feature not in payload:
            errors.append(f"Missing required field: '{feature}'")
            continue
        val = payload[feature]
        if not isinstance(val, (int, float)):
            errors.append(f"'{feature}' must be a number")
            continue
        if feature in FEATURE_VALIDATION:
            mn, mx = FEATURE_VALIDATION[feature]
            if not (mn <= val <= mx):
                errors.append(f"'{feature}' value {val} out of range [{mn}, {mx}]")
    return errors


# ── Geocoding ─────────────────────────────────────────────────────────────────
def get_lat_lon(address):
    try:
        loc = geolocator.geocode(address, timeout=5)
        if loc:
            return loc.latitude, loc.longitude
        logger.warning(f"No geocode result for: {address}")
    except GeocoderTimedOut:
        logger.error(f"Geocoding timed out: {address}")
    except GeocoderServiceError as e:
        logger.error(f"Geocoding error: {e}")
    except Exception as e:
        logger.error(f"Unexpected geocoding error: {e}")
    return None, None


# ── Hospital finder ───────────────────────────────────────────────────────────
def find_hospitals(user_lat, user_lon, max_km=10):
    if hospitals_df.empty:
        return []

    df = hospitals_df.copy()
    if "specialty" in df.columns:
        df = df[df["specialty"].str.lower() == "cardiology"]
    if df.empty:
        df = hospitals_df.copy()  # fallback: return all hospitals if no cardiology filter match

    lat_r = np.radians(df["latitude"].values)
    lon_r = np.radians(df["longitude"].values)
    ulat  = radians(user_lat)
    ulon  = radians(user_lon)
    dlat  = lat_r - ulat
    dlon  = lon_r - ulon
    a     = np.sin(dlat/2)**2 + np.cos(ulat) * np.cos(lat_r) * np.sin(dlon/2)**2
    dist  = 6371 * 2 * np.arcsin(np.sqrt(a))

    df = df.copy()
    df["distance_km"] = np.round(dist, 2)
    nearby = df[df["distance_km"] <= max_km].sort_values("distance_km")

    return [{
        "name":        row.get("name", "Unknown"),
        "address":     row.get("address", "N/A"),
        "specialty":   row.get("specialty", "Cardiology"),
        "emergency":   row.get("emergency", "N/A"),
        "phone":       row.get("phone", "N/A"),
        "distance_km": row["distance_km"],
        "map_link":    f"https://www.google.com/maps?q={row['latitude']},{row['longitude']}"
    } for _, row in nearby.iterrows()]


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route(f"{API_PREFIX}/predict", methods=["POST"])
def predict():
    rid = str(uuid.uuid4())[:8]
    logger.info(f"[{rid}] /predict")

    payload = request.json
    if not payload:
        return jsonify({"error": "Request body must be JSON"}), 400

    errors = validate_payload(payload)
    if errors:
        return jsonify({"error": "Invalid input", "details": errors}), 422

    X = pd.DataFrame([{col: payload[col] for col in EXPECTED_FEATURES}])

    try:
        proba      = model.predict_proba(X)[0]
        prediction = int(model.predict(X)[0])
        confidence = round(float(proba[prediction]) * 100, 1)
        logger.info(f"[{rid}] Raw probabilities — No Disease: {proba[0]:.4f} | Heart Disease: {proba[1]:.4f}")
    except Exception as e:
        logger.error(f"[{rid}] Prediction error: {e}")
        return jsonify({"error": "Model prediction failed", "details": str(e)}), 500

    result_text = "Heart Disease Detected" if prediction == 1 else "No Heart Disease"
    severity    = classify_severity(prediction, payload)

    logger.info(f"[{rid}] {result_text} | {severity} | {confidence}%")

    # Show hospitals for heart disease OR high-risk healthy patients (high BP/cholesterol)
    nearby = []
    address = payload.get("address")
    bp   = payload.get("bp_systolic", 0)
    chol = payload.get("cholesterol", 0)
    show_hospitals = prediction == 1 or bp >= 160 or chol >= 240

    if show_hospitals and address:
        lat, lon = get_lat_lon(address)
        if lat and lon:
            nearby = find_hospitals(lat, lon)
            logger.info(f"[{rid}] Found {len(nearby)} nearby hospitals")

    return jsonify({
        "request_id":       rid,
        "prediction":       result_text,
        "confidence_pct":   confidence,
        "severity":         severity,
        "nearby_hospitals": nearby,
        "features_used":    EXPECTED_FEATURES
    })


# FIX #4: Wire up the PDF report endpoint (was dead code before)
@app.route(f"{API_PREFIX}/report", methods=["POST"])
def report():
    rid = str(uuid.uuid4())[:8]
    logger.info(f"[{rid}] /report")

    data = request.json
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    required = ["prediction", "severity"]
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 422

    os.makedirs("reports", exist_ok=True)
    filepath = f"reports/report_{rid}.pdf"

    report_data = {
        "request_id":       data.get("request_id", rid),
        "domain":           data.get("prediction", "N/A"),
        "severity":         data.get("severity", "N/A"),
        "nearby_hospitals": data.get("nearby_hospitals", []),
        "confidence_pct":   data.get("confidence_pct", "N/A"),
        "patient_data":     data.get("patient_data", {}),
    }

    success = generate_medical_report(report_data, filepath)
    if not success:
        return jsonify({"error": "Failed to generate report"}), 500

    return send_file(filepath, as_attachment=True, download_name=f"cardio_report_{rid}.pdf")


# FIX #5: Enhanced health check — reports model status and feature count
@app.route(f"{API_PREFIX}/health", methods=["GET"])
def health():
    return jsonify({
        "status":         "ok",
        "model_loaded":   model is not None,
        "features":       EXPECTED_FEATURES,
        "feature_count":  len(EXPECTED_FEATURES),
        "hospitals_loaded": not hospitals_df.empty,
        "hospital_count": len(hospitals_df) if not hospitals_df.empty else 0
    }), 200


if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    port  = int(os.getenv("PORT", 5000))
    logger.info(f"Starting on port {port}, debug={debug}")
    app.run(debug=debug, port=port)