# Healithics — Cardiac Prediction Backend

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add data files
Place your dataset in `data/`:
- `data/heart.csv` — UCI Heart Disease dataset (primary)
- OR `data/final_cardiology_dataset.csv` — merged dataset from your pipeline

Optional:
- `data/hospital.csv` — hospital list with columns: `name, address, specialty, latitude, longitude, phone, emergency`

### 3. Train the model
```bash
python train_cardiology_model.py
```
This creates `models/cardiology_model.pkl` and `models/cardio_model.pkl`.

### 4. Run the server
```bash
python app.py
```
Server starts on `http://localhost:5000`

---

## API Endpoints

### GET /api/v1/health
Returns server and model status.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "features": ["age", "sex", ...],
  "feature_count": 10,
  "hospitals_loaded": false,
  "hospital_count": 0
}
```

---

### POST /api/v1/predict
Run cardiac prediction.

**Request body (10-feature schema):**
```json
{
  "age": 55,
  "sex": 1,
  "bp_systolic": 145,
  "cholesterol": 280,
  "fasting_blood_sugar": 1,
  "max_heart_rate": 115,
  "exercise_angina": 1,
  "chest_pain_type": 1,
  "st_depression": 2.5,
  "resting_ecg": 1,
  "address": "Kolkata, West Bengal"
}
```

**Response:**
```json
{
  "request_id": "a1b2c3d4",
  "prediction": "Heart Disease Detected",
  "confidence_pct": 87.3,
  "severity": "Severe",
  "nearby_hospitals": [...],
  "features_used": ["age", "sex", ...]
}
```

---

### POST /api/v1/report
Generate and download a PDF report.

**Request body:** Pass the full response from `/predict` plus optional `patient_data`:
```json
{
  "request_id": "a1b2c3d4",
  "prediction": "Heart Disease Detected",
  "severity": "Severe",
  "confidence_pct": 87.3,
  "nearby_hospitals": [...],
  "patient_data": { "age": 55, "sex": 1, ... }
}
```

**Response:** PDF file download.

---

## Field Reference

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| age | int | 0–120 | Age in years |
| sex | int | 0–1 | 0=Female, 1=Male |
| bp_systolic | int | 50–300 | Systolic blood pressure (mmHg) |
| cholesterol | float | 0–600 | Cholesterol (mg/dL or binary 0/1) |
| fasting_blood_sugar | int | 0–1 | 1 if fasting BS > 120 mg/dL |
| max_heart_rate | int | 60–220 | Max heart rate achieved |
| exercise_angina | int | 0–1 | 1 = chest pain during exercise |
| chest_pain_type | int | 1–4 | 1=typical angina, 4=asymptomatic |
| st_depression | float | 0–10 | ST depression on ECG |
| resting_ecg | int | 0–2 | Resting ECG result |
| address | string | — | Optional, for hospital finder |