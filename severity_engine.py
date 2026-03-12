import logging
logger = logging.getLogger(__name__)


def classify_severity(prediction: int, patient: dict) -> str:
    """
    Classify cardiac severity. Works with both 6-feature and 10-feature input.
    Returns: "Healthy" | "Mild" | "Moderate" | "Severe"
    """
    if prediction == 0:
        return "Healthy"

    score = 0

    # Blood pressure
    bp = patient.get("bp_systolic", 0)
    if bp >= 160:       score += 2
    elif bp >= 140:     score += 1

    # Chest pain (10-feature schema only)
    chest_pain = patient.get("chest_pain_type")
    if chest_pain is not None:
        if chest_pain == 1:   score += 2
        elif chest_pain == 2: score += 1

    # Max heart rate (10-feature schema only)
    hr = patient.get("max_heart_rate")
    if hr is not None:
        if hr < 120:    score += 2
        elif hr < 140:  score += 1

    # ST depression (10-feature schema only)
    st = patient.get("st_depression", 0)
    if st >= 2.0:       score += 2
    elif st >= 1.0:     score += 1

    # Exercise angina (10-feature schema only)
    if patient.get("exercise_angina", 0) == 1:
        score += 1

    # Smoking (6-feature schema)
    if patient.get("smoking", 0) == 1:
        score += 1

    # High cholesterol
    chol = patient.get("cholesterol", 0)
    if chol > 240:
        score += 1

    # Glucose / fasting blood sugar (both schemas)
    glucose = patient.get("glucose", patient.get("fasting_blood_sugar", 0))
    if glucose == 1:
        score += 1

    if score >= 6:      return "Severe"
    elif score >= 3:    return "Moderate"
    else:               return "Mild"