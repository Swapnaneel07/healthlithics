import os
import logging
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.pdfgen import canvas

logger = logging.getLogger(__name__)


def generate_medical_report(data: dict, filepath: str) -> bool:
    """
    Generate a PDF medical prediction report.
    Args:
        data:     Dict with prediction, severity, nearby_hospitals, patient_data, etc.
        filepath: Output path for the PDF file.
    Returns:
        True on success, False on failure.
    """
    try:
        dir_name = os.path.dirname(filepath)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        c = canvas.Canvas(filepath, pagesize=A4)
        width, height = A4
        margin = 40

        # ── Header ─────────────────────────────────────────────────────────────
        c.setFillColor(colors.HexColor("#1a73e8"))
        c.rect(0, height - 65, width, 65, fill=True, stroke=False)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 18)
        c.drawString(margin, height - 35, "Healithics — AI Cardiac Prediction Report")
        c.setFont("Helvetica", 10)
        c.drawString(margin, height - 52, f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}")

        y = height - 90

        # ── Prediction Summary box ─────────────────────────────────────────────
        c.setFillColor(colors.HexColor("#f8f9fa"))
        c.rect(margin, y - 70, width - 2*margin, 70, fill=True, stroke=False)
        c.setStrokeColor(colors.HexColor("#dee2e6"))
        c.rect(margin, y - 70, width - 2*margin, 70, fill=False, stroke=True)

        severity    = data.get("severity", "N/A")
        prediction  = data.get("domain", data.get("prediction", "N/A"))
        request_id  = data.get("request_id", "N/A")
        confidence  = data.get("confidence_pct", "N/A")
        patient_name = data.get("patient_data", {}).get("patient_name", "")

        severity_colors = {
            "Severe":   colors.HexColor("#dc3545"),
            "Moderate": colors.HexColor("#fd7e14"),
            "Mild":     colors.HexColor("#28a745"),
            "Healthy":  colors.HexColor("#20c997"),
        }

        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 13)
        c.drawString(margin + 10, y - 20, "Prediction Result")
        c.setFont("Helvetica", 11)
        if patient_name:
            c.drawString(margin + 10, y - 38, f"Patient:      {patient_name}")
            c.drawString(margin + 10, y - 54, f"Request ID:   {request_id}")
        else:
            c.drawString(margin + 10, y - 38, f"Request ID:   {request_id}")
            c.drawString(margin + 10, y - 54, f"Diagnosis:    {prediction}")
        c.drawString(margin + 10, y - (70 if patient_name else 54), f"Diagnosis:    {prediction}" if patient_name else "")
        if confidence != "N/A":
            c.drawString(width // 2, y - 38, f"Confidence:   {confidence}%")
        c.setFillColor(severity_colors.get(severity, colors.black))
        c.setFont("Helvetica-Bold", 11)
        c.drawString(width // 2, y - 54, f"Severity:     {severity}")
        c.setFillColor(colors.black)

        y -= 90

        # ── Patient Data ───────────────────────────────────────────────────────
        patient = data.get("patient_data", {})
        if patient:
            c.setFont("Helvetica-Bold", 12)
            c.drawString(margin, y, "Patient Data")
            y -= 5
            c.setStrokeColor(colors.HexColor("#1a73e8"))
            c.line(margin, y, width - margin, y)
            y -= 15

            field_labels = {
                "age": "Age", "sex": "Sex (0=F, 1=M)",
                "bp_systolic": "Systolic BP (mmHg)", "cholesterol": "Cholesterol",
                "fasting_blood_sugar": "Fasting Blood Sugar", "glucose": "Glucose",
                "smoking": "Smoking", "max_heart_rate": "Max Heart Rate",
                "exercise_angina": "Exercise Angina", "chest_pain_type": "Chest Pain Type",
                "st_depression": "ST Depression", "resting_ecg": "Resting ECG",
            }

            c.setFont("Helvetica", 10)
            col_x = [margin + 10, width // 2]
            col, row_y = 0, y

            for key, label in field_labels.items():
                if key in patient:
                    c.drawString(col_x[col], row_y, f"{label}: {patient[key]}")
                    col += 1
                    if col >= 2:
                        col = 0
                        row_y -= 16

            y = row_y - 25

        # ── Nearby Hospitals ───────────────────────────────────────────────────
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin, y, "Nearby Cardiology Hospitals")
        y -= 5
        c.setStrokeColor(colors.HexColor("#1a73e8"))
        c.line(margin, y, width - margin, y)
        y -= 15

        hospitals = data.get("nearby_hospitals", [])
        c.setFont("Helvetica", 10)

        if not hospitals:
            c.setFillColor(colors.grey)
            c.drawString(margin + 10, y, "No nearby hospitals found or address not provided.")
            c.setFillColor(colors.black)
            y -= 20
        else:
            for h in hospitals[:5]:
                if y < 100:
                    c.showPage()
                    y = height - 60
                    c.setFont("Helvetica", 10)

                c.setFont("Helvetica-Bold", 10)
                c.setFillColor(colors.HexColor("#1a73e8"))
                c.drawString(margin + 10, y, f"- {h.get('name','Unknown')}  ({h.get('distance_km','?')} km)")
                c.setFillColor(colors.black)
                y -= 14
                c.setFont("Helvetica", 9)
                c.drawString(margin + 20, y, f"Address: {h.get('address','N/A')}")
                y -= 12
                c.drawString(margin + 20, y, f"Phone: {h.get('phone','N/A')}   |   Emergency: {h.get('emergency','N/A')}")
                y -= 20

        # ── Disclaimer ─────────────────────────────────────────────────────────
        if y < 80:
            c.showPage()
            y = height - 60

        c.setFillColor(colors.HexColor("#fff3cd"))
        c.rect(margin, y - 42, width - 2*margin, 42, fill=True, stroke=False)
        c.setStrokeColor(colors.HexColor("#ffc107"))
        c.rect(margin, y - 42, width - 2*margin, 42, fill=False, stroke=True)
        c.setFont("Helvetica-Bold", 9)
        c.setFillColor(colors.HexColor("#856404"))
        c.drawString(margin + 10, y - 14, "Disclaimer")
        c.setFont("Helvetica-Oblique", 8)
        c.drawString(margin + 10, y - 27,
                     "This report is AI-generated and is NOT a substitute for medical diagnosis.")
        c.drawString(margin + 10, y - 39,
                     "Consult a qualified healthcare professional before making any medical decisions.")

        c.setFillColor(colors.black)
        c.showPage()
        c.save()
        logger.info(f"Report saved to {filepath}")
        return True

    except Exception as e:
        logger.error(f"Failed to generate report at '{filepath}': {e}")
        return False