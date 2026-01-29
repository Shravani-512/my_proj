import requests
import os

def generate_disease_report(disease, prediction):
    disease = disease.replace("_", " ").title()

    reports = {
        "Alzheimers": (
            "Alzheimer’s disease is a progressive neurological disorder "
            "that causes memory loss and cognitive decline. "
            "Early diagnosis helps in slowing progression and managing symptoms."
        ),
        "Brain Cancer": (
            "Brain cancer involves abnormal growth of cells within the brain. "
            "Early detection helps in planning surgery, radiation, or chemotherapy."
        ),
        "Brain Stroke": (
            "Brain stroke occurs due to interrupted blood supply to the brain. "
            "Immediate diagnosis is critical to reduce long-term neurological damage."
        )
    }

    base_text = reports.get(
        disease,
        "Neurological disorder detected. Further clinical analysis is recommended."
    )

    return f"""
Disease Overview:
{base_text}

Predicted Condition:
{prediction}

Clinical Note:
This AI-generated analysis is intended to assist doctors and should not replace
professional medical judgment.
"""
