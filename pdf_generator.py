from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import os
from datetime import datetime

def generate_pdf(report_text, filename):
    file_path = f"static/reports/{filename}"
    doc = SimpleDocTemplate(file_path)

    styles = getSampleStyleSheet()
    content = []

    for line in report_text.split("\n"):
        content.append(Paragraph(line, styles["Normal"]))

    doc.build(content)
    return file_path
