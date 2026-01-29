from flask import Flask, render_template, request, redirect, session, send_file
from flask import Flask, render_template, request, redirect, session, make_response
from utils.auth import register_doctor, login_doctor
from utils.prediction import predict_image
from utils.chatbot import disease_bot
import csv
from report_generator import generate_disease_report
from pdf_generator import generate_pdf
from datetime import datetime
import os
import pytz
import io
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import pdfkit


app = Flask(__name__)
app.secret_key = "neuro_secret"

CONFIDENCE_THRESHOLD = 70.0  # %

# ===================== LOGIN =====================
@app.route("/", methods=["GET", "POST"])
def login():
    if "doctor" in session:
        return redirect("/home")

    if request.method == "POST":
        user = login_doctor(
            request.form["email"],
            request.form["password"]
        )
        if user:
            session["doctor"] = user
            return redirect("/home")

    return render_template("login.html")


# ===================== REGISTER =====================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        register_doctor(
            request.form["username"],
            request.form["email"],
            request.form["password"]
        )
        return redirect("/")
    return render_template("register.html")


# ===================== HOME =====================
@app.route("/home")
def home():
    if "doctor" not in session:
        return redirect("/")

    tz = pytz.timezone("Asia/Kolkata")
    now = datetime.now(tz)

    return render_template(
        "home.html",
        current_date=now.strftime("%B %d, %Y"),
        current_time=now.strftime("%I:%M %p")
    )


# ===================== DETECT =====================
@app.route("/detect", methods=["GET", "POST"])
def detect():
    if "doctor" not in session:
        return redirect("/")

    # -------------------- GET REQUEST --------------------
    if request.method == "GET":
        return render_template("detect.html", result=None)

    # -------------------- SAFE FORM READ --------------------
    disease = request.form.get("disease")  # may be empty (auto-detect)
    file = request.files.get("image")

    if not file:
        return render_template(
            "detect.html",
            result=None,
            error="❌ Please upload a brain scan image."
        )

    # -------------------- AI PREDICTION --------------------
    output = predict_image(file, disease, session["doctor"])

    if not output or output.get("status") == "error":
        return render_template(
            "detect.html",
            result=None,
            error="❌ Prediction failed. Please try again."
        )

    # -------------------- NORMAL / UNKNOWN CASE --------------------
    if output.get("status") == "unknown":
        return render_template(
            "detect.html",
            result=None,
            error="⚠️ Uploaded image appears to be a normal / healthy scan."
        )

    # -------------------- MISMATCH CASE (OPTIONAL LOGIC) --------------------
    if output.get("status") == "mismatch":
        return render_template(
            "detect.html",
            result=None,
            error=(
                f"❌ Image belongs to "
                f"{output.get('detected','unknown').title()} but you selected "
                f"{output.get('selected','unknown').title()}."
            )
        )

    # -------------------- EXTRACT RESULT SAFELY --------------------
    prediction = output.get("prediction")
    confidence = output.get("confidence")
    detected_disease = output.get("disease") or disease

    if prediction is None or confidence is None:
        return render_template(
            "detect.html",
            result=None,
            error="❌ Invalid prediction output."
        )

    # -------------------- CONFIDENCE THRESHOLD --------------------
    if confidence < CONFIDENCE_THRESHOLD:
        return render_template(
            "detect.html",
            result=None,
            error="❌ Confidence too low. Scan may not be clinically valid."
        )

    # -------------------- GENERATE AI REPORT TEXT --------------------
    ai_text = generate_disease_report(detected_disease, prediction)

    full_report = f"""
AI-Based Neurological Disease Detection Report

Detected Disease : {detected_disease.replace('_',' ').title()}
Prediction       : {prediction}
Confidence Score : {confidence:.2f} %

Date             : {datetime.now().strftime("%d-%m-%Y")}
Doctor           : {session['doctor']}

{ai_text}

DISCLAIMER:
This AI-generated report is for clinical decision support only.
"""

    # -------------------- GENERATE PDF --------------------
    pdf_name = f"report_{datetime.now().strftime('%Y%m%d%H%M%S')}.pdf"
    pdf_path = generate_pdf(full_report, pdf_name)

    # -------------------- SAVE FOR DASHBOARD (SESSION) --------------------
    session["last_report"] = {
        "date": datetime.now().strftime("%d-%m-%Y"),
        "disease": detected_disease,
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "heatmap": output.get("heatmap"),
        "original_image": output.get("original_image"),
        "pdf": pdf_path
    }

    # -------------------- SAVE TO CHAT HISTORY (CSV) --------------------
    csv_path = "data/chat_history.csv"
    os.makedirs("data", exist_ok=True)
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "doctor",
                "disease",
                "prediction",
                "confidence",
                "question",
                "answer",
                "report_pdf"
            ])

        writer.writerow([
            datetime.now().strftime("%d-%m-%Y %H:%M"),
            session.get("doctor"),
            detected_disease,
            prediction,
            round(confidence, 2),
            "—",
            "AI prediction generated",
            pdf_path
        ])

    # -------------------- REDIRECT TO DASHBOARD --------------------
    return redirect("/dashboard")

# ===================== DASHBOARD =====================
@app.route("/dashboard")
def dashboard():
    if "doctor" not in session:
        return redirect("/")

    report = session.get("last_report")

    if not report:
        return render_template("dashboard.html", no_data=True)

    confidence = float(report["confidence"])

    if confidence >= 85:
        severity = "High"
        severity_color = "danger"
    elif confidence >= 70:
        severity = "Medium"
        severity_color = "warning"
    else:
        severity = "Low"
        severity_color = "success"

    return render_template(
        "dashboard.html",
        no_data=False,
        report=report,
        confidence=confidence,
        severity=severity,
        severity_color=severity_color
    )


# ===================== DASHBOARD PDF =====================
@app.route("/dashboard/pdf")
def dashboard_pdf():
    if "doctor" not in session:
        return redirect("/")

    report = session.get("last_report")
    if not report:
        return redirect("/dashboard")

    confidence = float(report["confidence"])

    if confidence >= 85:
        severity = "High"
        severity_color = "danger"
    elif confidence >= 70:
        severity = "Medium"
        severity_color = "warning"
    else:
        severity = "Low"
        severity_color = "success"

    # ✅ Convert relative paths to absolute file paths
    base_dir = os.path.abspath(os.getcwd())

    original_image_path = os.path.join(base_dir, report["original_image"])
    heatmap_path = os.path.join(base_dir, report["heatmap"])

    rendered_html = render_template(
        "dashboard_pdf.html",
        report=report,
        confidence=confidence,
        severity=severity,
        severity_color=severity_color,
        original_image=original_image_path,
        heatmap_image=heatmap_path
    )

    # ✅ wkhtmltopdf configuration
    config = pdfkit.configuration(
        wkhtmltopdf=os.path.join(base_dir, "wkhtmltopdf", "bin", "wkhtmltopdf.exe")
    )

    options = {
        "enable-local-file-access": "",
        "encoding": "UTF-8",
        "quiet": ""
    }

    pdf = pdfkit.from_string(
        rendered_html,
        False,
        configuration=config,
        options=options
    )

    response = make_response(pdf)
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = "attachment; filename=NeuroCare_Report.pdf"

    return response

# ===================== ANALYSIS =====================
@app.route("/analysis", methods=["GET", "POST"])
def analysis():
    if "doctor" not in session:
        return redirect("/")

    if request.method == "POST":
        os.makedirs("data", exist_ok=True)
        with open("data/analysis.csv", "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                session["doctor"],
                request.form["disease"],
                request.form["analysis"],
                datetime.now().strftime("%d-%m-%Y %H:%M")
            ])

    return render_template("analysis.html")


# ===================== CHATBOT =====================
@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():
    response = None
    csv_path = "data/chat_history.csv"

    if request.method == "POST":
        question = request.form["question"]
        response = disease_bot(question)

        case = session.get("last_report", {})
        file_exists = os.path.exists(csv_path)

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            if not file_exists:
                writer.writerow([
                    "timestamp",
                    "doctor",
                    "disease",
                    "prediction",
                    "confidence",
                    "question",
                    "answer",
                    "report_pdf"
                ])

            writer.writerow([
                datetime.now().strftime("%d-%m-%Y %H:%M"),
                session.get("doctor"),
                case.get("disease"),
                case.get("prediction"),
                case.get("confidence"),
                question,
                response,
                case.get("pdf")
            ])

    return render_template("chatbot.html", response=response)


# ===================== CHAT HISTORY =====================
@app.route("/chat-history")
def chat_history():
    records = []
    csv_path = "data/chat_history.csv"

    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            records = list(reader)

    return render_template("chat_history.html", records=records)


# ===================== LOGOUT =====================
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


# ===================== RUN =====================
if __name__ == "__main__":
    app.run(debug=True)
