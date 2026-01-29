import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from utils.gradcam import generate_gradcam, save_gradcam
from datetime import datetime
import os

# -------------------------------
# Load models once
# -------------------------------
global_model = load_model("models/global_disease_model.h5")

global_labels = [
    "alzheimers",
    "brain tumor",
    "brain stroke",
    "normal"
]

models = {
    "alzheimers": load_model("models/alzheimers_model.h5"),
    "brain_tumor": load_model("models/brain_tumor_model.h5"),
    "brain_stroke": load_model("models/brain_stroke_model.h5")
}

labels = {
    "alzheimers": [
        "MildDemented",
        "ModerateDemented",
        "NonDemented",
        "VeryMildDemented"
    ],
    "brain_tumor": ["Healthy", "Tumor"],
    "brain_stroke": ["Normal", "Stroke"]
}

# -------------------------------
# Prediction function
# -------------------------------
def predict_image(file, selected_disease, doctor_email=None):

    # ---------- SAVE ORIGINAL IMAGE ----------
    os.makedirs("static/uploads", exist_ok=True)

    img_name = f"scan_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
    original_path = os.path.join("static/uploads", img_name)

    file.stream.seek(0)
    Image.open(file.stream).convert("RGB").save(original_path)

    # ---------- PREPROCESS ----------
    img = Image.open(original_path).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ---------- GLOBAL DISEASE CHECK ----------
    if selected_disease != "brain_stroke":

        global_preds = global_model.predict(img_array)
        detected_index = int(np.argmax(global_preds))
        detected_disease = global_labels[detected_index]
        detected_confidence = float(np.max(global_preds)) * 100

        if detected_disease == "normal":
            return {"status": "unknown"}

        if detected_disease != selected_disease.replace("_", " "):
            return {
                "status": "mismatch",
                "detected": detected_disease,
                "selected": selected_disease.replace("_", " ")
            }

    # ---------- DISEASE-SPECIFIC MODEL ----------
    preds = models[selected_disease].predict(img_array)
    class_idx = int(np.argmax(preds))
    confidence = round(float(np.max(preds)) * 100, 2)

    # ---------- GRAD-CAM ----------
    original_img = cv2.imread(original_path)
    heatmap = generate_gradcam(models[selected_disease], img_array)

    heatmap_name = f"heatmap_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
    heatmap_path = save_gradcam(original_img, heatmap, heatmap_name)

    return {
        "status": "matched",
        "prediction": labels[selected_disease][class_idx],
        "confidence": confidence,
        "heatmap": heatmap_path,
        "original_image": original_path
    }
