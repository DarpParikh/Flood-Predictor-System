import os
from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import joblib
from werkzeug.utils import secure_filename

# Configuration
UPLOAD_FOLDER = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max file

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and scaler
model = joblib.load(os.path.join("models", "flood_model.pkl"))
scaler = joblib.load(os.path.join("models", "scaler.pkl"))

# Update this with your actual training accuracy from train_model.py
TRAINING_ACCURACY = 0.9035

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        return redirect(url_for("predict"))
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        try:
            # Read form data (must match training features exactly)
            features = [
                float(request.form.get("MonsoonIntensity", 0)),
                float(request.form.get("TopographyDrainage", 0)),
                float(request.form.get("RiverManagement", 0)),
                float(request.form.get("Deforestation", 0)),
                float(request.form.get("Urbanization", 0)),
                float(request.form.get("ClimateChange", 0)),
                float(request.form.get("DamsQuality", 0)),
                float(request.form.get("SiltClogging", 0)),
                float(request.form.get("AgriculturalPractices", 0)),
                float(request.form.get("Encroachments", 0)),
                float(request.form.get("IneffectiveDisasterPreparedness", 0)),
                float(request.form.get("DrainageSystems", 0)),
                float(request.form.get("CoastalVulnerability", 0)),
                float(request.form.get("Landslides", 0)),
                float(request.form.get("Watersheds", 0)),
                float(request.form.get("DeterioratingInfrastructure", 0)),
                float(request.form.get("PopulationScore", 0)),
                float(request.form.get("WetlandLoss", 0)),
                float(request.form.get("InadequatePlanning", 0)),
                float(request.form.get("PoliticalInterference", 0))
            ]

            # Scale and predict
            features_array = np.array([features])
            features_scaled = scaler.transform(features_array)
            proba = model.predict_proba(features_scaled)[0, 1]
            pred = model.predict(features_scaled)[0]

            result_label = "🚨 HIGH FLOOD RISK" if pred == 1 else "✅ LOW FLOOD RISK"
            probability_percent = round(proba * 100, 2)

            # Handle image upload
            uploaded_image_path = None
            file = request.files.get("flood_image")
            if file and file.filename != "" and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(save_path)
                uploaded_image_path = url_for("static", filename=f"uploads/{filename}")

            # Plot paths
            cm_path = url_for("static", filename="plots/confusion_matrix.png")
            roc_path = url_for("static", filename="plots/roc_curve.png")
            fi_path = url_for("static", filename="plots/feature_importance.png")

            return render_template(
                "result.html",
                result_label=result_label,
                probability_percent=probability_percent,
                training_accuracy=TRAINING_ACCURACY,
                cm_path=cm_path,
                roc_path=roc_path,
                fi_path=fi_path,
                uploaded_image_path=uploaded_image_path
            )
        except Exception as e:
            return f"Error: {str(e)}. Please check your inputs."

    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)