import os
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------
# Load the trained model
# ---------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "random_forest_classifier.pkl")
model = joblib.load(MODEL_PATH)

DISEASE_MAP = {
    1: "Healthy",
    2: "Pre-Diabetes",
    3: "Hypertension",
    4: "Heart Disease",
    5: "Diabetes",
}


# ---------------------------------------------------------------
# Static pages
# ---------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/project")
def project():
    return render_template("project.html")


@app.route("/contact", methods=["GET", "POST"])
def contact():
    submitted = False
    if request.method == "POST":
        # In a real deployment you'd email/store this. For now we just
        # acknowledge receipt on the same page.
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        subject = request.form.get("subject", "").strip()
        message = request.form.get("message", "").strip()
        submitted = True
    return render_template("contact.html", submitted=submitted)


# ---------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html")

    try:
        age = float(request.form["Age"])
        gender = 1 if request.form["Gender"] == "Female" else 0
        bmi = float(request.form["BMI"])
        blood_pressure = float(request.form["BloodPressure"])
        glucose_level = float(request.form["GlucoseLevel"])
        cholesterol = float(request.form["Cholesterol"])
        heart_rate = float(request.form["HeartRate"])
        smoking = 1 if request.form["Smoking"] == "Yes" else 0
        alcohol = 1 if request.form["Alcohol"] == "Yes" else 0
        family_history = 1 if request.form["FamilyHistory"] == "Yes" else 0

        activity = request.form["PhysicalActivity"]
        activity_low = 1 if activity == "Low" else 0
        activity_medium = 1 if activity == "Medium" else 0

        features = np.array([[
            age,
            gender,
            bmi,
            blood_pressure,
            glucose_level,
            cholesterol,
            heart_rate,
            smoking,
            alcohol,
            family_history,
            activity_low,
            activity_medium,
        ]])

        prediction = int(model.predict(features)[0])
        result_text = DISEASE_MAP.get(prediction, "Unknown")

        return render_template("result.html", prediction=result_text)

    except Exception as exc:
     print(exc)
    return str(exc)
        # Missing/invalid form field - send the user back to the form
    return render_template(
            "predict.html",
            error=f"Please check your inputs: {exc}",
        )


if __name__ == "__main__":
    app.run(debug=True)
