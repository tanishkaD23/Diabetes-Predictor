from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("diabetes_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    pregnancies = int(request.form["pregnancies"])
    glucose = int(request.form["glucose"])
    bloodpressure = int(request.form["bloodpressure"])
    skinthickness = int(request.form["skinthickness"])
    insulin = int(request.form["insulin"])
    bmi = float(request.form["bmi"])
    dpf = float(request.form["dpf"])
    age = int(request.form["age"])

    features = np.array([[pregnancies,
                          glucose,
                          bloodpressure,
                          skinthickness,
                          insulin,
                          bmi,
                          dpf,
                          age]])

    prediction = model.predict(features)[0]

    if prediction == 1:
        result = "⚠ High Risk of Diabetes"
    else:
        result = "✅ No Diabetes Detected"

    return render_template("result.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)