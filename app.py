from flask import Flask, request, jsonify, render_template_string
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

# Home page with form
@app.route("/")
def home():
    return '''
    <h2>Iris Flower Prediction</h2>
    <form method="post" action="/predict-form">
        <label>Sepal Length:</label><br>
        <input name="f1"><br><br>

        <label>Sepal Width:</label><br>
        <input name="f2"><br><br>

        <label>Petal Length:</label><br>
        <input name="f3"><br><br>

        <label>Petal Width:</label><br>
        <input name="f4"><br><br>

        <button type="submit">Predict</button>
    </form>
    '''

# API endpoint (unchanged)
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["features"]
    prediction = model.predict([data])
    return jsonify({"prediction": prediction.tolist()})

# Form submission handler
@app.route("/predict-form", methods=["POST"])
def predict_form():
    try:
        f1 = float(request.form["f1"])
        f2 = float(request.form["f2"])
        f3 = float(request.form["f3"])
        f4 = float(request.form["f4"])

        prediction = model.predict([[f1, f2, f3, f4]])[0]

        labels = ["Setosa", "Versicolor", "Virginica"]

        return f"""
        <h2>Prediction: {labels[prediction]} 🌸</h2>
        <a href="/">Try Again</a>
        """
    except Exception as e:
        return f"<h3>Error: {str(e)}</h3>"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)