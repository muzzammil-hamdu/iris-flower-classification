from flask import Flask, request, jsonify, render_template_string
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return '''
    <h2>Iris Flower Prediction</h2>
    <form method="post" action="/predict-form">
        <input name="f1" placeholder="Sepal length"><br><br>
        <input name="f2" placeholder="Sepal width"><br><br>
        <input name="f3" placeholder="Petal length"><br><br>
        <input name="f4" placeholder="Petal width"><br><br>
        <button type="submit">Predict</button>
    </form>
    '''

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["features"]
    prediction = model.predict([data])
    return jsonify({"prediction": prediction.tolist()})

@app.route("/predict-form", methods=["POST"])
def predict_form():
    f1 = float(request.form["f1"])
    f2 = float(request.form["f2"])
    f3 = float(request.form["f3"])
    f4 = float(request.form["f4"])

    prediction = model.predict([[f1, f2, f3, f4]])[0]

    labels = ["Setosa", "Versicolor", "Virginica"]

    return f"<h2>Prediction: {labels[prediction]}</h2>"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)