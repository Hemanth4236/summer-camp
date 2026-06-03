from flask import Flask, request, render_template
import pickle

from utils import MODEL_PATH

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Run train.py first to create the model."
    )

with MODEL_PATH.open("rb") as file:
    model = pickle.load(file)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.ihtml")

@app.route("/predict", methods=["POST"])
def predict():
    name = request.form.get("name", "").strip()
    if not name:
        return render_template("index.ihtml", error="Please enter a name.")
    prediction = model.predict([name])[0]
    return render_template("index.ihtml", name=name, prediction=prediction)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
