import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "liner.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Must match the training column names and order
FEATURES = [
    "Square_Footage",
    "Num_Bedrooms",
    "Num_Bathrooms",
    "Year_Built",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality",
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>House Price Predictor</title>
  <style>
    body{font-family:system-ui,sans-serif;background:#f4f6f8;margin:0;padding:24px;color:#1f2937}
    .card{max-width:480px;margin:0 auto;background:#fff;padding:24px;border-radius:12px;box-shadow:0 2px 10px rgba(0,0,0,.08)}
    h1{font-size:1.4rem;margin-top:0}
    label{display:block;margin:12px 0 4px;font-size:.9rem}
    input{width:100%;padding:8px;border:1px solid #cbd5e1;border-radius:6px;box-sizing:border-box}
    button{margin-top:18px;width:100%;padding:10px;background:#2563eb;color:#fff;border:0;border-radius:6px;font-size:1rem;cursor:pointer}
    .result{margin-top:18px;padding:12px;background:#ecfdf5;border-radius:6px;font-weight:600}
    .error{background:#fef2f2;color:#b91c1c}
  </style>
</head>
<body>
  <div class="card">
    <h1>House Price Predictor</h1>
    <form method="post" action="/">
      {% for f in features %}
      <label>{{ f.replace('_',' ') }}
        <input type="number" step="any" name="{{ f }}" value="{{ values.get(f,'') }}" required>
      </label>
      {% endfor %}
      <button type="submit">Predict</button>
    </form>
    {% if prediction is not none %}<div class="result">Predicted price: ${{ "{:,.2f}".format(prediction) }}</div>{% endif %}
    {% if error %}<div class="result error">{{ error }}</div>{% endif %}
  </div>
</body>
</html>
"""


def predict_one(data):
    row = {f: float(data[f]) for f in FEATURES}
    df = pd.DataFrame([row], columns=FEATURES)
    return float(model.predict(df)[0])


@app.route("/", methods=["GET", "POST"])
def home():
    prediction, error, values = None, None, {}
    if request.method == "POST":
        values = request.form.to_dict()
        try:
            prediction = predict_one(values)
        except (KeyError, ValueError):
            error = "Please enter a valid number in every field."
    return render_template_string(
        PAGE, features=FEATURES, values=values, prediction=prediction, error=error
    )


@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify({"predicted_price": predict_one(data)})
    except (KeyError, ValueError, TypeError):
        return jsonify({"error": f"Send JSON with numeric fields: {FEATURES}"}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
