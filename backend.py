"""
Crop Recommendation System — Backend API (Flask)
================================================
Loads the trained KNN and Decision Tree models exported from the
Google Colab notebook and exposes a prediction endpoint.

The Streamlit frontend (frontend.py) and any HTML frontend both talk to this.

Run locally:
    pip install -r requirements.txt
    python backend.py
API runs at http://127.0.0.1:5000

Files needed next to this script:
    knn_crop_model.pkl
    knn_scaler.pkl
    decision_tree_crop_model.pkl
    selected_crop_model.pkl   (optional)
    model_selection.txt       (optional)
"""

import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # allows the frontend (different port/domain) to call this API

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

KNN_MODEL_PATH       = os.path.join(BASE_DIR, "knn_crop_model.pkl")
KNN_SCALER_PATH      = os.path.join(BASE_DIR, "knn_scaler.pkl")
TREE_MODEL_PATH      = os.path.join(BASE_DIR, "decision_tree_crop_model.pkl")
SELECTED_MODEL_PATH  = os.path.join(BASE_DIR, "selected_crop_model.pkl")
MODEL_SELECTION_PATH = os.path.join(BASE_DIR, "model_selection.txt")

FEATURES = ["N", "P", "K", "temperature", "rainfall", "ph"]

# --- Load models once at startup ---
knn_model  = joblib.load(KNN_MODEL_PATH)
knn_scaler = joblib.load(KNN_SCALER_PATH)
tree_model = joblib.load(TREE_MODEL_PATH)

if os.path.exists(MODEL_SELECTION_PATH):
    with open(MODEL_SELECTION_PATH) as f:
        SELECTED_MODEL_NAME = f.read().strip() or "Decision Tree"
else:
    SELECTED_MODEL_NAME = "Decision Tree"


def predict_crop(features: dict, model_choice: str = None):
    """Return (crop_label, model_used) for one sample."""
    missing = [f for f in FEATURES if f not in features]
    if missing:
        raise ValueError(f"Missing required feature(s): {', '.join(missing)}")

    row = pd.DataFrame([[features[f] for f in FEATURES]], columns=FEATURES)
    choice = (model_choice or SELECTED_MODEL_NAME).strip().lower()

    if choice == "knn":
        scaled = knn_scaler.transform(row)
        return str(knn_model.predict(scaled)[0]), "KNN"

    return str(tree_model.predict(row)[0]), "Decision Tree"


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Crop Recommendation System API is running",
        "selected_model": SELECTED_MODEL_NAME,
        "features": FEATURES,
        "endpoints": {"POST /predict": "Predict a crop from soil & climate values"}
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    try:
        # coerce inputs to float so strings from a form don't break prediction
        features = {k: float(data[k]) for k in FEATURES if k in data}
        crop, used_model = predict_crop(features, data.get("model"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {e}"}), 500

    return jsonify({"crop": crop, "model": used_model})


if __name__ == "__main__":
    # use_reloader off => models loaded only once
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
