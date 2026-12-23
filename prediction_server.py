"""Flask API for the Wi-Fi CSI CNN-LSTM simulation.

This server expects one raw CSI window:
- amplitude: 200 x 30
- phase:     200 x 30

Preprocessing, filtering, phase unwrapping, normalization, and class mapping
are handled by the shared functions in model/predict.py.
This is a synthetic simulation pipeline, not a real ESP32 CSI receiver.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from flask import Flask, jsonify, request

from predict import (
    EXPECTED_CLASSES,
    SUBCARRIERS,
    TIME_STEPS,
    load_resources,
    prepare_input,
    predict_activity,
)


# ---------------------------------------------------------------------
# 1. SERVER CONFIGURATION
# ---------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

HOST = "127.0.0.1"
PORT = 5000

# Load the model exactly once when the server starts.
print("\nStarting Wi-Fi CSI CNN-LSTM prediction server...")
model, feature_mean, feature_std, class_names = load_resources()

if tuple(class_names.tolist()) != EXPECTED_CLASSES:
    raise RuntimeError(
        "Loaded model class order does not match the expected class order: "
        f"{class_names.tolist()}"
    )

# Serialize calls to the Keras model in case Flask handles overlapping requests.
PREDICTION_LOCK = threading.Lock()
print("CNN-LSTM model loaded successfully.")
print(f"Supported activities: {', '.join(class_names.tolist())}")
print(f"Expected CSI window: {TIME_STEPS} frames x {SUBCARRIERS} subcarriers")


# ---------------------------------------------------------------------
# 2. CORS HEADERS FOR THE LOCAL HTML SIMULATION
# ---------------------------------------------------------------------
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------------
# 3. BASIC AND HEALTH ROUTES
# ---------------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify(
        {
            "project": "Privacy-Preserving Wi-Fi CSI Sensing",
            "server": "running",
            "model": "CNN-LSTM",
            "status": "ready",
            "note": "Inference uses simulated CSI, not live ESP32 measurements.",
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": model is not None,
            "activities": class_names.tolist(),
            "input_shape": [TIME_STEPS, SUBCARRIERS, 2],
            "feature_order": ["amplitude", "phase"],
        }
    )


# ---------------------------------------------------------------------
# 4. CSI PREDICTION ROUTE
# ---------------------------------------------------------------------
@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return ("", 204)

    try:
        payload: Any = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(
                {"success": False, "error": "Request body must be a JSON object."}
            ), 400

        if "amplitude" not in payload or "phase" not in payload:
            return jsonify(
                {
                    "success": False,
                    "error": "Both 'amplitude' and 'phase' fields are required.",
                }
            ), 400

        amplitude = np.asarray(payload["amplitude"], dtype=np.float32)
        phase = np.asarray(payload["phase"], dtype=np.float32)

        expected_raw_shape = (TIME_STEPS, SUBCARRIERS)
        if amplitude.shape != expected_raw_shape:
            return jsonify(
                {
                    "success": False,
                    "error": (
                        f"Amplitude must have shape {expected_raw_shape}; "
                        f"received {amplitude.shape}."
                    ),
                }
            ), 400

        if phase.shape != expected_raw_shape:
            return jsonify(
                {
                    "success": False,
                    "error": (
                        f"Phase must have shape {expected_raw_shape}; "
                        f"received {phase.shape}."
                    ),
                }
            ), 400

        if not np.isfinite(amplitude).all():
            return jsonify(
                {"success": False, "error": "Amplitude contains NaN or infinite values."}
            ), 400

        if not np.isfinite(phase).all():
            return jsonify(
                {"success": False, "error": "Phase contains NaN or infinite values."}
            ), 400

        # This performs the exact shared preprocessing contract:
        # moving-average amplitude, unwrap + moving-average phase,
        # feature stacking, and training-statistic normalization.
        model_input = prepare_input(
            amplitude,
            phase,
            feature_mean,
            feature_std,
        )

        with PREDICTION_LOCK:
            result = predict_activity(model, model_input, class_names)

        # Diagnostics help compare the simulation's raw CSI range with training.
        diagnostics = {
            "amplitude_mean": float(np.mean(amplitude)),
            "amplitude_std": float(np.std(amplitude)),
            "phase_mean": float(np.mean(phase)),
            "phase_std": float(np.std(phase)),
            "model_input_shape": list(model_input.shape),
        }

        print(
            "Prediction: "
            f"{result['raw_prediction']} "
            f"({result['confidence'] * 100:.2f}%) | "
            f"amp_mean={diagnostics['amplitude_mean']:.4f} | "
            f"phase_std={diagnostics['phase_std']:.4f}"
        )

        return jsonify(
            {
                "success": True,
                "prediction": result,
                "diagnostics": diagnostics,
            }
        ), 200

    except (ValueError, TypeError, OverflowError) as error:
        return jsonify({"success": False, "error": str(error)}), 400

    except Exception:
        app.logger.exception("Unexpected prediction error")
        return jsonify(
            {"success": False, "error": "Prediction failed. Check the server terminal."}
        ), 500


# ---------------------------------------------------------------------
# 5. REQUEST SIZE ERROR
# ---------------------------------------------------------------------
@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(
        {"success": False, "error": "CSI request is too large (5 MB limit)."}
    ), 413


# ---------------------------------------------------------------------
# 6. START SERVER
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 52)
    print(" WIFI CSI CNN-LSTM PREDICTION SERVER")
    print("=" * 52)
    print(f"Server URL : http://{HOST}:{PORT}")
    print(f"Health URL : http://{HOST}:{PORT}/health")
    print(f"Predict API: http://{HOST}:{PORT}/predict")
    print("Press CTRL+C to stop the server.\n")

    app.run(host=HOST, port=PORT, debug=False, threaded=True)
