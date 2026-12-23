
import numpy as np
import tensorflow as tf

from pathlib import Path

# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = PROJECT_DIR / "model" / "csi_activity_model.keras"
DATA_FILE = PROJECT_DIR / "data" / "prepared_csi_dataset.npz"

ACTIVITIES = [
    "empty",
    "entering",
    "walking",
    "standing",
    "leaving"
]

EXPECTED_SHAPE = (200, 30, 2)


# =====================================================
# 2. LOAD MODEL AND NORMALIZATION DATA
# =====================================================

def load_resources():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Prepared dataset not found. Run prepare_dataset.py first."
        )

    model = tf.keras.models.load_model(
        MODEL_FILE,
        compile=False
    )

    with np.load(DATA_FILE, allow_pickle=False) as data:

        mean = data["feature_mean"]
        std = data["feature_std"]

        class_names = data["label_names"].astype(str)

    if tuple(model.input_shape[1:]) != EXPECTED_SHAPE:
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}"
        )

    if len(class_names) != model.output_shape[-1]:
        raise ValueError(
            "Model output classes do not match dataset labels."
        )

    return model, mean, std, class_names


# =====================================================
# 3. PREPARE CSI INPUT
# =====================================================

def prepare_input(amplitude, phase, mean, std):

    amplitude = np.asarray(amplitude, dtype=np.float32)
    phase = np.asarray(phase, dtype=np.float32)

    if amplitude.shape != (200, 30):
        raise ValueError(
            f"Amplitude shape must be (200,30), got {amplitude.shape}"
        )

    if phase.shape != (200, 30):
        raise ValueError(
            f"Phase shape must be (200,30), got {phase.shape}"
        )

    if not np.isfinite(amplitude).all():
        raise ValueError("Amplitude contains invalid values.")

    if not np.isfinite(phase).all():
        raise ValueError("Phase contains invalid values.")

    sample = np.stack(
        [amplitude, phase],
        axis=-1
    )

    sample = (sample - mean.reshape(1, 1, 2)) / np.maximum(
        std.reshape(1, 1, 2), 1e-8
    )

    return np.expand_dims(sample, axis=0).astype(np.float32)


# =====================================================
# 4. PREDICT ACTIVITY
# =====================================================

def predict_activity(model, sample, class_names):

    probabilities = model.predict(
        sample,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    results = {
        "activity": str(class_names[predicted_index]),
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            str(class_names[i]): float(probabilities[i])
            for i in range(len(class_names))
        }
    }

    return results


# =====================================================
# 5. TEST USING A HELD-OUT DATASET SAMPLE
# =====================================================

def test_prediction(model, mean, std, class_names):

    with np.load(DATA_FILE, allow_pickle=False) as data:

        X_test = data["X_test"]
        y_test = data["y_test"]

    sample_index = 0

    # X_test is already normalized by prepare_dataset.py.
    # Do not normalize it a second time.
    sample = X_test[sample_index:sample_index + 1]

    result = predict_activity(
        model,
        sample,
        class_names
    )

    actual_activity = class_names[int(y_test[sample_index])]

    print("\n" + "=" * 45)
    print("CSI ACTIVITY PREDICTION")
    print("=" * 45)

    print(f"Actual activity    : {actual_activity}")
    print(f"Predicted activity : {result['activity']}")
    print(f"Confidence         : {result['confidence'] * 100:.2f}%")

    print("\nClass probabilities:")

    for activity, probability in result["probabilities"].items():

        print(
            f"{activity:12s}: {probability * 100:.2f}%"
        )

    print("\nPrediction:", 
          "CORRECT" if actual_activity == result["activity"]
          else "INCORRECT")


# =====================================================
# 6. MAIN
# =====================================================

if __name__ == "__main__":

    print("Loading CNN-LSTM model...")

    model, mean, std, class_names = load_resources()

    print("Model loaded successfully.")

    test_prediction(
        model,
        mean,
        std,
        class_names
    )
