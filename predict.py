"""CNN-LSTM CSI prediction helpers.

Training input convention:
    (samples, 200, 30, 2)
    feature order = [filtered_amplitude, filtered_phase]

The Flask API passes one raw 200 x 30 amplitude/phase window to
prepare_input(). This module applies the training preprocessing and
normalization, then adds exactly one batch dimension.
"""

from pathlib import Path
import numpy as np
import tensorflow as tf

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = PROJECT_DIR / "model" / "csi_activity_model.keras"
DATA_FILE = PROJECT_DIR / "data" / "prepared_csi_dataset.npz"

TIME_STEPS = 200
SUBCARRIERS = 30
FEATURES = 2
EXPECTED_SHAPE = (TIME_STEPS, SUBCARRIERS, FEATURES)
CONFIDENCE_THRESHOLD = 0.60
FILTER_WINDOW = 5
EXPECTED_CLASSES = ("empty", "entering", "walking", "standing", "leaving")


def moving_average(signal: np.ndarray, window_size: int = FILTER_WINDOW) -> np.ndarray:
    """Centered moving average with edge padding, matching signal_analysis.py."""
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("moving_average expects a one-dimensional signal.")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("Filter window must be a positive odd number.")
    if window_size == 1:
        return signal.copy()
    pad = window_size // 2
    padded = np.pad(signal, (pad, pad), mode="edge")
    kernel = np.ones(window_size, dtype=np.float32) / float(window_size)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def preprocess_raw_window(amplitude: np.ndarray, phase: np.ndarray):
    """Apply the same 5-point amplitude and unwrapped-phase filtering as training."""
    amplitude = np.asarray(amplitude, dtype=np.float32)
    phase = np.asarray(phase, dtype=np.float32)

    expected_2d = (TIME_STEPS, SUBCARRIERS)
    if amplitude.shape != expected_2d:
        raise ValueError(f"Amplitude must have shape {expected_2d}; got {amplitude.shape}.")
    if phase.shape != expected_2d:
        raise ValueError(f"Phase must have shape {expected_2d}; got {phase.shape}.")
    if not np.isfinite(amplitude).all():
        raise ValueError("Amplitude contains NaN or infinite values.")
    if not np.isfinite(phase).all():
        raise ValueError("Phase contains NaN or infinite values.")

    filtered_amplitude = np.empty_like(amplitude, dtype=np.float32)
    filtered_phase = np.empty_like(phase, dtype=np.float32)

    for subcarrier in range(SUBCARRIERS):
        filtered_amplitude[:, subcarrier] = moving_average(
            amplitude[:, subcarrier], FILTER_WINDOW
        )

    # Match signal_analysis.py: unwrap independently down time for each tone,
    # then apply the same centered moving average.
    unwrapped_phase = np.unwrap(phase, axis=0)
    for subcarrier in range(SUBCARRIERS):
        filtered_phase[:, subcarrier] = moving_average(
            unwrapped_phase[:, subcarrier], FILTER_WINDOW
        )

    return filtered_amplitude, filtered_phase


def load_resources():
    """Load the trained model, training normalization statistics and labels."""
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_FILE}. Run train_model.py first.")
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {DATA_FILE}. Run prepare_dataset.py first.")

    print("Loading CNN-LSTM model...")
    model = tf.keras.models.load_model(MODEL_FILE, compile=False)

    with np.load(DATA_FILE, allow_pickle=False) as data:
        required = ("feature_mean", "feature_std", "label_names")
        missing = [key for key in required if key not in data.files]
        if missing:
            raise ValueError(f"Prepared dataset is missing keys: {missing}")
        # Store exactly two per-feature values. This avoids accidental
        # broadcasting that can silently create a 5-D tensor.
        feature_mean = np.asarray(data["feature_mean"], dtype=np.float32).reshape(-1)
        feature_std = np.asarray(data["feature_std"], dtype=np.float32).reshape(-1)
        class_names = data["label_names"].astype(str)

    if tuple(model.input_shape[1:]) != EXPECTED_SHAPE:
        raise ValueError(f"Model input shape {model.input_shape} does not match (None, {EXPECTED_SHAPE}).")
    if feature_mean.shape != (FEATURES,) or feature_std.shape != (FEATURES,):
        raise ValueError(
            "Normalization statistics must each contain exactly 2 values; "
            f"got mean={feature_mean.shape}, std={feature_std.shape}."
        )
    if not np.isfinite(feature_mean).all() or not np.isfinite(feature_std).all():
        raise ValueError("Normalization statistics contain invalid values.")
    if np.any(feature_std <= 0):
        raise ValueError("Normalization standard deviations must be positive.")
    if len(class_names) != int(model.output_shape[-1]):
        raise ValueError("Model output classes do not match prepared dataset labels.")
    if tuple(class_names.tolist()) != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected class order: {class_names.tolist()}; expected {list(EXPECTED_CLASSES)}."
        )

    print("Model loaded successfully.")
    return model, feature_mean, feature_std, class_names


def prepare_input(amplitude, phase, mean, std):
    """Convert one raw CSI window into one normalized model batch.

    Returns exactly (1, 200, 30, 2), never (1, 1, 200, 30, 2).
    """
    filtered_amplitude, filtered_phase = preprocess_raw_window(amplitude, phase)
    sample = np.stack((filtered_amplitude, filtered_phase), axis=-1).astype(np.float32)
    if sample.shape != EXPECTED_SHAPE:
        raise RuntimeError(f"Stacked CSI sample has shape {sample.shape}; expected {EXPECTED_SHAPE}.")

    mean_vector = np.asarray(mean, dtype=np.float32).reshape(-1)
    std_vector = np.asarray(std, dtype=np.float32).reshape(-1)
    if mean_vector.shape != (FEATURES,) or std_vector.shape != (FEATURES,):
        raise ValueError(
            "mean and std must each contain 2 feature values; "
            f"got mean={mean_vector.shape}, std={std_vector.shape}."
        )
    if np.any(std_vector <= 0) or not np.isfinite(std_vector).all():
        raise ValueError("std must contain finite positive values.")

    # Explicit (1, 1, 2) broadcasting over (200, 30, 2).
    normalized = (sample - mean_vector.reshape(1, 1, FEATURES)) / std_vector.reshape(1, 1, FEATURES)
    batch = normalized[np.newaxis, ...].astype(np.float32)

    expected_batch_shape = (1, *EXPECTED_SHAPE)
    if batch.shape != expected_batch_shape:
        raise RuntimeError(f"Prepared input has shape {batch.shape}; expected {expected_batch_shape}.")
    if not np.isfinite(batch).all():
        raise ValueError("Normalized model input contains NaN or infinite values.")
    return batch


def predict_activity(model, sample, class_names, threshold=CONFIDENCE_THRESHOLD):
    """Run one model prediction and return activity, confidence and probabilities."""
    sample = np.asarray(sample, dtype=np.float32)
    expected_batch_shape = (1, *EXPECTED_SHAPE)
    if sample.shape != expected_batch_shape:
        raise ValueError(f"Input must have shape {expected_batch_shape}; got {sample.shape}.")
    if not np.isfinite(sample).all():
        raise ValueError("Model input contains NaN or infinite values.")
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1.")

    probabilities = np.asarray(model.predict(sample, verbose=0)[0], dtype=np.float64)
    class_names = np.asarray(class_names).astype(str)
    if probabilities.shape != (len(class_names),):
        raise ValueError(
            f"Model returned {probabilities.shape}; expected ({len(class_names)},) probabilities."
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned non-finite probabilities.")

    # Protect against tiny numerical deviations from a probability sum of 1.
    probabilities = np.clip(probabilities, 0.0, 1.0)
    total = float(probabilities.sum())
    if total <= 0:
        raise ValueError("Model returned an invalid all-zero probability vector.")
    probabilities /= total

    predicted_index = int(np.argmax(probabilities))
    raw_prediction = str(class_names[predicted_index])
    confidence = float(probabilities[predicted_index])

    messages = {
        "empty": "No person detected in the room",
        "entering": "A person is entering the room",
        "walking": "A person is walking",
        "standing": "A person is standing",
        "leaving": "A person is leaving the room",
    }
    if confidence < threshold:
        activity = "uncertain"
        status = "Prediction confidence is low"
    else:
        activity = raw_prediction
        status = messages.get(raw_prediction, "Unknown activity")

    return {
        "activity": activity,
        "raw_prediction": raw_prediction,
        "confidence": confidence,
        "status": status,
        "probabilities": {
            str(class_names[i]): float(probabilities[i])
            for i in range(len(class_names))
        },
    }


def test_prediction(model, mean, std, class_names):
    """Test the live preprocessing path using a raw held-out CSV window.

    This deliberately reads raw amplitude/phase from synthetic_csi_dataset.csv,
    rather than using already-normalized X_test, so it exercises prepare_input().
    """
    raw_file = PROJECT_DIR / "data" / "synthetic_csi_dataset.csv"
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw synthetic dataset not found: {raw_file}")

    import pandas as pd
    df = pd.read_csv(raw_file)
    grouped = df.groupby("window", sort=True)
    first_window_id, window_df = next(iter(grouped))
    window_df = window_df.sort_values(["time_step", "subcarrier"])
    amp = window_df["amplitude"].to_numpy(dtype=np.float32).reshape(TIME_STEPS, SUBCARRIERS)
    phase = window_df["phase"].to_numpy(dtype=np.float32).reshape(TIME_STEPS, SUBCARRIERS)
    sample = prepare_input(amp, phase, mean, std)
    result = predict_activity(model, sample, class_names)

    actual = str(window_df["activity"].iloc[0])
    print("\n" + "=" * 50)
    print("RAW CSI → PREPROCESS → NORMALIZE → CNN-LSTM")
    print("=" * 50)
    print(f"Window ID          : {first_window_id}")
    print(f"Actual activity    : {actual}")
    print(f"Predicted activity : {result['activity']}")
    print(f"Raw prediction     : {result['raw_prediction']}")
    print(f"Confidence         : {result['confidence'] * 100:.2f}%")
    print(f"Prepared input     : {sample.shape}")
    print("Class probabilities:")
    for name, probability in result["probabilities"].items():
        print(f"  {name:10s}: {probability * 100:7.2f}%")
    print("=" * 50)
    return result


if __name__ == "__main__":
    print("\nStarting CSI Activity Prediction...")
    loaded_model, mean, std, names = load_resources()
    test_prediction(loaded_model, mean, std, names)
    print("\nPrediction completed successfully.")
