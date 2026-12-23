"""Preprocess synthetic CSI windows for CNN-LSTM training.

Input : data/synthetic_csi_dataset.csv
Output: data/processed_csi_dataset.csv

The generator produces HTML-matched amplitude (already using the HTML
exponential smoother) and raw atan2 phase. This script applies the same
additional training-time operations that inference must also apply:
  * 5-sample moving average on amplitude
  * phase unwrap along time, independently per subcarrier
  * 5-sample moving average on unwrapped phase

This is synthetic simulation data, not real ESP32 CSI measurements.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

INPUT_FILE = DATA_DIR / "synthetic_csi_dataset.csv"
OUTPUT_FILE = DATA_DIR / "processed_csi_dataset.csv"

ACTIVITIES = ["empty", "entering", "walking", "standing", "leaving"]
TIME_STEPS = 200
SUBCARRIERS = 30
FILTER_WINDOW = 5

REQUIRED_COLUMNS = [
    "activity",
    "window",
    "time_step",
    "subcarrier",
    "amplitude",
    "phase",
]


# ---------------------------------------------------------------------
# 2. SIGNAL PROCESSING HELPERS
# ---------------------------------------------------------------------
def moving_average(signal: np.ndarray, window_size: int = FILTER_WINDOW) -> np.ndarray:
    """Centered moving average with edge padding; output length is unchanged."""
    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError("moving_average expects a one-dimensional signal.")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("FILTER_WINDOW must be a positive odd integer.")
    if signal.size == 0:
        raise ValueError("Cannot filter an empty signal.")
    if window_size == 1:
        return signal.copy()

    pad = window_size // 2
    padded = np.pad(signal, (pad, pad), mode="edge")
    kernel = np.full(window_size, 1.0 / window_size, dtype=np.float64)
    filtered = np.convolve(padded, kernel, mode="valid")

    if filtered.shape != signal.shape:
        raise RuntimeError("Moving-average filter changed the signal length.")
    return filtered


def unwrap_phase(phase_matrix: np.ndarray) -> np.ndarray:
    """Unwrap phase across time for each subcarrier independently."""
    phase_matrix = np.asarray(phase_matrix, dtype=np.float64)
    if phase_matrix.shape != (TIME_STEPS, SUBCARRIERS):
        raise ValueError(
            f"Phase matrix must have shape {(TIME_STEPS, SUBCARRIERS)}, "
            f"got {phase_matrix.shape}."
        )
    return np.unwrap(phase_matrix, axis=0)


def process_window(window_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return filtered amplitude and phase matrices for one complete window."""
    ordered = window_df.sort_values(["time_step", "subcarrier"])

    amplitude = ordered["amplitude"].to_numpy(dtype=np.float64).reshape(
        TIME_STEPS, SUBCARRIERS
    )
    phase = ordered["phase"].to_numpy(dtype=np.float64).reshape(
        TIME_STEPS, SUBCARRIERS
    )

    filtered_amplitude = np.empty_like(amplitude)
    for subcarrier in range(SUBCARRIERS):
        filtered_amplitude[:, subcarrier] = moving_average(
            amplitude[:, subcarrier], FILTER_WINDOW
        )

    unwrapped_phase = unwrap_phase(phase)
    filtered_phase = np.empty_like(unwrapped_phase)
    for subcarrier in range(SUBCARRIERS):
        filtered_phase[:, subcarrier] = moving_average(
            unwrapped_phase[:, subcarrier], FILTER_WINDOW
        )

    return filtered_amplitude, filtered_phase


# ---------------------------------------------------------------------
# 3. VALIDATE RAW DATASET
# ---------------------------------------------------------------------
def validate_dataset(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Input CSI dataset is empty.")
    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Input CSI dataset contains missing values.")

    numeric_columns = ["window", "time_step", "subcarrier", "amplitude", "phase"]
    numeric = df[numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("Input CSI dataset contains NaN or infinite values.")

    found_activities = set(df["activity"].astype(str).unique())
    expected_activities = set(ACTIVITIES)
    if found_activities != expected_activities:
        raise ValueError(
            "Activity labels do not match the configured five classes. "
            f"Expected {sorted(expected_activities)}, found {sorted(found_activities)}."
        )

    if df.duplicated(["window", "time_step", "subcarrier"]).any():
        raise ValueError("Duplicate (window, time_step, subcarrier) rows found.")

    if not df["time_step"].between(0, TIME_STEPS - 1).all():
        raise ValueError(f"time_step must be between 0 and {TIME_STEPS - 1}.")
    if not df["subcarrier"].between(0, SUBCARRIERS - 1).all():
        raise ValueError(f"subcarrier must be between 0 and {SUBCARRIERS - 1}.")

    expected_rows = TIME_STEPS * SUBCARRIERS
    sizes = df.groupby("window", sort=False).size()
    invalid_sizes = sizes[sizes != expected_rows]
    if not invalid_sizes.empty:
        sample = invalid_sizes.head(10).to_dict()
        raise ValueError(
            f"Found {len(invalid_sizes)} incomplete windows; examples: {sample}"
        )

    labels_per_window = df.groupby("window", sort=False)["activity"].nunique()
    invalid_labels = labels_per_window[labels_per_window != 1]
    if not invalid_labels.empty:
        raise ValueError(
            f"Windows contain multiple activity labels: {invalid_labels.index[:10].tolist()}"
        )

    print("Dataset validation successful.")
    print(f"Windows: {df['window'].nunique():,}")
    print(f"Rows: {len(df):,}")


# ---------------------------------------------------------------------
# 4. PROCESS COMPLETE DATASET
# ---------------------------------------------------------------------
def process_dataset() -> pd.DataFrame:
    print("=" * 64)
    print("CSI SIGNAL PREPROCESSING — HTML-MATCHED DATA")
    print("=" * 64)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Raw CSI dataset not found: {INPUT_FILE}\n"
            "Run: python data/generate_csi.py"
        )

    print(f"\nLoading: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df):,} rows.")
    validate_dataset(df)

    # Deterministic row order is essential before reshaping into (200, 30).
    df = df.sort_values(
        ["window", "time_step", "subcarrier"], kind="stable"
    ).reset_index(drop=True)

    expected_times = np.repeat(np.arange(TIME_STEPS), SUBCARRIERS)
    expected_subcarriers = np.tile(np.arange(SUBCARRIERS), TIME_STEPS)

    filtered_amplitude_all = np.empty(len(df), dtype=np.float32)
    filtered_phase_all = np.empty(len(df), dtype=np.float32)

    grouped = list(df.groupby("window", sort=False))
    total_windows = len(grouped)
    rows_per_window = TIME_STEPS * SUBCARRIERS

    print("\nFiltering amplitude and phase windows...")
    for window_number, (window_id, window_df) in enumerate(grouped, start=1):
        ordered = window_df.sort_values(
            ["time_step", "subcarrier"], kind="stable"
        )

        if not np.array_equal(ordered["time_step"].to_numpy(), expected_times):
            raise ValueError(f"Invalid time-step order in window {window_id}.")
        if not np.array_equal(
            ordered["subcarrier"].to_numpy(), expected_subcarriers
        ):
            raise ValueError(f"Invalid subcarrier order in window {window_id}.")

        amp, phase = process_window(ordered)
        start = (window_number - 1) * rows_per_window
        end = start + rows_per_window
        filtered_amplitude_all[start:end] = amp.reshape(-1).astype(np.float32)
        filtered_phase_all[start:end] = phase.reshape(-1).astype(np.float32)

        if window_number % 100 == 0 or window_number == total_windows:
            print(f"  Processed {window_number}/{total_windows} windows")

    df["filtered_amplitude"] = filtered_amplitude_all
    df["filtered_phase"] = filtered_phase_all

    processed_values = df[["filtered_amplitude", "filtered_phase"]].to_numpy()
    if not np.isfinite(processed_values).all():
        raise ValueError("Processed CSI contains NaN or infinite values.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 64)
    print("SIGNAL PREPROCESSING COMPLETED")
    print("=" * 64)
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Rows: {len(df):,}")
    print("Window counts:")
    counts = df.groupby("activity")["window"].nunique().reindex(ACTIVITIES)
    for activity, count in counts.items():
        print(f"  {activity:10s}: {int(count):,}")
    print("\nFiltering applied:")
    print(f"  Amplitude: {FILTER_WINDOW}-sample centered moving average")
    print("  Phase: unwrap along time, then moving average")
    print("  Normalization: not performed here (done in prepare_dataset.py)")

    return df


if __name__ == "__main__":
    process_dataset()
