"""Prepare filtered CSI windows for CNN-LSTM training.

Expected input:
    data/processed_csi_dataset.csv

Expected columns:
    activity, window, time_step, subcarrier,
    filtered_amplitude, filtered_phase

Output:
    data/prepared_csi_dataset.npz

Each model sample has shape (200, 30, 2), with channels ordered as
[filtered_amplitude, filtered_phase]. Normalization statistics are learned
from the training split only and are saved for use by predict.py.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

INPUT_FILE = DATA_DIR / "processed_csi_dataset.csv"
OUTPUT_FILE = DATA_DIR / "prepared_csi_dataset.npz"

ACTIVITIES = ["empty", "entering", "walking", "standing", "leaving"]
ACTIVITY_TO_INDEX = {name: index for index, name in enumerate(ACTIVITIES)}

TIME_STEPS = 200
SUBCARRIERS = 30
FEATURES = 2

RANDOM_SEED = 42
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

REQUIRED_COLUMNS = [
    "activity",
    "window",
    "time_step",
    "subcarrier",
    "filtered_amplitude",
    "filtered_phase",
]


# ============================================================
# 2. LOAD AND VALIDATE PROCESSED DATA
# ============================================================

def load_dataset() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {INPUT_FILE}\n"
            "Run: python processing/signal_analysis.py"
        )

    print(f"Loading processed dataset: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Required dataset columns contain missing values.")

    values = df[["filtered_amplitude", "filtered_phase"]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Filtered amplitude/phase contains NaN or infinite values.")

    observed = set(df["activity"].astype(str).unique())
    expected = set(ACTIVITIES)
    if observed != expected:
        raise ValueError(
            "Activity labels do not match the model classes. "
            f"Expected {sorted(expected)}, found {sorted(observed)}"
        )

    if not pd.api.types.is_integer_dtype(df["time_step"]):
        if not np.all(np.equal(df["time_step"], np.floor(df["time_step"]))):
            raise ValueError("time_step must contain integer values.")
        df["time_step"] = df["time_step"].astype(np.int32)

    if not pd.api.types.is_integer_dtype(df["subcarrier"]):
        if not np.all(np.equal(df["subcarrier"], np.floor(df["subcarrier"]))):
            raise ValueError("subcarrier must contain integer values.")
        df["subcarrier"] = df["subcarrier"].astype(np.int32)

    if not df["time_step"].between(0, TIME_STEPS - 1).all():
        raise ValueError(f"time_step must be between 0 and {TIME_STEPS - 1}.")

    if not df["subcarrier"].between(0, SUBCARRIERS - 1).all():
        raise ValueError(f"subcarrier must be between 0 and {SUBCARRIERS - 1}.")

    if df.duplicated(["window", "time_step", "subcarrier"]).any():
        raise ValueError("Duplicate (window, time_step, subcarrier) rows found.")

    rows_per_window = TIME_STEPS * SUBCARRIERS
    counts = df.groupby("window", sort=False).size()
    invalid = counts[counts != rows_per_window]
    if not invalid.empty:
        raise ValueError(
            f"Found {len(invalid)} incomplete windows; each must contain "
            f"{rows_per_window} rows. Example window IDs: {invalid.index[:5].tolist()}"
        )

    labels_per_window = df.groupby("window", sort=False)["activity"].nunique()
    invalid_labels = labels_per_window[labels_per_window != 1]
    if not invalid_labels.empty:
        raise ValueError(
            "Some windows contain more than one activity label. "
            f"Example window IDs: {invalid_labels.index[:5].tolist()}"
        )

    print(f"Loaded rows: {len(df):,}")
    print(f"Complete windows: {df['window'].nunique():,}")
    print("Dataset validation successful.")
    return df


# ============================================================
# 3. CONVERT CSV WINDOWS TO MODEL TENSORS
# ============================================================

def create_windows(df: pd.DataFrame):
    X_list = []
    y_list = []
    group_list = []

    expected_times = np.repeat(np.arange(TIME_STEPS), SUBCARRIERS)
    expected_subcarriers = np.tile(np.arange(SUBCARRIERS), TIME_STEPS)
    expected_rows = TIME_STEPS * SUBCARRIERS

    print("\nConverting processed CSV rows into CSI windows...")

    for position, (window_id, window_df) in enumerate(df.groupby("window", sort=True), start=1):
        window_df = window_df.sort_values(["time_step", "subcarrier"])

        if len(window_df) != expected_rows:
            raise ValueError(
                f"Window {window_id} has {len(window_df)} rows; expected {expected_rows}."
            )

        if not np.array_equal(window_df["time_step"].to_numpy(), expected_times):
            raise ValueError(f"Incorrect time-step ordering in window {window_id}.")

        if not np.array_equal(window_df["subcarrier"].to_numpy(), expected_subcarriers):
            raise ValueError(f"Incorrect subcarrier ordering in window {window_id}.")

        labels = window_df["activity"].astype(str).unique()
        if len(labels) != 1:
            raise ValueError(f"Window {window_id} has multiple activity labels.")

        amplitude = window_df["filtered_amplitude"].to_numpy(dtype=np.float32)
        phase = window_df["filtered_phase"].to_numpy(dtype=np.float32)

        amplitude = amplitude.reshape(TIME_STEPS, SUBCARRIERS)
        phase = phase.reshape(TIME_STEPS, SUBCARRIERS)

        # Last dimension: 0 = amplitude, 1 = phase.
        sample = np.stack((amplitude, phase), axis=-1)
        X_list.append(sample)
        y_list.append(ACTIVITY_TO_INDEX[labels[0]])
        group_list.append(window_id)

        if position % 100 == 0:
            print(f"  Converted {position}/{df['window'].nunique()} windows")

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    groups = np.asarray(group_list)

    if X.ndim != 4 or X.shape[1:] != (TIME_STEPS, SUBCARRIERS, FEATURES):
        raise ValueError(f"Unexpected tensor shape: {X.shape}")

    if not np.isfinite(X).all():
        raise ValueError("Constructed CSI tensor contains invalid values.")

    return X, y, groups


# ============================================================
# 4. STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def split_dataset(X, y, groups):
    if not np.isclose(TRAIN_FRACTION + VALIDATION_FRACTION + TEST_FRACTION, 1.0):
        raise ValueError("Train, validation and test fractions must add up to 1.0.")

    indices = np.arange(len(X))
    temporary_fraction = VALIDATION_FRACTION + TEST_FRACTION

    train_indices, temporary_indices = train_test_split(
        indices,
        test_size=temporary_fraction,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    test_fraction_of_temporary = TEST_FRACTION / temporary_fraction
    val_indices, test_indices = train_test_split(
        temporary_indices,
        test_size=test_fraction_of_temporary,
        random_state=RANDOM_SEED,
        stratify=y[temporary_indices],
    )

    # Guard against accidentally placing one source window in multiple splits.
    train_groups = set(groups[train_indices].tolist())
    val_groups = set(groups[val_indices].tolist())
    test_groups = set(groups[test_indices].tolist())

    if not train_groups.isdisjoint(val_groups):
        raise AssertionError("Window leakage between training and validation splits.")
    if not train_groups.isdisjoint(test_groups):
        raise AssertionError("Window leakage between training and test splits.")
    if not val_groups.isdisjoint(test_groups):
        raise AssertionError("Window leakage between validation and test splits.")

    return train_indices, val_indices, test_indices


# ============================================================
# 5. TRAINING-ONLY FEATURE NORMALIZATION
# ============================================================

def normalize_data(X_train, X_val, X_test):
    # One mean and standard deviation for each feature channel.
    # Statistics are computed ONLY from training data to avoid leakage.
    feature_mean = X_train.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    feature_std = X_train.std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    feature_std = np.maximum(feature_std, 1e-8).astype(np.float32)

    X_train = (X_train - feature_mean.reshape(1, 1, 1, FEATURES)) / feature_std.reshape(1, 1, 1, FEATURES)
    X_val = (X_val - feature_mean.reshape(1, 1, 1, FEATURES)) / feature_std.reshape(1, 1, 1, FEATURES)
    X_test = (X_test - feature_mean.reshape(1, 1, 1, FEATURES)) / feature_std.reshape(1, 1, 1, FEATURES)

    for name, array in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains invalid values after normalization.")

    return (
        X_train.astype(np.float32),
        X_val.astype(np.float32),
        X_test.astype(np.float32),
        feature_mean,
        feature_std,
    )


# ============================================================
# 6. REPORT SPLIT COUNTS
# ============================================================

def print_split_counts(name, y):
    counts = np.bincount(y, minlength=len(ACTIVITIES))
    print(f"\n{name} class distribution:")
    for class_name, count in zip(ACTIVITIES, counts):
        print(f"  {class_name:10s}: {int(count)}")
    if np.any(counts == 0):
        raise ValueError(f"{name} split is missing at least one class.")


# ============================================================
# 7. MAIN PIPELINE
# ============================================================

def prepare_dataset():
    print("=" * 64)
    print("CNN-LSTM DATASET PREPARATION")
    print("=" * 64)

    df = load_dataset()
    X, y, groups = create_windows(df)

    print("\nFull dataset:")
    print(f"  Samples: {len(X):,}")
    print(f"  Tensor:  {X.shape}")
    print_split_counts("Full dataset", y)

    train_idx, val_idx, test_idx = split_dataset(X, y, groups)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    X_train, X_val, X_test, feature_mean, feature_std = normalize_data(
        X_train, X_val, X_test
    )

    print("\nSplit sizes:")
    print(f"  Training:   {len(X_train):,}")
    print(f"  Validation: {len(X_val):,}")
    print(f"  Testing:    {len(X_test):,}")

    print_split_counts("Training", y_train)
    print_split_counts("Validation", y_val)
    print_split_counts("Testing", y_test)

    print("\nModel input shape:", X_train.shape[1:])
    print("Feature order: [filtered_amplitude, filtered_phase]")
    print("Feature mean:", feature_mean)
    print("Feature std :", feature_std)

    np.savez_compressed(
        OUTPUT_FILE,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        label_names=np.asarray(ACTIVITIES),
        feature_mean=feature_mean,
        feature_std=feature_std,
        input_shape=np.asarray([TIME_STEPS, SUBCARRIERS, FEATURES], dtype=np.int32),
        feature_names=np.asarray(["filtered_amplitude", "filtered_phase"]),
        random_seed=np.asarray(RANDOM_SEED, dtype=np.int32),
    )

    print("\n" + "=" * 64)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 64)
    print(f"Saved: {OUTPUT_FILE}")
    print("Saved normalization statistics for use during inference.")


if __name__ == "__main__":
    prepare_dataset()
