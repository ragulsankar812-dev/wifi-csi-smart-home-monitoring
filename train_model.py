"""Train and evaluate the Wi-Fi CSI CNN-LSTM activity classifier.

Input : data/prepared_csi_dataset.npz
Output: model/csi_activity_model.keras
        results/training_history.png
        results/confusion_matrix.png
        results/class_performance.png
        results/classification_report.txt

The model is trained on the prepared synthetic CSI dataset. The data is
synthetic and does not establish real-world ESP32 sensing accuracy.
"""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening interactive windows.
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


# ---------------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "model"
OUTPUT_DIR = PROJECT_DIR / "results"

DATA_FILE = DATA_DIR / "prepared_csi_dataset.npz"
MODEL_FILE = MODEL_DIR / "csi_activity_model.keras"
HISTORY_FILE = OUTPUT_DIR / "training_history.png"
CONFUSION_FILE = OUTPUT_DIR / "confusion_matrix.png"
CLASS_METRICS_FILE = OUTPUT_DIR / "class_performance.png"
REPORT_FILE = OUTPUT_DIR / "classification_report.txt"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ACTIVITIES = ["empty", "entering", "walking", "standing", "leaving"]
RANDOM_SEED = 42
TIME_STEPS = 200
SUBCARRIERS = 30
FEATURES = 2
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.keras.utils.set_random_seed(RANDOM_SEED)


# ---------------------------------------------------------------------
# 2. LOAD AND VALIDATE PREPARED DATASET
# ---------------------------------------------------------------------
def load_dataset():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Prepared dataset not found: {DATA_FILE}\n"
            "Run signal_analysis.py and prepare_dataset.py first."
        )

    print("Loading prepared CSI dataset...")
    with np.load(DATA_FILE, allow_pickle=False) as data:
        required = {
            "X_train", "X_val", "X_test",
            "y_train", "y_val", "y_test",
            "label_names", "feature_mean", "feature_std",
        }
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(f"Prepared dataset is missing keys: {missing}")

        X_train = data["X_train"].astype(np.float32)
        X_val = data["X_val"].astype(np.float32)
        X_test = data["X_test"].astype(np.float32)
        y_train = data["y_train"].astype(np.int64)
        y_val = data["y_val"].astype(np.int64)
        y_test = data["y_test"].astype(np.int64)
        class_names = data["label_names"].astype(str)
        feature_mean = data["feature_mean"].astype(np.float32)
        feature_std = data["feature_std"].astype(np.float32)

    expected_shape = (TIME_STEPS, SUBCARRIERS, FEATURES)
    for split_name, X, y in (
        ("training", X_train, y_train),
        ("validation", X_val, y_val),
        ("testing", X_test, y_test),
    ):
        if X.ndim != 4 or tuple(X.shape[1:]) != expected_shape:
            raise ValueError(
                f"{split_name} tensor has shape {X.shape}; expected "
                f"(samples, {TIME_STEPS}, {SUBCARRIERS}, {FEATURES})."
            )
        if len(X) == 0 or len(X) != len(y):
            raise ValueError(f"Invalid number of {split_name} samples/labels.")
        if not np.isfinite(X).all():
            raise ValueError(f"{split_name} tensor contains NaN or infinity.")
        if not np.isfinite(y).all():
            raise ValueError(f"{split_name} labels contain NaN or infinity.")

    if list(class_names) != ACTIVITIES:
        raise ValueError(
            "Class order does not match the project configuration. "
            f"Expected {ACTIVITIES}, found {list(class_names)}."
        )

    if len(class_names) != len(set(class_names)):
        raise ValueError("Duplicate class names found in label_names.")

    for split_name, y in (("training", y_train), ("validation", y_val), ("testing", y_test)):
        if np.any(y < 0) or np.any(y >= len(class_names)):
            raise ValueError(f"{split_name} labels contain an invalid class index.")
        present = set(np.unique(y).tolist())
        expected = set(range(len(class_names)))
        if present != expected:
            raise ValueError(
                f"{split_name} split does not contain every class. "
                f"Found indexes {sorted(present)}."
            )

    # Check saved feature statistics are usable by predict.py.
    if feature_mean.size != FEATURES or feature_std.size != FEATURES:
        raise ValueError(
            "feature_mean and feature_std must each contain exactly two values."
        )
    if not np.isfinite(feature_mean).all() or not np.isfinite(feature_std).all():
        raise ValueError("Normalization statistics contain invalid values.")
    if np.any(feature_std <= 0):
        raise ValueError("feature_std must contain positive values.")

    print("\nDataset loaded successfully.")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_val  : {X_val.shape}")
    print(f"  X_test : {X_test.shape}")
    print(f"  Classes: {class_names.tolist()}")
    print(f"  Feature mean: {feature_mean.reshape(-1).tolist()}")
    print(f"  Feature std : {feature_std.reshape(-1).tolist()}")

    print("\nClass distribution:")
    for split_name, y in (("Train", y_train), ("Validation", y_val), ("Test", y_test)):
        counts = np.bincount(y, minlength=len(class_names))
        print(f"  {split_name:10s}: " + ", ".join(
            f"{name}={int(count)}" for name, count in zip(class_names, counts)
        ))

    return X_train, X_val, X_test, y_train, y_val, y_test, class_names


# ---------------------------------------------------------------------
# 3. BUILD CNN-LSTM
# ---------------------------------------------------------------------
def build_model(num_classes: int) -> tf.keras.Model:
    inputs = tf.keras.Input(
        shape=(TIME_STEPS, SUBCARRIERS, FEATURES),
        name="csi_input",
    )

    # CNN extracts per-frame patterns across the 30 subcarriers.
    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")
    )(inputs)
    x = tf.keras.layers.TimeDistributed(tf.keras.layers.BatchNormalization())(x)
    x = tf.keras.layers.TimeDistributed(tf.keras.layers.MaxPooling1D(pool_size=2))(x)

    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")
    )(x)
    x = tf.keras.layers.TimeDistributed(
        tf.keras.layers.GlobalAveragePooling1D()
    )(x)

    # LSTM learns how these frame-level features evolve over time.
    x = tf.keras.layers.LSTM(64, name="temporal_lstm")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="activity_prediction",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="CSI_CNN_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------
# 4. TRAIN — KEEP THE BEST CHECKPOINT
# ---------------------------------------------------------------------
def train_model(model, X_train, y_train, X_val, y_val):
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_FILE),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=8,
            restore_best_weights=False,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("\nStarting CNN-LSTM training...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    # Do not call model.save() here. ModelCheckpoint has already stored
    # the best validation-loss model and a final save could overwrite it.
    if not MODEL_FILE.is_file():
        raise FileNotFoundError("Training finished but no best model checkpoint exists.")

    print(f"\nBest validation-loss checkpoint saved: {MODEL_FILE}")
    return history


# ---------------------------------------------------------------------
# 5. EVALUATE THE SAVED BEST MODEL
# ---------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, class_names):
    print("\nEvaluating the saved best model on the test split...")
    test_loss, test_accuracy = model.evaluate(
        X_test, y_test, batch_size=BATCH_SIZE, verbose=1
    )

    probabilities = model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)
    if probabilities.shape != (len(X_test), len(class_names)):
        raise ValueError(f"Unexpected prediction shape: {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned NaN or infinite probabilities.")

    predictions = np.argmax(probabilities, axis=1)
    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\n" + "=" * 60)
    print("TEST PERFORMANCE — HELD-OUT SYNTHETIC DATA")
    print("=" * 60)
    print(f"Test loss       : {test_loss:.4f}")
    print(f"Test accuracy   : {accuracy * 100:.2f}%")
    print(f"Macro precision: {precision:.4f}")
    print(f"Macro recall   : {recall:.4f}")
    print(f"Macro F1-score : {f1:.4f}")
    print("\nClassification report:\n")
    print(report)

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        file.write("CSI CNN-LSTM TEST RESULTS\n")
        file.write("Dataset: HTML-matched synthetic CSI; not real ESP32 measurements.\n\n")
        file.write(f"Test loss: {test_loss:.6f}\n")
        file.write(f"Test accuracy: {accuracy:.6f}\n")
        file.write(f"Macro precision: {precision:.6f}\n")
        file.write(f"Macro recall: {recall:.6f}\n")
        file.write(f"Macro F1-score: {f1:.6f}\n\n")
        file.write(report)

    return predictions, accuracy


# ---------------------------------------------------------------------
# 6. SAVE TRAINING HISTORY GRAPH
# ---------------------------------------------------------------------
def plot_training_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(history.history.get("accuracy", []), label="Training accuracy")
    axes[0].plot(history.history.get("val_accuracy", []), label="Validation accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history.get("loss", []), label="Training loss")
    axes[1].plot(history.history.get("val_loss", []), label="Validation loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("CNN-LSTM Training History")
    fig.tight_layout()
    fig.savefig(HISTORY_FILE, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training history graph saved: {HISTORY_FILE}")


# ---------------------------------------------------------------------
# 7. SAVE CONFUSION MATRIX
# ---------------------------------------------------------------------
def plot_confusion_matrix(y_test, predictions, class_names):
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Activity",
        ylabel="Actual Activity",
        title="CSI Activity Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

    threshold = cm.max() / 2.0 if cm.size and cm.max() else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                color="white" if cm[row, col] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(CONFUSION_FILE, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved: {CONFUSION_FILE}")


# ---------------------------------------------------------------------
# 8. SAVE PER-CLASS METRICS GRAPH
# ---------------------------------------------------------------------
def plot_class_performance(y_test, predictions, class_names):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        zero_division=0,
    )

    positions = np.arange(len(class_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(positions - width, precision, width, label="Precision")
    ax.bar(positions, recall, width, label="Recall")
    ax.bar(positions + width, f1, width, label="F1-score")
    ax.set_xticks(positions)
    ax.set_xticklabels(class_names, rotation=25)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Activity-wise Model Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CLASS_METRICS_FILE, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Per-class performance graph saved: {CLASS_METRICS_FILE}")


# ---------------------------------------------------------------------
# 9. MAIN
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 64)
    print("PRIVACY-PRESERVING WI-FI CSI ACTIVITY RECOGNITION")
    print("CNN-LSTM TRAINING PIPELINE")
    print("=" * 64)

    tf.keras.backend.clear_session()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        class_names,
    ) = load_dataset()

    model = build_model(num_classes=len(class_names))
    print("\nModel architecture:")
    model.summary()

    history = train_model(model, X_train, y_train, X_val, y_val)

    print("\nLoading the best saved checkpoint for evaluation...")
    best_model = tf.keras.models.load_model(MODEL_FILE, compile=False)
    best_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    predictions, _ = evaluate_model(best_model, X_test, y_test, class_names)
    plot_training_history(history)
    plot_confusion_matrix(y_test, predictions, class_names)
    plot_class_performance(y_test, predictions, class_names)

    print("\n" + "=" * 64)
    print("TRAINING AND EVALUATION COMPLETED")
    print("=" * 64)
    print(f"Saved model : {MODEL_FILE}")
    print(f"Saved report: {REPORT_FILE}")
    print(f"Saved plots : {OUTPUT_DIR}")
    print("Reminder: performance is measured on synthetic CSI data.")
