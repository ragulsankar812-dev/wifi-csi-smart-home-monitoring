
from pathlib import Path
import numpy as np
import tensorflow as tf

# Locate the project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "model" / "csi_activity_model.keras"
DATASET_PATH = PROJECT_DIR / "data" / "prepared_csi_dataset.npz"

print("\n========== WIFI CSI MODEL INSPECTION ==========\n")

# Check model file
if not MODEL_PATH.exists():
    print("ERROR: Trained model not found!")
    print("Expected:", MODEL_PATH)
    raise SystemExit

print("MODEL FILE FOUND:", MODEL_PATH.name)

# Load trained model
try:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("\nMODEL LOADED SUCCESSFULLY")
    print("Input shape :", model.input_shape)
    print("Output shape:", model.output_shape)

    print("\nMODEL LAYERS:")
    for layer in model.layers:
        print(
            layer.name,
            "|",
            layer.__class__.__name__,
            "|",
            getattr(layer, "output_shape", "not available")
        )

except Exception as error:
    print("MODEL LOADING ERROR:", error)
    raise SystemExit

# Inspect prepared dataset
print("\n========== DATASET INSPECTION ==========\n")

if not DATASET_PATH.exists():
    print("ERROR: Prepared dataset not found!")
    print("Expected:", DATASET_PATH)
    raise SystemExit

print("DATASET FOUND:", DATASET_PATH.name)

try:
    with np.load(DATASET_PATH, allow_pickle=False) as dataset:

        print("\nAVAILABLE DATASET KEYS:")

        for key in dataset.files:
            array = dataset[key]

            print(f"\nKey       : {key}")
            print(f"Shape     : {array.shape}")
            print(f"Data type : {array.dtype}")

            if np.issubdtype(array.dtype, np.number):
                print(f"Minimum   : {np.min(array):.6f}")
                print(f"Maximum   : {np.max(array):.6f}")
                print(f"Mean      : {np.mean(array):.6f}")
                print(f"Std Dev   : {np.std(array):.6f}")

except Exception as error:
    print("DATASET ERROR:", error)
    raise SystemExit

print("\n========== INSPECTION COMPLETE ==========\n")
