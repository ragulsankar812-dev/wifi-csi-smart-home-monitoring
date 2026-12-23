
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Dataset configuration
ACTIVITIES = [
    "empty",
    "entering",
    "walking",
    "standing",
    "leaving"
]

NUM_WINDOWS = 20
TIME_STEPS = 100
SUBCARRIERS = 16

rows = []

print("Generating synthetic CSI dataset...")

for activity in ACTIVITIES:

    for window in range(NUM_WINDOWS):

        # Time sequence
        t = np.linspace(0, 1, TIME_STEPS)

        # Activity-specific variation
        if activity == "empty":
            movement = np.zeros(TIME_STEPS)

        elif activity == "entering":
            movement = np.linspace(0, 1, TIME_STEPS)

        elif activity == "walking":
            movement = np.sin(2 * np.pi * 3 * t)

        elif activity == "standing":
            movement = np.ones(TIME_STEPS) * 0.4

        elif activity == "leaving":
            movement = np.linspace(1, 0, TIME_STEPS)

        # Generate measurements for each subcarrier
        for step in range(TIME_STEPS):

            for subcarrier in range(SUBCARRIERS):

                # Small variation between subcarriers
                frequency_factor = 1 + subcarrier * 0.03

                # Synthetic amplitude
                amplitude = (
                    1.0
                    + 0.3 * movement[step] * frequency_factor
                    + np.random.normal(0, 0.025)
                )

                # Synthetic phase
                phase = (
                    0.5 * movement[step] * frequency_factor
                    + np.random.normal(0, 0.02)
                )

                rows.append([
                    activity,
                    window,
                    step,
                    subcarrier,
                    amplitude,
                    phase
                ])

# Create dataset
columns = [
    "activity",
    "window",
    "time_step",
    "subcarrier",
    "amplitude",
    "phase"
]

df = pd.DataFrame(rows, columns=columns)

# Create output directory if needed
os.makedirs("data", exist_ok=True)

# Save dataset
df.to_csv("data/synthetic_csi_dataset.csv", index=False)

print("\nDataset generated successfully!")
print("Total measurements:", len(df))
print("\nActivity distribution:")
print(df.groupby("activity")["window"].nunique())

# Plot one example sequence
sample = df[
    (df["activity"] == "walking") &
    (df["window"] == 0) &
    (df["subcarrier"] == 0)
]

plt.figure(figsize=(10, 4))
plt.plot(sample["time_step"], sample["amplitude"])
plt.title("Synthetic CSI Amplitude - Walking")
plt.xlabel("Time step")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()
plt.show()
