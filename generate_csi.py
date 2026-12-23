"""Generate synthetic CSI windows using the same simplified channel model
as the Wi-Fi CSI 3D Smart Home Lab HTML simulation.

This is simulated data, not real ESP32 CSI measurements.
Run from the project root or from any directory:
    python data/generate_csi.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = DATA_DIR / "synthetic_csi_dataset.csv"
PLOT_FILE = DATA_DIR / "csi_sample_signal.png"

RANDOM_SEED = 42
ACTIVITIES = ["empty", "entering", "walking", "standing", "leaving"]

# 200 time samples x 30 subcarriers = one model window.
WINDOWS_PER_ACTIVITY = 200
TIME_STEPS = 200
SUBCARRIERS = 30

# The HTML page gathers one sample on each animation frame. 1/60 s
# approximates a typical 60 FPS browser session. Keep the browser at 1x.
DT = 1.0 / 60.0

# Match the HTML defaults: 2.4 GHz, 20 MHz channel, noise slider 5,
# smoothing ON (EMA alpha 0.24), amplitude divisor 2.32.
BAND_HZ = 2.4e9
BANDWIDTH_HZ = 20e6
NOISE_DB = 5.0
NOISE_SCALE = 10.0 ** ((NOISE_DB - 20.0) / 20.0)
EMA_ALPHA = 0.24
AMPLITUDE_DIVISOR = 2.32

# Positions from the HTML simulation.
TX = np.array([-3.35, 1.08, -0.35], dtype=np.float64)
RX = np.array([3.35, 0.96, 0.25], dtype=np.float64)
DIRECT_DISTANCE = float(np.linalg.norm(RX - TX))
LIGHT_SPEED = 3.0e8
WAVELENGTH = LIGHT_SPEED / BAND_HZ


# ---------------------------------------------------------------------
# 2. SMALL HELPERS
# ---------------------------------------------------------------------
def clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def get_person_trajectory(activity: str, rng: np.random.Generator):
    """Create a 200-frame person trajectory similar to updateSimulation().

    Returns positions (200, 3), a walking/entering/leaving mask, and
    a per-window phase/time offset. The human is absent for Empty.
    """
    frame_time = np.arange(TIME_STEPS, dtype=np.float64) * DT
    speed = rng.uniform(0.85, 1.15)
    time_offset = rng.uniform(0.0, 40.0)
    sim_time = time_offset + frame_time * speed
    elapsed = frame_time * speed

    positions = np.zeros((TIME_STEPS, 3), dtype=np.float64)
    positions[:, 1] = 1.28  # torso/chest height for the CSI scatter point

    if activity == "empty":
        return positions, np.zeros(TIME_STEPS, dtype=bool), sim_time, False

    if activity == "entering":
        progress = np.clip(elapsed / 4.2, 0.0, 1.0)
        positions[:, 0] = -3.45 + progress * 2.85
        positions[:, 2] = 1.25 - progress * 0.55
        moving_mask = np.ones(TIME_STEPS, dtype=bool)

    elif activity == "walking":
        progress = np.clip(elapsed / 4.6, 0.0, 1.0)
        positions[:, 0] = -1.45 + progress * 3.05
        positions[:, 2] = 0.65 + np.sin(progress * 2.0 * np.pi) * 0.42
        moving_mask = np.ones(TIME_STEPS, dtype=bool)

    elif activity == "leaving":
        progress = np.clip(elapsed / 4.2, 0.0, 1.0)
        positions[:, 0] = 0.55 - progress * 3.95
        positions[:, 2] = 0.65 + progress * 0.60
        moving_mask = np.ones(TIME_STEPS, dtype=bool)

    elif activity == "standing":
        # In the HTML, standing eases the person toward (0.55, 0.55).
        # Randomize the starting pose slightly to mimic transitions.
        x = rng.uniform(-0.30, 1.30)
        z = rng.uniform(-0.05, 1.30)
        for i in range(TIME_STEPS):
            factor = min(1.0, DT * 3.5)
            x += (0.55 - x) * factor
            z += (0.55 - z) * factor
            positions[i, 0] = x
            positions[i, 2] = z
        moving_mask = np.zeros(TIME_STEPS, dtype=bool)

    else:
        raise ValueError(f"Unsupported activity: {activity}")

    return positions, moving_mask, sim_time, True


def compute_channel_csi(
    activity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one window using the HTML simulation's channel equations.

    Output amplitude/phase shapes are both (200, 30). Amplitude includes
    the same EMA smoothing as the HTML page. Phase is raw atan2 phase;
    the shared preprocessing step will unwrap and smooth it.
    """
    positions, moving_mask, sim_time, person_present = get_person_trajectory(
        activity, rng
    )

    # Match the HTML's default person position and chest height.
    chest_y = 1.28
    if activity == "standing":
        chest_y = 1.28

    # Distances, body-to-link coupling and path-rate over time.
    scatter_distance = np.zeros(TIME_STEPS, dtype=np.float64)
    coupling = np.zeros(TIME_STEPS, dtype=np.float64)
    excess_path = np.zeros(TIME_STEPS, dtype=np.float64)

    if person_present:
        for i in range(TIME_STEPS):
            chest = np.array(
                [positions[i, 0], chest_y, positions[i, 2]],
                dtype=np.float64,
            )
            d_tx = float(np.linalg.norm(chest - TX))
            d_rx = float(np.linalg.norm(RX - chest))
            scatter_distance[i] = d_tx + d_rx
            excess_path[i] = max(0.0, scatter_distance[i] - DIRECT_DISTANCE)

            segment = RX - TX
            to_human = chest - TX
            projection = clamp(
                float(np.dot(to_human, segment) / max(0.01, np.dot(segment, segment))),
                0.0,
                1.0,
            )
            closest = TX + segment * projection
            perpendicular = float(np.linalg.norm(chest - closest))
            fresnel_r1 = math.sqrt(
                WAVELENGTH * DIRECT_DISTANCE * projection * (1.0 - projection)
                + 0.01
            )
            coupling[i] = math.exp(-((perpendicular / (fresnel_r1 * 2.3 + 0.4)) ** 2))

    path_rate = np.zeros(TIME_STEPS, dtype=np.float64)
    if person_present:
        path_rate[1:] = np.diff(scatter_distance) / DT
        # The first sample has no prior point in this window; leave it at 0.

    gait_micro = np.where(moving_mask, np.sin(sim_time * 8.2) * 0.45, 0.0)
    breathing_displacement = (
        np.sin(sim_time * 1.65) * 0.008
        if activity == "standing"
        else np.zeros(TIME_STEPS, dtype=np.float64)
    )

    if person_present:
        doppler = np.clip(
            (-(path_rate + gait_micro) / WAVELENGTH)
            * (0.4 + 0.6 * coupling)
            + breathing_displacement * 20.0,
            -32.0,
            32.0,
        )
    else:
        doppler = np.zeros(TIME_STEPS, dtype=np.float64)

    amplitude = np.zeros((TIME_STEPS, SUBCARRIERS), dtype=np.float32)
    phase = np.zeros((TIME_STEPS, SUBCARRIERS), dtype=np.float32)
    smooth_amplitude = np.full(SUBCARRIERS, 0.45, dtype=np.float64)

    subcarrier_indices = np.arange(SUBCARRIERS, dtype=np.float64)

    for time_index in range(TIME_STEPS):
        for k in range(SUBCARRIERS):
            # Same subcarrier frequency expression used in the HTML.
            fk = BAND_HZ + ((k - SUBCARRIERS / 2.0) / SUBCARRIERS) * BANDWIDTH_HZ
            direct_phase = -2.0 * np.pi * fk * DIRECT_DISTANCE / LIGHT_SPEED
            reflected_phase = (
                -2.0 * np.pi * fk * (DIRECT_DISTANCE + 2.1) / LIGHT_SPEED
            )

            real = math.cos(direct_phase) + 0.30 * math.cos(reflected_phase)
            imag = math.sin(direct_phase) + 0.30 * math.sin(reflected_phase)

            if person_present:
                gain = 0.30 + 0.52 * coupling[time_index]
                micro_motion = excess_path[time_index] + breathing_displacement[time_index]
                if activity == "walking":
                    micro_motion += (
                        0.04 * math.sin(sim_time[time_index] * 7.0 + k * 0.12)
                    )
                person_phase = (
                    -2.0 * np.pi * fk * (DIRECT_DISTANCE + micro_motion) / LIGHT_SPEED
                    + sim_time[time_index] * doppler[time_index] * 0.14
                )
                real += gain * math.cos(person_phase)
                imag += gain * math.sin(person_phase)

            # Same independent real/imaginary noise form as the HTML.
            real += (rng.random() - 0.5) * NOISE_SCALE * 0.9
            imag += (rng.random() - 0.5) * NOISE_SCALE * 0.9

            raw_amplitude = clamp(
                math.hypot(real, imag) / AMPLITUDE_DIVISOR,
                0.04,
                1.0,
            )
            smooth_amplitude[k] = (
                smooth_amplitude[k] * (1.0 - EMA_ALPHA)
                + raw_amplitude * EMA_ALPHA
            )

            amplitude[time_index, k] = smooth_amplitude[k]
            phase[time_index, k] = math.atan2(imag, real)

    return amplitude, phase


# ---------------------------------------------------------------------
# 3. WRITE DATASET IN SMALL BATCHES (LOWER MEMORY USE)
# ---------------------------------------------------------------------
def generate_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    print("=" * 64)
    print("HTML-MATCHED SYNTHETIC CSI DATASET GENERATION")
    print("=" * 64)
    print(f"Activities       : {len(ACTIVITIES)}")
    print(f"Windows/activity : {WINDOWS_PER_ACTIVITY}")
    print(f"Window shape     : ({TIME_STEPS}, {SUBCARRIERS})")
    print(f"Total windows    : {len(ACTIVITIES) * WINDOWS_PER_ACTIVITY}")
    print("Source            : 3D HTML simulation channel equations")
    print("Note              : synthetic data, not real ESP32 CSI")

    time_steps = np.repeat(np.arange(TIME_STEPS, dtype=np.int16), SUBCARRIERS)
    subcarriers = np.tile(np.arange(SUBCARRIERS, dtype=np.int16), TIME_STEPS)
    first_walking_sample = None
    window_id = 0

    # Write one window at a time. This avoids storing millions of Python dicts.
    for activity in ACTIVITIES:
        print(f"\nGenerating {activity}...")
        for local_index in range(WINDOWS_PER_ACTIVITY):
            amplitude, phase = compute_channel_csi(activity, rng)

            if activity == "walking" and first_walking_sample is None:
                first_walking_sample = (amplitude.copy(), phase.copy())

            rows = TIME_STEPS * SUBCARRIERS
            frame = pd.DataFrame(
                {
                    "activity": np.full(rows, activity, dtype=object),
                    "window": np.full(rows, window_id, dtype=np.int32),
                    "time_step": time_steps,
                    "subcarrier": subcarriers,
                    "amplitude": amplitude.reshape(-1),
                    "phase": phase.reshape(-1),
                }
            )
            frame.to_csv(
                OUTPUT_FILE,
                mode="a",
                header=(window_id == 0),
                index=False,
            )
            window_id += 1

            if (local_index + 1) % 25 == 0 or local_index + 1 == WINDOWS_PER_ACTIVITY:
                print(f"  {local_index + 1}/{WINDOWS_PER_ACTIVITY} windows")

    if first_walking_sample is not None:
        amp, _ = first_walking_sample
        plt.figure(figsize=(12, 5))
        plt.plot(np.arange(TIME_STEPS) * DT, amp[:, 0], label="HTML-matched CSI amplitude")
        plt.title("Synthetic CSI Amplitude — Walking (HTML-matched channel)")
        plt.xlabel("Simulation time (seconds)")
        plt.ylabel("Amplitude (smoothed)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOT_FILE, dpi=150)
        plt.close()

    print("\nDataset generation completed.")
    print(f"CSV : {OUTPUT_FILE}")
    print(f"Plot: {PLOT_FILE}")
    print("Window count per activity:")
    print(f"  {WINDOWS_PER_ACTIVITY} each")
    for activity in ACTIVITIES:
        print(f"  {activity}: {WINDOWS_PER_ACTIVITY} windows")
    return None


if __name__ == "__main__":
    generate_dataset()
