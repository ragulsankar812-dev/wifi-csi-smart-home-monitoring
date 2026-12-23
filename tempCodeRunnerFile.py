"""Smoke-test the local Flask CNN-LSTM API with raw generated CSI windows.

Run from the project root:
    python model/test_prediction_api.py

The script sends raw (200, 30) amplitude/phase windows from
 data/synthetic_csi_dataset.csv to the running Flask server. The server
performs filtering, phase unwrapping, normalization, and model inference.

This verifies the Python generator -> Flask -> CNN-LSTM path. It does NOT
verify the browser HTML signal path or real ESP32 CSI performance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "synthetic_csi_dataset.csv"
API_BASE = "http://127.0.0.1:5000"
ACTIVITIES = ["empty", "entering", "walking", "standing", "leaving"]
TIME_STEPS = 200
SUBCARRIERS = 30
ROWS_PER_WINDOW = TIME_STEPS * SUBCARRIERS
WINDOWS_PER_ACTIVITY = 200
TEST_WINDOWS_PER_ACTIVITY = 5
RANDOM_SEED = 123
CHUNK_ROWS = ROWS_PER_WINDOW * 20  # exactly 20 complete windows per chunk


def get_json(url: str, timeout: int = 10) -> dict:
    request = Request(url, headers={"Accept": "application/json"}, method="GET")
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(url: str, payload: dict, timeout: int = 60) -> dict:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def choose_window_ids() -> dict[str, list[int]]:
    rng = np.random.default_rng(RANDOM_SEED)
    selected: dict[str, list[int]] = {}
    for class_index, activity in enumerate(ACTIVITIES):
        first_id = class_index * WINDOWS_PER_ACTIVITY
        available = np.arange(first_id, first_id + WINDOWS_PER_ACTIVITY)
        selected[activity] = sorted(
            rng.choice(available, size=TEST_WINDOWS_PER_ACTIVITY, replace=False)
            .astype(int)
            .tolist()
        )
    return selected


def load_selected_windows(selected_ids: set[int]) -> dict[int, pd.DataFrame]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Raw CSI dataset not found: {DATA_FILE}\n"
            "Run python data/generate_csi.py first."
        )

    columns = ["activity", "window", "time_step", "subcarrier", "amplitude", "phase"]
    dtypes = {
        "activity": "string",
        "window": "int32",
        "time_step": "int16",
        "subcarrier": "int16",
        "amplitude": "float32",
        "phase": "float32",
    }
    found: dict[int, pd.DataFrame] = {}

    print(f"Reading selected windows from: {DATA_FILE}")
    for chunk in pd.read_csv(
        DATA_FILE,
        usecols=columns,
        dtype=dtypes,
        chunksize=CHUNK_ROWS,
    ):
        matching = chunk[chunk["window"].isin(selected_ids)]
        if matching.empty:
            continue
        for window_id, window_df in matching.groupby("window", sort=False):
            found[int(window_id)] = window_df.copy()
        if len(found) == len(selected_ids):
            break

    missing = sorted(selected_ids.difference(found))
    if missing:
        raise ValueError(f"Could not find selected dataset windows: {missing}")
    return found


def main() -> int:
    print("=" * 66)
    print("FLASK CNN-LSTM API SMOKE TEST — RAW SYNTHETIC CSI")
    print("=" * 66)

    try:
        health = get_json(f"{API_BASE}/health")
    except (URLError, TimeoutError, OSError) as error:
        print(f"ERROR: Cannot connect to {API_BASE}: {error}")
        print("Start the server in another terminal:")
        print("  python -u model/prediction_server.py")
        return 1

    if health.get("status") != "healthy" or health.get("model_loaded") is not True:
        print("ERROR: Flask health check did not report a loaded model:")
        print(json.dumps(health, indent=2))
        return 1
    if health.get("activities") != ACTIVITIES:
        print("ERROR: API class order does not match the generator:")
        print(json.dumps(health, indent=2))
        return 1
    if health.get("input_shape") != [TIME_STEPS, SUBCARRIERS, 2]:
        print("ERROR: API input shape is unexpected:")
        print(json.dumps(health, indent=2))
        return 1

    print("Health check: PASS")
    print("Class order  :", ", ".join(health["activities"]))
    print("Input shape  :", health["input_shape"])

    selected_by_class = choose_window_ids()
    selected_ids = {
        window_id
        for ids in selected_by_class.values()
        for window_id in ids
    }
    windows = load_selected_windows(selected_ids)

    results: list[tuple[str, str, float, int]] = []
    print("\nSending raw CSI windows to Flask...")

    for activity in ACTIVITIES:
        for window_id in selected_by_class[activity]:
            frame = windows[window_id].sort_values(["time_step", "subcarrier"])
            if len(frame) != ROWS_PER_WINDOW:
                raise ValueError(
                    f"Window {window_id} has {len(frame)} rows; expected {ROWS_PER_WINDOW}."
                )
            if frame["activity"].nunique() != 1 or str(frame["activity"].iloc[0]) != activity:
                raise ValueError(f"Window {window_id} has an incorrect/mixed activity label.")

            expected_time = np.repeat(np.arange(TIME_STEPS), SUBCARRIERS)
            expected_subcarrier = np.tile(np.arange(SUBCARRIERS), TIME_STEPS)
            if not np.array_equal(frame["time_step"].to_numpy(), expected_time):
                raise ValueError(f"Window {window_id} has invalid time-step ordering.")
            if not np.array_equal(frame["subcarrier"].to_numpy(), expected_subcarrier):
                raise ValueError(f"Window {window_id} has invalid subcarrier ordering.")

            amplitude = frame["amplitude"].to_numpy(dtype=np.float32).reshape(
                TIME_STEPS, SUBCARRIERS
            )
            phase = frame["phase"].to_numpy(dtype=np.float32).reshape(
                TIME_STEPS, SUBCARRIERS
            )
            payload = {
                "amplitude": amplitude.astype(float).tolist(),
                "phase": phase.astype(float).tolist(),
            }

            try:
                response = post_json(f"{API_BASE}/predict", payload)
            except HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"API returned HTTP {error.code} for {activity} window {window_id}: {detail}"
                ) from error
            except (URLError, TimeoutError, OSError) as error:
                raise RuntimeError(
                    f"API request failed for {activity} window {window_id}: {error}"
                ) from error

            if response.get("success") is not True:
                raise RuntimeError(
                    f"API rejected {activity} window {window_id}: {response.get('error')}"
                )

            prediction = response.get("prediction", {})
            predicted = str(prediction.get("raw_prediction", "unknown"))
            confidence = float(prediction.get("confidence", 0.0))
            results.append((activity, predicted, confidence, window_id))
            print(
                f"  actual={activity:9s} predicted={predicted:9s} "
                f"confidence={confidence * 100:6.2f}% window={window_id}"
            )

    print("\n" + "=" * 66)
    print("API TEST SUMMARY")
    print("=" * 66)
    total_correct = sum(actual == predicted for actual, predicted, _, _ in results)
    print(f"Overall: {total_correct}/{len(results)} correct ({total_correct / len(results) * 100:.1f}%)")

    for activity in ACTIVITIES:
        class_rows = [row for row in results if row[0] == activity]
        correct = sum(actual == predicted for actual, predicted, _, _ in class_rows)
        print(f"{activity:10s}: {correct}/{len(class_rows)} correct")

    print("\nConfusion counts (actual -> predicted):")
    for activity in ACTIVITIES:
        counts = {
            predicted: sum(
                actual == activity and result_prediction == predicted
                for actual, result_prediction, _, _ in results
            )
            for predicted in ACTIVITIES
        }
        print(f"{activity:10s}: " + ", ".join(f"{name}={counts[name]}" for name in ACTIVITIES))

    print("\nInterpretation:")
    print("- This checks generated raw CSI -> Flask preprocessing -> CNN-LSTM prediction.")
    print("- It does not yet validate the browser's live HTML-generated CSI stream.")
    print("- High API accuracy here means the next test should focus on HTML integration.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nTEST FAILED: {exc}", file=sys.stderr)
        raise
