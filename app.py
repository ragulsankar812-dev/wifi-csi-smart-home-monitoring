"""Industry-grade, layman-friendly Wi-Fi CSI Smart Home Dashboard.

Run from the project root:
    python -m streamlit run dashboard\\app.py

Evaluates the saved CNN-LSTM model on the prepared test set and supports
one-click CSV, multi-sheet Excel (.xlsx), and visual PDF (.pdf) report exports.
Clearly distinguishes synthetic/offline evaluation data from live ESP32 streams.
"""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# Project paths & defaults
# -----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "model"

MODEL_PATH = MODEL_DIR / "csi_activity_model.keras"
PREPARED_PATH = DATA_DIR / "prepared_csi_dataset.npz"
RAW_CSV_PATH = DATA_DIR / "synthetic_csi_dataset.csv"
PROCESSED_CSV_PATH = DATA_DIR / "processed_csi_dataset.csv"
TRAINING_PLOT_PATH = PROJECT_DIR / "results" / "training_history.png"
DEFAULT_API_URL = "http://127.0.0.1:5000"

DEFAULT_CLASSES = ["empty", "entering", "walking", "standing", "leaving"]

ACTIVITY_GUIDE: dict[str, tuple[str, str]] = {
    "empty": ("🏠", "Room is quiet with no person moving across the Wi-Fi waves."),
    "entering": ("🚪", "Someone just stepped into the sensing area near the doorway."),
    "walking": ("🚶", "Steady rhythmic ripples caused by walking across the room."),
    "sitting": ("🪑", "Gentle downward shift followed by calm, low-motion posture."),
    "standing": ("🧍", "Upright posture with small natural body sway."),
    "fall detected": ("🚨", "Sudden sharp wave spike followed by stillness — safety alert."),
    "fall": ("🚨", "Sudden sharp wave spike followed by stillness — safety alert."),
    "leaving": ("👋", "Motion moving out of the Wi-Fi sensing zone."),
}

st.set_page_config(
    page_title="Wi-Fi CSI | Smart Home Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Clean dark-teal executive styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
    :root {
      --bg:#07111d; --panel:#0d1c2c; --panel-2:#10243a;
      --line:rgba(151,185,215,.16); --cyan:#43d9e7;
      --green:#52d7a0; --amber:#f5b942; --red:#ff7188;
      --text:#edf5fc; --muted:#95adc2;
    }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp {
      background:radial-gradient(ellipse at 10% 0%,#142b41 0%,#081522 45%,#050b12 100%);
      color:var(--text);
    }
    [data-testid="stHeader"] { background:rgba(5,12,20,.68); }
    [data-testid="stSidebar"] {
      background:linear-gradient(180deg,#0b1b2b,#07111d);
      border-right:1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color:#dce9f5; }
    .block-container { max-width:1480px; padding-top:1.35rem; padding-bottom:2.4rem; }
    h1,h2,h3 { color:var(--text); letter-spacing:-.03em; }
    h1 { font-weight:800; }
    p, label, .stMarkdown { color:#c8d8e6; }
    [data-testid="stMetric"] {
      background:linear-gradient(145deg,rgba(17,39,59,.96),rgba(8,20,33,.97));
      border:1px solid var(--line); border-radius:15px; padding:14px 16px;
    }
    [data-testid="stMetricLabel"] {
      color:#9db4c9; font-size:.76rem; text-transform:uppercase; letter-spacing:.08em;
    }
    [data-testid="stMetricValue"] { color:#f3f8fd; font-weight:800; }
    [data-testid="stAlert"] { border-radius:12px; }
    .hero {
      border:1px solid rgba(67,217,231,.25); border-radius:20px;
      padding:24px 28px; margin-bottom:18px;
      background:linear-gradient(112deg,rgba(16,80,96,.48),rgba(13,31,49,.94) 52%,rgba(8,19,32,.97));
      box-shadow:0 18px 46px rgba(0,0,0,.24);
    }
    .eyebrow {
      color:var(--cyan); font:600 .69rem 'IBM Plex Mono',monospace;
      letter-spacing:.17em; text-transform:uppercase; margin-bottom:7px;
    }
    .hero-title {
      font-size:clamp(1.55rem,3vw,2.35rem); line-height:1.12; font-weight:800;
      letter-spacing:-.045em; color:#f4f9ff;
    }
    .hero-sub {
      color:#b0c5d8; max-width:880px; margin-top:9px; line-height:1.6; font-size:.94rem;
    }
    .status-row { display:flex; gap:8px; flex-wrap:wrap; margin-top:15px; }
    .status {
      display:inline-flex; align-items:center; gap:7px; padding:6px 12px;
      border:1px solid var(--line); background:rgba(3,14,25,.58);
      border-radius:99px; color:#cfe1f0; font-size:.72rem; letter-spacing:.03em;
    }
    .dot { width:7px; height:7px; border-radius:50%; background:var(--green); box-shadow:0 0 8px var(--green); }
    .dot.warn { background:var(--amber); box-shadow:0 0 8px var(--amber); }
    .section-kicker {
      color:var(--cyan); font:600 .71rem 'IBM Plex Mono',monospace;
      letter-spacing:.15em; text-transform:uppercase; margin:18px 0 8px;
    }
    .panel {
      background:linear-gradient(150deg,rgba(15,34,53,.95),rgba(7,17,29,.97));
      border:1px solid var(--line); border-radius:16px; padding:17px 19px; margin-bottom:13px;
    }
    .panel-title { color:#eef6fd; font-weight:750; font-size:1.02rem; margin-bottom:5px; }
    .panel-caption { color:#96aec4; font-size:.82rem; line-height:1.55; }
    .big-pred {
      font-size:2.05rem; font-weight:850; letter-spacing:-.045em;
      color:#f4fbff; line-height:1.15; margin-bottom:4px;
    }
    .small-note { color:#93abc0; font-size:.78rem; line-height:1.55; }
    .stButton>button, .stDownloadButton>button {
      border-radius:10px; border:1px solid rgba(67,217,231,.35);
      background:linear-gradient(120deg,#12647b,#174d70); color:white; font-weight:700;
    }
    .stButton>button:hover, .stDownloadButton>button:hover {
      border-color:var(--cyan); color:white;
    }
    div[data-baseweb="select"]>div { background:#10253a; border-color:var(--line); }
    .stDataFrame, [data-testid="stTable"] {
      border:1px solid var(--line); border-radius:12px; overflow:hidden;
    }
    hr { border-color:var(--line); }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# File, data, and model helpers
# -----------------------------------------------------------------------------
def modified_time(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def size_label(path: Path) -> str:
    if not path.exists():
        return "Missing"
    size = path.stat().st_size
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MB"
    return f"{size / 1024:.1f} KB"


def activity_meta(name: str) -> tuple[str, str]:
    key = name.strip().lower()
    return ACTIVITY_GUIDE.get(key, ("📡", "Detected Wi-Fi signal pattern for this activity class."))


@st.cache_resource(show_spinner="Loading your saved CNN-LSTM model...")
def load_model(path_text: str, mtime: float):
    path = Path(path_text)
    if not path.is_file():
        return None, f"Model file not found at `{path}`."
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(path, compile=False), None
    except ImportError:
        return None, "TensorFlow is not installed in this Python environment (`pip install tensorflow`)."
    except Exception as exc:
        return None, f"Could not load model: {exc}"


@st.cache_data(show_spinner="Loading prepared CSI sequences...")
def load_prepared(path_text: str, mtime: float) -> dict[str, Any]:
    path = Path(path_text)
    if not path.is_file():
        return {"error": f"Prepared dataset not found at `{path}`.", "keys": []}
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.files)
            data = {key: archive[key] for key in keys}
        data["keys"] = keys
        data["error"] = None
        return data
    except Exception as exc:
        return {"error": f"Could not read prepared dataset: {exc}", "keys": []}


def first_array(data: dict[str, Any], candidates: tuple[str, ...]) -> np.ndarray | None:
    for name in candidates:
        value = data.get(name)
        if isinstance(value, np.ndarray):
            return value
    return None


def get_class_names(data: dict[str, Any], n_classes: int) -> list[str]:
    # prepare_dataset.py stores this array as label_names. Accept both keys.
    stored = data.get("label_names", data.get("class_names"))
    if stored is not None:
        try:
            candidate = [str(x).strip() for x in np.asarray(stored).reshape(-1).tolist() if str(x).strip()]
            if len(candidate) == n_classes:
                return candidate
        except Exception:
            pass
    if n_classes == len(DEFAULT_CLASSES):
        return DEFAULT_CLASSES.copy()
    return [f"Class {i}" for i in range(n_classes)]


def labels_to_names(raw: np.ndarray | None, names: list[str]) -> np.ndarray | None:
    if raw is None:
        return None
    arr = np.asarray(raw)
    if arr.ndim > 1 and arr.shape[-1] > 1:
        arr = np.argmax(arr, axis=-1)
    arr = arr.reshape(-1)
    if arr.dtype.kind in {"U", "S", "O"}:
        return np.asarray([str(x).strip() for x in arr], dtype=str)
    result = []
    for value in arr:
        index = int(value)
        result.append(names[index] if 0 <= index < len(names) else f"Class {index}")
    return np.asarray(result, dtype=str)


def probabilities_from_output(output: np.ndarray) -> np.ndarray:
    values = np.asarray(output, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    row_sums = values.sum(axis=1)
    if np.all(values >= -1e-6) and np.allclose(row_sums, 1.0, atol=1e-2):
        values = np.clip(values, 0.0, 1.0)
        return values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    shifted = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.maximum(exp_values.sum(axis=1, keepdims=True), 1e-12)


def align_input_tensor(x_test: np.ndarray, model_input_shape: Any) -> tuple[np.ndarray | None, str | None]:
    """Safely aligns 3D or 4D CSI test tensors to the saved Keras model's expected rank."""
    arr = np.asarray(x_test, dtype=np.float32)
    if isinstance(model_input_shape, list):
        model_input_shape = model_input_shape[0]
    expected = tuple(model_input_shape[1:]) if model_input_shape else None

    if expected is not None:
        expected_rank = len(expected) + 1
        # Common case: 3D (N, T, S) data fed into 4D (None, T, S, 1) CNN-LSTM
        if arr.ndim == 3 and expected_rank == 4 and expected[-1] == 1:
            arr = arr[..., np.newaxis]
        # Single sample missing batch dimension
        elif arr.ndim == len(expected) and tuple(arr.shape) == expected:
            arr = arr[np.newaxis, ...]

        if arr.ndim != expected_rank:
            return None, f"Model expects {expected_rank}D input {expected}, but dataset has shape {arr.shape}."
        for dim_exp, dim_act in zip(expected, arr.shape[1:]):
            if dim_exp is not None and dim_exp != dim_act:
                return None, f"Shape mismatch: model expects {expected}, dataset has {arr.shape[1:]}."
    else:
        if arr.ndim not in (3, 4):
            return None, f"Expected 3D or 4D X_test array, received shape {arr.shape}."

    if not np.isfinite(arr).all():
        return None, "X_test contains NaN or infinite values. Please re-run prepare_dataset.py."
    return arr, None


@st.cache_data(show_spinner="Running saved CNN-LSTM model on test sequences...")
def evaluate_model(model_path: str, model_mtime: float, data_path: str, data_mtime: float) -> dict[str, Any]:
    model, model_error = load_model(model_path, model_mtime)
    data = load_prepared(data_path, data_mtime)
    if model_error:
        return {"error": model_error}
    if data.get("error"):
        return {"error": data["error"]}

    x_raw = first_array(data, ("X_test", "x_test", "test_X"))
    y_raw = first_array(data, ("y_test", "Y_test", "test_y"))
    if x_raw is None:
        return {"error": "X_test was not found in the NPZ archive. Keys found: " + ", ".join(data.get("keys", []))}

    x_test, shape_error = align_input_tensor(x_raw, getattr(model, "input_shape", None))
    if shape_error or x_test is None:
        return {"error": shape_error or "Could not align X_test tensor."}

    start = time.perf_counter()
    try:
        output = model.predict(x_test, verbose=0)
    except Exception as exc:
        return {"error": f"Model prediction failed: {exc}"}
    inference_ms = (time.perf_counter() - start) * 1000.0 / max(1, len(x_test))

    probs = probabilities_from_output(output)
    class_names = get_class_names(data, probs.shape[1])
    predicted = np.asarray([class_names[i] for i in np.argmax(probs, axis=1)], dtype=str)
    actual = labels_to_names(y_raw, class_names)

    accuracy = None
    if actual is not None and len(actual) == len(predicted):
        accuracy = float(np.mean(np.char.lower(actual) == np.char.lower(predicted)))
    else:
        actual = None

    return {
        "error": None,
        "source_mode": "SAVED MODEL & TEST SET",
        "x_test": x_test,
        "probabilities": probs,
        "predicted": predicted,
        "actual": actual,
        "class_names": class_names,
        "accuracy": accuracy,
        "inference_ms": inference_ms,
        "input_shape": tuple(x_test.shape[1:]),
        "samples": int(len(x_test)),
    }


@st.cache_data(show_spinner=False)
def build_demo_results() -> dict[str, Any]:
    """Generates clearly labeled built-in demo data when local model files are not yet created."""
    rng = np.random.default_rng(42)
    classes = DEFAULT_CLASSES.copy()
    n_samples, n_steps, n_sub = 60, 80, 30
    t = np.linspace(0, 4 * np.pi, n_steps)

    x_list, actual_list, prob_list = [], [], []
    for i in range(n_samples):
        cls_idx = i % len(classes)
        freq = [0.25, 0.9, 1.8, 0.45, 1.1][cls_idx]
        amp_scale = [0.08, 0.45, 0.85, 0.22, 0.55][cls_idx]
        base_amp = amp_scale * np.sin(freq * t)[:, None] + rng.normal(0, 0.08, (n_steps, n_sub))
        base_phase = amp_scale * np.cos(freq * t * 0.7)[:, None] + rng.normal(0, 0.10, (n_steps, n_sub))
        x_list.append(np.stack([base_amp, base_phase], axis=-1))
        actual_list.append(classes[cls_idx])

        logits = rng.normal(-1.4, 0.5, len(classes))
        # Mostly accurate with realistic occasional confusion
        target = cls_idx if rng.random() < 0.90 else (cls_idx + 1) % len(classes)
        logits[target] += 3.8
        prob_list.append(probabilities_from_output(logits)[0])

    probs = np.asarray(prob_list, dtype=np.float64)
    predicted = np.asarray([classes[i] for i in np.argmax(probs, axis=1)], dtype=str)
    actual = np.asarray(actual_list, dtype=str)
    return {
        "error": None,
        "source_mode": "BUILT-IN DEMO PREVIEW",
        "x_test": np.asarray(x_list, dtype=np.float32),
        "probabilities": probs,
        "predicted": predicted,
        "actual": actual,
        "class_names": classes,
        "accuracy": float(np.mean(actual == predicted)),
        "inference_ms": 1.42,
        "input_shape": (n_steps, n_sub, 2),
        "samples": n_samples,
    }


@st.cache_data(show_spinner=False)
def read_csv_preview(path_text: str, mtime: float, max_rows: int = 1000):
    path = Path(path_text)
    if not path.is_file():
        return None, None
    try:
        return pd.read_csv(path, nrows=max_rows), None
    except Exception as exc:
        return None, str(exc)


# -----------------------------------------------------------------------------
# Flask API + raw CSI replay helpers
# -----------------------------------------------------------------------------
def api_request_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 35) -> dict[str, Any]:
    """Call the local Flask API using the Python standard library."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            result = json.loads(raw) if raw else {}
            if not isinstance(result, dict):
                raise RuntimeError("API returned an unexpected JSON response.")
            return result
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Flask API returned HTTP {exc.code}: {detail[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot connect to Flask API at {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Flask API request timed out after {timeout} seconds.") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Flask API returned invalid JSON.") from exc


@st.cache_data(show_spinner="Indexing raw CSI windows (first run may take a moment)...")
def load_raw_window_catalog(path_text: str, mtime: float) -> dict[str, list[int]]:
    """Build an activity-to-window index without loading all 6M CSI rows at once."""
    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(f"Raw synthetic CSI CSV not found: {path}")
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=["activity", "window"],
        chunksize=500_000,
        dtype={"activity": "string", "window": "int64"},
    ):
        parts.append(chunk.drop_duplicates())
    if not parts:
        raise ValueError("Raw CSI CSV is empty.")
    catalog = pd.concat(parts, ignore_index=True).drop_duplicates()
    catalog["activity"] = catalog["activity"].astype(str).str.strip().str.lower()
    result: dict[str, list[int]] = {}
    for activity, group in catalog.groupby("activity"):
        result[str(activity)] = sorted(int(x) for x in group["window"].unique())
    return result


@st.cache_data(show_spinner="Loading selected 200 × 30 CSI window...")
def load_raw_csi_window(path_text: str, mtime: float, window_id: int) -> dict[str, Any]:
    """Read one raw CSI window from a large CSV, keeping memory use bounded."""
    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(f"Raw CSI CSV not found: {path}")
    required = ["activity", "window", "time_step", "subcarrier", "amplitude", "phase"]
    collected: list[pd.DataFrame] = []
    found_rows = 0
    for chunk in pd.read_csv(path, usecols=required, chunksize=250_000):
        selected = chunk.loc[chunk["window"] == int(window_id)]
        if not selected.empty:
            collected.append(selected.copy())
            found_rows += len(selected)
        # Generated dataset is ordered by window. Once IDs pass the target,
        # the requested window is complete and the remaining CSV need not load.
        if not chunk.empty and int(chunk["window"].min()) > int(window_id) and found_rows:
            break
    if not collected:
        raise ValueError(f"Window {window_id} was not found in the raw CSI CSV.")
    frame = pd.concat(collected, ignore_index=True).sort_values(["time_step", "subcarrier"])
    if len(frame) != 200 * 30:
        raise ValueError(f"Window {window_id} has {len(frame)} rows; expected 6000.")
    expected_t = np.repeat(np.arange(200), 30)
    expected_s = np.tile(np.arange(30), 200)
    if not np.array_equal(frame["time_step"].to_numpy(), expected_t):
        raise ValueError(f"Window {window_id} has invalid time-step ordering.")
    if not np.array_equal(frame["subcarrier"].to_numpy(), expected_s):
        raise ValueError(f"Window {window_id} has invalid subcarrier ordering.")
    amplitude = frame["amplitude"].to_numpy(dtype=np.float32).reshape(200, 30)
    phase = frame["phase"].to_numpy(dtype=np.float32).reshape(200, 30)
    if not np.isfinite(amplitude).all() or not np.isfinite(phase).all():
        raise ValueError(f"Window {window_id} contains NaN or infinite CSI values.")
    activities = frame["activity"].astype(str).str.lower().unique()
    if len(activities) != 1:
        raise ValueError(f"Window {window_id} contains more than one activity label.")
    return {
        "window_id": int(window_id),
        "actual": str(activities[0]),
        "amplitude": amplitude,
        "phase": phase,
    }


def append_live_history(record: dict[str, Any]) -> None:
    history = st.session_state.setdefault("live_api_history", [])
    history.append(record)
    st.session_state.live_api_history = history[-100:]


def summarize_temporal_vote(history: list[dict[str, Any]], classes: list[str]) -> tuple[str, str, np.ndarray | None]:
    """Return a 2-of-3 stable label and the mean probabilities of recent windows."""
    recent = history[-3:]
    if not recent:
        return "Waiting", "No API predictions yet.", None
    labels = [str(item["raw_prediction"]).lower() for item in recent]
    counts = Counter(labels)
    winner, count = counts.most_common(1)[0]
    mean_probs = None
    usable = [np.asarray(item["probabilities"], dtype=np.float64) for item in recent if len(item["probabilities"]) == len(classes)]
    if usable:
        mean_probs = np.mean(np.stack(usable), axis=0)
    if len(recent) < 3:
        return "Collecting vote", f"{len(recent)}/3 recent predictions collected.", mean_probs
    if count >= 2 and winner in classes:
        return winner, f"Stable by 2-of-3 voting ({count}/3 recent predictions).", mean_probs
    return "Analyzing", "No majority across the last three predictions; collect another window.", mean_probs


# -----------------------------------------------------------------------------
# Analytics, charts, and multi-format export builders (CSV / Excel / PDF)
# -----------------------------------------------------------------------------
def build_predictions_df(results: dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame({
        "Sample": np.arange(1, results["samples"] + 1),
        "Predicted Activity": [x.title() for x in results["predicted"]],
        "Confidence (%)": np.round(np.max(results["probabilities"], axis=1) * 100.0, 2),
    })
    if results["actual"] is not None:
        df["Actual Activity"] = [x.title() for x in results["actual"]]
        matches = np.char.lower(results["predicted"]) == np.char.lower(results["actual"])
        df["Match Status"] = np.where(matches, "Correct", "Needs Review")
    return df


def per_class_report(actual: np.ndarray, predicted: np.ndarray, classes: list[str]) -> pd.DataFrame:
    act_l = np.char.lower(actual)
    pred_l = np.char.lower(predicted)
    rows = []
    for label in classes:
        lbl = label.lower()
        tp = int(np.sum((act_l == lbl) & (pred_l == lbl)))
        fp = int(np.sum((act_l != lbl) & (pred_l == lbl)))
        fn = int(np.sum((act_l == lbl) & (pred_l != lbl)))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        rows.append({
            "Activity": label.title(),
            "Precision (%)": round(precision * 100, 1),
            "Recall (%)": round(recall * 100, 1),
            "F1-Score (%)": round(f1 * 100, 1),
            "Test Samples": int(np.sum(act_l == lbl)),
        })
    return pd.DataFrame(rows)


def make_confusion_figure(actual: np.ndarray, predicted: np.ndarray, classes: list[str], light_theme: bool = False):
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    index = {name.lower(): i for i, name in enumerate(classes)}
    for truth, guess in zip(actual, predicted):
        t_key, g_key = str(truth).lower(), str(guess).lower()
        if t_key in index and g_key in index:
            matrix[index[t_key], index[g_key]] += 1

    bg = "#ffffff" if light_theme else "#0d1c2c"
    fg = "#102a36" if light_theme else "#dbe8f3"
    sub = "#475569" if light_theme else "#9fb5c9"

    fig, ax = plt.subplots(figsize=(6.8, 4.5), constrained_layout=True)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(classes)), [x.title() for x in classes], rotation=22, ha="right", color=fg)
    ax.set_yticks(range(len(classes)), [x.title() for x in classes], color=fg)
    ax.set_xlabel("Predicted Activity", color=sub, labelpad=8, fontweight="bold")
    ax.set_ylabel("Actual Activity", color=sub, labelpad=8, fontweight="bold")
    ax.tick_params(colors=sub, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            cell_color = "#ffffff" if (light_theme and matrix[r, c] > threshold) else (
                "#07111d" if (not light_theme and matrix[r, c] > threshold) else fg
            )
            ax.text(c, r, str(matrix[r, c]), ha="center", va="center",
                    color=cell_color, fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=sub)
    plt.setp(cbar.ax.get_yticklabels(), color=sub)
    return fig, matrix


def detect_excel_engine() -> str | None:
    for pkg in ("openpyxl", "xlsxwriter"):
        try:
            __import__(pkg)
            return pkg
        except ImportError:
            continue
    return None


def generate_excel_bytes(results: dict[str, Any]) -> tuple[bytes | None, str | None]:
    """Builds a formatted multi-sheet Excel (.xlsx) workbook with Summary, Metrics, and Predictions."""
    engine = detect_excel_engine()
    if engine is None:
        return None, "Install `openpyxl` or `xlsxwriter` (`pip install openpyxl`) to enable Excel downloads."

    pred_df = build_predictions_df(results)
    summary_rows = [
        ("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("Data Source Mode", results["source_mode"]),
        ("Total Test Sequences", results["samples"]),
        ("Activity Classes", ", ".join(c.title() for c in results["class_names"])),
        ("Overall Test Accuracy", f"{results['accuracy'] * 100:.2f}%" if results["accuracy"] is not None else "N/A"),
        ("Average Inference Time (ms)", round(results["inference_ms"], 3)),
        ("Model Input Shape", str(results["input_shape"])),
        ("Privacy Note", "Camera-free RF CSI evaluation; synthetic/offline data unless connected to live ESP32."),
    ]
    summary_df = pd.DataFrame(summary_rows, columns=["Metric", "Value"])

    metrics_df = (
        per_class_report(results["actual"], results["predicted"], results["class_names"])
        if results["actual"] is not None
        else pd.DataFrame({"Note": ["Actual ground-truth labels were not present in the dataset."]})
    )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine=engine) as writer:
        summary_df.to_excel(writer, sheet_name="Executive_Summary", index=False)
        metrics_df.to_excel(writer, sheet_name="Per_Activity_Metrics", index=False)
        pred_df.to_excel(writer, sheet_name="All_Predictions", index=False)

        # Auto-fit column widths safely
        if engine == "openpyxl":
            from openpyxl.styles import Font, PatternFill
            header_fill = PatternFill(start_color="0B7A75", end_color="0B7A75", fill_type="solid")
            header_font = Font(bold=True, color="FFFFFF")
            for sheet_name, frame in [
                ("Executive_Summary", summary_df),
                ("Per_Activity_Metrics", metrics_df),
                ("All_Predictions", pred_df),
            ]:
                ws = writer.sheets[sheet_name]
                for idx, col in enumerate(frame.columns, start=1):
                    cell = ws.cell(row=1, column=idx)
                    cell.fill = header_fill
                    cell.font = header_font
                    max_len = max([len(str(col))] + [len(str(v)) for v in frame[col].head(200)])
                    ws.column_dimensions[cell.column_letter].width = min(max_len + 4, 48)
        elif engine == "xlsxwriter":
            wb = writer.book
            hdr_fmt = wb.add_format({"bold": True, "bg_color": "#0B7A75", "font_color": "#FFFFFF"})
            for sheet_name, frame in [
                ("Executive_Summary", summary_df),
                ("Per_Activity_Metrics", metrics_df),
                ("All_Predictions", pred_df),
            ]:
                ws = writer.sheets[sheet_name]
                for idx, col in enumerate(frame.columns):
                    ws.write(0, idx, col, hdr_fmt)
                    max_len = max([len(str(col))] + [len(str(v)) for v in frame[col].head(200)])
                    ws.set_column(idx, idx, min(max_len + 4, 48))

    return buffer.getvalue(), None


def generate_pdf_bytes(results: dict[str, Any]) -> bytes:
    """Builds a clean, layman-friendly 2-page PDF report using matplotlib PdfPages (zero extra dependencies)."""
    buffer = io.BytesIO()
    pred_df = build_predictions_df(results)
    acc_str = f"{results['accuracy'] * 100:.1f}%" if results["accuracy"] is not None else "N/A"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    with PdfPages(buffer) as pdf:
        # ---------------- Page 1: Executive Summary & Table ----------------
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.patch.set_facecolor("#FFFFFF")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")

        # Top header band
        ax.add_patch(plt.Rectangle((0, 0.88), 1, 0.12, facecolor="#0D222D", transform=ax.transAxes))
        ax.text(0.06, 0.955, "WI-FI CSI SMART HOME INTELLIGENCE", color="#43D9E7",
                fontsize=9, fontweight="bold", family="DejaVu Sans")
        ax.text(0.06, 0.915, "Activity Recognition Evaluation Report", color="#FFFFFF",
                fontsize=19, fontweight="bold", family="DejaVu Sans")
        ax.text(0.06, 0.892, f"Generated {now_str}  |  Mode: {results['source_mode']}",
                color="#B8CEDE", fontsize=8.5, family="DejaVu Sans")

        # Layman plain-English explanation box
        ax.add_patch(plt.Rectangle((0.06, 0.775), 0.88, 0.082, facecolor="#EBF5F5",
                                   edgecolor="#0B7A75", linewidth=1.0, transform=ax.transAxes))
        ax.text(0.08, 0.835, "Plain-English Summary (For Non-Technical Readers)",
                color="#0B7A75", fontsize=10, fontweight="bold")
        summary_msg = (
            f"This system senses human movement using ordinary Wi-Fi waves — with zero cameras or microphones.\n"
            f"Across {results['samples']} test recordings covering {len(results['class_names'])} activities, "
            f"the AI achieved {acc_str} accuracy at {results['inference_ms']:.2f} ms per prediction."
        )
        ax.text(0.08, 0.788, summary_msg, color="#102A36", fontsize=8.8, linespacing=1.45)

        # KPI Cards
        kpis = [
            ("Test Sequences", f"{results['samples']:,}"),
            ("Activity Classes", f"{len(results['class_names'])}"),
            ("Overall Accuracy", acc_str),
            ("Avg. Speed", f"{results['inference_ms']:.2f} ms"),
        ]
        for i, (k_lbl, k_val) in enumerate(kpis):
            x0 = 0.06 + i * 0.225
            ax.add_patch(plt.Rectangle((x0, 0.675), 0.205, 0.075, facecolor="#F8FAFC",
                                       edgecolor="#CBD5E1", linewidth=0.9, transform=ax.transAxes))
            ax.text(x0 + 0.015, 0.728, k_lbl.upper(), color="#475569", fontsize=7.5, fontweight="bold")
            ax.text(x0 + 0.015, 0.692, k_val, color="#0D222D", fontsize=14, fontweight="bold")

        # Per-activity performance table
        ax.text(0.06, 0.635, "Per-Activity Model Performance", color="#0D222D", fontsize=11.5, fontweight="bold")
        if results["actual"] is not None:
            rep = per_class_report(results["actual"], results["predicted"], results["class_names"])
            tbl_ax = fig.add_axes([0.06, 0.43, 0.88, 0.19])
            tbl_ax.axis("off")
            table = tbl_ax.table(
                cellText=rep.values,
                colLabels=rep.columns,
                loc="upper center",
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8.5)
            table.scale(1, 1.45)
            for (r, c), cell in table.get_celld().items():
                cell.set_edgecolor("#CBD5E1")
                if r == 0:
                    cell.set_facecolor("#0B7A75")
                    cell.set_text_props(color="white", weight="bold")
                else:
                    cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "#FFFFFF")
        else:
            ax.text(0.06, 0.59, "Ground-truth labels were not present in the dataset.", color="#64748B", fontsize=9)

        # Sample predictions preview table (first 12 rows)
        ax.text(0.06, 0.395, "Sample Test Predictions (First 12 Sequences)", color="#0D222D",
                fontsize=11.5, fontweight="bold")
        preview = pred_df.head(12)
        p_ax = fig.add_axes([0.06, 0.08, 0.88, 0.30])
        p_ax.axis("off")
        ptable = p_ax.table(
            cellText=preview.values,
            colLabels=preview.columns,
            loc="upper center",
            cellLoc="center",
        )
        ptable.auto_set_font_size(False)
        ptable.set_fontsize(8.0)
        ptable.scale(1, 1.32)
        for (r, c), cell in ptable.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r == 0:
                cell.set_facecolor("#0D222D")
                cell.set_text_props(color="white", weight="bold")
            else:
                cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "#FFFFFF")

        ax.text(0.06, 0.03,
                "Note: Offline evaluation on prepared/synthetic CSI sequences — not live ESP32 hardware telemetry.",
                color="#64748B", fontsize=7.8, style="italic")
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Page 2: Visual Charts ----------------
        fig2 = plt.figure(figsize=(8.27, 11.69))
        fig2.patch.set_facecolor("#FFFFFF")
        fig2.suptitle("Visual Evaluation: Class Distribution & Confusion Matrix",
                      fontsize=14, fontweight="bold", color="#0D222D", y=0.96)

        # Bar chart of predicted classes
        ax_bar = fig2.add_axes([0.10, 0.56, 0.80, 0.32])
        counts = pd.Series(results["predicted"]).value_counts().reindex(results["class_names"], fill_value=0)
        bars = ax_bar.bar([c.title() for c in counts.index], counts.values, color="#0B7A75", width=0.58)
        ax_bar.set_title("Predicted Sequences per Activity", fontsize=11, fontweight="bold", color="#0D222D", pad=10)
        ax_bar.set_ylabel("Number of Sequences", color="#334155")
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.grid(axis="y", ls=":", alpha=0.5)
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.3, str(int(h)),
                        ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0D222D")

        # Confusion matrix
        if results["actual"] is not None:
            ax_cm = fig2.add_axes([0.14, 0.10, 0.72, 0.36])
            classes = results["class_names"]
            matrix = np.zeros((len(classes), len(classes)), dtype=int)
            idx_map = {n.lower(): i for i, n in enumerate(classes)}
            for tr, pr in zip(results["actual"], results["predicted"]):
                if str(tr).lower() in idx_map and str(pr).lower() in idx_map:
                    matrix[idx_map[str(tr).lower()], idx_map[str(pr).lower()]] += 1
            im = ax_cm.imshow(matrix, cmap="Blues", aspect="auto")
            ax_cm.set_title("Confusion Matrix (Higher Diagonal = Better Accuracy)",
                            fontsize=11, fontweight="bold", color="#0D222D", pad=10)
            ax_cm.set_xticks(range(len(classes)), [c.title() for c in classes], rotation=20, ha="right")
            ax_cm.set_yticks(range(len(classes)), [c.title() for c in classes])
            ax_cm.set_xlabel("Predicted Activity", fontweight="bold")
            ax_cm.set_ylabel("Actual Activity", fontweight="bold")
            thresh = matrix.max() / 2.0 if matrix.size else 0.0
            for r in range(matrix.shape[0]):
                for c in range(matrix.shape[1]):
                    ax_cm.text(c, r, str(matrix[r, c]), ha="center", va="center",
                               color="white" if matrix[r, c] > thresh else "#0D222D",
                               fontsize=9.5, fontweight="bold")
            fig2.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

        pdf.savefig(fig2)
        plt.close(fig2)

    return buffer.getvalue()


def render_download_bar(results: dict[str, Any], key_prefix: str):
    """Renders 1-click CSV, Excel (.xlsx), and PDF (.pdf) download buttons side by side."""
    pred_df = build_predictions_df(results)
    csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
    xlsx_bytes, xlsx_err = generate_excel_bytes(results)
    pdf_bytes = generate_pdf_bytes(results)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "📄 Download CSV Data",
            data=csv_bytes,
            file_name="wifi_csi_predictions.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv",
            use_container_width=True,
        )
    with c2:
        if xlsx_bytes is not None:
            st.download_button(
                "📊 Download Excel Workbook (.xlsx)",
                data=xlsx_bytes,
                file_name="wifi_csi_evaluation_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"{key_prefix}_xlsx",
                use_container_width=True,
            )
        else:
            st.info(xlsx_err or "Excel export unavailable.")
    with c3:
        st.download_button(
            "📑 Download Executive PDF Report",
            data=pdf_bytes,
            file_name="wifi_csi_evaluation_report.pdf",
            mime="application/pdf",
            key=f"{key_prefix}_pdf",
            use_container_width=True,
        )


# -----------------------------------------------------------------------------
# UI helpers
# -----------------------------------------------------------------------------
def section(label: str, caption: str | None = None):
    st.markdown(f'<div class="section-kicker">{label}</div>', unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def status_pill(label: str, ok: bool, ok_text: str = "READY", warn_text: str = "CHECK FILE") -> str:
    dot = "dot" if ok else "dot warn"
    txt = ok_text if ok else warn_text
    return f'<span class="status"><i class="{dot}"></i>{label}: {txt}</span>'


def render_hero(model_ready: bool, data_ready: bool, demo_mode: bool):
    mode_badge = (
        '<span class="status"><i class="dot warn"></i>BUILT-IN DEMO PREVIEW</span>'
        if demo_mode
        else '<span class="status"><i class="dot warn"></i>OFFLINE / SYNTHETIC TEST SET</span>'
    )
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">SMART HOME  ·  CAMERA-FREE RF INTELLIGENCE</div>
          <div class="hero-title">Wi-Fi CSI Activity Sensing<br>Operations Dashboard</div>
          <div class="hero-sub">
            Detects human movement and daily activities from invisible Wi-Fi wave ripples — with zero cameras and zero microphones.
            Built for both everyday reviewers and RF/AI engineers, with one-click CSV, Excel, and PDF reporting.
          </div>
          <div class="status-row">
            {status_pill("CNN-LSTM Model", model_ready)}
            {status_pill("Prepared CSI Dataset", data_ready)}
            {mode_badge}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_setup_help(model_error: str | None, data_error: str | None):
    if model_error:
        st.error(model_error)
    if data_error:
        st.warning(data_error)
    st.info(
        "Required files: `model/csi_activity_model.keras` and `data/prepared_csi_dataset.npz`. "
        "You can also toggle **Use Demo Preview Data** in the left sidebar to explore the full dashboard right away."
    )


# -----------------------------------------------------------------------------
# Sidebar navigation and lazy resource loading
# -----------------------------------------------------------------------------
model_file_exists = MODEL_PATH.is_file()
prepared_file_exists = PREPARED_PATH.is_file()

with st.sidebar:
    st.markdown("# 📡 CSI LAB")
    st.caption("PRIVACY-PRESERVING SMART HOME")
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "CSI Replay / API Monitor", "Activity Inspector", "Signal Explorer", "Model Performance", "Data & Export Center"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    use_demo = st.toggle(
        "Use Demo Preview Data",
        value=not (model_file_exists and prepared_file_exists),
        help="Explore charts and exports using built-in sample data when local model files are missing.",
    )
    st.markdown("**FLASK API**")
    api_base_url = st.text_input(
        "Prediction server URL",
        value=DEFAULT_API_URL,
        help="Local Flask CNN-LSTM API. Keep prediction_server.py running in another terminal.",
    ).strip().rstrip("/")
    st.markdown("**SYSTEM STATUS**")
    st.markdown(status_pill("Model file", model_file_exists), unsafe_allow_html=True)
    st.markdown(status_pill("Dataset file", prepared_file_exists), unsafe_allow_html=True)
    st.markdown(
        "<div class='small-note' style='margin-top:8px'>Saved synthetic CSI evaluation and raw synthetic-window replay are supported. This dashboard is not a live ESP32 receiver.</div>",
        unsafe_allow_html=True,
    )

# The API monitor uses the already-running Flask process; do not load a second
# TensorFlow model in Streamlit when that page is selected.
if page == "CSI Replay / API Monitor":
    model_obj = None
    model_error = None if model_file_exists else f"Model file not found at `{MODEL_PATH}`."
    prepared = {"error": None if prepared_file_exists else f"Prepared dataset not found at `{PREPARED_PATH}`.", "keys": []}
    data_error = prepared.get("error")
    model_ready = model_file_exists
    data_ready = prepared_file_exists
else:
    model_obj, model_error = load_model(str(MODEL_PATH), modified_time(MODEL_PATH))
    prepared = load_prepared(str(PREPARED_PATH), modified_time(PREPARED_PATH))
    data_error = prepared.get("error")
    model_ready = model_obj is not None
    data_ready = not bool(data_error)

results: dict[str, Any] | None = None
if page != "CSI Replay / API Monitor":
    if use_demo:
        results = build_demo_results()
    elif model_ready and data_ready:
        results = evaluate_model(
            str(MODEL_PATH), modified_time(MODEL_PATH),
            str(PREPARED_PATH), modified_time(PREPARED_PATH),
        )
        if results.get("error"):
            data_error = results["error"]
            results = None


# -----------------------------------------------------------------------------
# PAGE 1 — CSI REPLAY / FLASK API MONITOR
# -----------------------------------------------------------------------------
if page == "CSI Replay / API Monitor":
    render_hero(model_ready, data_ready, use_demo)
    section("01 / Flask CNN-LSTM API Monitor", "Replay labelled raw synthetic CSI windows through the same Flask endpoint used by the 3D simulation.")
    st.info("This is a synthetic-CSV replay and API integration test. It is not a live ESP32 stream. The Flask server applies the preprocessing and normalization in model/predict.py.")

    top_left, top_right = st.columns([1.2, 1.0])
    with top_left:
        st.markdown('<div class="panel-title">API connection</div>', unsafe_allow_html=True)
        st.caption(f"Endpoint: {api_base_url}/health")
        if st.button("Check Flask server", key="live_check_api", use_container_width=True):
            try:
                health = api_request_json(f"{api_base_url}/health", timeout=8)
                st.session_state.live_health = health
                st.session_state.live_health_error = None
            except Exception as exc:
                st.session_state.live_health = None
                st.session_state.live_health_error = str(exc)
        health = st.session_state.get("live_health")
        health_error = st.session_state.get("live_health_error")
        if health and health.get("status") == "healthy" and health.get("model_loaded") is True:
            st.success("Flask server online · model loaded")
            st.caption("Classes: " + ", ".join(health.get("activities", [])))
            st.caption("Input shape: " + str(health.get("input_shape", "not reported")))
        elif health_error:
            st.error(health_error)
        else:
            st.warning("Click 'Check Flask server' to verify the connection.")
    with top_right:
        st.markdown('<div class="panel-title">Replay source</div>', unsafe_allow_html=True)
        st.metric("Raw CSI CSV", size_label(RAW_CSV_PATH))
        st.caption("Each window contains 200 frames × 30 subcarriers with raw amplitude and phase.")

    section("02 / Select a labelled CSI window", "Choose a known synthetic activity and send its raw amplitude/phase matrix to Flask.")
    if not RAW_CSV_PATH.is_file():
        st.error(f"Raw CSI dataset not found: {RAW_CSV_PATH}")
    else:
        try:
            catalog = load_raw_window_catalog(str(RAW_CSV_PATH), modified_time(RAW_CSV_PATH))
            available_classes = [c for c in DEFAULT_CLASSES if catalog.get(c)]
            if not available_classes:
                st.error("No supported activity classes were found in the raw CSV.")
            else:
                control_a, control_b, control_c = st.columns([1.0, 1.0, 1.2])
                with control_a:
                    chosen_activity = st.selectbox("Ground-truth activity", available_classes, key="live_activity")
                window_ids = catalog[chosen_activity]
                with control_b:
                    chosen_window = st.selectbox("Window ID", window_ids, key=f"live_window_{chosen_activity}")
                with control_c:
                    st.metric("Available windows", len(window_ids))

                action_a, action_b, action_c = st.columns([1.0, 1.0, 1.2])
                run_one = action_a.button("Run one API prediction", key="live_run_one", use_container_width=True)
                run_three = action_b.button("Run 3 windows for this class", key="live_run_three", use_container_width=True)
                clear_history = action_c.button("Reset vote / history", key="live_reset", use_container_width=True)
                if clear_history:
                    st.session_state.live_api_history = []
                    st.session_state.live_last_window = None
                    st.success("Temporal vote and replay history cleared.")

                def run_window(window_id: int) -> dict[str, Any]:
                    raw = load_raw_csi_window(str(RAW_CSV_PATH), modified_time(RAW_CSV_PATH), int(window_id))
                    payload = {
                        "amplitude": raw["amplitude"].tolist(),
                        "phase": raw["phase"].tolist(),
                    }
                    started = time.perf_counter()
                    response = api_request_json(f"{api_base_url}/predict", payload=payload, timeout=45)
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    if response.get("success") is not True or not isinstance(response.get("prediction"), dict):
                        raise RuntimeError(str(response.get("error", "Flask returned an invalid prediction response.")))
                    prediction = response["prediction"]
                    probabilities = prediction.get("probabilities", {})
                    # Keep probabilities aligned with the model's documented class order.
                    classes = DEFAULT_CLASSES
                    prob_vector = [float(probabilities.get(name, 0.0)) for name in classes]
                    raw_label = str(prediction.get("raw_prediction", prediction.get("activity", "unknown"))).lower()
                    confidence = float(prediction.get("confidence", 0.0))
                    record = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "window_id": int(window_id),
                        "actual": raw["actual"],
                        "raw_prediction": raw_label,
                        "confidence_pct": round(confidence * 100.0, 2),
                        "probabilities": prob_vector,
                        "latency_ms": round(latency_ms, 2),
                        "status": str(prediction.get("status", "")),
                    }
                    append_live_history(record)
                    st.session_state.live_last_window = {
                        "window_id": int(window_id),
                        "actual": raw["actual"],
                        "amplitude": raw["amplitude"],
                        "phase": raw["phase"],
                        "prediction": prediction,
                        "latency_ms": latency_ms,
                    }
                    return record

                if run_one or run_three:
                    try:
                        # Ensure the API is online before sending inference requests.
                        live_health = api_request_json(f"{api_base_url}/health", timeout=8)
                        if live_health.get("status") != "healthy" or live_health.get("model_loaded") is not True:
                            raise RuntimeError("Flask health check did not report a loaded model.")
                        reported_classes = [str(x).strip().lower() for x in live_health.get("activities", [])]
                        if reported_classes != DEFAULT_CLASSES:
                            raise RuntimeError(
                                "Flask class order mismatch. Expected "
                                + ", ".join(DEFAULT_CLASSES)
                                + "; received " + ", ".join(reported_classes)
                            )
                        st.session_state.live_health = live_health
                        st.session_state.live_health_error = None
                        selected_ids = [int(chosen_window)]
                        if run_three:
                            start_idx = window_ids.index(int(chosen_window))
                            selected_ids = window_ids[start_idx:start_idx + 3]
                            if len(selected_ids) < 3:
                                selected_ids = window_ids[max(0, len(window_ids) - 3):]
                        with st.spinner(f"Sending {len(selected_ids)} raw CSI window(s) to Flask..."):
                            latest_record = None
                            for wid in selected_ids:
                                latest_record = run_window(int(wid))
                        st.success(f"Completed {len(selected_ids)} Flask prediction request(s).")
                        if latest_record:
                            st.caption(f"Last replayed window: {latest_record['window_id']} · actual={latest_record['actual']} · raw prediction={latest_record['raw_prediction']}")
                    except Exception as exc:
                        st.error(f"API replay failed: {exc}")

                history = st.session_state.get("live_api_history", [])
                if history:
                    classes_for_vote = DEFAULT_CLASSES
                    stable_label, vote_detail, mean_probs = summarize_temporal_vote(history, classes_for_vote)
                    latest = history[-1]
                    section("03 / Latest CNN-LSTM result", "Raw model prediction is shown separately from the optional 2-of-3 temporal display.")
                    metric_cols = st.columns(4)
                    metric_cols[0].metric("Actual label", latest["actual"].title())
                    metric_cols[1].metric("Raw model result", latest["raw_prediction"].title())
                    metric_cols[2].metric("Confidence", f"{latest['confidence_pct']:.2f}%")
                    metric_cols[3].metric("API latency", f"{latest['latency_ms']:.1f} ms")
                    if stable_label in DEFAULT_CLASSES:
                        st.success(f"Stable display: {stable_label.title()} · {vote_detail}")
                    else:
                        st.info(f"Stable display: {stable_label} · {vote_detail}")
                    if mean_probs is not None:
                        prob_df = pd.DataFrame({"Mean probability (%)": mean_probs * 100.0}, index=[c.title() for c in classes_for_vote])
                        st.bar_chart(prob_df, height=240)
                    st.caption("Temporal voting changes only the stable display. The raw CNN-LSTM prediction and confidence remain available in the history table.")

                    section("04 / Recent replay history", "Up to 100 API predictions are kept in this Streamlit session.")
                    history_df = pd.DataFrame([
                        {k: v for k, v in item.items() if k != "probabilities"}
                        for item in history
                    ])
                    history_df["match"] = np.where(
                        history_df["actual"].str.lower() == history_df["raw_prediction"].str.lower(),
                        "Correct", "Review"
                    )
                    st.dataframe(history_df.iloc[::-1], use_container_width=True, hide_index=True, height=260)
                    match_rate = float((history_df["match"] == "Correct").mean() * 100.0)
                    st.metric("Replay match rate in this session", f"{match_rate:.1f}%", help="This is only the selected synthetic CSV replay history, not a live-hardware accuracy metric.")
                    csv_bytes = history_df.to_csv(index=False).encode("utf-8")
                    st.download_button("Download replay history CSV", data=csv_bytes, file_name="wifi_csi_api_replay_history.csv", mime="text/csv", key="live_history_csv")

                last_window = st.session_state.get("live_last_window")
                if last_window:
                    section("05 / CSI signal view", "Raw data from the selected synthetic CSV window before Flask preprocessing.")
                    amp = last_window["amplitude"]
                    phase = last_window["phase"]
                    sig_left, sig_right = st.columns(2)
                    with sig_left:
                        st.markdown("**Amplitude heatmap**")
                        fig, ax = plt.subplots(figsize=(8, 3.4))
                        image = ax.imshow(amp.T, aspect="auto", origin="lower", cmap="viridis")
                        ax.set_xlabel("Time step")
                        ax.set_ylabel("Subcarrier")
                        fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    with sig_right:
                        st.markdown("**Phase heatmap**")
                        fig, ax = plt.subplots(figsize=(8, 3.4))
                        image = ax.imshow(phase.T, aspect="auto", origin="lower", cmap="twilight")
                        ax.set_xlabel("Time step")
                        ax.set_ylabel("Subcarrier")
                        fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    signal_summary = pd.DataFrame({
                        "Mean amplitude": amp.mean(axis=1),
                        "Mean phase": phase.mean(axis=1),
                    }, index=pd.Index(np.arange(1, 201), name="Time step"))
                    st.line_chart(signal_summary, height=230)
                else:
                    st.caption("Run one prediction to display CSI heatmaps and model probabilities here.")
        except Exception as exc:
            st.error(f"Could not prepare the raw CSI window catalog: {exc}")


# -----------------------------------------------------------------------------
# PAGE 2 — OVERVIEW
# -----------------------------------------------------------------------------
elif page == "Overview":
    render_hero(model_ready, data_ready, use_demo)

    with st.expander("💡 New here? How this works in plain English (No technical jargon)"):
        st.markdown(
            """
            - **Like ripples in a pond:** Your Wi-Fi router fills the room with invisible radio waves. When someone walks, sits, or falls, those waves bend slightly.
            - **Zero cameras, zero mics:** Only harmless wave strength and timing patterns are measured — never photos, videos, or voices.
            - **AI pattern reader:** Our CNN-LSTM neural network reads each short wave recording and predicts what activity happened.
            """
        )

    section("01 / Executive Snapshot", "High-level health of the saved model evaluation.")
    if results:
        acc = results["accuracy"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Recordings", f"{results['samples']:,}")
        c2.metric("Activities Tracked", f"{len(results['class_names'])}")
        c3.metric("Overall Accuracy", f"{acc * 100:.1f}%" if acc is not None else "N/A")
        c4.metric("Prediction Speed", f"{results['inference_ms']:.2f} ms")

        section("Quick Export", "Download the full evaluation in CSV, formatted Excel (.xlsx), or visual PDF (.pdf).")
        render_download_bar(results, "overview")

        left, right = st.columns([1.15, 0.85], gap="large")
        with left:
            section("Prediction Log", "Filterable summary of every evaluated test sequence.")
            summary_df = build_predictions_df(results)
            filter_opt = st.selectbox("Filter rows", ["All sequences", "Correct only", "Needs Review only"])
            if filter_opt == "Correct only" and "Match Status" in summary_df.columns:
                summary_df = summary_df[summary_df["Match Status"] == "Correct"]
            elif filter_opt == "Needs Review only" and "Match Status" in summary_df.columns:
                summary_df = summary_df[summary_df["Match Status"] == "Needs Review"]
            st.dataframe(summary_df, use_container_width=True, hide_index=True, height=330)
        with right:
            section("Predictions by Activity", "How many test recordings were classified into each state.")
            dist = pd.Series(results["predicted"]).value_counts().reindex(results["class_names"], fill_value=0)
            st.bar_chart(pd.DataFrame({"Test Sequences": dist}), height=300)
            st.markdown(
                "<div class='small-note'>Shows total counts per activity class across the test dataset.</div>",
                unsafe_allow_html=True,
            )
    else:
        show_setup_help(model_error, data_error)

    section("02 / Five-Stage Project Pipeline", "How raw radio waves become smart-home insights.")
    stages = st.columns(5)
    for col, num, title, detail in zip(
        stages,
        ["01", "02", "03", "04", "05"],
        ["Wi-Fi Ripples", "Noise Filter", "Windowing", "CNN-LSTM AI", "Dashboard"],
        ["Room & motion waves", "Remove radio static", "Slice & normalize", "Learn motion patterns", "Review & export"],
    ):
        with col:
            st.markdown(
                f'<div class="panel"><div class="eyebrow">STAGE {num}</div>'
                f'<div class="panel-title">{title}</div><div class="panel-caption">{detail}</div></div>',
                unsafe_allow_html=True,
            )
    st.warning("Metrics reflect offline/synthetic evaluation only — not live ESP32 hardware validation.")


# -----------------------------------------------------------------------------
# PAGE 2 — ACTIVITY INSPECTOR
# -----------------------------------------------------------------------------
elif page == "Activity Inspector":
    section("03 / Activity Inspector", "Examine any single test recording with plain-English explanations and confidence scores.")
    if not results:
        show_setup_help(model_error, data_error)
    else:
        col_sel, col_jump = st.columns([1.2, 1.8])
        with col_sel:
            sample_num = st.number_input(
                "Choose recording number",
                min_value=1,
                max_value=max(1, results["samples"]),
                value=1,
                step=1,
            )
        with col_jump:
            if results["actual"] is not None:
                mismatches = np.where(np.char.lower(results["predicted"]) != np.char.lower(results["actual"]))[0]
                if len(mismatches) > 0:
                    st.caption(
                        f"Found {len(mismatches)} sequence(s) needing review (e.g., recording #{int(mismatches[0]) + 1})."
                    )
                else:
                    st.caption("All evaluated sequences matched their saved test labels.")

        idx = int(sample_num) - 1
        probs = results["probabilities"][idx]
        pred_idx = int(np.argmax(probs))
        predicted = results["class_names"][pred_idx]
        confidence = float(probs[pred_idx] * 100.0)
        actual = results["actual"][idx] if results["actual"] is not None else None
        icon, plain_desc = activity_meta(predicted)

        left, mid, right = st.columns([1.45, 0.85, 0.9])
        with left:
            st.markdown(
                f'<div class="panel"><div class="eyebrow">AI PREDICTION</div>'
                f'<div class="big-pred">{icon} {predicted.title()}</div>'
                f'<div class="panel-caption">{plain_desc}</div></div>',
                unsafe_allow_html=True,
            )
        mid.metric("AI Confidence", f"{confidence:.1f}%")
        right.metric("Actual Label", actual.title() if actual else "Not available")

        if actual is not None:
            if actual.lower() == predicted.lower():
                st.success(f"Correct match — the AI predicted **{predicted.title()}**, matching the saved test label.")
            else:
                st.error(f"Mismatch — the AI predicted **{predicted.title()}**, while the saved label was **{actual.title()}**.")

        section("Confidence Breakdown", "Sorted from highest to lowest probability (numeric sort).")
        prob_table = pd.DataFrame({
            "Activity": [c.title() for c in results["class_names"]],
            "Probability (%)": np.round(probs * 100.0, 2),
        }).sort_values("Probability (%)", ascending=False, ignore_index=True)

        c_chart, c_tbl = st.columns([1.15, 0.85], gap="large")
        with c_chart:
            st.bar_chart(prob_table.set_index("Activity"), height=270)
        with c_tbl:
            st.dataframe(
                prob_table,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Probability (%)": st.column_config.ProgressColumn(
                        "Confidence (%)", min_value=0.0, max_value=100.0, format="%.2f%%"
                    )
                },
            )

        section("Download Full Results", "Export all predictions as CSV, formatted Excel, or executive PDF.")
        render_download_bar(results, "inspector")


# -----------------------------------------------------------------------------
# PAGE 3 — SIGNAL EXPLORER
# -----------------------------------------------------------------------------
elif page == "Signal Explorer":
    section("04 / Signal Explorer", "Visualize how Wi-Fi wave ripples change over time for any single recording.")
    if not results:
        show_setup_help(model_error, data_error)
    else:
        idx = int(
            st.number_input("Select recording number", min_value=1, max_value=max(1, results["samples"]), value=1, step=1)
        ) - 1
        sample = results["x_test"][idx]

        # Safely handle both 3D (T, S) and 4D (T, S, C) single-sample tensors
        if sample.ndim == 2:
            n_steps, n_sub, n_ch = sample.shape[0], sample.shape[1], 1
            values = sample
            channel_label = "Amplitude"
        else:
            n_steps, n_sub, n_ch = sample.shape[0], sample.shape[1], sample.shape[2]
            ch_names = ["Amplitude", "Phase"] if n_ch >= 2 else ["Amplitude"]
            if n_ch > 2:
                ch_names += [f"Channel {k}" for k in range(2, n_ch)]
            channel_label = st.radio("Signal channel to display", ch_names, horizontal=True)
            ch_idx = ch_names.index(channel_label)
            values = sample[:, :, ch_idx]

        average = values.mean(axis=1)
        low = values.min(axis=1)
        high = values.max(axis=1)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted State", results["predicted"][idx].title())
        m2.metric("Time Steps", f"{n_steps}")
        m3.metric("Wi-Fi Subcarriers", f"{n_sub}")
        m4.metric("Channels", f"{n_ch}")

        st.caption(
            "Plain-English guide: A flat line means a still room; larger waves and ripples indicate active movement across the Wi-Fi path."
        )
        signal_df = pd.DataFrame(
            {f"Average {channel_label}": average},
            index=pd.Index(np.arange(1, len(average) + 1), name="Time Step"),
        )
        st.line_chart(signal_df, height=310)

        with st.expander("Show minimum-to-maximum subcarrier spread (optional)"):
            spread_df = pd.DataFrame(
                {"Minimum": low, "Maximum": high},
                index=pd.Index(np.arange(1, len(low) + 1), name="Time Step"),
            )
            st.area_chart(spread_df, height=200)
        st.caption(f"Prepared model input tensor shape: {sample.shape} (normalized model inputs).")


# -----------------------------------------------------------------------------
# PAGE 4 — MODEL PERFORMANCE
# -----------------------------------------------------------------------------
elif page == "Model Performance":
    section("05 / Model Performance", "Detailed accuracy breakdown of the CNN-LSTM classifier.")
    if not results:
        show_setup_help(model_error, data_error)
    elif results["actual"] is None:
        st.warning("Ground-truth labels (`y_test`) were not found in the NPZ file, so accuracy and confusion matrix cannot be computed.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Test Accuracy", f"{results['accuracy'] * 100:.2f}%")
        c2.metric("Evaluated Sequences", f"{results['samples']:,}")
        c3.metric("Avg. Inference", f"{results['inference_ms']:.2f} ms")

        left, right = st.columns([1.05, 0.95], gap="large")
        with left:
            section("Confusion Matrix", "Diagonal squares show correct predictions; off-diagonal squares show mix-ups.")
            fig, _ = make_confusion_figure(results["actual"], results["predicted"], results["class_names"], light_theme=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with right:
            section("Per-Activity Report", "Precision (accuracy of guesses), Recall (how many were caught), and F1-Score.")
            rep_df = per_class_report(results["actual"], results["predicted"], results["class_names"])
            st.dataframe(
                rep_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Precision (%)": st.column_config.ProgressColumn("Precision", min_value=0, max_value=100, format="%.1f%%"),
                    "Recall (%)": st.column_config.ProgressColumn("Recall", min_value=0, max_value=100, format="%.1f%%"),
                    "F1-Score (%)": st.column_config.ProgressColumn("F1-Score", min_value=0, max_value=100, format="%.1f%%"),
                },
            )
            if TRAINING_PLOT_PATH.exists():
                with st.expander("View saved training history curve"):
                    st.image(str(TRAINING_PLOT_PATH), use_container_width=True)

        section("Export Performance Report", "Save charts, metrics, and predictions as PDF, Excel, or CSV.")
        render_download_bar(results, "perf")


# -----------------------------------------------------------------------------
# PAGE 5 — DATA & EXPORT CENTER
# -----------------------------------------------------------------------------
elif page == "Data & Export Center":
    section("06 / Export Center", "Download complete evaluation reports ready to share with stakeholders or faculty.")
    if results:
        render_download_bar(results, "center")
    else:
        show_setup_help(model_error, data_error)

    section("Project File Health", "Checks whether your local model and datasets are in the expected folders.")
    file_rows = []
    for label, path in [
        ("Trained CNN-LSTM model", MODEL_PATH),
        ("Prepared sequence dataset", PREPARED_PATH),
        ("Processed CSI CSV", PROCESSED_CSV_PATH),
        ("Original synthetic CSI CSV", RAW_CSV_PATH),
        ("Training history plot", TRAINING_PLOT_PATH),
    ]:
        file_rows.append({
            "File": label,
            "Status": "Available" if path.exists() else "Missing",
            "Size": size_label(path),
            "Relative Path": str(path.relative_to(PROJECT_DIR)),
        })
    st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)

    available_csvs = [(n, p) for n, p in [("Synthetic Dataset", RAW_CSV_PATH), ("Processed Dataset", PROCESSED_CSV_PATH)] if p.exists()]
    if available_csvs:
        section("Dataset Preview", "Inspect the first 200 rows of your local CSV datasets.")
        chosen = st.selectbox("Choose CSV file", [n for n, _ in available_csvs])
        chosen_path = dict(available_csvs)[chosen]
        preview, err = read_csv_preview(str(chosen_path), modified_time(chosen_path), 1000)
        if err:
            st.error(err)
        elif preview is not None:
            st.dataframe(preview.head(200), use_container_width=True, hide_index=True)

    section("Project Run Commands", "Run these from your main WiFi_Sensing_Project directory.")
    st.code(
        "python processing\\signal_analysis.py\n"
        "python model\\prepare_dataset.py\n"
        "python model\\train_model.py\n"
        "python -m streamlit run dashboard\\app.py",
        language="powershell",
    )

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div class='small-note' style='text-align:center'>"
    "WI-FI CSI SMART HOME INTELLIGENCE · CAMERA-FREE ACTIVITY RECOGNITION · CSV / EXCEL / PDF REPORTING<br>"
    "Saved synthetic CSI evaluation + Flask synthetic-window replay — not a live ESP32 receiver."
    "</div>",
    unsafe_allow_html=True,
)