"""
Human Activity Recognition - Unified Sensor Predictor Module
Provides fast, pure-NumPy inference using trained UCI HAR MLP weights,
plus dataset evaluation utilities.
"""

import os
import zipfile
import tempfile
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "UCI_HAR")

NPZ_PATH = os.path.join(MODELS_DIR, "har_weights.npz")
KERAS_PATH = os.path.join(MODELS_DIR, "har_model.keras")
DEMO_SAMPLES_PATH = os.path.join(MODELS_DIR, "demo_test_samples.npz")

ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

ACTIVITY_ICONS = {
    "WALKING": "🚶",
    "WALKING_UPSTAIRS": "🧗",
    "WALKING_DOWNSTAIRS": "🚵",
    "SITTING": "🪑",
    "STANDING": "🧍",
    "LAYING": "🛌"
}

_weights_cache = None
_dataset_cache = {}


def load_weights():
    """Load neural network weights into memory."""
    global _weights_cache
    if _weights_cache is not None:
        return _weights_cache

    # 1. Try loading from NPZ
    if os.path.exists(NPZ_PATH):
        data = np.load(NPZ_PATH)
        _weights_cache = {
            "w1": data["w1"], "b1": data["b1"],
            "w2": data["w2"], "b2": data["b2"],
            "w3": data["w3"], "b3": data["b3"],
            "w4": data["w4"], "b4": data["b4"],
        }
        return _weights_cache

    # 2. Extract from keras file via h5py
    if os.path.exists(KERAS_PATH):
        try:
            import h5py
            with zipfile.ZipFile(KERAS_PATH, "r") as z:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp:
                    tmp.write(z.read("model.weights.h5"))
                    tmp_path = tmp.name

            with h5py.File(tmp_path, "r") as f:
                _weights_cache = {
                    "w1": f["layers/dense/vars/0"][:],
                    "b1": f["layers/dense/vars/1"][:],
                    "w2": f["layers/dense_1/vars/0"][:],
                    "b2": f["layers/dense_1/vars/1"][:],
                    "w3": f["layers/dense_2/vars/0"][:],
                    "b3": f["layers/dense_2/vars/1"][:],
                    "w4": f["layers/dense_3/vars/0"][:],
                    "b4": f["layers/dense_3/vars/1"][:],
                }
            os.unlink(tmp_path)
            # Save npz for next time
            np.savez(NPZ_PATH, **_weights_cache)
            return _weights_cache
        except Exception as e:
            print("Failed to extract from keras:", e)

    raise FileNotFoundError("Could not find model weights at " + NPZ_PATH + " or " + KERAS_PATH)


def forward_pass(x, weights):
    """Run MLP forward pass with ReLU and Softmax."""
    x = np.asarray(x, dtype=np.float32)
    single_sample = (x.ndim == 1)
    if single_sample:
        x = x.reshape(1, -1)

    h1 = np.maximum(0, np.dot(x, weights["w1"]) + weights["b1"])
    h2 = np.maximum(0, np.dot(h1, weights["w2"]) + weights["b2"])
    h3 = np.maximum(0, np.dot(h2, weights["w3"]) + weights["b3"])
    logits = np.dot(h3, weights["w4"]) + weights["b4"]

    # Numerically stable softmax
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    if single_sample:
        return probs[0]
    return probs


def predict(features):
    """
    Predict activity for a 561-dimensional UCI HAR feature vector.
    Returns:
    {
        'activity': 'WALKING',
        'confidence': 98.4,
        'icon': '🚶',
        'probabilities': {'WALKING': 98.4, ...},
        'class_index': 0
    }
    """
    weights = load_weights()
    features = np.asarray(features, dtype=np.float32).flatten()

    if features.size != 561:
        raise ValueError(
            f"Expected 561 UCI HAR sensor features per sample, got {features.size}."
        )

    probs = forward_pass(features, weights)
    predicted_idx = int(np.argmax(probs))
    confidence = float(probs[predicted_idx]) * 100.0

    prob_dict = {
        ACTIVITIES[i]: round(float(probs[i]) * 100.0, 2)
        for i in range(len(ACTIVITIES))
    }

    return {
        "activity": ACTIVITIES[predicted_idx],
        "confidence": round(confidence, 2),
        "icon": ACTIVITY_ICONS.get(ACTIVITIES[predicted_idx], "🏃"),
        "probabilities": prob_dict,
        "class_index": predicted_idx
    }


def predict_batch(feature_matrix):
    """
    Predict activities for an (N, 561) matrix of UCI HAR sensor windows.
    Returns aggregated summary plus per-window predictions.
    """
    weights = load_weights()
    mat = np.asarray(feature_matrix, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    if mat.ndim != 2 or mat.shape[1] != 561:
        raise ValueError(
            f"Expected shape (N, 561) sensor feature matrix, got {mat.shape}."
        )
    if mat.shape[0] == 0:
        raise ValueError("Sensor feature matrix is empty.")

    probs_all = forward_pass(mat, weights)
    mean_probs = np.mean(probs_all, axis=0)
    overall_idx = int(np.argmax(mean_probs))
    overall_act = ACTIVITIES[overall_idx]
    overall_conf = round(float(mean_probs[overall_idx]) * 100.0, 2)

    pred_indices = np.argmax(probs_all, axis=1)
    activity_counts = {
        ACTIVITIES[i]: int(np.sum(pred_indices == i))
        for i in range(len(ACTIVITIES))
        if np.any(pred_indices == i)
    }

    window_samples = []
    for idx in range(min(len(mat), 25)):
        cls_i = int(pred_indices[idx])
        window_samples.append({
            "window": idx + 1,
            "activity": ACTIVITIES[cls_i],
            "confidence": round(float(probs_all[idx, cls_i]) * 100.0, 2),
        })

    return {
        "activity": overall_act,
        "confidence": overall_conf,
        "icon": ACTIVITY_ICONS.get(overall_act, "🏃"),
        "probabilities": {
            ACTIVITIES[i]: round(float(mean_probs[i]) * 100.0, 2)
            for i in range(len(ACTIVITIES))
        },
        "class_index": overall_idx,
        "num_windows": int(mat.shape[0]),
        "activity_counts": activity_counts,
        "window_samples": window_samples,
    }


def parse_sensor_text(text):
    """
    Parse .txt or .csv sensor text into an (N, 561) numpy float32 array.
    Supports single wrapped 561-value vectors or multi-row (N x 561) tables,
    ignoring optional non-numeric headers.
    """
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.replace(",", " ").replace(";", " ").split()
        vals = []
        for tok in tokens:
            try:
                vals.append(float(tok))
            except ValueError:
                pass
        if vals:
            rows.append(vals)

    if not rows:
        raise ValueError("Could not find numeric sensor values in file.")

    # Case 1: Every row has exactly 561 features
    if all(len(r) == 561 for r in rows):
        return np.array(rows, dtype=np.float32)

    # Case 2: Single sample wrapped across multiple lines totaling 561 values
    flat = [v for r in rows for v in r]
    if len(flat) == 561:
        return np.array(flat, dtype=np.float32).reshape(1, 561)

    # Case 3: Multi-row file where total values is an exact multiple of 561
    if len(flat) >= 561 and len(flat) % 561 == 0 and len(rows) > 1:
        # Only reshape if rows weren't mismatched feature counts
        row_lens = {len(r) for r in rows}
        if len(row_lens) == 1:
            raise ValueError(
                f"Each row has {next(iter(row_lens))} values; expected 561 UCI HAR features per sample."
            )
        return np.array(flat, dtype=np.float32).reshape(-1, 561)

    sample_len = len(rows[0]) if len(rows) > 1 else len(flat)
    raise ValueError(
        f"Invalid sensor feature count ({sample_len} values per row, {len(flat)} total). "
        "UCI HAR sensor files must contain 561 numeric features per sample."
    )


def load_test_dataset():
    """Load full UCI HAR test dataset, or fall back to bundled demo samples for cloud deploy."""
    global _dataset_cache
    if "X_test" in _dataset_cache:
        return _dataset_cache["X_test"], _dataset_cache["y_test"]

    x_path = os.path.join(DATASET_DIR, "test", "X_test.txt")
    y_path = os.path.join(DATASET_DIR, "test", "y_test.txt")

    if os.path.exists(x_path) and os.path.exists(y_path):
        X_test = np.loadtxt(x_path, dtype=np.float32)
        y_test = np.loadtxt(y_path).astype(int) - 1
        _dataset_cache["X_test"] = X_test
        _dataset_cache["y_test"] = y_test
        _dataset_cache["is_demo"] = False
        return X_test, y_test

    if os.path.exists(DEMO_SAMPLES_PATH):
        demo = np.load(DEMO_SAMPLES_PATH)
        X_test = demo["X"].astype(np.float32)
        y_test = demo["y"].astype(int)
        _dataset_cache["X_test"] = X_test
        _dataset_cache["y_test"] = y_test
        _dataset_cache["is_demo"] = True
        return X_test, y_test

    return None, None


def is_demo_dataset():
    """Return True if running on the bundled cloud demo sample set rather than full UCI HAR."""
    if "is_demo" not in _dataset_cache:
        load_test_dataset()
    return bool(_dataset_cache.get("is_demo", False))


def get_test_sample(sample_number):
    """
    Get a specific sample from test dataset (1-based index).
    Returns (features, actual_activity_name, sample_number, total_samples).
    """
    X_test, y_test = load_test_dataset()
    if X_test is None:
        return None, None, 0, 0

    total = len(X_test)
    idx = max(0, min(sample_number - 1, total - 1))
    actual_activity = ACTIVITIES[y_test[idx]]
    return X_test[idx], actual_activity, idx + 1, total


def get_samples_by_activity(activity_name, count=5):
    """Get representative test sample indices for an activity."""
    X_test, y_test = load_test_dataset()
    if X_test is None or activity_name not in ACTIVITIES:
        return []
    cls_idx = ACTIVITIES.index(activity_name)
    matches = np.where(y_test == cls_idx)[0]
    return [int(m + 1) for m in matches[:count]]
