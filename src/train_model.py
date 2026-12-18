"""
Human Activity Recognition - Model Training Script
Trains the 4-layer MLP neural network on the UCI HAR dataset and saves
both the Keras model (models/har_model.keras) and pure-NumPy weights
(models/har_weights.npz).

Note: Requires TensorFlow (optional, only needed for retraining).
"""

import os
import numpy as np


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "UCI_HAR", "train")
TEST_DIR = os.path.join(BASE_DIR, "dataset", "UCI_HAR", "test")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_split(folder, split_name):
    """Load feature matrix X and 0-indexed label vector y for a dataset split."""
    x_path = os.path.join(folder, f"X_{split_name}.txt")
    y_path = os.path.join(folder, f"y_{split_name}.txt")
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        raise FileNotFoundError(f"Missing UCI HAR {split_name} files in {folder}")
    X = np.loadtxt(x_path, dtype=np.float32)
    y = np.loadtxt(y_path).astype(int) - 1
    return X, y


def build_model(input_dim):
    """Build the 256 -> 128 -> 64 -> 6 MLP classifier."""
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout

    model = Sequential([
        Dense(256, activation="relu", input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(6, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train():
    """Train on UCI HAR, evaluate test accuracy, and export Keras + NumPy weights."""
    X_train, y_train = load_split(TRAIN_DIR, "train")
    X_test, y_test = load_split(TEST_DIR, "test")

    print("X_train:", X_train.shape, "X_test:", X_test.shape)

    model = build_model(X_train.shape[1])
    model.summary()

    model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=64,
        validation_split=0.2,
        verbose=1,
    )

    _, accuracy = model.evaluate(X_test, y_test, verbose=1)
    print(f"\nTEST ACCURACY: {accuracy * 100:.2f}%")

    os.makedirs(MODEL_DIR, exist_ok=True)
    keras_path = os.path.join(MODEL_DIR, "har_model.keras")
    model.save(keras_path)
    print("Saved Keras model:", keras_path)

    # Export pure NumPy weights for fast, TensorFlow-free runtime inference
    dense_layers = [layer for layer in model.layers if hasattr(layer, "kernel")]
    weights_dict = {}
    for idx, layer in enumerate(dense_layers, start=1):
        w, b = layer.get_weights()
        weights_dict[f"w{idx}"] = w
        weights_dict[f"b{idx}"] = b

    npz_path = os.path.join(MODEL_DIR, "har_weights.npz")
    np.savez(npz_path, **weights_dict)
    print("Saved NumPy weights:", npz_path)


if __name__ == "__main__":
    train()
