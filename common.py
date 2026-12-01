"""Shared helpers: data loading, augmentation, callbacks, training wrapper."""
import os, json, time
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = os.environ.get("DATA_DIR", "classification_dataset")  # contains train/ valid/ test/
IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42
CLASS_NAMES = ["bird", "drone"]          # bird = 0, drone = 1  -> sigmoid output = P(drone)
MODELS_DIR, RESULTS_DIR = "models", "results"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
AUTOTUNE = tf.data.AUTOTUNE


def load_split(split, shuffle=False):
    """Images are returned as raw 0-255 floats; each model rescales/normalises itself."""
    return keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, split), labels="inferred", label_mode="binary",
        class_names=CLASS_NAMES, image_size=IMG_SIZE, batch_size=BATCH,
        shuffle=shuffle, seed=SEED)


def get_datasets():
    train, val, test = load_split("train", True), load_split("valid"), load_split("test")
    return (train.prefetch(AUTOTUNE), val.prefetch(AUTOTUNE), test.prefetch(AUTOTUNE))


def augmentation():
    """Step 3 - rotation, flip, zoom, brightness, crop-like translation. Active only in training."""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
        layers.RandomContrast(0.1),
    ], name="augmentation")


def class_weights():
    """Step 1 follow-up - compensate the mild bird/drone imbalance (1414 vs 1248)."""
    counts = [len(os.listdir(os.path.join(DATA_DIR, "train", c))) for c in CLASS_NAMES]
    total = sum(counts)
    return {i: total / (2 * n) for i, n in enumerate(counts)}


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.Precision(name="precision"),
                           keras.metrics.Recall(name="recall")])


def get_callbacks(name, patience=5):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(os.path.join(MODELS_DIR, f"{name}.keras"),
                                        monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]


def save_history(name, history, seconds):
    hist = {k: [float(v) for v in vals] for k, vals in history.items()}
    with open(os.path.join(RESULTS_DIR, f"{name}_history.json"), "w") as f:
        json.dump({"history": hist, "train_seconds": seconds}, f)
