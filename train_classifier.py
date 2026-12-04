
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Dataset paths
TRAIN_DIR = BASE_DIR / "Classification Dataset" / "train-20261128T134239Z-1-001" / "train"

VALID_DIR = BASE_DIR / "Classification Dataset" / "valid-20261128T134206Z-1-001" / "valid"

TEST_DIR = BASE_DIR / "Classification Dataset" / "test-20261128T134351Z-1-001" / "test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load datasets
train_data = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"],
    label_mode="binary"
)

valid_data = keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"],
    label_mode="binary",
    shuffle=False
)

test_data = keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["bird", "drone"],
    label_mode="binary",
    shuffle=False
)

print("Class mapping:", train_data.class_names)

# Normalize images
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.map(
    lambda x, y: (x / 255.0, y)
).prefetch(AUTOTUNE)

valid_data = valid_data.map(
    lambda x, y: (x / 255.0, y)
).prefetch(AUTOTUNE)

test_data = test_data.map(
    lambda x, y: (x / 255.0, y)
).prefetch(AUTOTUNE)

# Create CNN model
model = keras.Sequential([
    keras.Input(shape=(224, 224, 3)),

    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(1, activation="sigmoid")
])

# Compile
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train
history = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=10
)

# Evaluate
test_loss, test_accuracy = model.evaluate(test_data)

print("Test Accuracy:", test_accuracy)

# Save trained model
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

model.save(MODEL_DIR / "drone_classifier.keras")

print("Model successfully saved!")
