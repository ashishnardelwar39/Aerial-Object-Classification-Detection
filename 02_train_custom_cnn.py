"""Step 4a/5 - Custom CNN: Conv + BatchNorm + Pooling + Dropout + Dense sigmoid output."""
import time
from tensorflow import keras
from tensorflow.keras import layers
from common import *


def build_custom_cnn():
    inp = keras.Input(IMG_SIZE + (3,))
    x = augmentation()(inp)
    x = layers.Rescaling(1.0 / 255)(x)                      # Step 2: pixels -> [0, 1]
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="custom_cnn")


if __name__ == "__main__":
    train, val, _ = get_datasets()
    model = build_custom_cnn(); model.summary()
    compile_model(model, 1e-3)
    t0 = time.time()
    h = model.fit(train, validation_data=val, epochs=40, class_weight=class_weights(),
                  callbacks=get_callbacks("custom_cnn", patience=6))
    save_history("custom_cnn", h.history, time.time() - t0)
