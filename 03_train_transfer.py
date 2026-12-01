"""Step 4b/5 - Transfer learning (ResNet50 / MobileNetV2 / EfficientNetB0).
Usage: python 03_train_transfer.py mobilenet|resnet50|efficientnet
Phase 1: frozen backbone, train the new head.  Phase 2: unfreeze top layers, fine-tune at tiny LR."""
import sys, time
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import ResNet50, MobileNetV2, EfficientNetB0
from tensorflow.keras.applications import resnet50, mobilenet_v2, efficientnet
from common import *

BACKBONES = {
    "resnet50":     (ResNet50,       resnet50.preprocess_input),
    "mobilenet":    (MobileNetV2,    mobilenet_v2.preprocess_input),
    "efficientnet": (EfficientNetB0, efficientnet.preprocess_input),   # no-op: model rescales itself
}


def build(name):
    ctor, preprocess = BACKBONES[name]
    base = ctor(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,))
    base.trainable = False
    inp = keras.Input(IMG_SIZE + (3,))
    x = augmentation()(inp)
    x = layers.Lambda(preprocess, name="preprocess")(x)        # each backbone's own normalisation
    x = base(x, training=False)                                # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name=name), base


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "mobilenet"
    train, val, _ = get_datasets()
    model, base = build(name)
    t0 = time.time()

    compile_model(model, 1e-3)                                  # phase 1
    h1 = model.fit(train, validation_data=val, epochs=10, class_weight=class_weights(),
                   callbacks=get_callbacks(f"tl_{name}", patience=3))

    base.trainable = True                                       # phase 2: fine-tune top layers
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 1e-5)
    h2 = model.fit(train, validation_data=val, epochs=15, class_weight=class_weights(),
                   callbacks=get_callbacks(f"tl_{name}", patience=4))

    merged = {k: h1.history[k] + h2.history[k] for k in h1.history}
    save_history(f"tl_{name}", merged, time.time() - t0)
