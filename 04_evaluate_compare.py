"""Steps 6-7 - evaluate every saved model on the TEST set, plot curves, compare, pick the best."""
import glob, json, os, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, accuracy_score,
                             precision_score, recall_score, f1_score)
from tensorflow import keras
from common import *

_, val, test = get_datasets()
y_true = np.concatenate([y.numpy().ravel() for _, y in test]).astype(int)
rows = []

for path in sorted(glob.glob(f"{MODELS_DIR}/*.keras")):
    name = os.path.basename(path)[:-6]
    if name == "best_model":
        continue
    model = keras.models.load_model(path)
    y_prob = model.predict(test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    print(f"\n===== {name} =====")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(name); plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/{name}_confusion.png", dpi=150); plt.close()

    hist_file = f"{RESULTS_DIR}/{name}_history.json"
    secs, gap = np.nan, np.nan
    if os.path.exists(hist_file):
        d = json.load(open(hist_file)); h = d["history"]; secs = d["train_seconds"]
        gap = h["accuracy"][-1] - h["val_accuracy"][-1]          # generalisation gap
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for a, m in zip(ax, ["accuracy", "loss"]):
            a.plot(h[m], label="train"); a.plot(h["val_" + m], label="val"); a.set_title(f"{name} {m}"); a.legend()
        fig.tight_layout(); fig.savefig(f"{RESULTS_DIR}/{name}_curves.png", dpi=150); plt.close(fig)

    rows.append(dict(model=name, accuracy=accuracy_score(y_true, y_pred),
                     precision=precision_score(y_true, y_pred), recall=recall_score(y_true, y_pred),
                     f1=f1_score(y_true, y_pred), train_minutes=secs / 60, train_val_acc_gap=gap))

df = pd.DataFrame(rows).sort_values(["f1", "accuracy"], ascending=False).round(4)
df.to_csv(f"{RESULTS_DIR}/model_comparison.csv", index=False)
print("\n", df.to_string(index=False))
best = df.iloc[0]["model"]
shutil.copy(f"{MODELS_DIR}/{best}.keras", f"{MODELS_DIR}/best_model.keras")
print(f"\nBest model: {best}  ->  models/best_model.keras (used by the Streamlit app)")
