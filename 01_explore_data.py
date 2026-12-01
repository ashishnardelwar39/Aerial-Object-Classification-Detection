"""Step 1 - understand the dataset: counts, imbalance, image sizes, sample grid.
Runs with only Pillow/matplotlib (no TensorFlow needed)."""
import os, random, sys
from collections import Counter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

DATA_DIR = os.environ.get("DATA_DIR", "classification_dataset")
OUT = "results"; os.makedirs(OUT, exist_ok=True)
SPLITS, CLASSES = ["train", "valid", "test"], ["bird", "drone"]

def files(split, cls):
    d = os.path.join(DATA_DIR, split, cls)
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

counts = {s: {c: len(files(s, c)) for c in CLASSES} for s in SPLITS}
print("Images per split/class:")
for s in SPLITS:
    tot = sum(counts[s].values())
    print(f"  {s:6s}", counts[s], f"total={tot}")
tr = counts["train"]
print(f"\nTrain imbalance ratio (majority/minority): {max(tr.values())/min(tr.values()):.2f}")

# bar chart
fig, ax = plt.subplots(figsize=(6, 4))
w = 0.35
for i, c in enumerate(CLASSES):
    ax.bar([x + i * w for x in range(3)], [counts[s][c] for s in SPLITS], w, label=c)
ax.set_xticks([x + w / 2 for x in range(3)]); ax.set_xticklabels(SPLITS)
ax.set_title("Class distribution"); ax.legend(); fig.tight_layout()
fig.savefig(f"{OUT}/class_distribution.png", dpi=150); plt.close(fig)

# image-size statistics (sample up to 200 train images)
sizes = Counter()
sample = [f for c in CLASSES for f in files("train", c)]
random.seed(42); random.shuffle(sample)
for f in sample[:200]:
    with Image.open(f) as im:
        sizes[im.size] += 1
print("\nMost common image sizes (w,h):", sizes.most_common(5))

# sample grid
fig, axes = plt.subplots(2, 5, figsize=(14, 6))
for r, c in enumerate(CLASSES):
    picks = random.sample(files("train", c), 5)
    for k, f in enumerate(picks):
        axes[r, k].imshow(Image.open(f).convert("RGB")); axes[r, k].axis("off")
        axes[r, k].set_title(c)
fig.tight_layout(); fig.savefig(f"{OUT}/sample_images.png", dpi=120)
print(f"\nSaved plots to {OUT}/")
