import sys; sys.path.insert(0, "notebooks")
import numpy as np, pandas as pd, matplotlib, joblib, tensorflow as tf
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from image_pipeline import *

man = pd.read_csv("data/processed/image_manifest.csv"); TARGET = "Demo_Bleeding_Risk_Label"
le = joblib.load("models/label_encoder.pkl"); man["y"] = le.transform(man[TARGET])
parts = {s: man[man.Split == s] for s in ("train", "validation", "test")}
dsets = {s: make_dataset(d.Split_Path.values, d.y.values, training=(s == "train")) for s, d in parts.items()}

for s, ds in dsets.items():
    xb, yb = next(iter(ds))
    print(f"{s:10s} images={len(parts[s]):2d} batches={len(ds)} | batch x: {xb.shape} {xb.dtype.name} range [{xb.numpy().min():.2f}, {xb.numpy().max():.2f}] | y: {yb.shape}")
    assert not np.isnan(xb.numpy()).any()

# before / resized / augmented (3 patients, one per class)
aug = make_augmenter(); ids = [parts["train"][parts["train"][TARGET] == c].iloc[0] for c in ("Low", "Moderate", "High")]
fig, ax = plt.subplots(3, 4, figsize=(11, 8))
for i, r in enumerate(ids):
    orig = Image.open(r.Split_Path); x = load_image(r.Split_Path)
    ax[i, 0].imshow(orig, cmap="gray"); ax[i, 0].set_title(f"{r.Patient_ID} original {orig.size}", fontsize=8)
    ax[i, 1].imshow((x.numpy() + 1) / 2); ax[i, 1].set_title("resized 224x224, scaled [-1,1]", fontsize=8)
    for j in (2, 3):
        ax[i, j].imshow((aug(x[None], training=True)[0].numpy() + 1) / 2); ax[i, j].set_title("augmented (random)", fontsize=8)
    for a in ax[i]: a.axis("off")
plt.tight_layout(); plt.savefig("reports/image_preprocessing_samples.png", dpi=110); plt.close()
print("\nSaved reports/image_preprocessing_samples.png")
