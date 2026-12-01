import shutil, hashlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW_IMG, PROC, REP, SEED = Path("data/raw/ultrasound_demo_images"), Path("data/processed"), Path("reports"), 42
TARGET, ORDER = "Demo_Bleeding_Risk_Label", ["Low", "Moderate", "High"]
sp = pd.read_csv(PROC / "patient_split.csv")                       # same 80/20 patient split as the tabular models

# ---- image manifest: Patient_ID -> Image_Path -> Target (filename pattern P###_ultrasound_demo.png) ----
sp["Image_Path"] = sp.Patient_ID.map(lambda p: str(RAW_IMG / f"{p}_ultrasound_demo.png"))
assert sp.Image_Path.map(lambda p: Path(p).exists()).all(), "missing image"           # nothing fabricated: every link is by exact ID
info = []
for p in sp.Image_Path:
    with Image.open(p) as im: im.load(); a = np.asarray(im.convert("L"), dtype=float); w, h = im.size; fmt = im.format
    info.append(dict(W=w, H=h, Fmt=fmt, Mean=a.mean(), Std=a.std(), MD5=hashlib.md5(Path(p).read_bytes()).hexdigest()))
sp = pd.concat([sp.reset_index(drop=True), pd.DataFrame(info)], axis=1)
print("Patients:", sp.Patient_ID.nunique(), "| images:", len(sp), "| images/patient:", sp.groupby("Patient_ID").size().unique().tolist())
print("Missing:", 0, "| unreadable:", 0, "| duplicate content:", int(sp.MD5.duplicated().sum()), "| sizes:", sp.groupby(["W", "H"]).size().to_dict(), "| formats:", sp.Fmt.unique().tolist())

# ---- carve a validation set out of TRAIN PATIENTS ONLY (test untouched), stratified, patient-level ----
trn = sp[sp.Split == "train"]
tr_ids, va_ids = train_test_split(trn.Patient_ID, test_size=9, random_state=SEED, stratify=trn[TARGET])
sp.loc[sp.Patient_ID.isin(va_ids), "Split"] = "validation"
S = {s: set(sp[sp.Split == s].Patient_ID) for s in ("train", "validation", "test")}
assert S["train"].isdisjoint(S["validation"]) and S["train"].isdisjoint(S["test"]) and S["validation"].isdisjoint(S["test"])
assert sum(map(len, S.values())) == 60
print("\nImage-model split (patients = images):", {k: len(v) for k, v in S.items()})
print(pd.crosstab(sp.Split, sp[TARGET])[ORDER].loc[["train", "validation", "test"]])
assert set(sp[sp.Split == "test"].Patient_ID) == set(pd.read_csv(PROC / "patient_split.csv").query("Split=='test'").Patient_ID)
print("Test patients identical to tabular test set: True")

# ---- copy (never move) images into images/<split>/<class>/ ; raw files preserved ----
root = Path("images")
for s in ("train", "validation", "test"):
    for c in ORDER: (root / s / c).mkdir(parents=True, exist_ok=True)
sp["Split_Path"] = [str(root / r.Split / r[TARGET] / Path(r.Image_Path).name) for _, r in sp.iterrows()]
for _, r in sp.iterrows(): shutil.copy2(r.Image_Path, r.Split_Path)
print("Copied:", {s: len(list((root / s).rglob('*.png'))) for s in ("train", "validation", "test")})
sp[["Patient_ID", "Image_Path", "Split_Path", TARGET, "Split"]].to_csv(PROC / "image_manifest.csv", index=False)

# ---- do the schematic images visibly encode the label? (exploratory only, not used for selection) ----
print("\nPer-class pixel stats (mean intensity / std):")
print(sp.groupby(TARGET)[["Mean", "Std"]].agg(["mean", "std"]).reindex(ORDER).round(1).to_string())
X = np.stack([np.asarray(Image.open(p).convert("L").resize((32, 32)), dtype=float).ravel() for p in sp.Image_Path])
y = sp[TARGET].values
cvs = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)), X, y,
                      cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED), scoring="f1_macro")
print(f"Raw 32x32 pixels + Logistic Regression, all 60 patients, 5x5 CV macro F1: {cvs.mean():.3f} +- {cvs.std():.3f}  (chance = 0.333)")

fig, ax = plt.subplots(3, 4, figsize=(11, 8))
for i, c in enumerate(ORDER):
    for j, (_, r) in enumerate(sp[sp[TARGET] == c].head(4).iterrows()):
        ax[i, j].imshow(Image.open(r.Image_Path), cmap="gray"); ax[i, j].axis("off"); ax[i, j].set_title(f"{r.Patient_ID} ({c})", fontsize=8)
plt.tight_layout(); plt.savefig(REP / "sample_images_by_class.png", dpi=110); plt.close()
print("\nSaved: image_manifest.csv, images/{train,validation,test}/<class>/, reports/sample_images_by_class.png")
