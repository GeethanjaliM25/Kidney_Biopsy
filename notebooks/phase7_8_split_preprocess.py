import json, joblib, numpy as np, pandas as pd, sklearn
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

PROC, MODELS = Path("data/processed"), Path("models"); MODELS.mkdir(exist_ok=True)
SEED, TARGET = 42, "Demo_Bleeding_Risk_Label"
df = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False)
roles = pd.read_csv(PROC / "column_roles.csv")

# ---------- feature groups by modality (needed later for the 3-system comparison) ----------
mod = dict(zip(roles.Column, roles.Modality))
feat = [c for c in df.columns if c not in ("Patient_ID", TARGET)]
mod.update({"MAP_mmHg": "Clinical", "Pulse_Pressure_mmHg": "Clinical", "eGFR_Category": "Laboratory"})
groups = {m: [c for c in feat if mod[c] == m] for m in ("Clinical", "Laboratory", "Ultrasound structured")}
assert sum(len(v) for v in groups.values()) == len(feat) == 25
json.dump(groups, open(MODELS / "feature_groups.json", "w"), indent=2)

# ---------- PHASE 7: PATIENT-LEVEL SPLIT (before any fitting) ----------
assert df.Patient_ID.is_unique          # 1 row == 1 patient, and exactly 1 image per patient (Phase 1)
le = LabelEncoder().fit(["Low", "Moderate", "High"])           # fixed order: High=0, Low=1, Moderate=2 (alphabetical)
train_ids, test_ids = train_test_split(df.Patient_ID, test_size=0.20, random_state=SEED, stratify=df[TARGET])
train = df[df.Patient_ID.isin(train_ids)].reset_index(drop=True)
test = df[df.Patient_ID.isin(test_ids)].reset_index(drop=True)
assert set(train.Patient_ID).isdisjoint(test.Patient_ID) and len(train) + len(test) == 60

order = ["Low", "Moderate", "High"]
print("Train patients:", len(train), "| Test patients:", len(test))
print(pd.DataFrame({"Train": train[TARGET].value_counts().reindex(order),
                    "Test": test[TARGET].value_counts().reindex(order)}))
print("Overlap of patient IDs between splits:", len(set(train.Patient_ID) & set(test.Patient_ID)))
split = pd.concat([train.assign(Split="train"), test.assign(Split="test")])[["Patient_ID", TARGET, "Split"]]
split.to_csv(PROC / "patient_split.csv", index=False)       # reused for images and every later model

X_train, y_train = train[feat], le.transform(train[TARGET])
X_test,  y_test  = test[feat],  le.transform(test[TARGET])

# ---------- PHASE 8: PREPROCESSING PIPELINE ----------
def build_preprocessor(X):
    num = X.select_dtypes("number").columns.tolist(); cat = [c for c in X.columns if c not in num]
    try: ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError: ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)]), cat),
    ]), num, cat

pre, num_cols, cat_cols = build_preprocessor(X_train)
Xtr = pre.fit_transform(X_train)        # fit on TRAIN only
Xte = pre.transform(X_test)             # transform only
names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]

print("\nOriginal feature count :", X_train.shape[1], f"({len(num_cols)} numeric + {len(cat_cols)} categorical)")
print("Processed feature count:", Xtr.shape[1])
print("Processed feature names:", names)
print("Train shape:", Xtr.shape, "| Test shape:", Xte.shape)

# ---------- verification ----------
for n, A in (("train", Xtr), ("test", Xte)):
    assert A.dtype.kind == "f", "non-float output"
    assert not np.isnan(A).any() and not np.isinf(A).any(), f"NaN/inf in {n}"
print("\nNaN: none | inf: none | all-numeric: yes")
sc = pre.named_transformers_["num"].named_steps["scaler"]; ni = len(num_cols)
print("Train numeric mean ~0:", np.allclose(Xtr[:, :ni].mean(0), 0, atol=1e-8), "| std ~1:", np.allclose(Xtr[:, :ni].std(0), 1, atol=1e-8))
print("Test numeric mean (not exactly 0, as expected - scaler never saw it):", np.round(Xte[:, :ni].mean(0)[:3], 2), "...")
assert np.allclose(sc.mean_, X_train[num_cols].mean().values)       # scaler stats come from train only
unseen = pre.transform(X_test.assign(Sex="Other"))                    # unseen category -> all-zero one-hot, no crash
print("Unseen category handled without error:", unseen.shape == Xte.shape)

joblib.dump(pre, MODELS / "preprocessor.pkl"); joblib.dump(names, MODELS / "processed_feature_names.pkl")
joblib.dump(le, MODELS / "label_encoder.pkl")
np.savez(PROC / "tabular_arrays.npz", Xtr=Xtr, Xte=Xte, ytr=y_train, yte=y_test,
         id_tr=train.Patient_ID.values, id_te=test.Patient_ID.values)
print("\nLabel encoding:", dict(zip(le.classes_, le.transform(le.classes_))))
print("Saved: preprocessor.pkl, processed_feature_names.pkl, label_encoder.pkl, feature_groups.json, patient_split.csv, tabular_arrays.npz")
print("sklearn", sklearn.__version__)
