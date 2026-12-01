import json, warnings, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
PROC, MODELS, REP = Path("data/processed"), Path("models"), Path("reports"); SEED, TARGET = 42, "Demo_Bleeding_Risk_Label"
ORDER = ["Low", "Moderate", "High"]
le = joblib.load(MODELS / "label_encoder.pkl"); IDX = [int(le.transform([c])[0]) for c in ORDER]
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
sp = pd.read_csv(PROC / "patient_split.csv"); G = json.load(open(MODELS / "feature_groups.json"))
tr_ids, te_ids = sp[sp.Split == "train"].Patient_ID.tolist(), sp[sp.Split == "test"].Patient_ID.tolist()
y = pd.Series(le.transform(raw[TARGET]), index=raw.index)
emb = pd.read_csv(PROC / "image_embeddings.csv").set_index("Patient_ID"); emb = emb[[c for c in emb.columns if c.startswith("img_emb_")]]
oof = pd.read_csv(PROC / "image_oof_probs.csv").set_index("Patient_ID"); oof = oof[[c for c in oof.columns if c.startswith("ImgP_")]]
CL, US = G["Clinical"] + G["Laboratory"], G["Ultrasound structured"]

def col_tf(X):
    num = X.select_dtypes("number").columns.tolist(); cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                              ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                                ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])

# ================= PHASE 16: structured ultrasound feature vector =================
us_pre = col_tf(raw.loc[tr_ids, US]); Utr = us_pre.fit_transform(raw.loc[tr_ids, US]); Ute = us_pre.transform(raw.loc[te_ids, US])
us_names = [n.split("__", 1)[1] for n in us_pre.get_feature_names_out()]
print("PHASE 16 structured US: raw", US, "->", Utr.shape[1], "dims:", us_names)
assert not np.isnan(Utr).any() and not np.isnan(Ute).any()
joblib.dump(us_pre, MODELS / "structured_us_preprocessor.pkl")

# ================= PHASE 17: feature-level fusion =================
def blocks(fit_ids, ids, img):
    """Fit all preprocessors on fit_ids only, transform ids. Returns fused matrix + names."""
    a = col_tf(raw.loc[fit_ids, CL]).fit(raw.loc[fit_ids, CL]); b = col_tf(raw.loc[fit_ids, US]).fit(raw.loc[fit_ids, US])
    c = StandardScaler().fit(img.loc[fit_ids])
    X = np.hstack([a.transform(raw.loc[ids, CL]), b.transform(raw.loc[ids, US]), c.transform(img.loc[ids])])
    names = [f"clin_lab__{n.split('__',1)[1]}" for n in a.get_feature_names_out()] + [f"us__{n}" for n in
             [m.split('__', 1)[1] for m in b.get_feature_names_out()]] + [f"img__{n}" for n in img.columns]
    return X, names, (a, b, c)

models = {"Logistic Regression": lambda: LogisticRegression(C=0.1, max_iter=3000, random_state=SEED),
          "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED),
          "XGBoost": lambda: XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                           eval_metric="mlogloss", random_state=SEED, verbosity=0),
          "MLP": lambda: MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=3000, random_state=SEED)}
variants = {"A: CNN embedding (64-d, final CNN)": emb, "B: OOF CNN probabilities (3-d)": oof}
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=SEED); dev = np.array(tr_ids)

def metrics(yt, p):
    _, _, f1m, _ = precision_recall_fscore_support(yt, p, average="macro", zero_division=0)
    pm, rm, _, _ = precision_recall_fscore_support(yt, p, average="macro", zero_division=0)
    _, rc, _, _ = precision_recall_fscore_support(yt, p, labels=IDX, zero_division=0)
    return dict(Accuracy=accuracy_score(yt, p), Precision=pm, Recall=rm, MacroF1=f1m, WeightedF1=f1_score(yt, p, average="weighted"), HighRecall=rc[2])

rows, cms, fitted = [], {}, {}
for vname, img in variants.items():
    Xtr, names, tf_ = blocks(tr_ids, tr_ids, img); Xte, _, _ = blocks(tr_ids, te_ids, img)
    assert not np.isnan(Xtr).any() and not np.isnan(Xte).any() and not np.isinf(Xtr).any()
    print(f"\n{vname}: fused vector = {Xtr.shape[1]} dims (clin+lab {len([n for n in names if n.startswith('clin_lab')])}, "
          f"US {len([n for n in names if n.startswith('us__')])}, image {len([n for n in names if n.startswith('img__')])})")
    for mname, mk in models.items():
        m = mk().fit(Xtr, y[tr_ids].values); p = m.predict(Xte); yt = y[te_ids].values
        cvf = []
        for a, b in cv.split(dev, y[dev].values):
            Xa, _, _ = blocks(list(dev[a]), list(dev[a]), img); Xb, _, _ = blocks(list(dev[a]), list(dev[b]), img)
            cvf.append(f1_score(y[dev[b]].values, mk().fit(Xa, y[dev[a]].values).predict(Xb), average="macro"))
        r = dict(Variant=vname[:1], Model=mname, **metrics(yt, p), CV_MacroF1=np.mean(cvf), CV_sd=np.std(cvf)); rows.append(r)
        cms[(vname[:1], mname)] = confusion_matrix(yt, p, labels=IDX).tolist(); fitted[(vname[:1], mname)] = (m, names, tf_)
        print(f"  {mname:20s} acc={r['Accuracy']:.3f} macroF1={r['MacroF1']:.3f} weightedF1={r['WeightedF1']:.3f} highRecall={r['HighRecall']:.2f} | CV macroF1={r['CV_MacroF1']:.3f}+-{r['CV_sd']:.3f}")
res = pd.DataFrame(rows); pd.set_option("display.width", 250)
print("\n=== FUSION RESULTS (test n=12; CV on the 48 development patients) ===\n", res.round(3).to_string(index=False))
print("\nConfusion matrices (rows=true, cols=pred; Low, Moderate, High):"); [print(" ", k, v) for k, v in cms.items()]
res.round(4).to_csv(REP / "fusion_results.csv", index=False)

# ---- save the deployable fusion model: variant A (final-CNN embedding is what the app can compute for one new image) ----
resA = res[res.Variant == "A"]; rank = {"Logistic Regression": 1, "Random Forest": 2, "XGBoost": 3, "MLP": 4}
elig = resA[(resA.CV_MacroF1 >= resA.CV_MacroF1.max() - 0.01) & (resA.HighRecall >= resA.HighRecall.max() - 0.01)]
pick = elig.assign(r=elig.Model.map(rank)).sort_values(["r"]).iloc[0].Model
m, names, (a, b, c) = fitted[("A", pick)]
joblib.dump(m, MODELS / "fusion_model.pkl"); joblib.dump(names, MODELS / "fusion_feature_names.pkl")
joblib.dump(a, MODELS / "clinlab_preprocessor.pkl"); joblib.dump(c, MODELS / "image_embedding_scaler.pkl")
joblib.dump({k: v[0] for k, v in fitted.items()}, MODELS / "fusion_candidates.pkl")
print("\nSaved deployable fusion model (variant A):", pick, "| fusion dims:", len(names))
