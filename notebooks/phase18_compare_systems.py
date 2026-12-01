import json, warnings, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score, log_loss, confusion_matrix
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
PROC, MODELS, REP = Path("data/processed"), Path("models"), Path("reports"); SEED, TARGET = 42, "Demo_Bleeding_Risk_Label"
le = joblib.load(MODELS / "label_encoder.pkl"); HIGH = int(le.transform(["High"])[0]); IDX = [int(le.transform([c])[0]) for c in ["Low", "Moderate", "High"]]
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
sp = pd.read_csv(PROC / "patient_split.csv"); G = json.load(open(MODELS / "feature_groups.json"))
tr, te = sp[sp.Split == "train"].Patient_ID.tolist(), sp[sp.Split == "test"].Patient_ID.tolist()
y = pd.Series(le.transform(raw[TARGET]), index=raw.index)
emb = pd.read_csv(PROC / "image_embeddings.csv").set_index("Patient_ID"); emb = emb[[c for c in emb.columns if c.startswith("img_emb_")]]
oof = pd.read_csv(PROC / "image_oof_probs.csv").set_index("Patient_ID"); oof = oof[[c for c in oof.columns if c.startswith("ImgP_")]]
CL, US = G["Clinical"] + G["Laboratory"], G["Ultrasound structured"]

def col_tf(X):
    num = X.select_dtypes("number").columns.tolist(); cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                              ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
def feats(fit, ids, cols, img=None):
    parts = [col_tf(raw.loc[fit, cols]).fit(raw.loc[fit, cols]).transform(raw.loc[ids, cols])]
    if img is not None: parts.append(StandardScaler().fit(img.loc[fit]).transform(img.loc[ids]))
    return np.hstack(parts)

systems = {"1. Clinical + Lab":                                   (CL, None),
           "2. Clinical + Lab + Structured US":                    (CL + US, None),
           "3a. Full fusion (CNN embedding, deployed)":            (CL + US, emb),
           "3b. Full fusion (out-of-fold CNN probs)":              (CL + US, oof)}
models = {"Logistic Regression": lambda: LogisticRegression(C=0.1, max_iter=3000, random_state=SEED),
          "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED),
          "XGBoost": lambda: XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss", random_state=SEED, verbosity=0)}
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=SEED); dev = np.array(tr); folds = list(cv.split(dev, y[dev].values))
rows, foldll = [], {}
for sname, (cols, img) in systems.items():
    Xtr, Xte = feats(tr, tr, cols, img), feats(tr, te, cols, img)
    for mname, mk in models.items():
        m = mk().fit(Xtr, y[tr].values); P = m.predict_proba(Xte); p = P.argmax(1); yt = y[te].values
        f1s, lls = [], []
        for a, b in folds:
            fa = list(dev[a]); fb = list(dev[b]); mm = mk().fit(feats(fa, fa, cols, img), y[fa].values)
            Pb = mm.predict_proba(feats(fa, fb, cols, img)); f1s.append(f1_score(y[fb].values, Pb.argmax(1), average="macro"))
            lls.append(log_loss(y[fb].values, Pb, labels=[0, 1, 2]))
        foldll[(sname, mname)] = np.array(lls)
        rows.append(dict(System=sname, Model=mname, Features=Xtr.shape[1], Accuracy=accuracy_score(yt, p), MacroF1=f1_score(yt, p, average="macro"),
                         HighRecall=recall_score(yt, p, labels=[HIGH], average=None)[0], TestLogLoss=log_loss(yt, P, labels=[0, 1, 2]),
                         CV_MacroF1=np.mean(f1s), CV_LogLoss=np.mean(lls), CM=confusion_matrix(yt, p, labels=IDX).tolist()))
res = pd.DataFrame(rows); pd.set_option("display.width", 250)
lr = res[res.Model == "Logistic Regression"].drop(columns=["Model", "CM"])
print("=== PRIMARY: Logistic Regression (selected model family), same split, same classifier ===\n", lr.round(3).to_string(index=False))
print("\n=== ROBUSTNESS: Random Forest / XGBoost ===\n", res[res.Model != "Logistic Regression"][["System", "Model", "Accuracy", "MacroF1", "HighRecall", "CV_MacroF1", "CV_LogLoss"]].round(3).to_string(index=False))
print("\nTest confusion matrices (Low, Moderate, High):", {f"{r.System[:2]}|{r.Model[:3]}": r.CM for r in res.itertuples() if r.Model == "Logistic Regression"})

# paired fold-by-fold differences in CV log loss (same 20 folds): is there any measurable gain from adding ultrasound/image?
def paired(a, b, m):
    d = foldll[(b, m)] - foldll[(a, m)]; return d.mean(), d.std() / np.sqrt(len(d)), (d < 0).mean()
print("\n=== PAIRED CV log-loss change (negative = adds value), Logistic Regression, 20 folds; mean, SE, share of folds improved ===")
names = list(systems)
for a, b in [(names[0], names[1]), (names[1], names[3]), (names[0], names[3])]:
    mu, se, fr = paired(a, b, "Logistic Regression"); print(f"  {a[:2]} -> {b[:2]}: {mu:+.4f}  (SE {se:.4f}; improved in {fr:.0%} of folds)")
res.drop(columns="CM").round(4).to_csv(REP / "system_comparison.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4)); l = lr.reset_index(drop=True); lab = [s[:2] for s in l.System]
ax[0].bar(lab, l.MacroF1, color="#5c6bc0"); ax[0].set_ylim(0, 1.05); ax[0].set_title("Test macro F1 (n=12)")
ax[1].bar(lab, l.CV_LogLoss, color="#ef6c00"); ax[1].set_title("CV log loss (lower = better probabilities)")
plt.tight_layout(); plt.savefig(REP / "system_comparison.png", dpi=130); plt.close(); print("\nSaved system_comparison.csv/png")
