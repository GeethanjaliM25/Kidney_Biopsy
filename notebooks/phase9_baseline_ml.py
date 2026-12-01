import json, warnings, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix)
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

PROC, MODELS, REP = Path("data/processed"), Path("models"), Path("reports")
SEED, TARGET = 42, "Demo_Bleeding_Risk_Label"
d = np.load(PROC / "tabular_arrays.npz", allow_pickle=True)
Xtr, Xte, ytr, yte = d["Xtr"], d["Xte"], d["ytr"], d["yte"]
le = joblib.load(MODELS / "label_encoder.pkl")            # High=0, Low=1, Moderate=2
ORDER = ["Low", "Moderate", "High"]; IDX = [int(le.transform([c])[0]) for c in ORDER]   # report in clinical order

models = {
 "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
 "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
 "Decision Tree": DecisionTreeClassifier(random_state=SEED),
 "SVM (RBF)": SVC(probability=True, random_state=SEED),
 "KNN": KNeighborsClassifier(n_neighbors=5),
 "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
 "XGBoost": XGBClassifier(n_estimators=200, eval_metric="mlogloss", random_state=SEED, verbosity=0),
 "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=SEED),
}

# --- stability check: repeated stratified CV on TRAIN only, preprocessing re-fitted inside each fold (no leakage)
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False)
split = pd.read_csv(PROC / "patient_split.csv")
tr_ids = list(d["id_tr"]); Xraw_tr = raw.set_index("Patient_ID").loc[tr_ids].drop(columns=TARGET)
pre = joblib.load(MODELS / "preprocessor.pkl")
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=SEED)     # 4 folds: 16 patients/class in train

rows, cms, perclass = [], {}, []
for name, m in models.items():
    m.fit(Xtr, ytr); p = m.predict(Xte)
    pm, rm, f1m, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
    pw, rw, f1w, _ = precision_recall_fscore_support(yte, p, average="weighted", zero_division=0)
    pr, rc, f1c, _ = precision_recall_fscore_support(yte, p, labels=IDX, zero_division=0)
    cm = confusion_matrix(yte, p, labels=IDX); cms[name] = cm
    cvs = cross_val_score(Pipeline([("pre", clone(pre)), ("m", clone(m))]), Xraw_tr, ytr, cv=cv, scoring="f1_macro")
    rows.append(dict(Model=name, Accuracy=accuracy_score(yte, p), Precision_macro=pm, Recall_macro=rm, Macro_F1=f1m,
                     Weighted_F1=f1w, High_Recall=rc[2], CV_MacroF1_mean=cvs.mean(), CV_MacroF1_std=cvs.std()))
    for i, c in enumerate(ORDER): perclass.append(dict(Model=name, Class=c, Precision=pr[i], Recall=rc[i], F1=f1c[i]))
    print(f"{name:20s} acc={accuracy_score(yte,p):.3f} macroF1={f1m:.3f} highRecall={rc[2]:.2f} | CV macroF1={cvs.mean():.3f}±{cvs.std():.3f}")

res = pd.DataFrame(rows).round(3); pc = pd.DataFrame(perclass).round(3)
pd.set_option("display.width", 250)
print("\n=== COMPARISON (12-patient test set) ===\n", res.to_string(index=False))
print("\n=== PER-CLASS METRICS ===\n", pc.pivot(index="Model", columns="Class", values=["Precision", "Recall", "F1"]).round(2).to_string())
res.to_csv(REP / "baseline_model_comparison.csv", index=False); pc.to_csv(REP / "baseline_per_class_metrics.csv", index=False)

print("\n=== CONFUSION MATRICES (rows=true, cols=pred; order Low, Moderate, High) ===")
for n, cm in cms.items(): print(n, cm.tolist())

# charts
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); x = np.arange(len(res)); w = .38
ax[0].bar(x - w/2, res.Accuracy, w, label="Accuracy"); ax[0].bar(x + w/2, res.Macro_F1, w, label="Macro F1")
ax[0].set_xticks(x); ax[0].set_xticklabels(res.Model, rotation=40, ha="right"); ax[0].set_ylim(0, 1.05); ax[0].legend(); ax[0].set_title("Test set (n=12)")
ax[1].barh(res.Model, res.CV_MacroF1_mean, xerr=res.CV_MacroF1_std, color="#5c6bc0"); ax[1].set_xlim(0, 1.05); ax[1].set_title("Train CV Macro F1 (4-fold x5, mean ± sd)")
plt.tight_layout(); plt.savefig(REP / "baseline_comparison.png", dpi=150); plt.close()
fig, axs = plt.subplots(2, 4, figsize=(14, 6.5))
for a, (n, cm) in zip(axs.ravel(), cms.items()):
    a.imshow(cm, cmap="Blues", vmin=0, vmax=4); a.set_title(n, fontsize=9)
    a.set_xticks(range(3)); a.set_yticks(range(3)); a.set_xticklabels(ORDER, fontsize=7); a.set_yticklabels(ORDER, fontsize=7)
    for i in range(3):
        for j in range(3): a.text(j, i, cm[i, j], ha="center", va="center")
plt.tight_layout(); plt.savefig(REP / "baseline_confusion_matrices.png", dpi=150); plt.close()
print("\nSaved: baseline_model_comparison.csv, baseline_per_class_metrics.csv, baseline_comparison.png, baseline_confusion_matrices.png")
