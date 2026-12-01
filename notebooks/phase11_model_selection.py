import warnings, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, recall_score, f1_score, accuracy_score, log_loss
warnings.filterwarnings("ignore")

PROC, MODELS, REP = Path("data/processed"), Path("models"), Path("reports")
SEED, TARGET = 42, "Demo_Bleeding_Risk_Label"
le = joblib.load(MODELS / "label_encoder.pkl"); HIGH = int(le.transform(["High"])[0])
pre = joblib.load(MODELS / "preprocessor.pkl"); cands = joblib.load(MODELS / "tuned_candidates.pkl")
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
sp = pd.read_csv(PROC / "patient_split.csv"); tr, te = sp[sp.Split == "train"].Patient_ID, sp[sp.Split == "test"].Patient_ID
Xtr, Xte = raw.loc[tr].drop(columns=TARGET), raw.loc[te].drop(columns=TARGET)
ytr, yte = le.transform(raw.loc[tr, TARGET]), le.transform(raw.loc[te, TARGET])

# 10 x 4-fold repeated CV (40 folds) on TRAIN only; preprocessing re-fitted inside each fold
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEED)
high_recall = make_scorer(lambda y, p: recall_score(y, p, labels=[HIGH], average=None, zero_division=0)[0])
scoring = {"f1": "f1_macro", "acc": "accuracy", "high_rec": high_recall, "nll": "neg_log_loss"}
INTERP = {"Logistic Regression": 1, "SVM": 2, "Random Forest": 3, "XGBoost": 4}   # 1 = most directly interpretable (my judgment)

# SVM candidate is a linear-kernel SVC with Platt-scaled probabilities; all four expose predict_proba
rows = []
Xte_p = pre.transform(Xte)
for name, clf in cands.items():
    cvr = cross_validate(Pipeline([("pre", clone(pre)), ("m", clone(clf))]), Xtr, ytr, cv=cv, scoring=scoring, n_jobs=-1)
    P = clf.predict_proba(Xte_p); pred = P.argmax(1)
    rows.append(dict(Model=name, CV_MacroF1=cvr["test_f1"].mean(), CV_F1_sd=cvr["test_f1"].std(),
                     CV_HighRecall=cvr["test_high_rec"].mean(), CV_LogLoss=-cvr["test_nll"].mean(),
                     Test_MacroF1=f1_score(yte, pred, average="macro"), Test_LogLoss=log_loss(yte, P, labels=[0, 1, 2]),
                     Test_MeanMaxProb=P.max(1).mean(), Interp_Rank=INTERP[name]))
res = pd.DataFrame(rows); pd.set_option("display.width", 250)
print("=== TUNED CANDIDATES (CV = 10x4-fold on train; log loss lower = better-calibrated probabilities) ===")
print(res.round(3).to_string(index=False)); res.round(4).to_csv(REP / "model_selection_table.csv", index=False)

# ---- explicit, pre-stated selection rule ----
# 1) keep models whose CV macro F1 is within 0.01 of the best AND whose CV High-risk recall is within 0.01 of the best
# 2) among those, prefer the more interpretable model; 3) break remaining ties by lower CV log loss
elig = res[(res.CV_MacroF1 >= res.CV_MacroF1.max() - 0.01) & (res.CV_HighRecall >= res.CV_HighRecall.max() - 0.01)]
final_name = elig.sort_values(["Interp_Rank", "CV_LogLoss"]).iloc[0].Model
print("\nEligible after performance filter:", elig.Model.tolist(), "\nSELECTED:", final_name)

final = cands[final_name]
joblib.dump(final, MODELS / "tabular_model.pkl")

# ---- reload check: saved model + saved preprocessor reproduce predictions; no retraining ----
m2, p2 = joblib.load(MODELS / "tabular_model.pkl"), joblib.load(MODELS / "preprocessor.pkl")
P2 = m2.predict_proba(p2.transform(Xte)); pred = P2.argmax(1)
print("\nReloaded model test accuracy:", accuracy_score(yte, pred), "| macro F1:", f1_score(yte, pred, average="macro"),
      "| probs sum to 1:", np.allclose(P2.sum(1), 1), "| classes:", dict(zip(le.classes_, m2.classes_)))
out = pd.DataFrame(P2, columns=[f"P_{c}" for c in le.inverse_transform(m2.classes_)], index=Xte.index)
out["True"] = le.inverse_transform(yte); out["Pred"] = le.inverse_transform(pred)
print("\nTest-set predicted probabilities (selected model):\n", out.round(3).to_string())
out.round(4).to_csv(REP / "final_tabular_test_predictions.csv")
if final_name == "Logistic Regression":
    names = joblib.load(MODELS / "processed_feature_names.pkl")
    coef = pd.DataFrame(final.coef_.T, index=names, columns=le.inverse_transform(final.classes_))
    top = coef["High"].abs().sort_values(ascending=False).head(8).index
    print("\nLargest |coefficients| toward class High (standardised features):\n", coef.loc[top, "High"].round(3).to_string())
