import warnings, joblib, numpy as np, pandas as pd, time
from pathlib import Path
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold, RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, recall_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

PROC, MODELS, REP = Path("data/processed"), Path("models"), Path("reports")
SEED, TARGET = 42, "Demo_Bleeding_Risk_Label"
le = joblib.load(MODELS / "label_encoder.pkl"); HIGH = int(le.transform(["High"])[0])
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
split = pd.read_csv(PROC / "patient_split.csv")
tr, te = split[split.Split == "train"].Patient_ID, split[split.Split == "test"].Patient_ID
Xtr, Xte = raw.loc[tr].drop(columns=TARGET), raw.loc[te].drop(columns=TARGET)
ytr, yte = le.transform(raw.loc[tr, TARGET]), le.transform(raw.loc[te, TARGET])
pre = joblib.load(MODELS / "preprocessor.pkl")                   # structure reused; cloned (unfitted) inside every CV fold
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)

grids = {
 "Logistic Regression": (LogisticRegression(max_iter=3000, random_state=SEED),
                         {"m__C": [0.1, 1, 10], "m__solver": ["lbfgs", "newton-cg"]}),
 "SVM": (SVC(probability=True, random_state=SEED),
         {"m__C": [0.1, 1, 10], "m__kernel": ["linear", "rbf"], "m__gamma": ["scale", 0.01]}),
 "Random Forest": (RandomForestClassifier(random_state=SEED),
                   {"m__n_estimators": [100, 300], "m__max_depth": [None, 3, 5],
                    "m__min_samples_split": [2, 4], "m__min_samples_leaf": [1, 2]}),
 "XGBoost": (XGBClassifier(eval_metric="mlogloss", random_state=SEED, verbosity=0),
             {"m__n_estimators": [100, 200], "m__max_depth": [2, 3], "m__learning_rate": [0.05, 0.1],
              "m__subsample": [0.8, 1.0], "m__colsample_bytree": [0.8, 1.0]}),
}
rows, best_clf = [], {}
for name, (est, grid) in grids.items():
    t = time.time()
    gs = GridSearchCV(Pipeline([("pre", clone(pre)), ("m", est)]), grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
    gs.fit(Xtr, ytr); p = gs.predict(Xte)
    n_tied = int((gs.cv_results_["mean_test_score"] >= gs.best_score_ - 1e-12).sum())
    rows.append(dict(Model=name, CV_MacroF1=round(gs.best_score_, 3), Test_Accuracy=round(accuracy_score(yte, p), 3),
                     Test_MacroF1=round(f1_score(yte, p, average="macro"), 3),
                     High_Recall=round(recall_score(yte, p, labels=[HIGH], average=None)[0], 3),
                     Combos=len(gs.cv_results_["params"]), Tied_at_best=n_tied, Best_params={k[3:]: v for k, v in gs.best_params_.items()}))
    best_clf[name] = gs.best_estimator_.named_steps["m"]
    print(f"{name:20s} done in {time.time()-t:.0f}s | best CV macro F1 {gs.best_score_:.3f} | {n_tied}/{len(gs.cv_results_['params'])} combos tie")
res = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print("\n", res.drop(columns="Best_params").to_string(index=False))
for r in rows: print(f"\n{r['Model']} best params: {r['Best_params']}")
res.to_csv(REP / "tuning_results.csv", index=False)
joblib.dump(best_clf, MODELS / "tuned_candidates.pkl")

# ---------- SUPPLEMENTARY: harder feature set (no Renal_Vascularity, no eGFR_Category), default models ----------
drop = ["Renal_Vascularity", "eGFR_Category"]
Xa, Xb = Xtr.drop(columns=drop), Xte.drop(columns=drop)
num = Xa.select_dtypes("number").columns.tolist(); cat = [c for c in Xa.columns if c not in num]
pre2 = ColumnTransformer([("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                          ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])
rcv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=SEED); abl = []
for name, est in {"Logistic Regression": LogisticRegression(max_iter=3000, random_state=SEED),
                  "SVM": SVC(random_state=SEED), "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
                  "XGBoost": XGBClassifier(n_estimators=200, eval_metric="mlogloss", random_state=SEED, verbosity=0)}.items():
    pl = Pipeline([("pre", clone(pre2)), ("m", est)]); s = cross_val_score(pl, Xa, ytr, cv=rcv, scoring="f1_macro"); pl.fit(Xa, ytr); p = pl.predict(Xb)
    abl.append(dict(Model=name, CV_MacroF1=f"{s.mean():.3f}±{s.std():.3f}", Test_Accuracy=round(accuracy_score(yte, p), 3),
                    Test_MacroF1=round(f1_score(yte, p, average="macro"), 3),
                    High_Recall=round(recall_score(yte, p, labels=[HIGH], average=None)[0], 3)))
ab = pd.DataFrame(abl); print("\n=== SUPPLEMENTARY: without Renal_Vascularity & eGFR_Category (22 features left) ===\n", ab.to_string(index=False))
ab.to_csv(REP / "ablation_no_vascularity_egfrcat.csv", index=False)
