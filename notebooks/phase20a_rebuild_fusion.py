"""Rebuild the DEPLOYED fusion model on out-of-fold CNN probabilities (leak-aware), regenerate SHAP + schema, archive variant A."""
import sys, json, shutil, warnings, joblib, numpy as np, pandas as pd, shap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, "backend")
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, log_loss, confusion_matrix
from explainability import GroupedLinearExplainer
import preprocessing as pp
warnings.filterwarnings("ignore")
PROC, M, REP = Path("data/processed"), Path("models"), Path("reports/shap"); TARGET = "Demo_Bleeding_Risk_Label"; IMG = "Ultrasound image (CNN)"
le = joblib.load(M / "label_encoder.pkl"); CLS = [str(c) for c in le.classes_]; HIGH = CLS.index("High")
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
sp = pd.read_csv(PROC / "patient_split.csv"); tr, te = sp[sp.Split == "train"].Patient_ID.tolist(), sp[sp.Split == "test"].Patient_ID.tolist(); allp = tr + te
oof = pd.read_csv(PROC / "image_oof_probs.csv").set_index("Patient_ID"); oof = oof[[c for c in oof.columns if c.startswith("ImgP_")]]
assert list(oof.columns) == [f"ImgP_{c}" for c in CLS]
y = pd.Series(le.transform(raw[TARGET]), index=raw.index)

# archive the old embedding-based deployment (kept, not deleted)
arch = M / "archive_variant_A"; arch.mkdir(exist_ok=True)
for f in ["fusion_model.pkl", "fusion_feature_names.pkl", "image_embedding_scaler.pkl", "fusion_candidates.pkl", "shap_artifacts.pkl"]:
    if (M / f).exists() and not (arch / f).exists(): shutil.move(M / f, arch / f)

p_cl, p_us = joblib.load(M / "clinlab_preprocessor.pkl"), joblib.load(M / "structured_us_preprocessor.pkl")
CLC = pp.CLINICAL + ["MAP_mmHg", "Pulse_Pressure_mmHg"] + pp.LAB + ["eGFR_Category"]
sc = StandardScaler().fit(oof.loc[tr])
fuse = lambda ids: np.hstack([p_cl.transform(raw.loc[ids, CLC]), p_us.transform(raw.loc[ids, pp.ULTRASOUND]), sc.transform(oof.loc[ids])])
names = [f"clin_lab__{n.split('__',1)[1]}" for n in p_cl.get_feature_names_out()] + [f"us__{n.split('__',1)[1]}" for n in p_us.get_feature_names_out()] + [f"img__{c}" for c in oof.columns]
Xtr, Xte, Xall = fuse(tr), fuse(te), fuse(allp); assert Xtr.shape[1] == len(names) == 48 and not np.isnan(Xall).any()
model = LogisticRegression(C=0.1, max_iter=3000, random_state=42).fit(Xtr, y[tr].values)
P = model.predict_proba(Xte); p = P.argmax(1); yt = y[te].values
print("Deployed fusion (OOF image probabilities) on 12 test patients: acc=%.3f macroF1=%.3f highRecall=%.2f logloss=%.3f" % (
      accuracy_score(yt, p), f1_score(yt, p, average="macro"), recall_score(yt, p, labels=[HIGH], average=None)[0], log_loss(yt, P, labels=[0, 1, 2])))
print("Confusion (Low, Moderate, High):", confusion_matrix(yt, p, labels=[CLS.index(c) for c in ["Low", "Moderate", "High"]]).tolist())
joblib.dump(sc, M / "image_probs_scaler.pkl"); joblib.dump(model, M / "fusion_model.pkl"); joblib.dump(names, M / "fusion_feature_names.pkl")

# ---- artifacts the backend needs ----
orig = pp.CLINICAL + pp.LAB + pp.ULTRASOUND + ["MAP_mmHg", "Pulse_Pressure_mmHg", "eGFR_Category"]
ex = GroupedLinearExplainer(model, Xtr, names, orig, IMG)
tab_bg = np.load(PROC / "tabular_arrays.npz", allow_pickle=True)["Xtr"]
joblib.dump(dict(background=Xtr, tab_background=tab_bg, group_names=ex.gnames, class_order=CLS, image_group=IMG), M / "shap_artifacts.pkl")
schema = dict(required_fields=pp.REQUIRED, categories={c: sorted(raw[c].unique().tolist()) for c in pp.CATEGORICAL},
              ranges=pp.RANGES, class_order_model=CLS, risk_order=["Low", "Moderate", "High"], image_formats=sorted(pp.ALLOWED_IMAGE_FORMATS), disclaimer=pp.DISCLAIMER)
json.dump(schema, open(M / "input_schema.json", "w"), indent=2); print("Schema categories:", schema["categories"])

# ---- SHAP outputs for the DEPLOYED model ----
sv = ex.explainer.shap_values(Xall); sv = np.stack(sv, -1) if isinstance(sv, list) else sv
assert np.allclose(ex.explainer.expected_value + sv.sum(1), model.decision_function(Xall), atol=1e-6); print("SHAP additivity check passed")
gs = np.stack([sv[:, ex.gidx[g], :].sum(1) for g in ex.gnames], 1)
imp = pd.DataFrame(np.abs(gs).mean(0), index=ex.gnames, columns=CLS); imp["Mean(all classes)"] = imp.mean(1); imp = imp.sort_values("Mean(all classes)", ascending=False)
print("\nGLOBAL IMPORTANCE (mean |SHAP|), top 12:\n", imp.head(12).round(3).to_string()); print("Image share of total:", f"{imp.loc[IMG,'Mean(all classes)']/imp['Mean(all classes)'].sum():.1%}")
imp.round(4).to_csv(REP / "shap_global_importance.csv")
t = imp.head(15)[::-1]; plt.figure(figsize=(7.5, 5.5)); plt.barh(t.index, t["Mean(all classes)"], color="#5c6bc0"); plt.xlabel("mean |SHAP| (log-odds), averaged over classes")
plt.title("Global feature importance - deployed fusion model (60 patients)"); plt.tight_layout(); plt.savefig(REP / "shap_bar_global.png", dpi=140); plt.close()
ordmap = {"Sex": {"Female": 0, "Male": 1}, "SLE": {"No": 0, "Yes": 1}, "Diabetes": {"No": 0, "Yes": 1}, "Anticoagulant_Use": {"No": 0, "Yes": 1}, "Urine_Blood": {"Negative": 0, "Trace": 1, "1+": 2, "2+": 3, "3+": 4},
          "Renal_Vascularity": {"Normal": 0, "Moderate": 1, "Abnormal": 2}, "Cortical_Echogenicity": {"Normal": 0, "Increased": 1, "Markedly increased": 2}}
def colour(g):
    if g == IMG: return sc.transform(oof.loc[allp])[:, CLS.index("High")]
    s = raw.loc[allp, g]
    if g in ordmap: return s.map(ordmap[g]).values
    if g == "eGFR_Category": return (s.str.extract(r"G(\d)")[0].astype(float) * 2 + s.str.contains("b").astype(float)).values
    return pd.factorize(s)[0] if not pd.api.types.is_numeric_dtype(s) else s.values.astype(float)
plt.figure(); shap.summary_plot(gs[:, :, HIGH], np.stack([colour(g) for g in ex.gnames], 1), feature_names=ex.gnames, max_display=15, show=False)
plt.title("SHAP summary - contribution to HIGH-risk score"); plt.tight_layout(); plt.savefig(REP / "shap_summary_high.png", dpi=140, bbox_inches="tight"); plt.close()
Pall = model.predict_proba(Xall); pos = {q: i for i, q in enumerate(allp)}
hi = max([q for q in te if CLS[int(Pall[pos[q]].argmax())] == "High"], key=lambda q: Pall[pos[q]].max()); lo = min(te, key=lambda q: Pall[pos[q]].max())
for pid in (hi, lo):
    i = pos[pid]; c = int(Pall[i].argmax())
    data = np.array([f"{raw.loc[pid, g]:g}" if g != IMG else "CNN probabilities" if True else "" for g in ex.gnames], dtype=object) if False else \
           np.array([(str(raw.loc[pid, g]) if g != IMG else "CNN probabilities") for g in ex.gnames], dtype=object)
    plt.figure(); shap.plots.waterfall(shap.Explanation(values=gs[i, :, c], base_values=float(ex.explainer.expected_value[c]), data=data, feature_names=ex.gnames), max_display=10, show=False)
    plt.title(f"{pid} - {CLS[c]} score (log-odds)", fontsize=9); plt.savefig(REP / f"shap_waterfall_{pid}.png", dpi=140, bbox_inches="tight"); plt.close()
    print(f"\n{pid}: true={raw.loc[pid, TARGET]} predicted={CLS[c]} probs={dict(zip(CLS, Pall[i].round(3)))}")
    for g in pd.Series(gs[i, :, c], index=ex.gnames).abs().sort_values(ascending=False).head(6).index: print(f"   {g:26s} SHAP {gs[i, ex.gnames.index(g), c]:+.3f}")
print("\nSaved final deployment artifacts. Old embedding-based files moved to models/archive_variant_A/")
