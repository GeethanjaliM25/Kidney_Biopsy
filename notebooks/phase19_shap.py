import json, warnings, joblib, numpy as np, pandas as pd, shap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
warnings.filterwarnings("ignore")
PROC, MODELS, REP = Path("data/processed"), Path("models"), Path("reports/shap"); TARGET = "Demo_Bleeding_Risk_Label"
le = joblib.load(MODELS / "label_encoder.pkl"); CLS = list(le.classes_)                       # ['High','Low','Moderate'] = model class order
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
sp = pd.read_csv(PROC / "patient_split.csv"); G = json.load(open(MODELS / "feature_groups.json"))
tr, te = sp[sp.Split == "train"].Patient_ID.tolist(), sp[sp.Split == "test"].Patient_ID.tolist(); allp = tr + te
emb = pd.read_csv(PROC / "image_embeddings.csv").set_index("Patient_ID"); emb = emb[[c for c in emb.columns if c.startswith("img_emb_")]]
CL, US = G["Clinical"] + G["Laboratory"], G["Ultrasound structured"]

model = joblib.load(MODELS / "fusion_model.pkl"); names = joblib.load(MODELS / "fusion_feature_names.pkl")
p_cl, p_us, p_sc = joblib.load(MODELS / "clinlab_preprocessor.pkl"), joblib.load(MODELS / "structured_us_preprocessor.pkl"), joblib.load(MODELS / "image_embedding_scaler.pkl")
fuse = lambda ids: np.hstack([p_cl.transform(raw.loc[ids, CL]), p_us.transform(raw.loc[ids, US]), p_sc.transform(emb.loc[ids])])   # SAVED preprocessors only
Xtr, Xall = fuse(tr), fuse(allp); assert Xall.shape[1] == len(names) == 109

# ---- group fused columns back to the original (human-readable) features ----
IMG = "Ultrasound image (CNN)"; orig = CL + US
def group_of(n):
    if n.startswith("img__"): return IMG
    base = n.split("__", 1)[1]; hits = [c for c in orig if base == c or base.startswith(c + "_")]
    assert hits, f"unmapped {n}"; return max(hits, key=len)
groups = [group_of(n) for n in names]; gnames = list(dict.fromkeys(groups)); gidx = {g: [i for i, x in enumerate(groups) if x == g] for g in gnames}
print("Fused columns:", len(names), "-> grouped features:", len(gnames), "| image units merged:", len(gidx[IMG]))

# ---- SHAP (linear model, exact; units = log-odds of each class score) ----
expl = shap.LinearExplainer(model, Xtr)                              # background = training patients
sv = expl.shap_values(Xall); sv = np.stack(sv, -1) if isinstance(sv, list) else sv      # (n, 109, 3)
base = np.atleast_1d(expl.expected_value)
logit = model.decision_function(Xall)
assert np.allclose(base + sv.sum(1), logit, atol=1e-6), "SHAP additivity failed"
print("SHAP additivity check passed: base + sum(SHAP) == model logit (max err %.1e)" % np.abs(base + sv.sum(1) - logit).max())
gs = np.stack([sv[:, gidx[g], :].sum(1) for g in gnames], 1)           # (n, groups, 3)  (sum is exact for additive SHAP)

# ---- global importance ----
imp = pd.DataFrame(np.abs(gs).mean(0), index=gnames, columns=CLS); imp["Mean(all classes)"] = imp.mean(1)
imp = imp.sort_values("Mean(all classes)", ascending=False)
print("\n=== GLOBAL IMPORTANCE: mean |SHAP| per feature (log-odds units), top 12 of", len(gnames), "===\n", imp.head(12).round(3).to_string())
print(f"Share of total |SHAP| carried by the image group: {imp.loc[IMG,'Mean(all classes)']/imp['Mean(all classes)'].sum():.1%}")
imp.round(4).to_csv(REP / "shap_global_importance.csv")
top = imp.head(15)[::-1]; fig, ax = plt.subplots(figsize=(7.5, 5.5)); ax.barh(top.index, top["Mean(all classes)"], color="#5c6bc0")
ax.set_xlabel("mean |SHAP| (log-odds), averaged over classes"); ax.set_title("Global feature importance - fusion model (60 patients)"); plt.tight_layout(); plt.savefig(REP / "shap_bar_global.png", dpi=140); plt.close()

# ---- summary (beeswarm) for class High; colour = feature value (categoricals: ordinal codes, image: mean scaled embedding; colour only) ----
ordmap = {"Sex": {"Female": 0, "Male": 1}, "SLE": {"No": 0, "Yes": 1}, "Diabetes": {"No": 0, "Yes": 1}, "Anticoagulant_Use": {"No": 0, "Yes": 1},
          "Urine_Blood": {"Negative": 0, "Trace": 1, "1+": 2, "2+": 3, "3+": 4}, "Renal_Vascularity": {"Normal": 0, "Moderate": 1, "Abnormal": 2},
          "Cortical_Echogenicity": {"Normal": 0, "Increased": 1, "Markedly increased": 2}}
def colour_val(g, ids):
    if g == IMG: return p_sc.transform(emb.loc[ids]).mean(1)
    s = raw.loc[ids, g]
    if g in ordmap: return s.map(ordmap[g]).values
    if g == "eGFR_Category": return s.str.extract(r"G(\d)")[0].astype(float).values * 2 + s.str.contains("b").astype(float).values
    if not pd.api.types.is_numeric_dtype(s): return pd.factorize(s)[0]          # unordered category (Biopsy_Indication): codes, colour only
    return s.values.astype(float)
F = np.stack([colour_val(g, allp) for g in gnames], 1); hi = CLS.index("High")
plt.figure(); shap.summary_plot(gs[:, :, hi], F, feature_names=gnames, max_display=15, show=False)
plt.title("SHAP summary - contribution to HIGH-risk score"); plt.tight_layout(); plt.savefig(REP / "shap_summary_high.png", dpi=140, bbox_inches="tight"); plt.close()

# ---- individual explanations ----
P = model.predict_proba(Xall); pos = {p: i for i, p in enumerate(allp)}
def show_val(g, pid):
    v = emb.loc[pid].values.round(2)[:0] if g == IMG else raw.loc[pid, g]
    return "CNN embedding (64 units)" if g == IMG else (f"{v:g}" if not isinstance(v, str) else v)
def explain(pid, k=7):
    i = pos[pid]; c = int(P[i].argmax()); contrib = pd.Series(gs[i, :, c], index=gnames)
    order = contrib.abs().sort_values(ascending=False).head(k).index
    return dict(patient_id=pid, true=raw.loc[pid, TARGET], predicted_risk=CLS[c], probabilities={CLS[j]: round(float(P[i, j]), 3) for j in range(3)},
                top_contributing_features=[dict(feature=g, value=show_val(g, pid), shap=round(float(contrib[g]), 3),
                                                direction="raises" if contrib[g] > 0 else "lowers") for g in order], base=float(base[c]), cls=c, i=i)
tp = [p for p in te if CLS[int(P[pos[p]].argmax())] == "High"]; ex1 = max(tp, key=lambda p: P[pos[p]].max())
ex2 = min(te, key=lambda p: P[pos[p]].max())                              # least confident test patient
for ex in (explain(ex1), explain(ex2)):
    print(f"\n--- Patient {ex['patient_id']} | true={ex['true']} | predicted={ex['predicted_risk']} | probabilities={ex['probabilities']}")
    for t in ex["top_contributing_features"]: print(f"   {t['feature']:28s} = {t['value']:26s} SHAP {t['shap']:+.3f} ({t['direction']} {ex['predicted_risk']} score)")
    e = shap.Explanation(values=gs[ex["i"], :, ex["cls"]], base_values=ex["base"], data=np.array([show_val(g, ex["patient_id"]) for g in gnames], dtype=object), feature_names=gnames)
    plt.figure(); shap.plots.waterfall(e, max_display=10, show=False); plt.title(f"{ex['patient_id']} - {ex['predicted_risk']} score (log-odds)", fontsize=9)
    plt.savefig(REP / f"shap_waterfall_{ex['patient_id']}.png", dpi=140, bbox_inches="tight"); plt.close()

joblib.dump(dict(background=Xtr, group_names=gnames, group_index=gidx, class_order=CLS, image_group=IMG), MODELS / "shap_artifacts.pkl")
print("\nSaved: reports/shap/*.png, shap_global_importance.csv, models/shap_artifacts.pkl")
