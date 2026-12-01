import json, warnings, joblib, numpy as np, pandas as pd, shap
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
PROC, MODELS = Path("data/processed"), Path("models"); TARGET = "Demo_Bleeding_Risk_Label"
le = joblib.load(MODELS / "label_encoder.pkl"); raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
sp = pd.read_csv(PROC / "patient_split.csv"); G = json.load(open(MODELS / "feature_groups.json"))
tr, te = sp[sp.Split == "train"].Patient_ID.tolist(), sp[sp.Split == "test"].Patient_ID.tolist(); allp = tr + te
oof = pd.read_csv(PROC / "image_oof_probs.csv").set_index("Patient_ID"); oof = oof[[c for c in oof.columns if c.startswith("ImgP_")]]
CL, US = G["Clinical"] + G["Laboratory"], G["Ultrasound structured"]
p_cl, p_us = joblib.load(MODELS / "clinlab_preprocessor.pkl"), joblib.load(MODELS / "structured_us_preprocessor.pkl")
y = le.transform(raw.loc[tr, TARGET])
tab = lambda ids: np.hstack([p_cl.transform(raw.loc[ids, CL]), p_us.transform(raw.loc[ids, US])])
names_tab = [n for n in joblib.load(MODELS / "fusion_feature_names.pkl") if not n.startswith("img__")]
def grp(n):
    if n.startswith("img__"): return "IMAGE"
    b = n.split("__", 1)[1]; return max([c for c in CL + US if b == c or b.startswith(c + "_")], key=len)
def run(label, Xtr, Xall, names, model):
    sv = shap.LinearExplainer(model, Xtr).shap_values(Xall); sv = np.stack(sv, -1) if isinstance(sv, list) else sv
    g = [grp(n) for n in names]; gn = list(dict.fromkeys(g))
    imp = pd.Series(np.abs(np.stack([sv[:, [i for i, x in enumerate(g) if x == k], :].sum(1) for k in gn], 1)).mean((0, 2)), index=gn).sort_values(ascending=False)
    print(f"\n{label}: {len(names)} fused cols -> {len(gn)} features | top 5 mean|SHAP|:", {k: round(v, 3) for k, v in imp.head(5).items()})
    if "IMAGE" in imp: print(f"   image share of total |SHAP|: {imp['IMAGE']/imp.sum():.1%}")
# System 2: no image
m2 = LogisticRegression(C=0.1, max_iter=3000, random_state=42).fit(tab(tr), y); run("System 2 (clinical+lab+structured US, no image)", tab(tr), tab(allp), names_tab, m2)
# Variant B: out-of-fold CNN class probabilities (3 features)
sc = StandardScaler().fit(oof.loc[tr]); fb = lambda ids: np.hstack([tab(ids), sc.transform(oof.loc[ids])])
mB = joblib.load(MODELS / "fusion_candidates.pkl")[("B", "Logistic Regression")]
run("Variant B (OOF CNN probabilities)", fb(tr), fb(allp), names_tab + [f"img__{c}" for c in oof.columns], mB)
