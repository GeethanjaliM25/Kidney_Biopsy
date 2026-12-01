import pandas as pd, numpy as np
from pathlib import Path

PROC = Path("data/processed"); REP = Path("reports")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
df = pd.read_csv(PROC / "model_dataset.csv", keep_default_na=False)
TARGET = "Demo_Bleeding_Risk_Label"
raw_copy = df.copy()
log = []   # every check / transformation is recorded here

# ---------------- PHASE 5: CLEANING ----------------
num_cols = df.drop(columns=["Patient_ID", TARGET]).select_dtypes("number").columns.tolist()
cat_cols = [c for c in df.drop(columns=["Patient_ID", TARGET]).columns if c not in num_cols]

# 1. missing values (empty strings count as missing too)
miss = df.replace("", np.nan).isna().sum(); miss = miss[miss > 0]
log.append(("Missing values", "none found" if miss.empty else miss.to_dict(), "no imputation applied to the data itself; imputers are fitted on train only in Phase 8"))

# 2. duplicates
log.append(("Duplicate rows", int(df.duplicated().sum()), "none removed"))
log.append(("Duplicate Patient_ID", int(df.Patient_ID.duplicated().sum()), "none removed"))

# 3. whitespace + case/spelling variants in categorical columns
changed = 0
for c in cat_cols + [TARGET]:
    stripped = df[c].astype(str).str.strip()
    changed += int((stripped != df[c].astype(str)).sum()); df[c] = stripped
log.append(("Whitespace stripped in categorical columns", changed, "values changed" if changed else "no change needed"))
variants = {c: sorted(df[c].unique()) for c in cat_cols + [TARGET]}
collisions = {c: v for c, v in variants.items() if len({x.lower() for x in v}) != len(v)}
log.append(("Case-variant categories", collisions or "none", "no merging needed"))
for c, v in variants.items(): print(f"{c:22s}: {v}")

# 4. dtypes
bad = [c for c in num_cols if not pd.api.types.is_numeric_dtype(df[c])]
log.append(("Non-numeric dtype in numeric columns", bad or "none", "no conversion needed"))

# 5. impossible values (physiological plausibility limits, report only)
limits = {"Age": (0, 110), "Systolic_BP_mmHg": (60, 260), "Diastolic_BP_mmHg": (30, 150),
          "Hemoglobin_g_dL": (3, 20), "Platelets_per_uL": (5000, 1_000_000), "Creatinine_mg_dL": (0.1, 25),
          "eGFR_mL_min_1_73m2": (0, 150), "PT_seconds": (5, 60), "INR": (0.5, 8), "aPTT_seconds": (10, 150),
          "Fibrinogen_mg_dL": (50, 800), "Serum_Albumin_g_dL": (1, 6), "Cortical_Thickness_mm": (1, 30), "Kidney_Size_cm": (4, 16)}
viol = {c: int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in limits.items()}
viol["Diastolic >= Systolic"] = int((df.Diastolic_BP_mmHg >= df.Systolic_BP_mmHg).sum())
log.append(("Impossible values", {k: v for k, v in viol.items() if v} or "none", "none removed"))

# 6. outliers: IDENTIFY ONLY (Tukey 1.5*IQR), never auto-removed
rows = []
for c in num_cols:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1; lo, hi = q1 - 1.5 * i, q3 + 1.5 * i
    o = df[(df[c] < lo) | (df[c] > hi)]
    if len(o): rows.append((c, round(lo, 2), round(hi, 2), len(o), dict(zip(o.Patient_ID, o[c]))))
outliers = pd.DataFrame(rows, columns=["Feature", "LowerFence", "UpperFence", "N", "Patient:Value"])
print("\nOutliers flagged (kept):\n", outliers.to_string(index=False))
outliers.to_csv(REP / "outlier_report.csv", index=False)
log.append(("Outliers", f"{int(outliers.N.sum())} flagged in {len(outliers)} feature(s)", "kept: values are plausible, StandardScaler/tree models tolerate them"))

# ---------------- PHASE 6: FEATURE ENGINEERING ----------------
# Deterministic formulas from the same patient's own values -> no fitted statistics -> safe before the split.
df["MAP_mmHg"] = ((df.Systolic_BP_mmHg + 2 * df.Diastolic_BP_mmHg) / 3).round(1)
df["Pulse_Pressure_mmHg"] = df.Systolic_BP_mmHg - df.Diastolic_BP_mmHg
bins = [-np.inf, 15, 30, 45, 60, 90, np.inf]                      # KDIGO GFR categories
labels = ["G5 (<15)", "G4 (15-29)", "G3b (30-44)", "G3a (45-59)", "G2 (60-89)", "G1 (>=90)"]
df["eGFR_Category"] = pd.cut(df.eGFR_mL_min_1_73m2, bins=bins, labels=labels, right=False).astype(str)
log.append(("Derived: MAP_mmHg", "(SBP + 2*DBP)/3", "from clinical BP only"))
log.append(("Derived: Pulse_Pressure_mmHg", "SBP - DBP", "from clinical BP only"))
log.append(("Derived: eGFR_Category", "KDIGO G1-G5 bins on eGFR", "from lab eGFR only"))
log.append(("Not derivable", "BMI", "height/weight not in dataset"))

print("\neGFR_Category counts:\n", df.eGFR_Category.value_counts().reindex(labels[::-1]).to_string())
print("\nDerived feature summary:\n", df[["MAP_mmHg", "Pulse_Pressure_mmHg"]].describe().round(1).T.to_string())
print("\nEngineered features vs target (mean MAP / eGFR category counts):")
print(df.groupby(TARGET)["MAP_mmHg"].mean().round(1).reindex(["Low", "Moderate", "High"]).to_string())
print(pd.crosstab(df.eGFR_Category, df[TARGET]).reindex(labels[::-1]).to_string())

# ---------------- VALIDATION + SAVE ----------------
assert df.Patient_ID.is_unique and len(df) == 60
assert df.drop(columns="Patient_ID").replace("", np.nan).isna().sum().sum() == 0
assert not np.isinf(df.select_dtypes("number").to_numpy()).any()
assert (df[num_cols].values == raw_copy[num_cols].values).all(), "raw numeric values were altered!"
for bad in ["Demo_US_Risk_Features", "Post_Biopsy_Bleeding_Grade", "Biopsy_Attempts", "Bleeding_Onset"]:
    assert bad not in df.columns
df.to_csv(PROC / "model_dataset_engineered.csv", index=False)
pd.DataFrame(log, columns=["Step", "Finding", "Action"]).to_csv(PROC / "cleaning_log.csv", index=False)
print("\nCleaning log:"); print(pd.DataFrame(log, columns=["Step", "Finding", "Action"]).to_string(index=False))
print("\nSaved: model_dataset_engineered.csv", df.shape, "| features:", df.shape[1] - 2)
print("Numeric:", df.drop(columns=["Patient_ID", TARGET]).select_dtypes("number").columns.tolist())
print("Categorical:", df.drop(columns=["Patient_ID", TARGET]).select_dtypes(exclude="number").columns.tolist())
