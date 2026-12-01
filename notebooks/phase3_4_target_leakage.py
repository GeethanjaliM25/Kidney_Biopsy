import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RAW = Path("data/raw"); PROC = Path("data/processed"); REP = Path("reports")
PROC.mkdir(parents=True, exist_ok=True); REP.mkdir(exist_ok=True)

# keep_default_na=False so the string "None" in Post_Biopsy_Bleeding_Grade stays a category
rd = lambda f: pd.read_csv(RAW / f, keep_default_na=False)
clinical, lab, us, out = rd("clinical_data.csv"), rd("laboratory_data.csv"), rd("ultrasound_metadata.csv"), rd("bleeding_outcomes.csv")

# strict 1:1 patient-level merge (raises if any ID is duplicated)
full = (clinical.merge(lab, on="Patient_ID", validate="1:1")
                .merge(us, on="Patient_ID", validate="1:1")
                .merge(out, on="Patient_ID", validate="1:1"))
assert len(full) == 60 and full.Patient_ID.is_unique

# ---------------- PHASE 3: TARGET ----------------
TARGET = "Demo_Bleeding_Risk_Label"
order = ["Low", "Moderate", "High"]
counts = full[TARGET].value_counts().reindex(order)
tgt = pd.DataFrame({"Count": counts, "Percent": (counts / counts.sum() * 100).round(1)})
print("Target column :", TARGET)
print("Definition    : synthetic prototype label (README) - NOT clinically derived, NOT the post-biopsy grade")
print("Classes       :", full[TARGET].nunique(), order)
print(tgt, "\n")
print("Target vs post-biopsy grade (shows label != outcome):")
print(pd.crosstab(full[TARGET], full["Post_Biopsy_Bleeding_Grade"]).reindex(order), "\n")
tgt.to_csv(REP / "target_distribution.csv")

fig, ax = plt.subplots(figsize=(5, 3.5))
bars = ax.bar(order, counts.values, color=["#4caf50", "#ffb300", "#e53935"])
ax.bar_label(bars); ax.set_ylabel("Patients"); ax.set_title("Demo_Bleeding_Risk_Label (n=60)")
plt.tight_layout(); plt.savefig(REP / "target_distribution.png", dpi=150); plt.close()

# ---------------- PHASE 4: LEAKAGE / COLUMN ROLES ----------------
roles = {
 "Patient_ID": ("IDENTIFIER", "Linkage key only; would let a model memorise patients"),
 "Biopsy_Type": ("NON-PREDICTIVE", "Constant (all 60 'Percutaneous renal biopsy'); zero information"),
 "Demo_US_Risk_Features": ("LEAKAGE", "Identical to target for 60/60 patients (a label copy)"),
 "Biopsy_Attempts": ("EXCLUDED (intra-procedural)", "Known only during biopsy; excluded from main models by decision"),
 "Post_Biopsy_Bleeding_Grade": ("LEAKAGE", "Post-biopsy outcome"),
 "Bleeding_Onset": ("LEAKAGE", "Post-biopsy outcome"),
 "Transfusion_Required": ("LEAKAGE", "Post-biopsy outcome"),
 "Intervention_Required": ("LEAKAGE", "Post-biopsy outcome"),
 "Additional_Hospital_Days": ("LEAKAGE", "Post-biopsy outcome"),
 TARGET: ("TARGET", "Prediction target"),
}
modality = {}
for c in clinical.columns: modality[c] = "Clinical"
for c in lab.columns: modality[c] = "Laboratory"
for c in us.columns: modality[c] = "Ultrasound structured"
for c in out.columns: modality.setdefault(c, "Outcome")
modality["Patient_ID"] = "All"

rows = []
for c in full.columns:
    role, why = roles.get(c, ("SAFE PRE-BIOPSY FEATURE", "Available before biopsy"))
    rows.append((c, modality[c], role, why))
roles_df = pd.DataFrame(rows, columns=["Column", "Modality", "Role", "Reason"])
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(roles_df.to_string(index=False), "\n")
roles_df.to_csv(PROC / "column_roles.csv", index=False)

safe = roles_df.loc[roles_df.Role == "SAFE PRE-BIOPSY FEATURE", "Column"].tolist()
model_df = full[["Patient_ID"] + safe + [TARGET]].copy()
outcome_df = full[["Patient_ID", TARGET, "Biopsy_Attempts", "Post_Biopsy_Bleeding_Grade", "Bleeding_Onset",
                   "Transfusion_Required", "Intervention_Required", "Additional_Hospital_Days"]].copy()
model_df.to_csv(PROC / "model_dataset.csv", index=False)       # features + target (no leakage)
outcome_df.to_csv(PROC / "outcome_analysis.csv", index=False)  # kept separately for outcome analysis

print("Model feature count:", len(safe))
print("Clinical:", [c for c in safe if modality[c] == "Clinical"])
print("Lab     :", [c for c in safe if modality[c] == "Laboratory"])
print("US      :", [c for c in safe if modality[c] == "Ultrasound structured"])

# ---------------- VALIDATION CHECKS ----------------
forbidden = set(c for c, (r, _) in roles.items() if r in ("LEAKAGE", "IDENTIFIER", "EXCLUDED (intra-procedural)", "NON-PREDICTIVE"))
assert not forbidden & set(safe), "leakage column in features!"
assert model_df.isna().sum().sum() == 0 and model_df.Patient_ID.is_unique
print("\nChecks passed: no leakage/ID columns in features, no NaN, IDs unique, shape", model_df.shape)
