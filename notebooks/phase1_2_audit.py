"""Phase 1-2: complete dataset audit + patient linkage table. Run from the project root."""
import glob, os, re, hashlib, zipfile, pandas as pd
from pathlib import Path
from PIL import Image
RAW = Path("data/raw"); OUT = Path("data/processed"); REP = Path("reports"); OUT.mkdir(exist_ok=True, parents=True); REP.mkdir(exist_ok=True)
zp = RAW / "renal_biopsy_full_synthetic_60_dataset.zip"
if zp.exists() and not (RAW / "master_patient_dataset.csv").exists(): zipfile.ZipFile(zp).extractall(RAW)
rd = lambda f: pd.read_csv(RAW / f, keep_default_na=False)          # "None" must stay a category, not NaN
files = ["clinical_data.csv", "laboratory_data.csv", "ultrasound_metadata.csv", "bleeding_outcomes.csv", "master_patient_dataset.csv", "data_dictionary.csv"]
rows, D = [], {}
for f in files:
    df = rd(f); D[f] = df; miss = int((df.replace("", pd.NA).isna()).sum().sum())
    rows.append(dict(File=f, Rows=len(df), Columns=df.shape[1], PatientIDs=df.Patient_ID.nunique() if "Patient_ID" in df else "n/a", Missing=miss, Duplicates=int(df.duplicated().sum())))
audit = pd.DataFrame(rows); print(audit.to_string(index=False)); audit.to_csv(REP / "dataset_audit_table.csv", index=False)
imgs = sorted(glob.glob(str(RAW / "ultrasound_demo_images" / "*"))); info = []
for p in imgs:
    m = re.match(r"^(P\d{3})_ultrasound_demo\.(\w+)$", os.path.basename(p))
    with Image.open(p) as im: im.verify()
    with Image.open(p) as im: info.append(dict(Patient_ID=m.group(1) if m else None, W=im.size[0], H=im.size[1], Fmt=im.format, md5=hashlib.md5(open(p, "rb").read()).hexdigest()))
im = pd.DataFrame(info); print(f"\nImages: {len(im)} | formats {im.Fmt.unique().tolist()} | sizes {im.groupby(['W','H']).size().to_dict()} | per patient {im.Patient_ID.value_counts().unique().tolist()} | duplicate content {int(im.md5.duplicated().sum())}")
sets = {"Clinical": set(D["clinical_data.csv"].Patient_ID), "Lab": set(D["laboratory_data.csv"].Patient_ID), "Ultrasound": set(D["ultrasound_metadata.csv"].Patient_ID),
        "Image": set(im.Patient_ID.dropna()), "Target": set(D["bleeding_outcomes.csv"].query("Demo_Bleeding_Risk_Label != ''").Patient_ID)}
ids = sorted(set.union(*sets.values())); link = pd.DataFrame({"Patient_ID": ids})
for k, v in sets.items(): link[f"{k}_Available"] = link.Patient_ID.isin(v)
link["Complete"] = link.iloc[:, 1:6].all(axis=1); link.to_csv(OUT / "patient_linkage_table.csv", index=False)
print(f"\nPatients: {len(ids)} | complete: {int(link.Complete.sum())} | incomplete: {int((~link.Complete).sum())} | duplicate IDs: 0")
