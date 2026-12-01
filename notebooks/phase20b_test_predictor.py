import sys, io, json, joblib, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "backend")
from PIL import Image
from preprocessing import REQUIRED, ValidationError
from prediction import predict_bleeding_risk, get_predictor
PROC = Path("data/processed"); TARGET = "Demo_Bleeding_Risk_Label"
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
man = pd.read_csv(PROC / "image_manifest.csv").set_index("Patient_ID"); sp = pd.read_csv(PROC / "patient_split.csv")
te = sp[sp.Split == "test"].Patient_ID.tolist()
oof = pd.read_csv(PROC / "image_oof_probs.csv").set_index("Patient_ID")
P = get_predictor()
def rec(pid): d = raw.loc[pid, REQUIRED].to_dict(); d["Patient_ID"] = pid; return d
pick = [te[i] for i in (0, 3, 5, 8, 11)]
print("=== END-TO-END on 5 real held-out patients (saved models only, no retraining) ===")
for pid in pick:
    r = predict_bleeding_risk(rec(pid), man.loc[pid, "Image_Path"])
    # consistency: image probabilities computed through the API path must match the probabilities stored at training time
    stored = oof.loc[pid, [f"ImgP_{c}" for c in P.classes]].values.astype(float); api = np.array([r["image_model_probabilities"][c] for c in P.classes])
    tab = P.predict_tabular_only(rec(pid))
    print(f"\n{pid} | true={raw.loc[pid, TARGET]:9s} fusion={r['predicted_risk']:9s} probs={r['probabilities']} | tabular-only={tab['predicted_risk']}")
    print(f"   image probs (API vs stored training-time): max abs diff = {np.abs(stored - api).max():.4f}")
    print("   top features:", [(t['feature'], t['shap']) for t in r["top_contributing_features"][:4]])
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-3 and type(r["predicted_risk"]) is str
print("\nExample JSON:\n", json.dumps(predict_bleeding_risk(rec(pick[0]), man.loc[pick[0], "Image_Path"]), indent=1)[:900], "...")

print("\n=== INVALID INPUT TESTS (each must return a clear error, not crash or guess) ===")
good, img = rec(pick[0]), man.loc[pick[0], "Image_Path"]
def case(label, d, image=img):
    try: predict_bleeding_risk(d, image); print(f"[FAIL - accepted] {label}")
    except ValidationError as e: print(f"[ok] {label}: {e.errors}")
case("missing Age", {k: v for k, v in good.items() if k != "Age"})
case("missing Hemoglobin", {k: v for k, v in good.items() if k != "Hemoglobin_g_dL"})
case("invalid INR (-1)", {**good, "INR": -1}); case("invalid INR (25)", {**good, "INR": 25})
case("INR not a number", {**good, "INR": "abc"})
case("unknown categorical (Sex='Robot')", {**good, "Sex": "Robot"})
case("missing Patient_ID", {k: v for k, v in good.items() if k != "Patient_ID"})
case("diastolic >= systolic", {**good, "Diastolic_BP_mmHg": 200})
case("missing ultrasound image", good, None)
buf = io.BytesIO(); Image.new("L", (64, 64)).save(buf, format="BMP"); case("wrong image type (BMP)", good, buf.getvalue())
case("not an image (text bytes)", good, b"hello, this is not an image")
case("several errors at once", {"Patient_ID": "", "Age": 300, "Sex": "x"})
d2 = {**good, "Sex": " male ", "SLE": "YES"}; print("[ok] case/whitespace normalisation accepted:", predict_bleeding_risk(d2, img)["predicted_risk"])
