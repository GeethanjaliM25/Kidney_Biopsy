import sys, io, json, warnings; sys.path.insert(0, "backend"); warnings.filterwarnings("ignore")
import pandas as pd
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
from preprocessing import REQUIRED
from main import app
PROC = Path("data/processed"); TARGET = "Demo_Bleeding_Risk_Label"
raw = pd.read_csv(PROC / "model_dataset_engineered.csv", keep_default_na=False).set_index("Patient_ID")
man = pd.read_csv(PROC / "image_manifest.csv").set_index("Patient_ID"); sp = pd.read_csv(PROC / "patient_split.csv")
te = sp[sp.Split == "test"].Patient_ID.tolist()
def rec(pid): d = raw.loc[pid, REQUIRED].to_dict(); d["Patient_ID"] = pid; return json.loads(json.dumps(d, default=lambda v: v.item()))
report = {"patients": [], "invalid": []}
with TestClient(app) as c:
    print("GET /        ->", c.get("/").status_code, "| GET /health ->", c.get("/health").json(), "| GET /schema ->", c.get("/schema").status_code, "| GET /ui/ ->", c.get("/ui/").status_code, "| /ui/src/app.js ->", c.get("/ui/src/app.js").status_code)
    print("\n=== 5 real patients through the HTTP API (Patient_ID -> clinical+lab+US+image -> prediction) ===")
    hits = 0
    for pid in te[:5] + te[5:12]:                       # first 5 shown in detail; all 12 test patients counted
        img = open(man.loc[pid, "Image_Path"], "rb").read()
        r = c.post("/predict-with-image", data={"patient_json": json.dumps(rec(pid))}, files={"image": (f"{pid}.png", img, "image/png")})
        assert r.status_code == 200, r.text; j = r.json(); ok = j["predicted_risk"] == raw.loc[pid, TARGET]; hits += ok
        t = c.post("/predict", json=rec(pid)).json(); x = c.post("/explain", data={"patient_json": json.dumps(rec(pid))}, files={"image": (f"{pid}.png", img, "image/png")}).json()
        assert abs(sum(j["probabilities"].values()) - 1) < 1e-3 and x["explanation"] and t["predicted_risk"] in ("Low", "Moderate", "High")
        report["patients"].append(dict(patient_id=pid, true=raw.loc[pid, TARGET], fusion=j["predicted_risk"], probabilities=j["probabilities"], tabular_only=t["predicted_risk"],
                                       top_features=[f["feature"] for f in j["top_contributing_features"][:4]]))
        if pid in te[:5]: print(f"{pid} true={raw.loc[pid, TARGET]:9s} fusion={j['predicted_risk']:9s} {j['probabilities']} | /predict (no image)={t['predicted_risk']} | /explain top={[f['feature'] for f in x['explanation'][:3]]}")
    print(f"\nAll 12 held-out patients via API: fusion matches true label in {hits}/12")
    print("\n=== INVALID REQUESTS via API ===")
    good = rec(te[0]); img = open(man.loc[te[0], "Image_Path"], "rb").read(); png = ("a.png", img, "image/png")
    def bad(label, resp, expect=422):
        ok = resp.status_code == expect; msg = resp.json().get("detail", {}); msg = msg.get("errors", msg) if isinstance(msg, dict) else msg
        print(f"[{'ok' if ok else 'FAIL'}] {label}: HTTP {resp.status_code} -> {str(msg)[:150]}"); report["invalid"].append(dict(case=label, status=resp.status_code, errors=msg if ok else str(msg)))
    P = lambda d, files=None: c.post("/predict-with-image", data={"patient_json": json.dumps(d)}, files=files)
    bad("missing Age", P({k: v for k, v in good.items() if k != "Age"}, {"image": png}))
    bad("missing Hemoglobin", P({k: v for k, v in good.items() if k != "Hemoglobin_g_dL"}, {"image": png}))
    bad("invalid INR", P({**good, "INR": 25}, {"image": png}))
    bad("unknown categorical", P({**good, "Renal_Vascularity": "Purple"}, {"image": png}))
    bad("missing Patient_ID", P({k: v for k, v in good.items() if k != "Patient_ID"}, {"image": png}))
    bad("diastolic >= systolic", P({**good, "Diastolic_BP_mmHg": good["Systolic_BP_mmHg"]}, {"image": png}))
    bad("missing ultrasound image", P(good))
    buf = io.BytesIO(); Image.new("L", (32, 32)).save(buf, format="GIF"); bad("wrong image type (GIF)", P(good, {"image": ("a.gif", buf.getvalue(), "image/gif")}))
    bad("corrupt file named .png", P(good, {"image": ("a.png", b"not really a png", "image/png")}))
    bad("patient_json not JSON", c.post("/predict-with-image", data={"patient_json": "{oops"}, files={"image": png}))
    bad("/predict missing field", c.post("/predict", json={k: v for k, v in good.items() if k != "Age"}))
json.dump(report, open("reports/end_to_end_test_report.json", "w"), indent=1); print("\nSaved reports/end_to_end_test_report.json")
