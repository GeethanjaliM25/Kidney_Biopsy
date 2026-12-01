"""predict_bleeding_risk(): validate -> preprocess clinical/lab/US -> CNN image probabilities -> fusion -> class probabilities -> SHAP.
Loads saved artifacts once; never trains anything."""
import json, sys, joblib, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import *
from explainability import GroupedLinearExplainer

N_FOLDS, ORDER = 5, ["Low", "Moderate", "High"]
CL_COLS = CLINICAL + ["MAP_mmHg", "Pulse_Pressure_mmHg"] + LAB + ["eGFR_Category"]
IMG_GROUP = "Ultrasound image (CNN)"

class BleedingRiskPredictor:
    def __init__(self, models_dir=MODELS_DIR):
        m = Path(models_dir); self.dir = m
        self.le = joblib.load(m / "label_encoder.pkl"); self.classes = [str(c) for c in self.le.classes_]   # model order: High, Low, Moderate
        self.schema = json.load(open(m / "input_schema.json"))
        self.p_cl, self.p_us = joblib.load(m / "clinlab_preprocessor.pkl"), joblib.load(m / "structured_us_preprocessor.pkl")
        self.p_img = joblib.load(m / "image_probs_scaler.pkl"); self.fusion = joblib.load(m / "fusion_model.pkl")
        self.names = joblib.load(m / "fusion_feature_names.pkl"); art = joblib.load(m / "shap_artifacts.pkl")
        orig = CLINICAL + LAB + ULTRASOUND + ["MAP_mmHg", "Pulse_Pressure_mmHg", "eGFR_Category"]
        self.expl = GroupedLinearExplainer(self.fusion, art["background"], self.names, orig, IMG_GROUP)
        self.tab_pre, self.tab_model = joblib.load(m / "preprocessor.pkl"), joblib.load(m / "tabular_model.pkl")
        self.tab_expl = GroupedLinearExplainer(self.tab_model, art["tab_background"], joblib.load(m / "processed_feature_names.pkl"), orig, IMG_GROUP)
        self._folds = None

    # ---- image branch ----
    def _fold_models(self):
        if self._folds is None:
            import os; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); import tensorflow as tf
            self._folds = [tf.keras.models.load_model(self.dir / f"ultrasound_fold_{k}.keras") for k in range(1, N_FOLDS + 1)]
        return self._folds
    def image_probabilities(self, image):
        x = load_image_tensor(image)[None]
        return np.mean([m.predict(x, verbose=0)[0] for m in self._fold_models()], axis=0)      # order = label_encoder classes

    # ---- shared helpers ----
    def _prep(self, patient_data):
        clean, pid = validate_patient(patient_data, self.schema); d = derive_features(clean); return d, pid
    def _result(self, pid, P, top, mode, extra=None):
        probs = {c: round(float(P[self.classes.index(c)]), 4) for c in ORDER}
        out = dict(patient_id=pid, predicted_risk=max(probs, key=probs.get), probabilities=probs, top_contributing_features=top, model=mode, disclaimer=DISCLAIMER)
        if extra: out.update(extra)
        return out

    def predict_with_image(self, patient_data, image):
        d, pid = self._prep(patient_data)                      # raises ValidationError with ALL problems
        if image is None: raise ValidationError(["Ultrasound image is missing"])
        ip = self.image_probabilities(image)
        df = to_frame(d)
        x = np.hstack([self.p_cl.transform(df[CL_COLS]), self.p_us.transform(df[ULTRASOUND]), self.p_img.transform(pd.DataFrame([ip], columns=[f"ImgP_{c}" for c in self.classes]))])[0]
        P = self.fusion.predict_proba(x.reshape(1, -1))[0]; c = int(P.argmax())
        disp = {k: (f"{v:g}" if not isinstance(v, str) else v) for k, v in d.items()}
        disp[IMG_GROUP] = "CNN class probabilities " + ", ".join(f"{k}={ip[i]:.2f}" for i, k in enumerate(self.classes))
        return self._result(pid, P, self.expl.explain(x, c, disp), "fusion: clinical + laboratory + structured ultrasound + ultrasound image",
                            dict(image_model_probabilities={k: round(float(ip[i]), 4) for i, k in enumerate(self.classes)}))

    def predict_tabular_only(self, patient_data):
        d, pid = self._prep(patient_data); df = to_frame(d)
        x = self.tab_pre.transform(df[CL_COLS + ULTRASOUND])[0]
        P = self.tab_model.predict_proba(x.reshape(1, -1))[0]; c = int(P.argmax())
        disp = {k: (f"{v:g}" if not isinstance(v, str) else v) for k, v in d.items()}
        return self._result(pid, P, self.tab_expl.explain(x, c, disp), "tabular only: clinical + laboratory + structured ultrasound (no image)")

_P = None
def get_predictor():
    global _P
    if _P is None: _P = BleedingRiskPredictor()
    return _P

def predict_bleeding_risk(patient_data, ultrasound_image):
    """Full multimodal prediction. patient_data: dict with Patient_ID + the 22 raw clinical/lab/ultrasound fields. ultrasound_image: path, bytes or file-like."""
    return get_predictor().predict_with_image(patient_data, ultrasound_image)
