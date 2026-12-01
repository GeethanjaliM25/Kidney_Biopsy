"""Input validation, derived features and image loading for the bleeding-risk predictor.
Mirrors the training-time preprocessing exactly (Phases 5-6, 13)."""
import io, json, math
from pathlib import Path
import numpy as np, pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CLINICAL = ["Age", "Sex", "Biopsy_Indication", "SLE", "Diabetes", "Anticoagulant_Use", "Systolic_BP_mmHg", "Diastolic_BP_mmHg"]
LAB = ["Hemoglobin_g_dL", "Platelets_per_uL", "Creatinine_mg_dL", "eGFR_mL_min_1_73m2", "PT_seconds", "INR",
       "aPTT_seconds", "Fibrinogen_mg_dL", "Urine_Blood", "Serum_Albumin_g_dL"]
ULTRASOUND = ["Renal_Vascularity", "Cortical_Echogenicity", "Cortical_Thickness_mm", "Kidney_Size_cm"]
REQUIRED = CLINICAL + LAB + ULTRASOUND
CATEGORICAL = ["Sex", "Biopsy_Indication", "SLE", "Diabetes", "Anticoagulant_Use", "Urine_Blood", "Renal_Vascularity", "Cortical_Echogenicity"]
# hard physiological plausibility limits (reject, never silently clip)
RANGES = {"Age": (0, 110), "Systolic_BP_mmHg": (60, 260), "Diastolic_BP_mmHg": (30, 150), "Hemoglobin_g_dL": (3, 20),
          "Platelets_per_uL": (5000, 1_000_000), "Creatinine_mg_dL": (0.1, 25), "eGFR_mL_min_1_73m2": (0, 150), "PT_seconds": (5, 60),
          "INR": (0.5, 8), "aPTT_seconds": (10, 150), "Fibrinogen_mg_dL": (50, 800), "Serum_Albumin_g_dL": (1, 6),
          "Cortical_Thickness_mm": (1, 30), "Kidney_Size_cm": (4, 16)}
IMG_SIZE, ALLOWED_IMAGE_FORMATS = 224, {"PNG", "JPEG"}
DISCLAIMER = "Prototype using available dataset. Not for clinical decision-making."

class ValidationError(ValueError):
    def __init__(self, errors): self.errors = errors; super().__init__("; ".join(errors))

def load_schema():
    return json.load(open(MODELS_DIR / "input_schema.json"))

def validate_patient(data: dict, schema=None):
    """Returns (clean_dict, patient_id). Raises ValidationError listing EVERY problem found."""
    schema = schema or load_schema(); errs, clean = [], {}
    pid = data.get("Patient_ID")
    if pid is None or not str(pid).strip(): errs.append("Patient_ID is missing or empty")
    for f in REQUIRED:
        v = data.get(f)
        if v is None or (isinstance(v, str) and not v.strip()): errs.append(f"{f} is missing"); continue
        if f in CATEGORICAL:
            canon = {c.lower(): c for c in schema["categories"][f]}
            key = str(v).strip().lower()
            if key in canon: clean[f] = canon[key]
            else: errs.append(f"{f}: unknown value '{v}' (allowed: {schema['categories'][f]})")
        else:
            try: x = float(v)
            except (TypeError, ValueError): errs.append(f"{f}: '{v}' is not a number"); continue
            lo, hi = RANGES[f]
            if not math.isfinite(x) or not (lo <= x <= hi): errs.append(f"{f}: {v} is outside the plausible range [{lo}, {hi}]")
            else: clean[f] = x
    if "Systolic_BP_mmHg" in clean and "Diastolic_BP_mmHg" in clean and clean["Diastolic_BP_mmHg"] >= clean["Systolic_BP_mmHg"]:
        errs.append("Diastolic_BP_mmHg must be lower than Systolic_BP_mmHg")
    if errs: raise ValidationError(errs)
    return clean, str(pid).strip()

EGFR_BINS = [(-np.inf, 15, "G5 (<15)"), (15, 30, "G4 (15-29)"), (30, 45, "G3b (30-44)"), (45, 60, "G3a (45-59)"), (60, 90, "G2 (60-89)"), (90, np.inf, "G1 (>=90)")]
def derive_features(clean: dict) -> dict:
    """Same deterministic formulas as Phase 6."""
    d = dict(clean)
    d["MAP_mmHg"] = round((d["Systolic_BP_mmHg"] + 2 * d["Diastolic_BP_mmHg"]) / 3, 1)
    d["Pulse_Pressure_mmHg"] = d["Systolic_BP_mmHg"] - d["Diastolic_BP_mmHg"]
    d["eGFR_Category"] = next(lab for lo, hi, lab in EGFR_BINS if lo <= d["eGFR_mL_min_1_73m2"] < hi)
    return d

def to_frame(d: dict) -> pd.DataFrame:
    return pd.DataFrame([d])

def load_image_tensor(image):
    """image: file path, bytes, or file-like. Returns float32 (224,224,3) in [-1,1], identical to training (grayscale -> resize -> RGB -> scale)."""
    import tensorflow as tf
    from PIL import Image, UnidentifiedImageError
    if image is None: raise ValidationError(["Ultrasound image is missing"])
    try:
        raw = Path(image).read_bytes() if isinstance(image, (str, Path)) else (image if isinstance(image, (bytes, bytearray)) else image.read())
        im = Image.open(io.BytesIO(raw)); fmt = im.format; im.verify(); im = Image.open(io.BytesIO(raw))
    except (UnidentifiedImageError, OSError, AttributeError, FileNotFoundError):
        raise ValidationError(["Ultrasound image is unreadable or not an image file"])
    if fmt not in ALLOWED_IMAGE_FORMATS: raise ValidationError([f"Unsupported image type '{fmt}' (allowed: PNG, JPEG)"])
    a = np.asarray(im.convert("L"), dtype=np.float32)[..., None]
    x = tf.image.resize(a, (IMG_SIZE, IMG_SIZE), method="bilinear")
    return (tf.image.grayscale_to_rgb(x) / 127.5 - 1.0).numpy()
