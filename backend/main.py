"""FastAPI backend. Loads the saved models once at startup; never retrains. Run from the project root:
   uvicorn backend.main:app --reload --port 8000     (UI at http://localhost:8000/ui/)"""
import json, sys, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastapi import Body, FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from preprocessing import DISCLAIMER, ValidationError, load_schema
from prediction import BleedingRiskPredictor

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Pre-biopsy bleeding-risk stratification (prototype)", version="1.0",
              description=DISCLAIMER + " Risk stratification / decision support only; it does not decide whether a biopsy should be performed.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
STATE = {"predictor": None}; LOCK = threading.Lock()          # TF inference guarded by a lock

@app.on_event("startup")
def load_models():
    STATE["predictor"] = BleedingRiskPredictor()               # loads the saved preprocessors/classifiers; CNNs load on first image request

def predictor() -> BleedingRiskPredictor:
    if STATE["predictor"] is None: STATE["predictor"] = BleedingRiskPredictor()
    return STATE["predictor"]

@app.exception_handler(ValidationError)
async def validation_handler(_: Request, exc: ValidationError):
    return JSONResponse(status_code=422, content={"detail": {"message": "Input validation failed", "errors": exc.errors}})

def parse_patient(text: str) -> dict:
    try: d = json.loads(text)
    except (json.JSONDecodeError, TypeError): raise ValidationError(["patient_json is not valid JSON"])
    if not isinstance(d, dict): raise ValidationError(["patient_json must be a JSON object"])
    return d

async def read_image(image: UploadFile | None):
    if image is None or not image.filename: return None
    data = await image.read(); return data if data else None

@app.get("/")
def root():
    return {"service": app.title, "version": app.version, "disclaimer": DISCLAIMER,
            "endpoints": {"GET /health": "status", "GET /schema": "accepted fields, categories, ranges",
                          "POST /predict": "JSON patient data -> tabular-only prediction (no image)",
                          "POST /predict-with-image": "multipart: patient_json + image -> full multimodal prediction",
                          "POST /explain": "same inputs as /predict-with-image (image optional) -> SHAP explanation focus"},
            "ui": "/ui/"}

@app.get("/health")
def health():
    p = STATE["predictor"]
    return {"status": "ok" if p else "loading", "models_loaded": p is not None,
            "image_models_loaded": bool(p and p._folds is not None), "classes": ["Low", "Moderate", "High"]}

@app.get("/schema")
def schema(): return load_schema()

@app.post("/predict")
def predict(patient: dict = Body(...)):
    with LOCK: return predictor().predict_tabular_only(patient)

@app.post("/predict-with-image")
async def predict_with_image(patient_json: str = Form(...), image: UploadFile | None = File(None)):
    patient, img = parse_patient(patient_json), await read_image(image)
    with LOCK: return predictor().predict_with_image(patient, img)

@app.post("/explain")
async def explain(patient_json: str = Form(...), image: UploadFile | None = File(None)):
    patient, img = parse_patient(patient_json), await read_image(image)
    with LOCK: r = predictor().predict_with_image(patient, img) if img is not None else predictor().predict_tabular_only(patient)
    return {"patient_id": r["patient_id"], "predicted_risk": r["predicted_risk"], "probabilities": r["probabilities"], "model": r["model"],
            "explanation": r["top_contributing_features"],
            "note": "SHAP values are log-odds contributions of each feature group to the predicted class score under this model. "
                    "They describe the model's behaviour and association, not causation.", "disclaimer": DISCLAIMER}

if (ROOT / "frontend").exists():
    app.mount("/ui", StaticFiles(directory=str(ROOT / "frontend"), html=True), name="ui")
