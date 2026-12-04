# AI-Driven Data-Fusion Framework for Pre-Biopsy Bleeding Risk Stratification in Renal Disease Patients.

> **Prototype using available dataset. Not for clinical decision-making.**
> The dataset is **synthetic**. The current results demonstrate technical feasibility of the proposed pipeline and are not evidence of clinical effectiveness.
> The system is a risk-stratification / decision-support prototype. It does **not** decide whether a biopsy should be performed.

## 1. Problem statement
Percutaneous renal biopsy carries a risk of bleeding. This project builds a prototype that combines clinical, laboratory, structured ultrasound and ultrasound-image information to stratify **pre-biopsy** bleeding risk as **Low / Moderate / High**, with feature-level explanations.

## 2. Objectives
Audit and link the multimodal data by Patient_ID; avoid post-biopsy leakage; compare tabular ML models; build an ultrasound CNN branch; fuse all modalities; explain predictions with SHAP; expose the model through a FastAPI backend and a web frontend.

## 3. Dataset description (REAL vs SYNTHETIC vs DEMO)
| Item | Nature |
|---|---|
| 60 patients, clinical / laboratory / structured-ultrasound / outcome CSVs, master file, data dictionary | **SYNTHETIC** (stated in the dataset README) |
| 60 PNG ultrasound images (256x256 grayscale, one per patient) | **DEMO**: schematic drawings (ellipse "kidney" on noise), not real ultrasound |
| Target `Demo_Bleeding_Risk_Label` (Low/Moderate/High, 20 each) | **SYNTHETIC prototype label**, not clinically derived and not the post-biopsy bleeding grade |
No REAL patient data is used anywhere.

## 4. Data linkage
All five CSVs contain the same 60 Patient_IDs (P001-P060), no duplicates. Images are linked by filename `P###_ultrasound_demo.png`. 60/60 patients have clinical, lab, structured ultrasound, image and target. Linkage table: `data/processed/patient_linkage_table.csv`. `master_patient_dataset.csv` equals the merge of the separate files (0 mismatches); the pipeline builds from the separate files with strict 1:1 merges.

## 5. Data preprocessing and leakage control
* `Demo_US_Risk_Features` is an exact copy of the target for 60/60 patients: **excluded (leakage)**.
* Post-biopsy variables excluded: `Post_Biopsy_Bleeding_Grade`, `Bleeding_Onset`, `Transfusion_Required`, `Intervention_Required`, `Additional_Hospital_Days`. `Biopsy_Attempts` (intra-procedural) also excluded. `Patient_ID` and the constant `Biopsy_Type` are not features. Outcomes are kept separately in `data/processed/outcome_analysis.csv`.
* Checks found no missing values, duplicates, whitespace/case variants or impossible values. One IQR outlier (`aPTT_seconds`=46.7, P001) was flagged and kept.
* Derived (deterministic, pre-biopsy only): `MAP_mmHg`, `Pulse_Pressure_mmHg`, `eGFR_Category` (KDIGO). BMI is not possible (no height/weight).
* 25 features -> patient-level 80/20 stratified split (`random_state=42`: 48 train / 12 test, 4 per class in test) **before** fitting; ColumnTransformer (median+StandardScaler; most-frequent+OneHot) fitted on train only -> 45 processed columns.

## 6. EDA / target
Perfectly balanced (20/20/20). The label differs from the post-biopsy grade. `Renal_Vascularity`, `eGFR_Category` and several labs separate the classes almost perfectly, because the labels were synthetically generated.

## 7. Machine-learning models
Eight baselines (Logistic Regression, Random Forest, Decision Tree, SVM, KNN, Gradient Boosting, XGBoost, MLP): **all scored 100% on the 12 test patients**, so the test set cannot rank them. Repeated stratified CV on the 48 training patients: LR/SVM/KNN/MLP/RF macro F1 1.00; Decision Tree 0.92, Gradient Boosting 0.91, XGBoost 0.90. Small grids were tuned with stratified CV; for LR/SVM/RF every combination tied, so tuned parameters are not meaningfully "optimal". **Selected tabular model: Logistic Regression (C=0.1)**: tied for best on the available data and chosen for stability and interpretability (not claimed to be medically best).

## 8. Ultrasound preprocessing and deep-learning model
Grayscale -> resize 224x224 -> 3 channels -> scale [-1,1]. Training augmentation only: small rotation (~7 deg), 4% shift, 5% zoom; **no flips**, no brightness jitter. Patient-level image split 39/9/12 (train/validation/test). Model: MobileNetV2 (width 0.5) + global average pooling + 64-unit embedding + softmax, trained **from random initialisation** (ImageNet weights could not be downloaded in the build environment; set `PRETRAINED = True` in `notebooks/phase14_cnn.py` to use them). Result on the 12 test images: accuracy 1.00. The images encode the label by construction (an untrained pixel-level logistic regression also reaches 1.00), so this shows the pipeline works, not ultrasound-interpretation ability.

## 9. Data fusion
Feature-level concatenation: clinical+lab (37 dims) + structured ultrasound (8) + image features. Two image feature types were evaluated: (A) the 64-d embedding of a CNN trained on the same patients, and (B) **out-of-fold** CNN class probabilities. Variant A looked better only because its embeddings were over-clean for training patients (leakage-like); SHAP showed it carried 66.6% of all attribution. **The deployed model uses variant B**: at inference the class probabilities of 5 fold-CNNs are averaged into 3 image features, then a Logistic Regression fuses them with the tabular features. Image share of attribution drops to 19.5% and clinical/laboratory features matter. Image aggregation: mean over a patient's images (exactly 1 image per patient here).

| System (Logistic Regression, same split) | Test acc. | Test macro F1 | High recall | CV log loss |
|---|---|---|---|---|
| 1. Clinical + Lab | 1.00 | 1.00 | 1.00 | 0.237 |
| 2. + Structured ultrasound | 1.00 | 1.00 | 1.00 | 0.211 |
| 3. Full fusion (out-of-fold image probs) | 1.00 | 1.00 | 1.00 | 0.143 |
Classification metrics are tied at the ceiling, so **adding ultrasound/image did not improve classification**. Probabilities become more confident with more modalities, which is expected because the ultrasound/image data were generated from the label.

## 10. SHAP explainability
Exact linear SHAP on the deployed fusion model (log-odds units; additivity verified). The 3 image columns are grouped as "Ultrasound image (CNN)" and one-hot columns are grouped back to their original feature. Outputs: `reports/shap/` (global bar, High-class summary, waterfall plots for two test patients, global importance CSV). SHAP shows contribution to the model's prediction; **it does not prove causation**.

## 11. Backend (FastAPI)
`backend/main.py` loads saved models at startup (never retrains). Endpoints: `GET /`, `GET /health`, `GET /schema`, `POST /predict` (JSON, tabular-only), `POST /predict-with-image` (multipart `patient_json` + `image`), `POST /explain`. Invalid input returns HTTP 422 with a list of clear errors (missing fields, out-of-range values such as INR, unknown categories, missing/corrupt/wrong-type image). `backend/prediction.py::predict_bleeding_risk(patient_data, ultrasound_image)` returns patient_id, predicted_risk, probabilities (Low/Moderate/High) and top contributing features.

## 12. Frontend
Plain HTML/CSS/JavaScript in `frontend/` (no build step, no Streamlit), served by the backend at `/ui/`. It can also run standalone (`cd frontend && npm start`, then open http://localhost:5173) while the backend runs on port 8000; there is no build step and `package.json` only provides the start script. Sections: Patient Information, Clinical Data, Laboratory Data, Ultrasound Data, Ultrasound Image Upload, Prediction, Risk Probability, SHAP Explanation, plus the visible prototype warning. Two demo patients can be loaded with one click.

## 13. How to run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
# open http://localhost:8000/ui/      (API docs: http://localhost:8000/docs)
```
Reproduce the pipeline (from the project root, in order): `python notebooks/phase1_2_audit.py`, `phase3_4_target_leakage.py`, `phase5_6_cleaning_features.py`, `phase7_8_split_preprocess.py`, `phase9_baseline_ml.py`, `phase10_tuning.py`, `phase11_model_selection.py`, `phase12_image_dataset.py`, `phase13_image_preprocessing.py`, `phase14_cnn.py`, `phase15_embeddings.py`, `phase15c_save_fold_cnns.py` (about 13 min), `phase16_17_fusion.py`, `phase18_compare_systems.py`, `phase20a_rebuild_fusion.py`. Tests: `phase20b_test_predictor.py`, `phase24_api_tests.py`. The notebooks `01`-`07` bundle the same scripts. Put the raw dataset ZIP in `data/raw/` first.

## 14. Model files (`models/`)
| File | Purpose |
|---|---|
| `fusion_model.pkl`, `fusion_feature_names.pkl` | deployed fusion classifier (Logistic Regression) and its 48 input names |
| `clinlab_preprocessor.pkl`, `structured_us_preprocessor.pkl`, `image_probs_scaler.pkl` | fitted preprocessing for the three fusion blocks |
| `ultrasound_fold_1..5.keras` | 5 CNNs whose averaged probabilities are the image features |
| `label_encoder.pkl` | class order High, Low, Moderate (internal) |
| `tabular_model.pkl`, `preprocessor.pkl`, `processed_feature_names.pkl` | tabular-only model (used by `/predict` when no image is supplied) |
| `ultrasound_model.keras` | single reference CNN (Phase 14; not used at inference) |
| `feature_names.pkl` | raw input fields, derived features, tabular processed names, fusion feature names |
| `shap_artifacts.pkl`, `input_schema.json`, `feature_groups.json` | SHAP background data, accepted fields/categories/ranges, feature groups |
| `tuned_candidates.pkl`, `archive_variant_A/` | tuned classifiers; archived embedding-based fusion (not deployed) |

## 15. Limitations
Synthetic data and schematic images; 60 patients (12-patient test set; one patient = 8.3 points); perfectly separable labels so every model scores ~100%; the label is not a real outcome; no external or clinical validation; CNN trained from scratch; out-of-fold CNN accuracy over development patients was 0.958 (imperfect, honest estimate); BatchNorm and early-stopping settings were adjusted after failed first runs (using validation behaviour, not test results); the 12-patient test set was also used for reporting only, but model/feature choices were made with awareness of its tiny size. Not validated for clinical use.

## 16. Future work
Real, de-identified multi-centre data with true post-biopsy outcomes and clinically defined risk labels; real ultrasound images and a pretrained/fine-tuned backbone; nested cross-validation; calibration analysis; prospective validation and clinical review; formal handling of missing inputs in the UI.
