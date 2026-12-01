RENAL BIOPSY BLEEDING-RISK PROTOTYPE — 60 SYNTHETIC PATIENTS

IMPORTANT:
This is a SOFTWARE/ML PROOF-OF-CONCEPT DATASET ONLY.
All 60 patients and all values/outcomes are synthetic and fictional.
No real NH Hospital patient information is included.
The ultrasound PNGs are schematic demo images, NOT medical ultrasound scans.
Do not use these data for clinical decisions, clinical validation, or medical claims.

PATIENT LINKAGE:
Every file uses the same Patient_ID (P001-P060). This demonstrates the intended
multimodal architecture:
Clinical + Laboratory + Ultrasound + Post-biopsy outcome -> risk model.

FILES:
- master_patient_dataset.csv
- clinical_data.csv
- laboratory_data.csv
- ultrasound_metadata.csv
- bleeding_outcomes.csv
- data_dictionary.csv
- ultrasound_demo_images/ (60 schematic PNGs)
- README.txt

PROTOTYPE RECOMMENDATION:
1. Use clinical + lab fields for the first tabular ML baseline.
2. Use ultrasound_metadata for a first multimodal/fusion prototype.
3. Use the synthetic ultrasound images only to demonstrate upload/UI flow.
4. Later replace them with actual hospital ultrasound images and develop/validate
   a CNN/transfer-learning branch.
5. Use SHAP for explainability of the tabular/fusion model where appropriate.
6. Once NH Hospital provides real linked data, replace all synthetic records and
   perform proper training, validation, and clinical evaluation.

TARGET:
Demo_Bleeding_Risk_Label is a synthetic target for the prototype. It is not a
clinically derived risk score.
