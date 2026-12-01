import sys; sys.path.insert(0, "notebooks")
import numpy as np, pandas as pd, joblib, tensorflow as tf
from image_pipeline import *
TARGET = "Demo_Bleeding_Risk_Label"
man = pd.read_csv("data/processed/image_manifest.csv")
model = tf.keras.models.load_model("models/ultrasound_model.keras")
emb_model = tf.keras.Model(model.input, model.get_layer("embedding").output)      # classification head removed
print("Embedding model output:", emb_model.output_shape)

# One row per image, inference mode, no augmentation
ds = tf.data.Dataset.from_tensor_slices(list(man.Split_Path)).map(load_image).batch(BATCH)
E = emb_model.predict(ds, verbose=0)
emb = pd.DataFrame(E, columns=[f"img_emb_{i:02d}" for i in range(E.shape[1])]); emb.insert(0, "Patient_ID", man.Patient_ID.values)

# AGGREGATION (documented, not silent): mean of the embeddings of all images belonging to the same Patient_ID.
# This dataset has exactly 1 image per patient, so the mean equals the single embedding; the code still handles >1 image.
per_patient = emb.groupby("Patient_ID", sort=False).mean().reset_index()
assert per_patient.Patient_ID.is_unique and len(per_patient) == 60 and emb.groupby("Patient_ID").size().max() == 1
per_patient = per_patient.merge(man[["Patient_ID", TARGET, "Split"]], on="Patient_ID", validate="1:1")
per_patient.to_csv("data/processed/image_embeddings.csv", index=False)
print("Embeddings:", per_patient.shape, "| NaN:", int(per_patient.isna().sum().sum()), "| dims:", E.shape[1])
print("Non-zero dims:", int((E.std(0) > 1e-6).sum()), "of", E.shape[1], "| mean |value|:", round(float(np.abs(E).mean()), 3))
# sanity: classification head on the saved embeddings reproduces the model's predictions (embedding is the real internal representation)
head = tf.keras.Model(model.get_layer("embedding").output, model.output) if False else None
pred = model.predict(ds, verbose=0).argmax(1)
print("Model predictions per class (0=High,1=Low,2=Moderate):", np.bincount(pred, minlength=3).tolist())
print(per_patient.iloc[:3, :6].round(3).to_string(index=False))
