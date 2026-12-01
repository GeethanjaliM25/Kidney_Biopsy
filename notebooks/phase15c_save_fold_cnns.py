"""Leakage-aware image features: out-of-fold CNN class probabilities.
5-fold stratified CV over the 48 development patients (39 train + 9 validation). Each fold CNN is trained on ~38 patients with a
FIXED epoch budget and NO early stopping on the held-out fold (so fold selection cannot leak). Held-out probabilities = OOF features.
Test patients (never seen by any CNN) get the average probability of the 5 fold models."""
import sys, time; sys.path.insert(0, "notebooks")
import numpy as np, pandas as pd, joblib, tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from image_pipeline import *
EPOCHS, ALPHA = 35, 0.5
TARGET = "Demo_Bleeding_Risk_Label"
le = joblib.load("models/label_encoder.pkl")
man = pd.read_csv("data/processed/image_manifest.csv"); man["y"] = le.transform(man[TARGET])
dev, test = man[man.Split != "test"].reset_index(drop=True), man[man.Split == "test"].reset_index(drop=True)
assert len(dev) == 48 and len(test) == 12

def build():
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, alpha=ALPHA, weights=None)
    for l in base.layers:
        if isinstance(l, tf.keras.layers.BatchNormalization): l.momentum = 0.9
    i = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3)); x = tf.keras.layers.GlobalAveragePooling2D()(base(i))
    x = tf.keras.layers.Dense(64, activation="relu", name="embedding")(x); x = tf.keras.layers.Dropout(0.3)(x)
    m = tf.keras.Model(i, tf.keras.layers.Dense(3, activation="softmax")(x))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"]); return m

oof = np.zeros((len(dev), 3)); tprob = np.zeros((len(test), 3)); log = []
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
ds_test = make_dataset(test.Split_Path.values, test.y.values, training=False)
for k, (a, b) in enumerate(skf.split(dev, dev.y)):
    t = time.time(); tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED + k)
    m = build(); trn = make_dataset(dev.Split_Path.values[a], dev.y.values[a], training=True)
    m.fit(trn, epochs=EPOCHS, verbose=0, callbacks=[tf.keras.callbacks.ReduceLROnPlateau("loss", factor=0.5, patience=8, min_lr=1e-6)])
    oof[b] = m.predict(make_dataset(dev.Split_Path.values[b], dev.y.values[b], training=False), verbose=0)
    tprob += m.predict(ds_test, verbose=0) / 5
    m.save(f"models/ultrasound_fold_{k+1}.keras")          # kept for deployment: new patients get the mean of the 5 fold models
    acc = (oof[b].argmax(1) == dev.y.values[b]).mean(); log.append(acc)
    print(f"fold {k+1}: train={len(a)} heldout={len(b)} heldout acc={acc:.3f} ({time.time()-t:.0f}s)", flush=True)
cls = [f"ImgP_{c}" for c in le.classes_]            # order follows label_encoder: High, Low, Moderate
out = pd.concat([pd.DataFrame(oof, columns=cls).assign(Patient_ID=dev.Patient_ID.values, Source="OOF"),
                 pd.DataFrame(tprob, columns=cls).assign(Patient_ID=test.Patient_ID.values, Source="TestAvg5")])
out.to_csv("data/processed/image_oof_probs.csv", index=False)
print("OOF accuracy over 48 dev patients:", round((oof.argmax(1) == dev.y.values).mean(), 3),
      "| test accuracy (avg of 5 fold models):", round((tprob.argmax(1) == test.y.values).mean(), 3), flush=True)
print("DONE", flush=True)
