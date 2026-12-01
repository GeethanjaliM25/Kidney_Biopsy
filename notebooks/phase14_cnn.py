import sys, json; sys.path.insert(0, "notebooks")
import numpy as np, pandas as pd, joblib, matplotlib, tensorflow as tf
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from image_pipeline import *

PRETRAINED = False          # set True on a machine with internet access to start from ImageNet weights (sandbox blocks the download)
ALPHA, EPOCHS, LR = 0.5, 100, 1e-3
tf.keras.utils.set_random_seed(SEED)
TARGET, ORDER = "Demo_Bleeding_Risk_Label", ["Low", "Moderate", "High"]
le = joblib.load("models/label_encoder.pkl"); IDX = [int(le.transform([c])[0]) for c in ORDER]
man = pd.read_csv("data/processed/image_manifest.csv"); man["y"] = le.transform(man[TARGET])
P = {s: man[man.Split == s] for s in ("train", "validation", "test")}
ds = {s: make_dataset(d.Split_Path.values, d.y.values, training=(s == "train")) for s, d in P.items()}

base = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, alpha=ALPHA,
                                         weights="imagenet" if PRETRAINED else None)
if not PRETRAINED:   # from-scratch BN on ~5 steps/epoch: default momentum 0.99 leaves inference statistics unconverged
    for l in base.layers:
        if isinstance(l, tf.keras.layers.BatchNormalization): l.momentum = 0.9
inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
x = base(inp, training=None)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
emb = tf.keras.layers.Dense(64, activation="relu", name="embedding")(x)       # <- 64-d embedding used for fusion (Phase 15)
x = tf.keras.layers.Dropout(0.3)(emb)
out = tf.keras.layers.Dense(3, activation="softmax", name="risk")(x)
model = tf.keras.Model(inp, out, name="ultrasound_mobilenetv2")
model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("Params:", f"{model.count_params():,}", "| pretrained:", PRETRAINED)

cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, start_from_epoch=10, restore_best_weights=True, verbose=1),
      tf.keras.callbacks.ModelCheckpoint("models/ultrasound_model.keras", monitor="val_loss", save_best_only=True),
      tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6, verbose=1)]
h = model.fit(ds["train"], validation_data=ds["validation"], epochs=EPOCHS, callbacks=cb, verbose=0)
H = pd.DataFrame(h.history); H.index.name = "epoch"; H.to_csv("reports/cnn_training_history.csv")
best = int(H.val_loss.idxmin())
print(f"Epochs run: {len(H)} | best epoch: {best + 1} | train acc {H.accuracy[best]:.3f} val acc {H.val_accuracy[best]:.3f} | val loss {H.val_loss[best]:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(H.accuracy, label="train"); ax[0].plot(H.val_accuracy, label="validation"); ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot(H.loss, label="train"); ax[1].plot(H.val_loss, label="validation"); ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
ax[1].axvline(best, ls="--", c="gray")
plt.tight_layout(); plt.savefig("reports/cnn_training_curves.png", dpi=130); plt.close()

# evaluation (restored best weights); training split re-evaluated WITHOUT augmentation
res = {}
for s in ("train", "validation", "test"):
    d = P[s]; e = make_dataset(d.Split_Path.values, d.y.values, training=False)
    prob = model.predict(e, verbose=0); pred = prob.argmax(1); y = d.y.values
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    _, rc, _, _ = precision_recall_fscore_support(y, pred, labels=IDX, zero_division=0)
    res[s] = dict(n=len(d), accuracy=accuracy_score(y, pred), precision_macro=p, recall_macro=r, macro_f1=f, high_recall=rc[2],
                  confusion_LowModHigh=confusion_matrix(y, pred, labels=IDX).tolist())
    print(f"{s:10s} n={len(d):2d} acc={res[s]['accuracy']:.3f} macroP={p:.3f} macroR={r:.3f} macroF1={f:.3f} highRecall={rc[2]:.2f}  CM={res[s]['confusion_LowModHigh']}")
json.dump(res, open("reports/cnn_metrics.json", "w"), indent=2)
model.save("models/ultrasound_model.keras")          # final (best-epoch) weights
print("Saved models/ultrasound_model.keras, reports/cnn_training_curves.png, cnn_metrics.json")
