"""Shared image pipeline (Phase 13). Reused by the CNN training script and, later, the backend."""
import os; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, tensorflow as tf
IMG_SIZE, BATCH, SEED = 224, 8, 42

def load_image(path, label=None):
    """Read PNG as 1-channel -> float -> resize 224x224 -> 3 channels -> scale to [-1, 1] (MobileNetV2 convention)."""
    img = tf.io.decode_png(tf.io.read_file(path), channels=1)
    img = tf.image.resize(tf.cast(img, tf.float32), (IMG_SIZE, IMG_SIZE), method="bilinear")
    img = tf.image.grayscale_to_rgb(img) / 127.5 - 1.0
    return img if label is None else (img, label)

# Realistic, mild augmentation ONLY. No horizontal flip (laterality is clinically meaningful), no colour/brightness jitter
# (echogenicity/brightness carries information), tiny zoom (apparent organ size carries information).
def make_augmenter():
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.02, fill_mode="reflect", seed=SEED),            # about +-7 degrees
        tf.keras.layers.RandomTranslation(0.04, 0.04, fill_mode="reflect", seed=SEED),   # up to 4% shift
        tf.keras.layers.RandomZoom(0.05, fill_mode="reflect", seed=SEED),                # +-5%
    ], name="augment")

def make_dataset(paths, labels, training):
    ds = tf.data.Dataset.from_tensor_slices((list(paths), np.asarray(labels, dtype="int32")))
    if training: ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH)
    if training:
        aug = make_augmenter(); ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)       # validation/test: never augmented
