"""
Fair test of the DIP pipeline: trains the same MobileNetV2 on raw or on Bilateral + CLAHE images.

The report compares raw and CLAHE inputs on a model that only ever saw CLAHE images, so part of
the gain may come from the model being used to CLAHE. Here each input type gets its own model,
trained with the recipe of train_mobilenetv2_local.py. The best epoch is chosen on 10% of the
training set, so the test set is used only once, at the end.

Needs archive/train and archive/test. Existing model files are not touched.

Run with (one process per arm, they can run side by side):
    python notebooks/compare_raw_vs_clahe.py --arm raw
    python notebooks/compare_raw_vs_clahe.py --arm clahe
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for folder in (PROJECT_ROOT, PROJECT_ROOT / "notebooks"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from evaluate_keras_model import CONDITIONS, VARIANTS, load_test_images, predict_classes, prepare
from src.model_tf import EMOTION_CLASSES, remove_random_augmentation
from src.preprocessing import simulate_degradation

IMG_SIZE = 96
BATCH_SIZE = 128
ARMS = {"raw": "Raw", "clahe": "Bilateral+CLAHE"}


def make_dataset(images, labels, shuffle_seed=None) -> tf.data.Dataset:
    x = np.stack(
        [cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR) for img in images]
    )[..., np.newaxis]
    y = tf.keras.utils.to_categorical(labels, len(EMOTION_CLASSES))
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle_seed is not None:
        ds = ds.shuffle(len(x), seed=shuffle_seed)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.map(lambda a, b: (tf.repeat(tf.cast(a, tf.float32), 3, axis=-1), b))
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model():
    """Same architecture as train_mobilenetv2_local.py."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), alpha=0.5, include_top=False, weights="imagenet"
    )
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.06)(x)
    x = layers.RandomZoom(0.06)(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(len(EMOTION_CLASSES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="EmotionMobileNetV2_4Q"), base


def compile_model(model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )


def train(images, labels, seed: int, head_epochs: int, tune_epochs: int):
    """Returns the inference model and its best validation accuracy."""
    tf.keras.utils.set_random_seed(seed)
    idx_train, idx_val = train_test_split(
        np.arange(len(labels)), test_size=0.10, stratify=labels, random_state=seed
    )
    train_ds = make_dataset([images[i] for i in idx_train], labels[idx_train], shuffle_seed=seed)
    val_ds = make_dataset([images[i] for i in idx_val], labels[idx_val])
    classes = np.arange(len(EMOTION_CLASSES))
    weights = compute_class_weight("balanced", classes=classes, y=labels[idx_train])
    class_weight = {i: float(w) for i, w in enumerate(weights)}

    model, base = build_model()
    base.trainable = False
    compile_model(model, 2e-3)
    model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, class_weight=class_weight, verbose=2)

    base.trainable = True
    for layer in base.layers[:-45]:
        layer.trainable = False
    compile_model(model, 3e-4)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=tune_epochs,
        class_weight=class_weight,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        ],
    )
    return remove_random_augmentation(model), max(history.history["val_accuracy"])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "archive")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models" / "experiments")
    parser.add_argument("--head-epochs", type=int, default=4)
    parser.add_argument("--tune-epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=8, help="CPU threads for this process")
    parser.add_argument("--limit", type=int, help="use every n-th image only, for a quick trial")
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)

    train_raw, y_train = load_test_images(args.data_dir / "train")
    test_raw, y_test = load_test_images(args.data_dir / "test")
    if args.limit:
        train_raw, y_train = train_raw[:: args.limit], y_train[:: args.limit]
        test_raw, y_test = test_raw[:: args.limit], y_test[:: args.limit]
    train_images = [prepare(img, ARMS[args.arm]) for img in train_raw]
    test_sets = {
        (condition, variant): [prepare(simulate_degradation(img, mode), variant) for img in test_raw]
        for mode, condition in CONDITIONS.items()
        for variant in VARIANTS
    }
    print(f"Arm: {args.arm} | Train: {len(train_images)} | Test: {len(test_raw)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"raw_vs_clahe_{args.arm}.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trained_on", "seed", "condition", "test_input", "accuracy_percent"])
        for seed in args.seeds:
            start = time.time()
            model, val_acc = train(train_images, y_train, seed, args.head_epochs, args.tune_epochs)
            model.save(args.model_dir / f"mobilenetv2_{args.arm}_seed{seed}.keras")
            for (condition, variant), images in test_sets.items():
                acc = float((predict_classes(model, images) == y_test).mean()) * 100
                writer.writerow([ARMS[args.arm], seed, condition, variant, round(acc, 2)])
                print(f"RESULT {args.arm} seed={seed} | {condition:26s} | {variant:22s} | {acc:.2f}", flush=True)
            f.flush()
            print(f"DONE {args.arm} seed={seed} val={val_acc * 100:.2f} minutes={(time.time() - start) / 60:.1f}", flush=True)


if __name__ == "__main__":
    main()
