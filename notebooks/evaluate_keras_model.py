"""
Re-measures a trained Keras model (scratch CNN or MobileNetV2) on the FER-2013 4-quadrant test set.

Why: the saved models store training=True on RandomFlip/Rotation/Zoom. Keras 3.15.1 (used for the
report) ignores it, but Keras 3.16.0 applies it during prediction, which makes results random.
This script measures the model without those layers, so the result does not depend on the Keras
version, and also reports the "as saved" accuracy on the installed version.

Needs archive/test/{angry,happy,neutral,sad}. Nothing is trained and no model file is changed.

Run with:
    python notebooks/evaluate_keras_model.py
    python notebooks/evaluate_keras_model.py --model path/to/other_model.keras
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_tf import DATASET_FOLDER_TO_CLASS, EMOTION_CLASSES, remove_random_augmentation
from src.preprocessing import run_dip_pipeline, simulate_degradation, to_grayscale

CONDITIONS = {
    "none": "Clean",
    "dark": "Dark Room (gamma=2.4)",
    "shadow": "Side Shadow i(x,y)",
    "noise": "Gaussian Noise (sigma=18)",
}
VARIANTS = ["Raw", "Bilateral+CLAHE", "Bilateral+Gamma+CLAHE"]


def load_test_images(test_dir: Path):
    images, labels = [], []
    for folder, class_name in DATASET_FOLDER_TO_CLASS.items():
        for path in sorted((test_dir / folder).glob("*.*")):
            img = cv2.imread(str(path))
            if img is None:
                continue
            gray = to_grayscale(img)
            images.append(cv2.resize(gray, (48, 48), interpolation=cv2.INTER_LINEAR))
            labels.append(EMOTION_CLASSES.index(class_name))
    return images, np.array(labels)


def prepare(gray48: np.ndarray, variant: str) -> np.ndarray:
    if variant == "Raw":
        return gray48
    return run_dip_pipeline(gray48, use_adaptive_gamma="Gamma" in variant)["clahe_final"]


def to_batch(images, input_shape) -> np.ndarray:
    """Same input format as EmotionClassifierTF.predict, for many images at once."""
    _, height, width, channels = input_shape
    resized = np.stack(
        [cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR) for img in images]
    ).astype(np.float32)
    if channels == 3:
        return np.repeat(resized[..., np.newaxis], 3, axis=-1)
    return resized[..., np.newaxis] / 255.0


def predict_classes(model, images) -> np.ndarray:
    batch = to_batch(images, model.input_shape)
    return np.argmax(model.predict(batch, batch_size=128, verbose=0), axis=1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "emotion_cnn_4q.keras")
    parser.add_argument("--test-dir", type=Path, default=PROJECT_ROOT / "archive" / "test")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    missing = [f for f in DATASET_FOLDER_TO_CLASS if not (args.test_dir / f).is_dir()]
    if missing:
        sys.exit(f"Dataset not found: {args.test_dir} is missing {', '.join(missing)}/")

    images, y_true = load_test_images(args.test_dir)
    counts = np.bincount(y_true, minlength=len(EMOTION_CLASSES))
    if counts.min() == 0:
        sys.exit(f"Every class needs at least one image, found: {dict(zip(EMOTION_CLASSES, counts))}")

    saved_model = tf.keras.models.load_model(str(args.model))
    model = remove_random_augmentation(saved_model)
    print(f"Model: {saved_model.name} | Test images: {len(images)} (the report uses 5212)")

    rows = []
    for mode, condition in CONDITIONS.items():
        degraded = [simulate_degradation(img, mode) for img in images]
        for variant in VARIANTS:
            y_pred = predict_classes(model, [prepare(img, variant) for img in degraded])
            rows.append([condition, variant, round(float((y_pred == y_true).mean()) * 100, 2)])
            if mode == "none" and variant == "Bilateral+CLAHE":
                print("\n=== Clean test set, Bilateral + CLAHE ===")
                print(classification_report(
                    y_true, y_pred, labels=range(len(EMOTION_CLASSES)),
                    target_names=EMOTION_CLASSES, digits=4, zero_division=0,
                ))

    # Five repeats, because the model as saved gives a different answer every time.
    clean_dip = [prepare(img, "Bilateral+CLAHE") for img in images]
    as_saved = [float((predict_classes(saved_model, clean_dip) == y_true).mean()) * 100 for _ in range(5)]

    print(f"{'Condition':28s}" + "".join(f"{v:>24s}" for v in VARIANTS))
    for condition in CONDITIONS.values():
        scores = [row[2] for row in rows if row[0] == condition]
        print(f"{condition:28s}" + "".join(f"{s:>23.2f}%" for s in scores))
    print(f"\nAs saved (random layers on), clean, 5 runs: {min(as_saved):.2f}% - {max(as_saved):.2f}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"evaluation_{saved_model.name}.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "preprocessing", "accuracy_percent"])
        writer.writerows(rows)
        writer.writerows(["Clean, as saved (random layers on)", "Bilateral+CLAHE", round(a, 2)] for a in as_saved)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
