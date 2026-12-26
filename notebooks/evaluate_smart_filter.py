"""
Measures the smart filter (apply_smart_denoise) on the FER-2013 4-quadrant test set.

Uses the models trained by compare_raw_vs_clahe.py and writes reports/smart_filter_seed<N>.csv in
the same format as reports/raw_vs_clahe_*.csv, which already hold the results without the filter.
Adds one condition the report does not have: medium noise (sigma=10), different for every image.

Run with:
    python notebooks/evaluate_smart_filter.py --seed 1
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for folder in (PROJECT_ROOT, PROJECT_ROOT / "notebooks"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from evaluate_keras_model import CONDITIONS, load_test_images, predict_classes, prepare
from src.model_tf import remove_random_augmentation
from src.preprocessing import SMART_NOISE_THRESHOLD, apply_smart_denoise, simulate_degradation

MEDIUM_NOISE = "Medium Noise (sigma=10)"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--seed", type=int, required=True, help="which trained model pair to use")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "archive")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models" / "experiments")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    images, y_true = load_test_images(args.data_dir / "test")
    rng = np.random.default_rng(7)
    medium = [
        np.clip(img.astype(np.float32) + rng.normal(0.0, 10.0, img.shape), 0, 255).astype(np.uint8)
        for img in images
    ]
    conditions = {
        name: [simulate_degradation(img, mode) for img in images] for mode, name in CONDITIONS.items()
    }
    conditions[MEDIUM_NOISE] = medium

    def load(arm: str):
        path = args.model_dir / f"mobilenetv2_{arm}_seed{args.seed}.keras"
        return remove_random_augmentation(tf.keras.models.load_model(str(path)))

    def accuracy(model, inputs) -> float:
        return round(float((predict_classes(model, inputs) == y_true).mean()) * 100, 2)

    raw_model, clahe_model = load("raw"), load("clahe")
    rows = []
    for name, inputs in conditions.items():
        results = [apply_smart_denoise(img) for img in inputs]
        used = np.mean([sigma > SMART_NOISE_THRESHOLD for _, sigma in results]) * 100
        rows.append(["Raw", args.seed, name, "Smart filter", accuracy(raw_model, [r[0] for r in results])])
        print(rows[-1], f"filter used on {used:.1f}% of images", flush=True)
    rows.append(["Raw", args.seed, MEDIUM_NOISE, "Raw", accuracy(raw_model, medium)])
    processed = [prepare(img, "Bilateral+CLAHE") for img in medium]
    rows.append(["Bilateral+CLAHE", args.seed, MEDIUM_NOISE, "Bilateral+CLAHE", accuracy(clahe_model, processed)])
    print(rows[-2], rows[-1], sep="\n")

    with open(args.out_dir / f"smart_filter_seed{args.seed}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trained_on", "seed", "condition", "test_input", "accuracy_percent"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
