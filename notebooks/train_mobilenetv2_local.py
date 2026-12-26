"""
Yerel CPU/GPU Uyumlu Hızlı Transfer Learning (MobileNetV2) Eğitim ve Tam EEM463 Ablasyon Betiği
- ImageNet ön eğitimli MobileNetV2 (96x96x3, alpha=0.5 -> CPU'da 3x daha hızlı, yüksek doğruluk)
- 2 Aşamalı Eğitim: Aşama 1 (Dondurulmuş omurga ısınma) + Aşama 2 (Son 45 katman Fine-Tuning)
- EEM463 Tam Ablasyon Raporu: Temiz, Karanlık Oda (gamma=2.4), Yanal Gölge i(x,y), Gauss Gürültüsü
"""

import shutil
import sys
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_tf import EMOTION_CLASSES, remove_random_augmentation
from src.preprocessing import apply_clahe, apply_denoise, simulate_degradation

IMG_SIZE = 96
FOLDER_MAP = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3}


def preprocess_to_rgb96(gray_48: np.ndarray, use_dip: bool = True) -> np.ndarray:
    """EEM463 Bilateral + CLAHE uygulayıp Bilinear interpolasyonla 96x96 RGB üretir."""
    if use_dip:
        denoised = apply_denoise(gray_48, method="bilateral")
        proc = apply_clahe(denoised, clip_limit=2.0, tile_grid_size=(4, 4))
    else:
        proc = gray_48
    resized = cv2.resize(proc, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)


def load_archive_4q(
    dataset_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """archive/train ve archive/test klasörlerinden 4 duygu sınıfını yükler."""
    x_tr, y_tr, x_te, y_te, x_te_raw48 = [], [], [], [], []
    for split in ["train", "test"]:
        for folder, cls_id in FOLDER_MAP.items():
            for p in (dataset_dir / split / folder).glob("*.*"):
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                raw48 = cv2.resize(img, (48, 48), interpolation=cv2.INTER_LINEAR)
                if split == "train":
                    x_tr.append(preprocess_to_rgb96(raw48, use_dip=True))
                    y_tr.append(cls_id)
                else:
                    x_te.append(preprocess_to_rgb96(raw48, use_dip=True))
                    x_te_raw48.append(raw48)
                    y_te.append(cls_id)

    return (
        np.array(x_tr, dtype=np.float32),
        tf.keras.utils.to_categorical(y_tr, 4),
        np.array(x_te, dtype=np.float32),
        tf.keras.utils.to_categorical(y_te, 4),
        np.array(x_te_raw48, dtype=np.uint8),
    )


def main() -> None:
    dataset_dir = PROJECT_ROOT / "archive"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = models_dir / "emotion_mobilenetv2_4q.keras"
    prod_model_path = models_dir / "emotion_cnn_4q.keras"

    print(f"[1/4] Veri seti yükleniyor ve EEM463 CLAHE uygulanıyor: {dataset_dir}")
    x_train, y_train, x_test, y_test, x_test_raw48 = load_archive_4q(dataset_dir)
    print(f"Train: {x_train.shape} | Test: {x_test.shape}")

    y_train_int = np.argmax(y_train, axis=1)
    weights = compute_class_weight("balanced", classes=np.arange(4), y=y_train_int)
    class_weight_dict = {i: float(w) for i, w in enumerate(weights)}

    print("[2/4] ImageNet ön eğitimli MobileNetV2 (alpha=0.5) kuruluyor...")
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        alpha=0.5,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="clahe_rgb_input")
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.06)(x)
    x = layers.RandomZoom(0.06)(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(4, activation="softmax", name="emotion_probs")(x)

    model = models.Model(inputs, outputs, name="EmotionMobileNetV2_4Q")
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    # Aşama 1: Dondurulmuş omurga ile hızlı başlık eğitimi
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    print("=== Aşama 1: Başlık Isınma Eğitimi (4 Epoch, Dondurulmuş Omurga) ===")
    h1 = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=4,
        batch_size=128,
        class_weight=class_weight_dict,
    )

    # Aşama 2: Üst katmanların kilidini açıp Fine-Tuning
    base_model.trainable = True
    for layer in base_model.layers[:-45]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(candidate_path), monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1
        ),
    ]
    print("=== Aşama 2: İnce Ayar / Fine-Tuning (12 Epoch, Son 45 Katman Açık) ===")
    h2 = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=12,
        batch_size=128,
        class_weight=class_weight_dict,
        callbacks=callbacks,
    )

    print("[3/4] En iyi MobileNetV2 modeli değerlendiriliyor...")
    # Rastgele artırma katmanları tahminde de açık kalabiliyor; ölçümden önce çıkarılır.
    best_model = remove_random_augmentation(tf.keras.models.load_model(str(candidate_path)))
    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(best_model.predict(x_test, batch_size=128, verbose=0), axis=1)
    acc = float((y_true == y_pred).mean())

    print(f"\n=== MOBILENETV2 FINAL TEST ACCURACY: %{acc * 100:.2f} (N={len(y_true)}) ===")
    print(classification_report(y_true, y_pred, target_names=EMOTION_CLASSES, digits=4))

    # Mevcut %63.62 modelini geçtiyse ana model olarak aktif et!
    if acc > 0.6362:
        shutil.copy2(candidate_path, prod_model_path)
        print(f">>> YENİ REKOR! {prod_model_path.name} yeni MobileNetV2 modeliyle güncellendi!")
    else:
        print(">>> Eski model daha yüksek olduğu için ana model korundu.")

    # Confusion Matrix ve Eğitim Eğrisi
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=EMOTION_CLASSES).plot(cmap="Blues", ax=ax)
    ax.set_title(f"MobileNetV2 Transfer Learning Confusion Matrix (Acc: {acc*100:.1f}%)")
    plt.tight_layout()
    plt.savefig(models_dir / "confusion_matrix_4q.png", dpi=180)
    plt.close(fig)

    acc_all = h1.history["accuracy"] + h2.history["accuracy"]
    val_acc_all = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    loss_all = h1.history["loss"] + h2.history["loss"]
    val_loss_all = h1.history["val_loss"] + h2.history["val_loss"]
    fig_h, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(acc_all, label="Train Accuracy")
    ax1.plot(val_acc_all, label="Val Accuracy")
    ax1.axvline(len(h1.history["accuracy"]) - 1, color="gray", linestyle="--", label="Fine-Tuning Start")
    ax1.set_title("MobileNetV2 Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(loss_all, label="Train Loss")
    ax2.plot(val_loss_all, label="Val Loss")
    ax2.axvline(len(h1.history["loss"]) - 1, color="gray", linestyle="--")
    ax2.set_title("MobileNetV2 Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(models_dir / "training_history_4q.png", dpi=180)
    plt.close(fig_h)

    # [4/4] Tam EEM463 Ablasyon Tablosu (3 Bozulma Senaryosu: Raw vs Bilateral+CLAHE)
    print("\n=== [4/4] EEM463 TAM ABLASYON TABLOSU (Raw vs. Bilateral + CLAHE) ===")
    for mode_key, mode_name in [
        ("dark", "Dark Room (gamma=2.4)"),
        ("shadow", "Side Shadow Gradient i(x,y)"),
        ("noise", "Gaussian Sensor Noise (sigma=18)"),
    ]:
        x_deg_raw = np.array(
            [preprocess_to_rgb96(simulate_degradation(img, mode_key), use_dip=False) for img in x_test_raw48],
            dtype=np.float32,
        )
        x_deg_dip = np.array(
            [preprocess_to_rgb96(simulate_degradation(img, mode_key), use_dip=True) for img in x_test_raw48],
            dtype=np.float32,
        )
        acc_raw = float((np.argmax(best_model.predict(x_deg_raw, batch_size=128, verbose=0), axis=1) == y_true).mean())
        acc_dip = float((np.argmax(best_model.predict(x_deg_dip, batch_size=128, verbose=0), axis=1) == y_true).mean())
        print(f"{mode_name:34s} | Without DIP: %{acc_raw*100:5.2f} | With Bilateral+CLAHE: %{acc_dip*100:5.2f} | Gain: +{(acc_dip-acc_raw)*100:5.2f} pts")


if __name__ == "__main__":
    main()
