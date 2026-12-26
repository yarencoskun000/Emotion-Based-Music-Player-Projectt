# %% [markdown]
# # Üye 3: FER-2013 + Microsoft FERPlus (MIT) — 4 Bölgeli TensorFlow CNN Eğitimi ve Ablasyon Deneyi
#
# Bu betik hem **Google Colab** hücreleri olarak (`# %%` bloklarıyla) hem de doğrudan terminalden çalıştırılabilir.
#
# **Desteklenen 2 Açık Kaynak Veri Biçimi:**
# 1. **Klasör Biçimi (`msambare/fer2013` Kaggle):** `train/{angry,happy,neutral,sad}` ve `test/{angry,happy,neutral,sad}`
# 2. **CSV + FERPlus Biçimi (`fer2013.csv` + Microsoft `fer2013new.csv` MIT Lisansı):** 10 etiketleyicinin oylarıyla temizlenmiş etiketler!

# %%
import os
import sys
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight

# Proje kök dizinini Python yoluna ekle
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_tf import EMOTION_CLASSES, build_emotion_cnn_4q, remove_random_augmentation
from src.preprocessing import apply_clahe, apply_denoise, simulate_degradation

# Alfabetik sıra: 0=Angry, 1=Happy, 2=Relaxed (neutral), 3=Sad
FOLDER_MAP = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3}


# %%
def preprocess_for_training(gray_48: np.ndarray, use_dip: bool = True) -> np.ndarray:
    """EEM463 Ön İşleme: Bilateral Gürültü Filtresi + CLAHE."""
    if not use_dip:
        return gray_48
    denoised = apply_denoise(gray_48, method="bilateral")
    return apply_clahe(denoised, clip_limit=2.0, tile_grid_size=(4, 4))


def load_from_kaggle_folders(
    dataset_dir: Path, use_dip: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Kaggle 'msambare/fer2013' klasör yapısından (train/ ve test/) yalnızca
    4 hedef duyguyu (angry, happy, neutral->Relaxed, sad) okur.
    """
    splits = {}
    for split_name in ["train", "test"]:
        images, labels = [], []
        split_path = dataset_dir / split_name
        for folder_name, class_idx in FOLDER_MAP.items():
            class_dir = split_path / folder_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Klasör bulunamadı: {class_dir}")
            for img_path in class_dir.glob("*.*"):
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, (48, 48), interpolation=cv2.INTER_LINEAR)
                img = preprocess_for_training(img, use_dip=use_dip)
                images.append(img)
                labels.append(class_idx)
        x_arr = np.array(images, dtype=np.float32)[..., np.newaxis] / 255.0
        y_arr = tf.keras.utils.to_categorical(labels, num_classes=4)
        splits[split_name] = (x_arr, y_arr)
    return splits["train"][0], splits["train"][1], splits["test"][0], splits["test"][1]


def load_from_ferplus_csv(
    fer2013_csv: Path, ferplus_new_csv: Path, use_dip: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Orijinal fer2013.csv piksellerini Microsoft FERPlus (MIT Lisanslı fer2013new.csv)
    çoklu oylama etiketleriyle birleştirir ve 4 ana bölgeye filtreler.
    """
    df_pix = pd.read_csv(fer2013_csv)
    df_plus = pd.read_csv(ferplus_new_csv)
    df_plus.columns = [c.strip().lower() for c in df_plus.columns]

    # FERPlus sütun adları -> 4 bölge indeks eşlemesi
    ferplus_cols = ["anger", "happiness", "neutral", "sadness"]
    all_emotion_cols = [
        "neutral", "happiness", "surprise", "sadness",
        "anger", "disgust", "fear", "contempt",
    ]

    x_train, y_train, x_test, y_test = [], [], [], []
    for idx, row in df_plus.iterrows():
        votes_all = row[all_emotion_cols].values.astype(np.float32)
        total_votes = votes_all.sum()
        if total_votes <= 0:
            continue

        # Baskın oy bizim 4 hedef sınıftan birinde mi ve en az %50 uzlaşı var mı?
        best_global_col = all_emotion_cols[int(np.argmax(votes_all))]
        if best_global_col not in ferplus_cols:
            continue
        if (votes_all.max() / total_votes) < 0.50:
            continue

        target_idx = ferplus_cols.index(best_global_col)
        pixels_str = df_pix.loc[idx, "pixels"]
        img = np.fromstring(pixels_str, dtype=np.uint8, sep=" ").reshape(48, 48)
        img = preprocess_for_training(img, use_dip=use_dip)

        usage = str(row.get("usage", df_pix.loc[idx, "Usage"])).strip()
        if usage == "Training":
            x_train.append(img)
            y_train.append(target_idx)
        else:
            x_test.append(img)
            y_test.append(target_idx)

    x_tr = np.array(x_train, dtype=np.float32)[..., np.newaxis] / 255.0
    y_tr = tf.keras.utils.to_categorical(y_train, num_classes=4)
    x_te = np.array(x_test, dtype=np.float32)[..., np.newaxis] / 255.0
    y_te = tf.keras.utils.to_categorical(y_test, num_classes=4)
    return x_tr, y_tr, x_te, y_te


# %%
def train_and_evaluate(
    data_dir: Path,
    output_model_path: Path,
    epochs: int = 35,
    batch_size: int = 64,
) -> None:
    """Modeli eğitir, Confusion Matrix çizer ve Karanlık Işık Ablasyon testi yapar."""
    fer2013_csv = data_dir / "fer2013.csv"
    ferplus_csv = data_dir / "fer2013new.csv"

    if fer2013_csv.exists() and ferplus_csv.exists():
        print("[Bilgi] FER-2013 + Microsoft FERPlus (MIT) CSV verisi yükleniyor...")
        x_train, y_train, x_test_dip, y_test = load_from_ferplus_csv(
            fer2013_csv, ferplus_csv, use_dip=True
        )
        _, _, x_test_raw, _ = load_from_ferplus_csv(
            fer2013_csv, ferplus_csv, use_dip=False
        )
    else:
        print(f"[Bilgi] Kaggle FER-2013 klasör verisi yükleniyor: {data_dir}")
        x_train, y_train, x_test_dip, y_test = load_from_kaggle_folders(
            data_dir, use_dip=True
        )
        _, _, x_test_raw, _ = load_from_kaggle_folders(data_dir, use_dip=False)

    print(f"Eğitim verisi: {x_train.shape} | Test verisi: {x_test_dip.shape}")

    # Sınıf dengesizliğini telafi etmek için otomatik class_weight
    y_train_int = np.argmax(y_train, axis=1)
    weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(4), y=y_train_int
    )
    class_weight_dict = {i: float(w) for i, w in enumerate(weights)}
    print("Sınıf Ağırlıkları:", class_weight_dict)

    model = build_emotion_cnn_4q(input_shape=(48, 48, 1), num_classes=4)
    model.summary()

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(output_model_path), monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test_dip, y_test),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
    )

    # Eğitim ve doğrulama eğrilerini (Accuracy & Loss) rapor için kaydet
    fig_h, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history.history["accuracy"], label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("4-Quadrant CNN Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history["loss"], label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title("4-Quadrant CNN Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    hist_path = output_model_path.parent / "training_history_4q.png"
    plt.savefig(hist_path, dpi=180)
    print(f"Eğitim grafiği kaydedildi: {hist_path}")

    # Rastgele artırma katmanları tahminde de açık kalabiliyor; ölçümden önce çıkarılır.
    model = remove_random_augmentation(model)
    model.compile(loss="categorical_crossentropy", metrics=["accuracy"])

    # 1. Standart CLAHE Test Değerlendirmesi ve Confusion Matrix
    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(model.predict(x_test_dip, verbose=0), axis=1)
    print("\n=== 4 Sınıflı Test Sonuçları (Bilateral + CLAHE) ===")
    print(classification_report(y_true, y_pred, target_names=EMOTION_CLASSES, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=EMOTION_CLASSES).plot(cmap="Blues", ax=ax)
    ax.set_title("4-Quadrant Emotion Confusion Matrix (CLAHE + CNN)")
    plt.tight_layout()
    cm_path = output_model_path.parent / "confusion_matrix_4q.png"
    plt.savefig(cm_path, dpi=180)
    print(f"Confusion Matrix kaydedildi: {cm_path}")

    # 2. EEM463 Ablasyon Deneyi: Karanlık Ortamda Ön İşlemesiz vs. CLAHE'li Başarım
    dark_raw_imgs, dark_clahe_imgs = [], []
    for raw_sample in (x_test_raw[..., 0] * 255.0).astype(np.uint8):
        dark = simulate_degradation(raw_sample, mode="dark")
        dark_raw_imgs.append(dark)
        dark_clahe_imgs.append(preprocess_for_training(dark, use_dip=True))

    x_dark_raw = np.array(dark_raw_imgs, dtype=np.float32)[..., np.newaxis] / 255.0
    x_dark_clahe = np.array(dark_clahe_imgs, dtype=np.float32)[..., np.newaxis] / 255.0

    _, acc_dark_raw = model.evaluate(x_dark_raw, y_test, verbose=0)
    _, acc_dark_clahe = model.evaluate(x_dark_clahe, y_test, verbose=0)
    print("\n=== EEM463 ABLASYON SONUCU (Karanlık Ortam Simülasyonu gamma=2.4) ===")
    print(f"Ön İşlemesiz Doğruluk : %{acc_dark_raw * 100:.2f}")
    print(f"Bilateral + CLAHE İle : %{acc_dark_clahe * 100:.2f}")


if __name__ == "__main__":
    archive_dir = PROJECT_ROOT / "archive"
    default_data = archive_dir if archive_dir.exists() else (PROJECT_ROOT / "data" / "fer2013")
    default_out = PROJECT_ROOT / "models" / "emotion_cnn_4q.keras"
    train_and_evaluate(default_data, default_out, epochs=25, batch_size=64)
