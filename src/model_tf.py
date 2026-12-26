"""
Üye 3 Sorumluluk Modülü: TensorFlow / Keras 4-Sınıflı Duygu Sınıflandırma Modeli
- Sınıflar (Faz 1 Russell 4 Bölgesi): Angry (0), Happy (1), Relaxed (2), Sad (3)
  Not: Veri setindeki ['angry', 'happy', 'neutral', 'sad'] alfabetik sırası ile
  ['Angry', 'Happy', 'Relaxed', 'Sad'] alfabetik sırası birebir aynıdır (0, 1, 2, 3).
- Çıkışta Softmax olasılıklarından 'Baskın Duygu' (argmax) seçilir.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

EMOTION_CLASSES = ["Angry", "Happy", "Relaxed", "Sad"]
DATASET_FOLDER_TO_CLASS = {
    "angry": "Angry",
    "happy": "Happy",
    "neutral": "Relaxed",
    "sad": "Sad",
}


@dataclass
class EmotionPrediction:
    """Sınıflandırma sonucunu ve baskın duyguyu tutar."""

    dominant_emotion: str
    confidence: float
    probabilities: Dict[str, float]
    used_demo_fallback: bool


def build_emotion_cnn_4q(
    input_shape: Tuple[int, int, int] = (48, 48, 1),
    num_classes: int = 4,
):
    """
    48x48x1 CLAHE uygulanmış gri yüz görüntüleri için hafif ve yüksek doğruluklu
    TensorFlow / Keras CNN mimarisi.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=input_shape, name="clahe_face_input")

    # Eğitim sırasında aşırı uyumu (overfitting) önleyen hafif veri artırma bloğu
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.06)(x)
    x = layers.RandomZoom(0.06)(x)

    # Blok 1: Temel kenar ve yönelim filtreleri
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Blok 2: Göz, kaş ve ağız dokusu öznitelikleri
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.30)(x)

    # Blok 3: Yüksek seviyeli yüz ifadesi temsili
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.35)(x)

    # Sınıflandırma başlığı
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EmotionCNN_4Q")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def remove_random_augmentation(model):
    """
    Returns an inference model that skips the RandomFlip/Rotation/Zoom/Contrast layers.
    The saved models have training=True stored on these layers. Keras 3.15.1 ignores it, but
    Keras 3.16.0 then distorts, and scores, the same photo differently on every prediction.
    Weights are shared with the original. Expects a plain layer-by-layer chain, like our models.
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    random_layers = (
        layers.RandomFlip,
        layers.RandomRotation,
        layers.RandomZoom,
        layers.RandomContrast,
    )
    if not any(isinstance(layer, random_layers) for layer in model.layers):
        return model

    inputs = layers.Input(shape=model.input_shape[1:])
    x = inputs
    for layer in model.layers:
        if not isinstance(layer, (layers.InputLayer, *random_layers)):
            x = layer(x)
    return tf.keras.Model(inputs, x, name=f"{model.name}_inference")


class EmotionClassifierTF:
    """
    Eğitilmiş Keras (.keras / .h5) modelini yükleyip tahmin üretir.
    Model dosyası henüz eğitilip models/ klasörüne konulmadıysa arayüzün
    test edilebilmesi için görüntü gradyanlarına dayalı güvenli bir demo tahmini üretir.
    """

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = model_path
        self.model = None
        if model_path is not None and Path(model_path).exists():
            import tensorflow as tf

            self.model = remove_random_augmentation(
                tf.keras.models.load_model(str(model_path))
            )

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def _heuristic_demo_probs(self, clahe_face_48: np.ndarray) -> np.ndarray:
        """
        Model henüz eğitilmeden önce web panelinin uçtan uca denenebilmesi için
        basit kenar/parlaklık istatistiklerinden deterministik demo olasılığı üretir.
        """
        norm = clahe_face_48.astype(np.float32) / 255.0
        upper = norm[:24, :]
        lower = norm[24:, :]

        # Yatay ve dikey gradyan enerjisi (ifade hareketliliği / arousal göstergesi)
        gx = np.abs(np.diff(norm, axis=1)).mean()
        gy = np.abs(np.diff(norm, axis=0)).mean()
        edge_energy = float(np.clip((gx + gy) * 4.5, 0.0, 1.0))

        mouth_contrast = float(np.std(lower[6:20, 10:38]))
        brow_tension = float(np.abs(np.diff(upper[6:18, 12:36], axis=1)).mean() * 5.0)

        scores = np.array(
            [
                0.20 + 0.65 * brow_tension + 0.30 * edge_energy,  # Angry
                0.22 + 1.35 * mouth_contrast + 0.25 * edge_energy,  # Happy
                0.45 + 0.55 * (1.0 - edge_energy),  # Relaxed
                0.25 + 0.45 * (1.0 - mouth_contrast) * (0.6 + 0.4 * (1.0 - float(norm.mean()))),  # Sad
            ],
            dtype=np.float32,
        )
        exp_s = np.exp((scores - np.max(scores)) * 3.2)
        return exp_s / np.sum(exp_s)

    def predict(self, clahe_face_48: np.ndarray) -> EmotionPrediction:
        """
        CLAHE uygulanmış gri yüz görüntüsünden 4 duygu olasılığını ve baskın
        duyguyu (argmax) döndürür. Hem 48x48x1 özel CNN hem de 96x96x3
        Transfer Learning (MobileNetV2) modellerine otomatik uyum sağlar.
        """
        if self.model is not None:
            import cv2

            _, target_h, target_w, target_c = self.model.input_shape
            img = clahe_face_48
            if img.shape[0] != target_h or img.shape[1] != target_w:
                img = cv2.resize(
                    img, (target_w, target_h), interpolation=cv2.INTER_LINEAR
                )

            if target_c == 3:
                # MobileNetV2 gibi RGB bekleyen Transfer Learning modelleri
                tensor = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).astype(np.float32)
                # Model icinde preprocess_input yoksa [0, 1] veya [-1, 1] kontrolu:
                # MobileNetV2 egitimimizde Rescaling(1./127.5, offset=-1) model icine gomuludur,
                # bu yuzden ham [0, 255] float32 gonderilir.
                tensor = np.expand_dims(tensor, axis=0)
            else:
                tensor = img.astype(np.float32) / 255.0
                tensor = np.expand_dims(tensor, axis=(0, -1))

            probs_arr = self.model.predict(tensor, verbose=0)[0]
            used_demo = False
        else:
            probs_arr = self._heuristic_demo_probs(clahe_face_48)
            used_demo = True

        dominant_idx = int(np.argmax(probs_arr))
        dominant_emotion = EMOTION_CLASSES[dominant_idx]
        confidence = float(probs_arr[dominant_idx])
        probs_dict = {
            cls_name: float(probs_arr[idx])
            for idx, cls_name in enumerate(EMOTION_CLASSES)
        }

        return EmotionPrediction(
            dominant_emotion=dominant_emotion,
            confidence=confidence,
            probabilities=probs_dict,
            used_demo_fallback=used_demo,
        )
