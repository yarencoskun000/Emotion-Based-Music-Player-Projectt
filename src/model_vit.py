"""
High-Accuracy Vision Transformer (ViT-Base) 4-Quadrant Emotion Classifier
- Fine-tuned on EEM463 Bilateral + CLAHE preprocessed facial images
- Classes: Angry (0), Happy (1), Relaxed (2), Sad (3)
- Runs on CUDA GPU if available, otherwise smoothly falls back to CPU.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.model_tf import EMOTION_CLASSES, EmotionPrediction


class EmotionClassifierViT:
    """Loads a locally saved HuggingFace ViT model for 4-quadrant emotion inference."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(str(self.model_dir))
        self.model = AutoModelForImageClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

    @property
    def is_loaded(self) -> bool:
        return True

    @torch.no_grad()
    def predict(self, clahe_face: np.ndarray) -> EmotionPrediction:
        """
        Predicts 4-quadrant probabilities and dominant emotion from a CLAHE-enhanced
        grayscale (or BGR) face image.
        """
        if clahe_face.ndim == 2:
            rgb = cv2.cvtColor(clahe_face, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(clahe_face, cv2.COLOR_BGR2RGB)

        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        logits = self.model(**inputs).logits[0]
        probs_arr = torch.softmax(logits, dim=-1).cpu().numpy()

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
            used_demo_fallback=False,
        )
