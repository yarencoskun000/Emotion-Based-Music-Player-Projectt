"""
Üye 1 Sorumluluk Modülü: Yüz Lokalizasyonu, Ana Kullanıcı Seçimi ve Geometrik Hizalama
Ders Bağlantısı (EEM463 - Ch. 2):
- Arka plan girişiminin (background interference) ROI kırpma ile elenmesi
- Göz merkezlerinden eğim açısı hesabı ve Affine Dönüşüm (Backward Mapping)
- Bilinear İnterpolasyon (cv2.INTER_LINEAR) ile standart 48x48 boyuta örnekleme
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class FaceDetectionResult:
    """Yüz tespiti ve hizalama çıktısını tutan veri yapısı."""

    face_roi_bgr: np.ndarray
    face_resized_bgr: np.ndarray
    primary_box: Optional[Tuple[int, int, int, int]]
    all_boxes: List[Tuple[int, int, int, int]]
    alignment_angle_deg: float
    used_fallback_full_image: bool


class FaceLocalizer:
    """OpenCV Haar Cascade tabanlı yüz bulucu ve geometrik hizalayıcı."""

    def __init__(self, target_size: Tuple[int, int] = (48, 48)) -> None:
        self.target_size = target_size
        cascade_base = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(
            cascade_base + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cascade_base + "haarcascade_eye.xml"
        )

    def _align_by_eyes(self, face_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Yüzün üst yarısında gözleri arar; iki göz bulunursa Affine dönüşüm
        ve Bilinear İnterpolasyon ile baş eğikliğini yatay eksene hizalar.
        """
        h, w = face_bgr.shape[:2]
        upper_gray = cv2.cvtColor(face_bgr[: int(h * 0.6), :], cv2.COLOR_BGR2GRAY)
        eyes = self.eye_cascade.detectMultiScale(
            upper_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(max(10, w // 8), max(10, h // 8)),
        )

        if len(eyes) < 2:
            return face_bgr, 0.0

        # En büyük iki göz kutusunu seç ve sol->sağ sırala
        eyes_sorted = sorted(eyes, key=lambda b: b[2] * b[3], reverse=True)[:2]
        eyes_sorted = sorted(eyes_sorted, key=lambda b: b[0])

        (x1, y1, w1, h1), (x2, y2, w2, h2) = eyes_sorted
        left_center = (x1 + w1 / 2.0, y1 + h1 / 2.0)
        right_center = (x2 + w2 / 2.0, y2 + h2 / 2.0)

        dy = right_center[1] - left_center[1]
        dx = right_center[0] - left_center[0]
        if abs(dx) < 1e-3:
            return face_bgr, 0.0

        angle_deg = float(np.degrees(np.arctan2(dy, dx)))
        # Yanlış göz eşleşmelerinde aşırı dönmeyi engellemek için [-25, +25] derece sınırı
        if abs(angle_deg) > 25.0:
            return face_bgr, 0.0

        center = (w / 2.0, h / 2.0)
        rot_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        aligned = cv2.warpAffine(
            face_bgr,
            rot_matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned, angle_deg

    def detect_and_extract(
        self, image_bgr: np.ndarray, align_eyes: bool = True
    ) -> FaceDetectionResult:
        """
        Görüntüdeki tüm yüzleri tespit eder; birden fazla kişi varsa en büyük
        kutuya sahip 'ana kullanıcıyı' seçer ve Bilinear interpolasyonla 48x48 yapar.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(36, 36),
        )

        all_boxes: List[Tuple[int, int, int, int]] = [
            (int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces
        ]

        if len(all_boxes) == 0:
            # Zaten kırpılmış (örn. 48x48 FER-2013) bir görsel yüklendiyse tamamını kullan
            resized = cv2.resize(
                image_bgr, self.target_size, interpolation=cv2.INTER_LINEAR
            )
            return FaceDetectionResult(
                face_roi_bgr=image_bgr.copy(),
                face_resized_bgr=resized,
                primary_box=None,
                all_boxes=[],
                alignment_angle_deg=0.0,
                used_fallback_full_image=True,
            )

        # Birden fazla yüz varsa alanı (w * h) en büyük olan baskın kullanıcıyı seç
        primary_box = max(all_boxes, key=lambda b: b[2] * b[3])
        x, y, w, h = primary_box
        face_roi = image_bgr[y : y + h, x : x + w].copy()

        angle_deg = 0.0
        if align_eyes:
            face_roi, angle_deg = self._align_by_eyes(face_roi)

        face_resized = cv2.resize(
            face_roi, self.target_size, interpolation=cv2.INTER_LINEAR
        )

        return FaceDetectionResult(
            face_roi_bgr=face_roi,
            face_resized_bgr=face_resized,
            primary_box=primary_box,
            all_boxes=all_boxes,
            alignment_angle_deg=angle_deg,
            used_fallback_full_image=False,
        )


def draw_face_annotations(
    image_bgr: np.ndarray, detection: FaceDetectionResult
) -> np.ndarray:
    """Web arayüzünde ana kullanıcıyı yeşil, diğer yüzleri gri çerçeveyle çizer."""
    annotated = image_bgr.copy()
    for box in detection.all_boxes:
        x, y, w, h = box
        is_primary = box == detection.primary_box
        color = (46, 204, 113) if is_primary else (160, 160, 160)
        thickness = 3 if is_primary else 1
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        if is_primary:
            cv2.putText(
                annotated,
                "Primary Face",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
    return annotated
