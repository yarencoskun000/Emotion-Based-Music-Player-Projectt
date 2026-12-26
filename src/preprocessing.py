"""
Üye 2 Sorumluluk Modülü: Düşük Seviyeli Görüntü İyileştirme (DIP Ön İşleme Hattı)
Ders Bağlantısı (EEM463 - Ch. 3 & Ch. 5):
- Gri seviye dönüşümü (Luminance)
- Uzamsal Gürültü Filtreleri: Median Filter, Gaussian Filter, Kenar Koruyucu Bilateral Filter
- Yoğunluk Dönüşümü: Adaptif Power-Law (Gamma) Düzeltmesi (s = c * r^gamma)
- Histogram İşleme: Global Histogram Equalization (CDF) vs. CLAHE
- Deneysel doğrulama için sentetik ışık/gölge/gürültü bozucu simülatör
"""

from typing import Dict, Tuple

import cv2
import numpy as np

# Estimated noise above which apply_smart_denoise filters. Chosen on held-out training images.
SMART_NOISE_THRESHOLD = 5.0


def to_grayscale(image_bgr_or_gray: np.ndarray) -> np.ndarray:
    """BGR görüntüyü 8-bit gri seviyeye çevirir."""
    if image_bgr_or_gray.ndim == 2:
        return image_bgr_or_gray.copy()
    return cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)


def apply_denoise(gray: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """
    Seçilen uzamsal filtre ile kamera/sensör gürültüsünü azaltır.
    method: 'none' | 'median' | 'gaussian' | 'bilateral'
    """
    method = method.lower()
    if method == "median":
        return cv2.medianBlur(gray, 3)
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (3, 3), 0)
    if method == "bilateral":
        # Göz ve ağız kenarlarındaki keskin geçişleri bulandırmadan düz bölgeleri yumuşatır
        return cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)
    return gray.copy()


def apply_adaptive_gamma(gray: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Ortalama parlaklığa (mu) göre otomatik Power-Law (Gamma) düzeltmesi uygular.
    Karanlık ortamda gamma < 1 (karanlık tonları açar), aşırı parlak ortamda gamma > 1.
    """
    mean_intensity = float(np.mean(gray))
    mean_clipped = np.clip(mean_intensity, 25.0, 230.0)
    # Hedef ortalama parlaklık ~128 olacak şekilde logaritmik gamma hesabı
    gamma = float(np.log(128.0 / 255.0) / np.log(mean_clipped / 255.0))
    gamma = float(np.clip(gamma, 0.55, 1.85))

    lookup_table = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8
    )
    return cv2.LUT(gray, lookup_table), gamma


def apply_global_he(gray: np.ndarray) -> np.ndarray:
    """Global Histogram Eşitleme (CDF dönüşümü: s_k = (L-1) * sum(p_r))."""
    return cv2.equalizeHist(gray)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (4, 4),
) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization):
    Yüzü yerel karolara bölerek gölgeli bölgelerde kontrastı dengeler, gürültü patlamasını sınırlar.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def simulate_degradation(gray: np.ndarray, mode: str = "none") -> np.ndarray:
    """
    Sunum ve Ablasyon Deneyi için gerçek dünya bozulmalarını simüle eder:
    - 'dark': Karanlık oda (gamma = 2.4 karartma)
    - 'shadow': Yandan vuran ışık / gölge gradyanı f(x,y) = i(x,y) * r(x,y)
    - 'noise': Düşük ışık sensör Gauss gürültüsü (sigma = 18)
    """
    mode = mode.lower()
    if mode == "dark":
        lut = np.array([((i / 255.0) ** 2.4) * 255.0 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(gray, lut)
    if mode == "shadow":
        h, w = gray.shape
        illum_gradient = np.linspace(0.25, 1.05, w, dtype=np.float32)
        illum_map = np.tile(illum_gradient, (h, 1))
        degraded = np.clip(gray.astype(np.float32) * illum_map, 0, 255)
        return degraded.astype(np.uint8)
    if mode == "noise":
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 18.0, size=gray.shape)
        degraded = np.clip(gray.astype(np.float32) + noise, 0, 255)
        return degraded.astype(np.uint8)
    return gray.copy()


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """
    Estimates the standard deviation of Gaussian noise from the image itself.
    The difference of two Laplacians cancels edges and smooth shading, so mostly noise is left;
    the median keeps the remaining facial details from counting as noise.
    """
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    response = cv2.filter2D(gray.astype(np.float32), -1, kernel)[1:-1, 1:-1]
    # The kernel scales noise by 6; median(|x|) = 0.6745 * sigma for Gaussian noise.
    return float(np.median(np.abs(response)) / (6.0 * 0.6745))


def apply_smart_denoise(
    gray: np.ndarray, threshold: float = SMART_NOISE_THRESHOLD
) -> Tuple[np.ndarray, float]:
    """
    Non-Local Means denoising that runs only on noisy images, with strength set by the noise.
    Returns the image and the estimated noise. Clean images are returned unchanged.
    """
    sigma = estimate_noise_sigma(gray)
    if sigma <= threshold:
        return gray.copy(), sigma
    denoised = cv2.fastNlMeansDenoising(
        gray, None, h=1.25 * sigma, templateWindowSize=3, searchWindowSize=9
    )
    return denoised, sigma


def run_dip_pipeline(
    face_image: np.ndarray,
    denoise_method: str = "bilateral",
    use_adaptive_gamma: bool = True,
    clahe_clip_limit: float = 2.0,
    degradation_mode: str = "none",
) -> Dict[str, np.ndarray]:
    """
    Tüm EEM463 görüntü işleme adımlarını sırayla çalıştırır ve hem model girdisini
    hem de web arayüzünde sergilenecek ara görüntüleri döndürür.
    """
    raw_gray = to_grayscale(face_image)
    input_gray = simulate_degradation(raw_gray, mode=degradation_mode)

    denoised = apply_denoise(input_gray, method=denoise_method)
    if use_adaptive_gamma:
        gamma_img, gamma_val = apply_adaptive_gamma(denoised)
    else:
        gamma_img, gamma_val = denoised.copy(), 1.0

    global_he = apply_global_he(denoised)
    clahe_final = apply_clahe(gamma_img, clip_limit=clahe_clip_limit)

    return {
        "raw_gray": raw_gray,
        "input_gray": input_gray,
        "denoised": denoised,
        "gamma_corrected": gamma_img,
        "global_he": global_he,
        "clahe_final": clahe_final,
        "gamma_value": np.array([gamma_val], dtype=np.float32),
    }
