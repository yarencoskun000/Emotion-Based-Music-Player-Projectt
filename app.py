"""
Emotion-Based Music Player — Streamlit Web Dashboard (English)
Features:
- EEM463 Image Processing Pipeline (Haar Cascade, Affine Eye Alignment, Bilateral/Median/Gaussian, Adaptive Gamma, HE vs. CLAHE)
- Multi-Model Support (High-Accuracy Vision Transformer + TensorFlow MobileNetV2 Transfer Learning)
- Russell 4-Quadrant Valence-Arousal Visualization + Mood Matching & Mood Regulation
- Official Spotify Embedded Player (Online) + Royalty-Free Local MP3 Player (Offline Backup)

Run with:
    streamlit run app.py
"""

import random
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from src.face_detector import FaceLocalizer, draw_face_annotations
from src.model_tf import EMOTION_CLASSES, EmotionClassifierTF
from src.music_player import (
    EMOTION_DISPLAY_LABELS,
    compute_valence_arousal,
    list_tracks_for_emotion,
    pick_spotify_track,
    pick_track,
    resolve_target_mood,
)
from src.preprocessing import SMART_NOISE_THRESHOLD, apply_smart_denoise, run_dip_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "emotion_cnn_4q.keras"
SMART_MODEL_PATH = PROJECT_ROOT / "models" / "emotion_smart_filter_4q.keras"
VIT_MODEL_DIR = PROJECT_ROOT / "models" / "vit_emotion_4q"
SMART_BACKEND = "MobileNetV2 + Smart Filter (Noise-Adaptive)"
MUSIC_ROOT = PROJECT_ROOT / "data" / "music"
DATASET_TEST_ROOT = PROJECT_ROOT / "archive" / "test"

FOLDER_TO_EMOTION = {
    "angry": "Angry",
    "happy": "Happy",
    "neutral": "Relaxed",
    "sad": "Sad",
}

st.set_page_config(
    page_title="Emotion-Based Music Player",
    page_icon="🎵",
    layout="wide",
)


@st.cache_resource
def get_face_localizer() -> FaceLocalizer:
    return FaceLocalizer(target_size=(48, 48))


@st.cache_resource
def get_tf_classifier(model_file_str: str, mtime: float) -> EmotionClassifierTF:
    path_obj = Path(model_file_str) if mtime > 0 else None
    return EmotionClassifierTF(model_path=path_obj)


@st.cache_resource
def get_vit_classifier(vit_dir_str: str, exists_flag: bool):
    """Returns (classifier, error_message). Both are None when no ViT folder exists."""
    if not exists_flag:
        return None, None
    try:
        from src.model_vit import EmotionClassifierViT

        return EmotionClassifierViT(Path(vit_dir_str)), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


@st.cache_data
def index_dataset_samples(test_root_str: str):
    """Indexes all 4-quadrant test images from archive/test/ for fast random sampling."""
    root = Path(test_root_str)
    samples = []
    if not root.exists():
        return samples
    for folder_name, emotion_label in FOLDER_TO_EMOTION.items():
        folder = root / folder_name
        if folder.exists():
            for img_path in folder.glob("*.*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    samples.append((str(img_path), emotion_label))
    return samples


def pick_random_dataset_image(category_filter: str) -> Optional[Tuple[Path, str]]:
    """Picks a new random image from archive/test/ matching the selected category filter."""
    all_samples = index_dataset_samples(str(DATASET_TEST_ROOT))
    if not all_samples:
        return None
    filtered = (
        [s for s in all_samples if s[1] == category_filter]
        if category_filter != "All"
        else all_samples
    )
    if not filtered:
        return None
    chosen_path, chosen_label = random.choice(filtered)
    return Path(chosen_path), chosen_label


def plot_histograms(
    input_gray: np.ndarray, he_img: np.ndarray, model_input: np.ndarray, model_input_title: str
):
    """Plots comparative intensity histograms: Input vs. Global HE vs. the image the model sees."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.4), sharey=True)
    titles_imgs = [
        ("Input Grayscale Histogram", input_gray, "#7f8c8d"),
        ("Global HE (CDF)", he_img, "#e67e22"),
        (model_input_title, model_input, "#2ecc71"),
    ]
    for ax, (title, img, color) in zip(axes, titles_imgs):
        ax.hist(img.ravel(), bins=32, range=(0, 256), color=color, alpha=0.85)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlim(0, 255)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    return fig


def plot_valence_arousal_quadrants(valence: float, arousal: float, dominant_emotion: str):
    """Plots Russell's 4-Quadrant Valence-Arousal plane with the predicted user state."""
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    fig.patch.set_facecolor("#121417")
    ax.set_facecolor("#181b20")

    ax.axvspan(-1, 0, ymin=0.5, ymax=1.0, color="#3b1c1c", alpha=0.65)  # Angry
    ax.axvspan(0, 1, ymin=0.5, ymax=1.0, color="#163524", alpha=0.65)   # Happy
    ax.axvspan(-1, 0, ymin=0.0, ymax=0.5, color="#182438", alpha=0.65)  # Sad
    ax.axvspan(0, 1, ymin=0.0, ymax=0.5, color="#162e30", alpha=0.65)   # Relaxed

    ax.axhline(0, color="#dcdde1", linewidth=1.3)
    ax.axvline(0, color="#dcdde1", linewidth=1.3)

    quadrant_texts = [
        (-0.52, 0.58, "Angry\nNegative, High Arousal", "#ff5252"),
        (0.52, 0.58, "Happy\nPositive, High Arousal", "#2ed573"),
        (-0.52, -0.58, "Sad\nNegative, Low Arousal", "#5352ed"),
        (0.52, -0.58, "Relaxed\nPositive, Low Arousal", "#1abc9c"),
    ]
    for qx, qy, label, col in quadrant_texts:
        ax.text(qx, qy, label, color=col, fontsize=10.0, fontweight="bold", ha="center", va="center")

    ax.scatter([valence], [arousal], s=220, c="#ffd32a", edgecolors="white", linewidths=2.0, zorder=6)
    ax.annotate(
        f" {dominant_emotion}\n ({valence:+.2f}, {arousal:+.2f})",
        (valence, arousal),
        color="white",
        fontsize=9,
        fontweight="bold",
        xytext=(8, -6),
        textcoords="offset points",
    )

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel("Valence (Negative  ←  →  Positive)", color="#f1f2f6", fontsize=9.5)
    ax.set_ylabel("Arousal (Low / Calm  ←  →  High / Energetic)", color="#f1f2f6", fontsize=9.5)
    ax.tick_params(colors="#a4b0be", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#57606f")
    plt.tight_layout()
    return fig


def main() -> None:
    st.title("🎵 Emotion-Based Music Player")
    st.caption(
        "EEM463 Image Processing Project — Face Localization, CLAHE Enhancement, "
        "4-Quadrant Emotion Recognition & Spotify / Local Music Playback"
    )

    model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
    tf_classifier = get_tf_classifier(str(MODEL_PATH), model_mtime)
    vit_classifier, vit_error = get_vit_classifier(str(VIT_MODEL_DIR), VIT_MODEL_DIR.exists())

    # Sidebar: Model Selection, Music Settings & DIP Parameters
    with st.sidebar:
        st.header("🧠 Emotion Classifier")
        ENSEMBLE_BACKEND = "Ensemble (ViT-Base + MobileNetV2 Smart Filter)"
        available_backends = []
        if vit_classifier is not None and SMART_MODEL_PATH.exists():
            available_backends.append(ENSEMBLE_BACKEND)
        if vit_classifier is not None:
            available_backends.append("Vision Transformer (ViT — High Accuracy)")
        available_backends.append("TensorFlow MobileNetV2 (Transfer Learning)")
        if SMART_MODEL_PATH.exists():
            available_backends.append(SMART_BACKEND)

        if vit_error is not None:
            st.warning(
                "⚠️ The ViT model folder exists but could not be loaded, so MobileNetV2 is used. "
                "Install its packages with `pip install -r requirements-vit.txt`."
            )
            st.caption(f"Details: `{vit_error}`")

        selected_backend = st.selectbox("Active Model", options=available_backends, index=0)
        ensemble_active = selected_backend == ENSEMBLE_BACKEND and vit_classifier is not None and SMART_MODEL_PATH.exists()
        smart_clf = (
            get_tf_classifier(str(SMART_MODEL_PATH), SMART_MODEL_PATH.stat().st_mtime)
            if SMART_MODEL_PATH.exists()
            else None
        )
        if ensemble_active:
            classifier = vit_classifier
            st.success("✅ Ensemble Active (0.70 × ViT-Base + 0.30 × MobileNetV2 Smart Filter)")
        elif selected_backend.startswith("Vision Transformer") and vit_classifier is not None:
            classifier = vit_classifier
            st.success("✅ ViT Emotion Classifier Active")
        elif selected_backend == SMART_BACKEND and smart_clf is not None:
            classifier = smart_clf
            st.success("✅ MobileNetV2 + Smart Filter Active (`emotion_smart_filter_4q.keras`)")
        else:
            classifier = tf_classifier
            if tf_classifier.is_loaded:
                st.success("✅ TensorFlow MobileNetV2 Active (`emotion_cnn_4q.keras`)")
            else:
                st.warning("⚠️ Demo Fallback Mode")

        st.divider()
        st.header("🎧 Music Player Settings")
        player_source = st.radio(
            "Playback Source",
            options=["Spotify Player (Online)", "Local Royalty-Free MP3 (Offline)"],
            index=0,
        )
        strategy_key = st.radio(
            "Recommendation Strategy",
            options=["matching", "regulation"],
            format_func=lambda x: {
                "matching": "🎯 Mood Matching (Match my emotion)",
                "regulation": "🌈 Mood Regulation (Calm / Uplift negative mood)",
            }[x],
            index=0,
        )

        st.divider()
        st.header("⚙️ Image Processing (DIP) Settings")
        align_eyes = st.checkbox("Eye Alignment (Affine + Bilinear)", value=True)
        # This model was trained on raw images, so it gets the smart filter instead of these steps.
        smart_active = selected_backend == SMART_BACKEND
        if smart_active:
            st.caption(
                "The smart filter measures the noise and cleans only noisy images, "
                "so the settings below are not used."
            )
        denoise_label = st.selectbox(
            "Spatial Denoising Filter",
            options=["bilateral", "median", "gaussian", "none"],
            format_func=lambda x: {
                "bilateral": "Bilateral Filter (Edge-Preserving)",
                "median": "Median Filter (3x3)",
                "gaussian": "Gaussian Filter (3x3)",
                "none": "None (Raw)",
            }[x],
            disabled=smart_active,
        )
        # On by default although the models were trained without it: on the 5,212 test images it
        # adds 1.9 (MobileNetV2) to 3.7 (CNN) points in the dark and changes little elsewhere.
        use_gamma = st.checkbox(
            "Adaptive Gamma Correction",
            value=True,
            help="Brightens dark faces. Measured gain in the dark-room test: +1.9 points (MobileNetV2).",
            disabled=smart_active,
        )
        clip_limit = st.slider(
            "CLAHE Contrast Limit (clipLimit)", 1.0, 4.0, 2.0, 0.5, disabled=smart_active
        )

        st.divider()
        st.subheader("🔦 Challenging Lighting Simulator")
        degradation_mode = st.selectbox(
            "Inject Synthetic Degradation",
            options=["none", "dark", "shadow", "noise"],
            format_func=lambda x: {
                "none": "None (Original Image)",
                "dark": "Dark Room (γ = 2.4)",
                "shadow": "Side Shadow Gradient i(x,y)",
                "noise": "Low-Light Gaussian Sensor Noise",
            }[x],
        )

    # Input Mode Selector
    input_mode = st.radio(
        "Select Input Source",
        options=["🎲 Random Dataset Photo", "📷 Webcam Capture", "🖼️ Upload Photo"],
        horizontal=True,
    )

    pil_image = None
    ground_truth_label: Optional[str] = None
    sample_source_name: Optional[str] = None

    if input_mode == "🎲 Random Dataset Photo":
        col_btn, col_cat = st.columns([1.2, 1.0])
        with col_cat:
            cat_filter = st.selectbox(
                "Dataset Class Filter",
                options=["All"] + EMOTION_CLASSES,
                index=0,
            )
        with col_btn:
            st.write("")
            pick_clicked = st.button(
                "🎲 Pick New Random Photo from Dataset",
                type="primary",
                use_container_width=True,
            )

        if pick_clicked or "random_sample" not in st.session_state:
            picked = pick_random_dataset_image(cat_filter)
            if picked is not None:
                st.session_state["random_sample"] = (str(picked[0]), picked[1])
                for k in list(st.session_state.keys()):
                    if k.startswith("selected_track_") or k.startswith("selected_spotify_"):
                        del st.session_state[k]

        if "random_sample" in st.session_state:
            s_path_str, s_label = st.session_state["random_sample"]
            s_path = Path(s_path_str)
            if s_path.exists():
                pil_image = Image.open(s_path).convert("RGB")
                ground_truth_label = s_label
                sample_source_name = f"archive/test/{s_path.parent.name}/{s_path.name}"
        else:
            st.warning(
                "Dataset folder `archive/test/` was not found. "
                "Please use Webcam Capture or Upload Photo instead."
            )

    elif input_mode == "📷 Webcam Capture":
        cam_photo = st.camera_input("Take a snapshot from your webcam")
        if cam_photo is not None:
            pil_image = Image.open(cam_photo).convert("RGB")
            sample_source_name = "Live Webcam Snapshot"

    else:
        uploaded = st.file_uploader(
            "Choose a facial image (JPG / PNG / WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            pil_image = Image.open(uploaded).convert("RGB")
            sample_source_name = uploaded.name

    if pil_image is None:
        st.info(
            "👆 Pick a random dataset image, take a webcam snapshot, or upload a photo "
            "above to start emotion analysis and music playback."
        )
        return

    image_rgb = np.array(pil_image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # Stage 1: Face Localization & Alignment
    localizer = get_face_localizer()
    det = localizer.detect_and_extract(image_bgr, align_eyes=align_eyes)

    # Without a detected face the "face" would be the whole picture, so do not guess an emotion.
    # Dataset photos are exempt because they are already tightly cropped 48x48 faces.
    if det.used_fallback_full_image and input_mode != "🎲 Random Dataset Photo":
        st.error(
            "🚫 No face was detected, so no emotion was predicted. "
            "Please use a well-lit, front-facing photo."
        )
        st.image(image_rgb, caption="No face detected", width=320)
        is_cropped_face = input_mode == "🖼️ Upload Photo" and st.checkbox(
            "This photo is already a tightly cropped face — analyze it anyway"
        )
        if not is_cropped_face:
            return

    annotated_bgr = draw_face_annotations(image_bgr, det)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # Stage 2: EEM463 Image Processing Pipeline
    dip_out = run_dip_pipeline(
        det.face_resized_bgr,
        denoise_method=denoise_label,
        use_adaptive_gamma=use_gamma,
        clahe_clip_limit=clip_limit,
        degradation_mode=degradation_mode,
    )

    if smart_active:
        model_input, noise_sigma = apply_smart_denoise(dip_out["input_gray"])
        filter_state = "cleaned" if noise_sigma > SMART_NOISE_THRESHOLD else "left unchanged"
        model_input_caption = f"3. Smart Filter: noise {noise_sigma:.1f}, {filter_state} (Model Input)"
        histogram_title = "Smart Filter Output"
    else:
        model_input = dip_out["clahe_final"]
        gamma_step = f" + Gamma({float(dip_out['gamma_value'][0]):.2f})" if use_gamma else ""
        model_input_caption = f"3. Denoise{gamma_step} + CLAHE (Model Input)"
        histogram_title = "CLAHE (Local Contrast)"

    # Stage 3: 4-Quadrant Emotion Classification (Dominant Emotion)
    if ensemble_active and smart_clf is not None:
        from src.model_tf import EmotionPrediction

        pred_vit = vit_classifier.predict(dip_out["clahe_final"])
        smart_img, _ = apply_smart_denoise(dip_out["input_gray"])
        pred_mb = smart_clf.predict(smart_img)
        merged_probs = {
            c: 0.70 * pred_vit.probabilities[c] + 0.30 * pred_mb.probabilities[c]
            for c in EMOTION_CLASSES
        }
        dom_cls = max(merged_probs, key=merged_probs.get)
        pred = EmotionPrediction(
            dominant_emotion=dom_cls,
            confidence=float(merged_probs[dom_cls]),
            probabilities=merged_probs,
            used_demo_fallback=False,
        )
    else:
        pred = classifier.predict(model_input)
    valence, arousal = compute_valence_arousal(pred.probabilities)
    target_mood, strategy_note = resolve_target_mood(pred.dominant_emotion, strategy=strategy_key)

    # --- Section 1: Image Processing Pipeline Showcase ---
    st.subheader("1. Image Processing Pipeline Stages (EEM463)")
    if sample_source_name:
        st.caption(f"Source: `{sample_source_name}`")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        caption_face = (
            "Full Image Used as Face (pre-cropped)"
            if det.used_fallback_full_image
            else f"Detected Face ({len(det.all_boxes)} face(s), tilt: {det.alignment_angle_deg:+.1f}°)"
        )
        st.image(annotated_rgb, caption=caption_face, use_container_width=True)
    with c2:
        st.image(
            dip_out["input_gray"],
            caption="1. Grayscale ROI Input (48x48)",
            clamp=True,
            use_container_width=True,
        )
    with c3:
        st.image(
            dip_out["global_he"],
            caption="2. Global Histogram Equalization",
            clamp=True,
            use_container_width=True,
        )
    with c4:
        st.image(
            model_input,
            caption=model_input_caption,
            clamp=True,
            use_container_width=True,
        )

    with st.expander("📊 Compare Intensity Histograms (Input vs. Global HE vs. Model Input)", expanded=True):
        st.pyplot(
            plot_histograms(
                dip_out["input_gray"], dip_out["global_he"], model_input, histogram_title
            )
        )

    # --- Section 2: Dominant Emotion & Automated Music Player ---
    st.subheader("2. Dominant Emotion Analysis & Automated Music Player")
    left_col, right_col = st.columns([1.08, 1.0])

    with left_col:
        st.success(
            f"🎯 **Dominant Emotion:** {EMOTION_DISPLAY_LABELS[pred.dominant_emotion]}  "
            f"—  **Confidence:** {pred.confidence * 100:.1f}%"
        )

        if ground_truth_label is not None:
            if ground_truth_label == pred.dominant_emotion:
                st.info(f"✅ **Dataset Ground Truth:** `{ground_truth_label}` — Correct Prediction!")
            else:
                st.warning(
                    f"ℹ️ **Dataset Ground Truth:** `{ground_truth_label}` "
                    f"(Predicted: `{pred.dominant_emotion}`)"
                )

        st.markdown("**4-Quadrant Probability Distribution:**")
        for cls_name in EMOTION_CLASSES:
            prob_val = pred.probabilities[cls_name]
            st.progress(prob_val, text=f"{EMOTION_DISPLAY_LABELS[cls_name]}: {prob_val * 100:.1f}%")

        st.divider()
        st.caption(f"🧭 {strategy_note}")

        if player_source.startswith("Spotify"):
            sp_key = f"selected_spotify_{target_mood}"
            if sp_key not in st.session_state:
                st.session_state[sp_key] = pick_spotify_track(target_mood, valence, arousal)
            sp_track = st.session_state[sp_key]

            st.markdown(
                f"🎧 **Spotify Recommendation ({target_mood}):** "
                f"**{sp_track.title}** — *{sp_track.artist}* "
                f"(`Valence: {sp_track.valence:.2f}`, `Energy: {sp_track.energy:.2f}`)"
            )
            components.iframe(sp_track.embed_url, height=152)

            b1, b2 = st.columns([1.2, 1.0])
            with b1:
                if st.button("🔀 Next Spotify Track in This Mood", use_container_width=True):
                    st.session_state[sp_key] = pick_spotify_track(
                        target_mood, valence, arousal, exclude_track_id=sp_track.track_id
                    )
                    st.rerun()
            with b2:
                st.link_button("↗ Open in Spotify App", sp_track.open_url, use_container_width=True)
        else:
            state_key = f"selected_track_{target_mood}"
            available_tracks = list_tracks_for_emotion(MUSIC_ROOT, target_mood)
            if state_key not in st.session_state or st.session_state[state_key] not in available_tracks:
                st.session_state[state_key] = pick_track(MUSIC_ROOT, target_mood)

            current_track = st.session_state[state_key]
            if current_track is not None:
                st.markdown(
                    f"🎶 **Now Playing Local MP3 (`{target_mood.lower()}/`):** `{current_track.name}`"
                )
                st.audio(str(current_track))
                if len(available_tracks) > 1 and st.button("🔀 Play Another Local Track"):
                    st.session_state[state_key] = pick_track(
                        MUSIC_ROOT, target_mood, exclude_path=current_track
                    )
                    st.rerun()

    with right_col:
        st.pyplot(plot_valence_arousal_quadrants(valence, arousal, pred.dominant_emotion))


if __name__ == "__main__":
    main()
