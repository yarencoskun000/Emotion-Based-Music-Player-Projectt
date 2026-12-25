"""
Generates the 10-slide 16:9 PowerPoint presentation for the EEM463 Final Presentation:
    reports/EEM463_Emotion_Music_Player_Presentation.pptx
"""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

# Color palette — Modern Dark Navy & Emerald Academic Theme
NAVY = RGBColor(18, 30, 52)
SLATE = RGBColor(34, 49, 74)
BG_LIGHT = RGBColor(246, 248, 252)
WHITE = RGBColor(255, 255, 255)
EMERALD = RGBColor(39, 174, 96)
TEAL = RGBColor(22, 160, 133)
AMBER = RGBColor(243, 156, 18)
TEXT_DARK = RGBColor(32, 39, 51)
TEXT_MUTED = RGBColor(96, 110, 130)
CARD_BG = RGBColor(255, 255, 255)
CARD_BORDER = RGBColor(214, 222, 234)


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, speaker_badge: str, slide_num: int) -> None:
    """Adds a consistent dark navy top banner + speaker tag + subtle footer."""
    set_slide_bg(slide, BG_LIGHT)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = EMERALD
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(9.5), Inches(0.7))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Segoe UI"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Speaker badge on top right
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.35), Inches(0.26), Inches(2.55), Inches(0.5))
    badge.fill.solid()
    badge.fill.fore_color.rgb = EMERALD
    badge.line.fill.background()
    btf = badge.text_frame
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = btf.paragraphs[0]
    bp.text = speaker_badge
    bp.alignment = PP_ALIGN.CENTER
    bp.font.name = "Segoe UI"
    bp.font.size = Pt(12)
    bp.font.bold = True
    bp.font.color.rgb = WHITE

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.1), Inches(12.2), Inches(0.3))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"EEM463 – Introduction to Image Processing  |  Emotion-Based Music Player  |  Slide {slide_num} / 10"
    fp.font.name = "Segoe UI"
    fp.font.size = Pt(10)
    fp.font.color.rgb = TEXT_MUTED


def add_card(slide, left, top, width, height, title: str, bullets: list, title_color: RGBColor = NAVY):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1.2)

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(height - 0.3))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(16)
    p0.font.bold = True
    p0.font.color.rgb = title_color
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Segoe UI"
        p.font.size = Pt(13.5)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(6)


def add_picture_fitted(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    """Adds an image preserving exact aspect ratio inside (max_w, max_h)."""
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    final_w = iw * ratio
    final_h = ih * ratio
    offset_x = left + (max_w - final_w) / 2.0
    offset_y = top + (max_h - final_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(offset_x), Inches(offset_y), width=Inches(final_w), height=Inches(final_h))


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: TITLE SLIDE ---
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)

    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.32), Inches(7.5))
    band.fill.solid()
    band.fill.fore_color.rgb = EMERALD
    band.line.fill.background()

    pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(1.15), Inches(5.3), Inches(0.48))
    pill.fill.solid()
    pill.fill.fore_color.rgb = SLATE
    pill.line.color.rgb = EMERALD
    ptf = pill.text_frame
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.text = "EEM463 – Introduction to Image Processing  |  Final Project"
    pp.alignment = PP_ALIGN.CENTER
    pp.font.name = "Segoe UI"
    pp.font.size = Pt(13)
    pp.font.bold = True
    pp.font.color.rgb = EMERALD

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.95), Inches(11.4), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Emotion-Based Music Player"
    p.font.name = "Segoe UI"
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Digital Image Enhancement, 4-Quadrant Facial Emotion Recognition & Automated Spotify Playback"
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(198, 214, 232)
    p2.space_before = Pt(10)

    # Team box
    team_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(4.55), Inches(11.3), Inches(2.15))
    team_box.fill.solid()
    team_box.fill.fore_color.rgb = SLATE
    team_box.line.color.rgb = RGBColor(64, 86, 120)
    ttf = team_box.text_frame
    ttf.word_wrap = True
    tp0 = ttf.paragraphs[0]
    tp0.text = "Project Team (Eskişehir Technical University – Dept. of Electrical & Electronics Engineering)"
    tp0.font.name = "Segoe UI"
    tp0.font.size = Pt(14)
    tp0.font.bold = True
    tp0.font.color.rgb = EMERALD
    tp0.space_after = Pt(8)

    members = [
        "1. Yaren Coşkun — [Student ID]    |    2. [Member 2 Name Surname] — [Student ID]",
        "3. [Member 3 Name Surname] — [Student ID]    |    4. [Member 4 Name Surname] — [Student ID]",
        "Instructor: Asst. Prof. Dr. Onur Kılınç   •   December 2026",
    ]
    for m in members:
        mp = ttf.add_paragraph()
        mp.text = m
        mp.font.name = "Segoe UI"
        mp.font.size = Pt(14)
        mp.font.color.rgb = WHITE
        mp.space_after = Pt(5)

    # --- SLIDE 2: PROBLEM STATEMENT & SYSTEM PIPELINE ---
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Problem Statement & End-to-End Architecture", "Member 1", 2)

    add_card(
        s2, 0.55, 1.35, 5.9, 2.55,
        "Core Challenges",
        [
            "Finding music that matches daily emotional states manually is tedious.",
            "Real-world facial images suffer from shifting lighting, side shadows, and low-light camera sensor noise.",
            "Cluttered backgrounds and head tilt degrade raw classifier accuracy.",
        ],
    )
    add_card(
        s2, 6.85, 1.35, 5.9, 2.55,
        "Project Objective",
        [
            "Bridge classical EEM463 Digital Image Processing (Ch. 2, 3, 5) with deep vision models.",
            "Quantify how Bilateral Filtering + CLAHE rescue accuracy under degraded lighting & noise.",
            "Deliver a live web player mapping dominant emotion onto Russell's 4 Quadrants + Spotify.",
        ],
        title_color=TEAL,
    )

    # 4-Stage Pipeline Visual Flow
    stages = [
        ("Stage 1: Localization", "Haar Cascade + Primary User\nAffine Eye Alignment\nBilinear Resampling"),
        ("Stage 2: DIP Enhancement", "Grayscale Conversion\nBilateral Denoising\nAdaptive Gamma + CLAHE"),
        ("Stage 3: Classification", "Scratch CNN -> MobileNetV2\n-> ViT-Base (76.27% Acc)\nDominant Emotion (argmax)"),
        ("Stage 4: Music Player", "Russell 4-Quadrant (V, A)\nMood Matching / Regulation\nSpotify Embed + Local MP3"),
    ]
    x_pos = 0.55
    for idx, (st_title, st_body) in enumerate(stages):
        box = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x_pos), Inches(4.35), Inches(2.85), Inches(2.35))
        box.fill.solid()
        box.fill.fore_color.rgb = NAVY if idx % 2 == 0 else SLATE
        box.line.color.rgb = EMERALD
        box.line.width = Pt(1.8)
        stf = box.text_frame
        stf.word_wrap = True
        sp0 = stf.paragraphs[0]
        sp0.text = st_title
        sp0.alignment = PP_ALIGN.CENTER
        sp0.font.name = "Segoe UI"
        sp0.font.size = Pt(14.5)
        sp0.font.bold = True
        sp0.font.color.rgb = EMERALD
        sp0.space_after = Pt(10)

        for line in st_body.split("\n"):
            sp = stf.add_paragraph()
            sp.text = line
            sp.alignment = PP_ALIGN.CENTER
            sp.font.name = "Segoe UI"
            sp.font.size = Pt(12.5)
            sp.font.color.rgb = WHITE
            sp.space_after = Pt(4)

        if idx < 3:
            arr = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x_pos + 2.91), Inches(5.32), Inches(0.32), Inches(0.35))
            arr.fill.solid()
            arr.fill.fore_color.rgb = EMERALD
            arr.line.fill.background()
        x_pos += 3.28

    # --- SLIDE 3: FACE LOCALIZATION & GEOMETRIC ALIGNMENT ---
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Stage 1: Face Localization & Geometric Alignment (Ch. 2)", "Member 1", 3)

    add_card(
        s3, 0.55, 1.38, 6.0, 5.4,
        "Eliminating Background Interference (src/face_detector.py)",
        [
            "Viola–Jones Haar Cascade detects frontal faces in real time directly from webcam or uploaded images.",
            "Multi-Face Handling: Selects the Primary User automatically via maximum bounding-box area (w × h), ignoring background people.",
            "Eye-Center Alignment: Detects left & right eye centers in the upper face ROI and computes head tilt angle θ = arctan2(Δy, Δx) (clamped to ±25°).",
            "Backward-Mapped Affine Rotation: Rotates the face horizontally around its center with border replication (no unmapped holes).",
            "Bilinear Interpolation (cv2.INTER_LINEAR): Resamples the aligned face ROI cleanly to standard dimensions (48×48 / 96×96 / 224×224).",
            "Dataset Compatibility: Automatically falls back to full-frame ROI when evaluating tightly cropped 48×48 FER-2013 benchmark images.",
        ],
    )

    add_card(
        s3, 6.85, 1.38, 5.9, 2.55,
        "Mathematical Formulation (Gonzalez & Woods Ch. 2)",
        [
            "2D Affine Rotation Matrix around center (cx, cy) with tilt angle θ.",
            "Backward Mapping: (v, w) = T⁻¹{(x, y)} guarantees every output pixel receives an interpolated intensity.",
            "Bilinear weights: f(x+Δx, y+Δy) = Σ w_ij · f_ij over 4 nearest neighbors.",
        ],
        title_color=TEAL,
    )
    add_card(
        s3, 6.85, 4.18, 5.9, 2.6,
        "Why Geometric Alignment Matters",
        [
            "Removes ~70–85% irrelevant background pixels (walls, furniture, clothing).",
            "Standardizes eye & mouth positions so convolutional filters focus purely on expression muscles.",
            "Directly addresses the 'background interference' challenge in our Project Proposal.",
        ],
        title_color=EMERALD,
    )

    # --- SLIDE 4: LOW-LEVEL DIP ENHANCEMENT PIPELINE ---
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Stage 2: Low-Level Image Enhancement Pipeline (Ch. 3 & Ch. 5)", "Member 2", 4)

    add_card(
        s4, 0.55, 1.35, 5.55, 5.45,
        "Solving Shifting Light & Sensor Noise (src/preprocessing.py)",
        [
            "Image Formation Model: f(x, y) = i(x, y) · r(x, y). Uneven illumination i(x, y) masks fine expression edges r(x, y).",
            "Grayscale Luminance: Removes color-cast bias across warm/cool indoor lighting.",
            "Edge-Preserving Bilateral Filter: Smooths flat-region Gaussian sensor noise while preserving sharp eyebrow, eye, and lip contours (unlike Gaussian blur).",
            "Adaptive Power-Law (Gamma): Automatically computes γ from face mean intensity μ so dark rooms expand shadows (γ < 1).",
            "CLAHE vs. Global HE: Global CDF Equalization washes out flat skin and amplifies background noise. CLAHE (clipLimit=2.0, 4×4 tiles) equalizes local contrast safely.",
        ],
    )
    add_picture_fitted(s4, REPORTS_DIR / "fig1_dip_pipeline_comparison.png", 6.3, 1.3, 6.5, 5.55)

    # --- SLIDE 5: RUSSELL 4-QUADRANT MODEL & DATASET ---
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Emotion Space: Russell's 4 Quadrants & Dataset Strategy", "Member 3", 5)

    add_card(
        s5, 0.55, 1.35, 5.85, 5.45,
        "Why 4 Quadrants + Dominant Emotion?",
        [
            "Dataset: Open-source FER-2013 (Kaggle), filtered to 4 core quadrants: 21,005 train / 5,212 unseen test images.",
            "Q1 — Happy (+Valence, +Arousal)  ←  'happy' (1,774 test)",
            "Q2 — Angry (−Valence, +Arousal)  ←  'angry' (958 test)",
            "Q3 — Sad (−Valence, −Arousal)  ←  'sad' (1,247 test)",
            "Q4 — Relaxed (+Valence, −Arousal)  ←  'neutral' (1,233 test)",
            "Eliminates extreme class imbalance and overlap of 'Disgust' & 'Fear' while mapping 1-to-1 to music psychology.",
            "Dominant Emotion: Softmax produces probabilities P ∈ R⁴; argmax(P) selects dominant mood, and weighted sum places user on 2D (V, A) plane.",
        ],
    )
    val_img = REPORTS_DIR / "fig0_valence_arousal_4q.png"
    if val_img.exists():
        add_picture_fitted(s5, val_img, 6.65, 1.55, 6.1, 5.1)

    # --- SLIDE 6: 3-MODEL EVOLUTION ---
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Stage 3: 3-Model Evolution (CNN → MobileNetV2 → ViT-Base)", "Member 3", 6)

    add_picture_fitted(s6, REPORTS_DIR / "fig3_model_comparison.png", 0.5, 1.32, 8.15, 5.45)

    add_card(
        s6, 8.8, 1.35, 4.0, 5.42,
        "Key Progression Gains",
        [
            "1. Scratch CNN (48×48, 156K): 63.62% Acc, weak Sad Recall (37.0%).",
            "2. MobileNetV2 (96×96, TF): 63.70% Acc, boosted Sad Recall to 47.5% (+10.5 pts).",
            "3. ViT-Base (224×224, RTX 2060, FP16 + Label Smoothing 0.08): 76.27% Acc (+12.65 pts!).",
            "Happy F1 reached 90.00%!",
            "Sad Recall jumped +29.51 pts (37.0% → 66.5%).",
            "Approaches raw FER-2013 human-agreement ceiling (~65–75%).",
        ],
        title_color=EMERALD,
    )

    # --- SLIDE 7: CONFUSION MATRIX & TRAINING CURVES ---
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "ViT-Base Diagnostics: Confusion Matrix & Training Curves", "Member 3", 7)

    add_picture_fitted(s7, MODELS_DIR / "confusion_matrix_vit_4q.png", 0.45, 1.35, 5.45, 4.55)
    add_picture_fitted(s7, MODELS_DIR / "training_history_vit_4q.png", 6.05, 1.35, 6.8, 4.55)

    note = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(6.05), Inches(12.25), Inches(0.88))
    note.fill.solid()
    note.fill.fore_color.rgb = WHITE
    note.line.color.rgb = EMERALD
    ntf = note.text_frame
    ntf.word_wrap = True
    np0 = ntf.paragraphs[0]
    np0.text = "Key Insight: Diagonal dominance is strong across all 4 quadrants (Happy 90.1% recall; Angry 69.1%; Relaxed 71.9%; Sad 66.5%). Smooth validation convergence across 6 GPU epochs (68.96% → 76.27%) with AdamW + Cosine LR + Label Smoothing."
    np0.font.name = "Segoe UI"
    np0.font.size = Pt(12.5)
    np0.font.color.rgb = TEXT_DARK

    # --- SLIDE 8: EEM463 ABLATION STUDY ---
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "EEM463 Ablation Study: Proving the Value of Bilateral + CLAHE", "Member 2 & 3", 8)

    add_picture_fitted(s8, REPORTS_DIR / "fig2_ablation_bar_chart.png", 0.5, 1.38, 7.65, 5.3)

    add_card(
        s8, 8.35, 1.38, 4.45, 5.3,
        "Consistent Gains Across Architectures",
        [
            "MobileNetV2 (Lightweight CNN):",
            "  • Dark Room (γ=2.4): 54.49% → 58.71% (+4.22 pts)",
            "  • Side Shadow i(x,y): 55.35% → 58.38% (+3.03 pts)",
            "  • Gaussian Noise (σ=18): 33.17% → 53.42% (+20.24 pts / +61% rel.!)",
            "ViT-Base (Heavy 86M Transformer):",
            "  • Dark Room: 71.16% → 72.37% (+1.21 pts)",
            "  • Side Shadow: 72.62% → 73.31% (+0.69 pts)",
            "  • Gaussian Noise: 59.79% → 63.51% (+3.72 pts)",
        ],
        title_color=EMERALD,
    )

    # --- SLIDE 9: SPOTIFY INTEGRATION & LIVE DEMO ---
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Stage 4: Spotify Player, Mood Regulation & Live Streamlit Demo", "Member 4", 9)

    add_card(
        s9, 0.55, 1.38, 6.0, 5.35,
        "Music Recommendation & Dual Playback (src/music_player.py)",
        [
            "Continuous (Valence, Arousal) Coordinate: Computes probability-weighted user point on [-1, +1]².",
            "Euclidean Distance Matching: Selects closest Spotify tracks using d = √[(V_u − V_s)² + (E_u − E_s)²].",
            "Official Spotify Embedded Player: Streams real curated tracks across all 4 quadrants (16 verified Spotify Track IDs) without hitting deprecated Spotify API 403 limits.",
            "Offline Backup Mode: Royalty-free Pixabay MP3s ensure 100% reliable classroom demos even offline.",
            "Two Psychological Modes: Mood Matching (empathy) vs. Mood Regulation (gently lifts Angry/Sad toward Relaxed).",
        ],
    )
    add_card(
        s9, 6.85, 1.38, 5.9, 5.35,
        "Interactive Web Dashboard Features (app.py)",
        [
            "3 Input Modes: Random Dataset Sample (with Ground Truth check), Live Webcam Capture, and Photo Upload.",
            "Live Model Switcher: Toggle between ViT-Base (76.3%) and TensorFlow MobileNetV2 (63.7%) in real time.",
            "Live EEM463 DIP Inspector: Side-by-side ROI, Global HE, Bilateral + CLAHE images & intensity histograms.",
            "Live Lighting Degradation Simulator: Toggle Dark Room / Side Shadow / Noise live to watch CLAHE recover facial detail.",
            "▶ LIVE DEMO TIME (localhost:8501)",
        ],
        title_color=EMERALD,
    )

    # --- SLIDE 10: CONCLUSION, FUTURE WORK & REFERENCES ---
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Conclusion, Future Work & References", "All Members", 10)

    add_card(
        s10, 0.55, 1.35, 6.0, 2.55,
        "Key Conclusions",
        [
            "Delivered a working end-to-end Emotion-Based Music Player uniting EEM463 DIP, Vision Transformers, and Spotify.",
            "3-model progression lifted accuracy from 63.62% → 76.27% (90.0% Happy F1; +29.5% Sad Recall).",
            "Ablation proved Bilateral + CLAHE recovers up to +20.24 pts under sensor noise.",
        ],
        title_color=EMERALD,
    )
    add_card(
        s10, 6.85, 1.35, 5.9, 2.55,
        "Future Work",
        [
            "Retrain on 10-annotator Microsoft FERPlus crowd distributions (targeting 85–90% accuracy).",
            "Add temporal EMA smoothing for continuous multi-frame webcam streams.",
            "Expand from 4 quadrants to 6–7 Russell Circumplex emotions (e.g., Surprise / Excited).",
        ],
        title_color=TEAL,
    )
    add_card(
        s10, 0.55, 4.15, 12.2, 2.7,
        "Key Academic References",
        [
            "Gonzalez, R. C., & Woods, R. E., Digital Image Processing (3rd/4th Ed.), Pearson.",
            "Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization (CLAHE), Graphics Gems IV.",
            "Viola, P., & Jones, M. (2001). Rapid Object Detection using a Boosted Cascade of Simple Features, IEEE CVPR.",
            "Goodfellow, I. J., et al. (2015). Challenges in Representation Learning (FER-2013), Neural Networks.",
            "Barsoum, E., et al. (2016). Training Deep Networks for FER with Crowd-Sourced Label Distribution (FER+), ACM ICMI.",
            "Russell, J. A. (1980). A Circumplex Model of Affect, J. Personality & Social Psychology.  |  Dosovitskiy et al. (2021), ViT, ICLR.",
        ],
    )

    out_path = REPORTS_DIR / "EEM463_Emotion_Music_Player_Presentation.pptx"
    prs.save(str(out_path))
    print(f"Saved PPTX: {out_path}")
    return out_path


if __name__ == "__main__":
    build_deck()
