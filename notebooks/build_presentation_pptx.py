"""
Generates the 16-slide (20-minute, 4 slides per member) 16:9 PowerPoint presentation
with embedded Presenter View Speaker Notes for the EEM463 Final Presentation:
    reports/EEM463_Emotion_Music_Player_Presentation.pptx
"""

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

TOTAL_SLIDES = 16

# Color palette — Modern Dark Navy & Emerald Academic Theme
NAVY = RGBColor(18, 30, 52)
SLATE = RGBColor(34, 49, 74)
BG_LIGHT = RGBColor(246, 248, 252)
WHITE = RGBColor(255, 255, 255)
EMERALD = RGBColor(39, 174, 96)
TEAL = RGBColor(22, 160, 133)
BLUE = RGBColor(41, 128, 185)
AMBER = RGBColor(230, 126, 34)
TEXT_DARK = RGBColor(32, 39, 51)
TEXT_MUTED = RGBColor(96, 110, 130)
CARD_BG = RGBColor(255, 255, 255)
CARD_BORDER = RGBColor(214, 222, 234)


def set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, notes_text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = notes_text


def add_header(slide, title: str, speaker_badge: str, slide_num: int, badge_color: RGBColor = EMERALD) -> None:
    set_slide_bg(slide, BG_LIGHT)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.02))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.02), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = badge_color
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.16), Inches(9.5), Inches(0.7))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Segoe UI"
    p.font.size = Pt(23)
    p.font.bold = True
    p.font.color.rgb = WHITE

    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.15), Inches(0.25), Inches(2.75), Inches(0.5))
    badge.fill.solid()
    badge.fill.fore_color.rgb = badge_color
    badge.line.fill.background()
    btf = badge.text_frame
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = btf.paragraphs[0]
    bp.text = speaker_badge
    bp.alignment = PP_ALIGN.CENTER
    bp.font.name = "Segoe UI"
    bp.font.size = Pt(11.5)
    bp.font.bold = True
    bp.font.color.rgb = WHITE

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.28))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"EEM463 – Introduction to Image Processing  |  Emotion-Based Music Player  |  Slide {slide_num} / {TOTAL_SLIDES}"
    fp.font.name = "Segoe UI"
    fp.font.size = Pt(10)
    fp.font.color.rgb = TEXT_MUTED


def add_card(slide, left, top, width, height, title: str, bullets: list, title_color: RGBColor = NAVY, font_size: float = 13.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1.2)

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(height - 0.28))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(15.5)
    p0.font.bold = True
    p0.font.color.rgb = title_color
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(6)


def add_picture_fitted(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    if not img_path.exists():
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    final_w, final_h = iw * ratio, ih * ratio
    offset_x = left + (max_w - final_w) / 2.0
    offset_y = top + (max_h - final_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(offset_x), Inches(offset_y), width=Inches(final_w), height=Inches(final_h))


def add_table(slide, left, top, width, height, headers, rows):
    tbl_shape = slide.shapes.add_table(1 + len(rows), len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table

    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Segoe UI"
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows):
        is_last = r_idx == len(rows) - 1
        bg = RGBColor(232, 248, 238) if is_last else (RGBColor(246, 249, 253) if r_idx % 2 == 1 else WHITE)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            p.font.name = "Segoe UI"
            p.font.size = Pt(11.5)
            p.font.bold = is_last or (c_idx == 0)
            p.font.color.rgb = RGBColor(20, 90, 50) if is_last else TEXT_DARK


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # MEMBER 1 — SLIDES 1 to 4 (~4.5 minutes)
    # =========================================================================

    # SLIDE 1: TITLE SLIDE
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.32), Inches(7.5))
    band.fill.solid()
    band.fill.fore_color.rgb = EMERALD
    band.line.fill.background()

    pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(1.05), Inches(5.8), Inches(0.48))
    pill.fill.solid()
    pill.fill.fore_color.rgb = SLATE
    pill.line.color.rgb = EMERALD
    ptf = pill.text_frame
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.text = "EEM463 – Introduction to Image Processing  |  Final Presentation"
    pp.alignment = PP_ALIGN.CENTER
    pp.font.name = "Segoe UI"
    pp.font.size = Pt(13)
    pp.font.bold = True
    pp.font.color.rgb = EMERALD

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.85), Inches(11.5), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Emotion-Based Music Player"
    p.font.name = "Segoe UI"
    p.font.size = Pt(48)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Low-Level Digital Image Enhancement, 4-Quadrant Facial Emotion Recognition & Automated Spotify Playback"
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(198, 214, 232)
    p2.space_before = Pt(10)

    team_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(4.45), Inches(11.4), Inches(2.25))
    team_box.fill.solid()
    team_box.fill.fore_color.rgb = SLATE
    team_box.line.color.rgb = RGBColor(64, 86, 120)
    ttf = team_box.text_frame
    ttf.word_wrap = True
    tp0 = ttf.paragraphs[0]
    tp0.text = "Project Team (Eskişehir Technical University – Electrical & Electronics Engineering)"
    tp0.font.name = "Segoe UI"
    tp0.font.size = Pt(14)
    tp0.font.bold = True
    tp0.font.color.rgb = EMERALD
    tp0.space_after = Pt(8)
    for line in [
        "1. Yaren Coşkun — [Student ID]   |   2. [Member 2 Name Surname] — [Student ID]",
        "3. [Member 3 Name Surname] — [Student ID]   |   4. [Member 4 Name Surname] — [Student ID]",
        "Instructor: Asst. Prof. Dr. Onur Kılınç   •   December 2026   •   20-Minute Presentation & Live Demo",
    ]:
        mp = ttf.add_paragraph()
        mp.text = line
        mp.font.name = "Segoe UI"
        mp.font.size = Pt(14)
        mp.font.color.rgb = WHITE
        mp.space_after = Pt(6)
    add_notes(s1, "[Member 1 — ~0.5 min] Welcome the instructor and classmates. Introduce the 4 team members and briefly state the goal: an end-to-end Emotion-Based Music Player built on EEM463 image processing techniques, deep vision models, and Spotify.")

    # SLIDE 2: PROBLEM STATEMENT & MOTIVATION
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Problem Statement, Motivation & Real-World Challenges", "Member 1  |  ~1.5 min", 2, EMERALD)
    add_card(
        s2, 0.55, 1.35, 6.0, 5.4,
        "Why Is This Problem Challenging?",
        [
            "User Experience Gap: Music strongly regulates daily mood, yet manually browsing playlists to match a fleeting emotional state is tedious.",
            "Shifting Indoor Lighting: Webcam frames vary wildly between dark rooms, laptop-screen glare, and strong side shadows.",
            "Low-Light Sensor Noise: Affordable laptop webcams inject significant Gaussian noise under dim lighting, obscuring fine facial wrinkles.",
            "Background Interference & Head Tilt: Unconstrained rooms include background objects, multiple people, and rotated faces.",
            "Noisy Emotion Benchmarks: Raw in-the-wild datasets (FER-2013) contain ~20–25% noisy labels and severe class imbalance (Disgust/Fear).",
        ],
    )
    add_card(
        s2, 6.85, 1.35, 5.9, 2.55,
        "Core Engineering Motivation",
        [
            "Demonstrate the practical, measurable value of Low-Level DIP (Gonzalez & Woods Ch. 2, 3, 5) before deep learning.",
            "Prove quantitatively via Ablation Studies how Bilateral Filtering + CLAHE rescue accuracy under harsh degradations.",
        ],
        title_color=TEAL,
    )
    add_card(
        s2, 6.85, 4.15, 5.9, 2.6,
        "Key Project Outcomes",
        [
            "3-model evolution lifting 4-quadrant accuracy from 63.62% → 76.27% (90.00% Happy F1).",
            "Up to +20.24 percentage point accuracy recovery under Gaussian sensor noise via DIP preprocessing.",
            "Live Streamlit web player with Official Spotify Embeds, Mood Regulation & Offline MP3 backup.",
        ],
        title_color=EMERALD,
    )
    add_notes(s2, "[Member 1 — ~1.5 min] Connect directly to the original Project Proposal. Emphasize that this is NOT just calling a pre-trained neural network: shifting lighting, sensor noise, and background clutter are classic EEM463 Image Processing problems that we explicitly model and solve.")

    # SLIDE 3: END-TO-END ARCHITECTURE & TEAM DIVISION
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "End-to-End 4-Stage Architecture & Modular Design", "Member 1  |  ~1.0 min", 3, EMERALD)
    stages = [
        ("Stage 1: Localization", "Member 1\n\nsrc/face_detector.py\n• Haar Cascade ROI\n• Primary User (max area)\n• Eye Affine Alignment\n• Bilinear Resampling"),
        ("Stage 2: DIP Pipeline", "Member 2\n\nsrc/preprocessing.py\n• Grayscale Luminance\n• Bilateral Denoising\n• Adaptive Gamma\n• Global HE vs. CLAHE"),
        ("Stage 3: Classification", "Member 3\n\nmodel_tf.py / model_vit.py\n• Scratch CNN (63.6%)\n• MobileNetV2 (63.7%)\n• ViT-Base GPU (76.3%)\n• Dominant Emotion"),
        ("Stage 4: Music & UI", "Member 4\n\nmusic_player.py / app.py\n• Russell 4-Quadrants\n• Mood Match / Regulate\n• Official Spotify Embed\n• Offline MP3 + Streamlit"),
    ]
    x_pos = 0.55
    for idx, (st_title, st_body) in enumerate(stages):
        box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x_pos), Inches(1.45), Inches(2.85), Inches(3.85))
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
        sp0.font.size = Pt(15)
        sp0.font.bold = True
        sp0.font.color.rgb = EMERALD
        sp0.space_after = Pt(10)
        for line in st_body.split("\n"):
            sp = stf.add_paragraph()
            sp.text = line
            sp.alignment = PP_ALIGN.LEFT if line.startswith("•") else PP_ALIGN.CENTER
            sp.font.name = "Segoe UI"
            sp.font.size = Pt(12.5)
            sp.font.color.rgb = WHITE if not line.startswith("Member") else RGBColor(163, 228, 215)
            sp.font.bold = line.startswith("Member")
            sp.space_after = Pt(4)
        if idx < 3:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x_pos + 2.91), Inches(3.15), Inches(0.32), Inches(0.35))
            arr.fill.solid()
            arr.fill.fore_color.rgb = EMERALD
            arr.line.fill.background()
        x_pos += 3.28

    add_card(
        s3, 0.55, 5.55, 12.22, 1.35,
        "Technology Stack & Hardware",
        [
            "Python 3.12  •  OpenCV 4.14 (DIP & Haar)  •  TensorFlow/Keras 2.22 (CNN & MobileNetV2)  •  PyTorch CUDA 12.6 + HuggingFace Transformers (ViT-Base on NVIDIA RTX 2060)  •  Streamlit Web UI + Official Spotify Embeds.",
        ],
        font_size=12.5,
    )
    add_notes(s3, "[Member 1 — ~1.0 min] Walk left-to-right across the 4 modular stages and show how each of the 4 team members owns a clean Python module with clear inputs and outputs.")

    # SLIDE 4: STAGE 1 — FACE LOCALIZATION & GEOMETRIC ALIGNMENT
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Stage 1: Face Localization & Geometric Alignment (EEM463 Ch. 2)", "Member 1  |  ~1.5 min", 4, EMERALD)
    add_card(
        s4, 0.55, 1.35, 6.0, 5.45,
        "Pipeline Details (src/face_detector.py)",
        [
            "Viola–Jones Haar Cascade: Fast integral-image boosted cascade isolates frontal faces from cluttered indoor scenes.",
            "Primary User Selection: If multiple people are detected, the system computes area A = w × h for every bounding box and selects the largest (closest) face—highlighting it in green and background faces in gray.",
            "Eye-Center Roll Estimation: Detects left & right eye centers in the upper 60% of the face ROI and calculates tilt angle θ = arctan2(y_R − y_L, x_R − x_L) (clamped to ±25° against false matches).",
            "Backward-Mapped Affine Rotation: Rotates around face center with BORDER_REPLICATE so no black corners appear.",
            "Bilinear Resampling: Scales ROI smoothly to 48×48 / 96×96 / 224×224 without jagged nearest-neighbor artifacts.",
            "Graceful Dataset Fallback: Tightly cropped 48×48 FER-2013 test photos pass directly as full-frame ROIs.",
        ],
        font_size=13.0,
    )
    add_card(
        s4, 6.85, 1.35, 5.9, 2.75,
        "Course Link: Gonzalez & Woods Chapter 2",
        [
            "2D Homogeneous Affine Rotation Matrix T(θ) around (cx, cy).",
            "Backward Mapping (v, w) = T⁻¹{(x, y)} prevents unmapped holes/gaps that occur in forward mapping.",
            "Bilinear Interpolation: f(x+Δx, y+Δy) = (1−Δx)(1−Δy)f₀₀ + Δx(1−Δy)f₁₀ + (1−Δx)Δyf₀₁ + ΔxΔyf₁₁.",
        ],
        title_color=TEAL,
        font_size=13.0,
    )
    add_card(
        s4, 6.85, 4.35, 5.9, 2.45,
        "Practical Impact on Emotion Recognition",
        [
            "Eliminates ~70–85% irrelevant background pixels (walls, monitors, lighting fixtures).",
            "Aligns eyes horizontally so eyebrow furrowing and mouth curvature remain spatially consistent.",
            "Transitions cleanly into Member 2's Low-Level Enhancement Pipeline.",
        ],
        title_color=EMERALD,
        font_size=13.0,
    )
    add_notes(s4, "[Member 1 — ~1.5 min] Highlight the EEM463 Chapter 2 math directly! Mention Backward Mapping vs Forward Mapping and Bilinear Interpolation—the exact concepts covered in Weeks 3–4 of EEM463. Then hand off to Member 2.")

    # =========================================================================
    # MEMBER 2 — SLIDES 5 to 8 (~4.5 minutes)
    # =========================================================================

    # SLIDE 5: IMAGE FORMATION MODEL & SPATIAL DENOISING
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Stage 2A: Illumination Model & Spatial Denoising (Ch. 3 & Ch. 5)", "Member 2  |  ~1.0 min", 5, TEAL)
    add_card(
        s5, 0.55, 1.35, 6.0, 5.45,
        "Physical Basis: Illumination–Reflectance Model",
        [
            "Gonzalez & Woods Model: f(x, y) = i(x, y) · r(x, y), where i(x, y) is incident ambient illumination and r(x, y) is facial surface reflectance.",
            "Emotional cues (eyebrow wrinkles, eye aperture, lip corners) reside in high-frequency reflectance edges r(x, y).",
            "Uneven lighting i(x, y) and low-light camera noise corrupt pixel intensities before the classifier ever sees the face.",
            "Luminance Grayscale Conversion (Y = 0.299R + 0.587G + 0.114B) removes warm/cool lamp color shifts.",
        ],
    )
    add_card(
        s5, 6.85, 1.35, 5.9, 5.45,
        "Why Bilateral Filter Over Gaussian / Median?",
        [
            "Gaussian Filter (3×3): Linearly smooths all pixels—reduces noise but blurs critical mouth and eyebrow edges.",
            "Median Filter (3×3, Ch. 5): Best for impulse (salt-and-pepper) noise, less optimal for smooth Gaussian low-light webcam noise.",
            "Bilateral Filter (Selected Default — d=5, σ_color=50, σ_space=50): Combines spatial proximity weight with intensity-similarity weight.",
            "Result: Smooths flat-skin noise on cheeks/forehead while keeping sharp expression boundaries crisp!",
            "All 3 filters remain interactively selectable in our Streamlit sidebar for live comparison.",
        ],
        title_color=TEAL,
    )
    add_notes(s5, "[Member 2 — ~1.0 min] Explain the EEM463 f(x,y) = i(x,y)r(x,y) model and clearly contrast Gaussian vs Median vs Bilateral filtering—especially WHY edge preservation matters for facial expressions.")

    # SLIDE 6: ADAPTIVE GAMMA & GLOBAL HE VS CLAHE
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Stage 2B: Adaptive Gamma & Global HE vs. CLAHE (Ch. 3)", "Member 2  |  ~1.0 min", 6, TEAL)
    add_card(
        s6, 0.55, 1.35, 6.0, 5.45,
        "Adaptive Power-Law (Gamma) Transformation",
        [
            "Formula (Ch. 3): s = c · r^γ applied via 256-entry lookup table (LUT).",
            "Fixed γ fails when lighting changes from dim night rooms to sunny windows.",
            "Our Adaptive Rule: Computes face mean intensity μ ∈ [25, 230] and solves γ = ln(128/255) / ln(μ/255) (clamped to [0.55, 1.85]).",
            "Dark Room (μ < 128) → γ < 1 expands compressed shadow tones.",
            "Overexposed Face (μ > 128) → γ > 1 restores washed-out highlights.",
        ],
    )
    add_card(
        s6, 6.85, 1.35, 5.9, 5.45,
        "Global Histogram Equalization (HE) vs. CLAHE",
        [
            "Global HE (CDF Transform): s_k = (L−1) Σ p_r(r_j). Spreads intensity globally across the whole face.",
            "Global HE Weakness: Over-amplifies noise in flat skin regions and fails when one half of the face is in deep shadow.",
            "CLAHE (Contrast Limited Adaptive HE — Zuiderveld, 1994): Divides the face into local 4×4 tiles, equalizes each tile independently, and clips peaks at clipLimit = 2.0.",
            "Clipped pixels are redistributed uniformly, capping noise amplification while revealing shadows locally.",
            "Bilinear tile interpolation removes block boundaries seamlessly.",
        ],
        title_color=EMERALD,
    )
    add_notes(s6, "[Member 2 — ~1.0 min] Emphasize the exact EEM463 Week 5 histogram equalization CDF formula and explain why CLAHE solves Global HE's noise-amplification failure on shadowed faces.")

    # SLIDE 7: VISUAL ENHANCEMENT SHOWCASE (FIG 1)
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Visual Comparison Under Challenging Conditions (Figure 1)", "Member 2  |  ~1.0 min", 7, TEAL)
    add_picture_fitted(s7, REPORTS_DIR / "fig1_dip_pipeline_comparison.png", 0.55, 1.25, 6.95, 5.7)
    add_card(
        s7, 7.75, 1.35, 5.0, 5.45,
        "What to Observe Across the 4 Rows",
        [
            "Row 1 (Clean): Both HE and CLAHE boost contrast, but CLAHE avoids harsh binary look on cheeks.",
            "Row 2 (Dark Room, γ=2.4): Raw face loses eye/mouth visibility; CLAHE restores balanced facial contours cleanly.",
            "Row 3 (Side Shadow i(x,y)): Global HE leaves asymmetric harshness; CLAHE locally lifts the dark left cheek without blowing out the bright right side.",
            "Row 4 (Gaussian Noise, σ=18): Global HE catastrophically amplifies grain across the entire face! Bilateral + CLAHE suppresses grain AND restores clean facial structure.",
        ],
        title_color=TEAL,
    )
    add_notes(s7, "[Member 2 — ~1.0 min] Point directly at Row 3 (Side Shadow) and Row 4 (Gaussian Noise) in Figure 1. Show how Global HE explodes the noise in Row 4 while Bilateral + CLAHE cleans it dramatically.")

    # SLIDE 8: EEM463 SMART NOISE-ADAPTIVE FILTER & ABLATION STUDY (FIG 2)
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "EEM463 Adaptive Restoration: Smart Noise-Adaptive Filter (Ch. 5)", "Member 2  |  ~1.5 min", 8, TEAL)
    add_picture_fitted(s8, REPORTS_DIR / "fig2_ablation_bar_chart.png", 0.45, 1.32, 7.8, 5.38)
    add_card(
        s8, 8.4, 1.35, 4.4, 5.35,
        "Key Finding: Filter Only When Needed!",
        [
            "Problem: Applying Bilateral+CLAHE blindly to clean faces slightly softens subtle textures (67.6% → 64.3%).",
            "Smart Filter (Ch. 5 Adaptive Restoration): Estimates Gaussian noise σ̂ via 3×3 Laplacian-difference MAD operator; triggers Non-Local Means (h = 1.25σ̂) ONLY if σ̂ > 5.0.",
            "MobileNetV2 (3-seed mean, N=5,212):",
            "  • Clean: 67.5% (no loss vs 67.6% raw!)",
            "  • Med Noise (σ=10): 47.4% → 64.3% (+16.9 pts!)",
            "  • Strong Noise (σ=18): 41.5% → 58.7% (+17.2 pts!)",
            "ViT-Base (RTX 2060): Strong Noise jumps 59.8% → 65.0% (+5.2 pts; 100% noise detection!).",
        ],
        title_color=EMERALD,
        font_size=11.8,
    )
    add_notes(s8, "[Member 2 — ~1.5 min] Highlight this breakthrough EEM463 discovery! We didn't just blindly filter every image—we proved via 3-seed controlled experiments that unconditional CLAHE slightly hurts clean images, so we built a Laplacian-MAD noise estimator + gated Non-Local Means Smart Filter that triggers 100% on noisy images and <8% on clean ones, winning BOTH clean and noisy scenarios! Hand off to Member 3.")

    # =========================================================================
    # MEMBER 3 — SLIDES 9 to 12 (~5.0 minutes)
    # =========================================================================

    # SLIDE 9: EMOTION SPACE & DATASET STRATEGY
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Emotion Space: Russell's 4 Quadrants & Dataset Mapping", "Member 3  |  ~1.0 min", 9, BLUE)
    add_card(
        s9, 0.55, 1.35, 5.95, 5.45,
        "FER-2013 → Russell's 4 Quadrants (21,005 Train / 5,212 Test)",
        [
            "Dataset: Open-source FER-2013 (Goodfellow et al.) — unconstrained in-the-wild 48×48 grayscale faces.",
            "Why 4 Quadrants instead of 7 classes? Disgust (<450 train samples) and Fear suffer severe overlap in FER-2013 and have unclear music mappings.",
            "Q1 Happy (+V, +A) ← 'happy'  (1,774 test samples)",
            "Q2 Angry (−V, +A) ← 'angry'  (958 test samples)",
            "Q3 Sad (−V, −A) ← 'sad'  (1,247 test samples)",
            "Q4 Relaxed (+V, −A) ← 'neutral'  (1,233 test samples — calm resting face)",
            "Dominant Emotion: Softmax outputs P ∈ R⁴; argmax(P) drives music selection while weighted anchors map user to continuous (V, A).",
        ],
        font_size=12.8,
    )
    add_picture_fitted(s9, REPORTS_DIR / "fig0_valence_arousal_4q.png", 6.75, 1.5, 6.0, 5.15)
    add_notes(s9, "[Member 3 — ~1.0 min] Explain why mapping FER-2013 onto Russell's 4 Quadrants bridges computer vision with music psychology cleanly, and note how 'Neutral' represents the calm/low-arousal non-negative state (Relaxed).")

    # SLIDE 10: 3 CLASSIFICATION ARCHITECTURES COMPARED
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Stage 3: Three Progressive Deep Vision Architectures", "Member 3  |  ~1.5 min", 10, BLUE)
    add_table(
        s10, 0.55, 1.4, 12.22, 3.25,
        ["Architecture", "Framework & Hardware", "Input & Params", "Training Strategy", "Key Strength / Limitation"],
        [
            [
                "1. Custom Scratch CNN\n(Baseline)",
                "TensorFlow / Keras\n(CPU, 25 epochs)",
                "48×48×1\n156K params",
                "3 Conv-BN-ReLU blocks, GAP, balanced class weights",
                "Ultra-lightweight (<5 ms), strong Happy (82.5%), weak Sad Recall (37.0%)",
            ],
            [
                "2. MobileNetV2\n(Transfer Learning)",
                "TensorFlow / Keras\n(CPU, 4+12 epochs)",
                "96×96×3\n~700K (α=0.5)",
                "ImageNet weights: Stage 1 frozen head + Stage 2 fine-tune top 45 layers",
                "Boosted Sad Recall +10.5 pts (47.5%) & Weighted F1 to 64.1%; fast CPU inference",
            ],
            [
                "3. ViT-Base\n(Vision Transformer)",
                "PyTorch CUDA 12.6\n(RTX 2060 GPU, 6 ep)",
                "224×224×3\n86M params",
                "ImageNet-21K ViT, FP16 mixed precision, AdamW + Cosine LR, Label Smoothing 0.08",
                "Global self-attention links eyes + eyebrows + mouth simultaneously → 76.27% Acc!",
            ],
        ],
    )
    add_card(
        s10, 0.55, 4.92, 12.22, 1.9,
        "Why Vision Transformer (ViT-Base) + Label Smoothing Made a Huge Leap",
        [
            "Self-Attention across 16×16 facial patches captures long-range co-occurrence (e.g., furrowed eyebrows + tense lips for Angry vs. drooping eyes + neutral mouth for Sad).",
            "Label Smoothing (ε = 0.08) prevents over-confidence on FER-2013's ~20% noisy crowd labels, improving unseen test generalization dramatically.",
        ],
        title_color=EMERALD,
        font_size=13.0,
    )
    add_notes(s10, "[Member 3 — ~1.5 min] Walk through the scientific iteration: we didn't stop at our first 63.6% CNN! We tested ImageNet Transfer Learning (MobileNetV2) and then leveraged the local NVIDIA RTX 2060 GPU to fine-tune a Vision Transformer (ViT-Base) with zero test leakage.")

    # SLIDE 11: 3-MODEL PERFORMANCE EVOLUTION (FIG 3)
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Experimental Results: 3-Model Performance Evolution (N = 5,212)", "Member 3  |  ~1.5 min", 11, BLUE)
    add_picture_fitted(s11, REPORTS_DIR / "fig3_model_comparison.png", 0.5, 1.32, 8.2, 5.45)
    add_card(
        s11, 8.85, 1.35, 3.95, 5.42,
        "Headline Improvements",
        [
            "Overall Accuracy: 63.62% → 76.27% (+12.65 pts).",
            "Macro F1-Score: 60.91% → 74.46% (+13.55 pts).",
            "Happy F1: Reached 90.00% (89.9% Prec / 90.1% Rec).",
            "Angry F1: 56.62% → 70.61% (+13.99 pts).",
            "Sad Recall: 36.97% → 66.48% (+29.51 pts!).",
            "Human Ceiling Note: Barsoum et al. (FER+) showed raw FER-2013 human agreement is ~65±5% (7 classes); 76.3% on 4 classes is near human ceiling!",
        ],
        title_color=EMERALD,
        font_size=12.4,
    )
    add_notes(s11, "[Member 3 — ~1.5 min] Highlight the massive jump on EVERY metric—especially Sad Recall jumping nearly +30 percentage points and Happy reaching 90.0% F1. Pre-empt the professor's question 'Why not 95%?' by citing Barsoum et al. (Microsoft FER+) on raw FER-2013 label noise.")

    # SLIDE 12: VIT-BASE DIAGNOSTICS (CONFUSION MATRIX & TRAINING CURVES)
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "ViT-Base Error Analysis: Confusion Matrix & Convergence", "Member 3  |  ~1.0 min", 12, BLUE)
    add_picture_fitted(s12, MODELS_DIR / "confusion_matrix_vit_4q.png", 0.45, 1.35, 5.45, 4.55)
    add_picture_fitted(s12, MODELS_DIR / "training_history_vit_4q.png", 6.05, 1.35, 6.8, 4.55)
    add_card(
        s12, 0.55, 6.0, 12.22, 0.96,
        "Diagnostic Takeaways",
        [
            "Strong diagonal dominance across all 4 quadrants; remaining errors are mainly subtle Sad ↔ Relaxed and Angry ↔ Sad boundaries (where human raters also disagree). Validation accuracy rises smoothly across 6 epochs (68.96% → 76.27%).",
        ],
        title_color=NAVY,
        font_size=12.0,
    )
    add_notes(s12, "[Member 3 — ~1.0 min] Briefly point to the strong diagonal in the confusion matrix and smooth validation curve (no collapse/divergence). Explain that remaining Sad vs Relaxed confusions are genuinely ambiguous micro-expressions. Hand off to Member 4.")

    # =========================================================================
    # MEMBER 4 — SLIDES 13 to 16 (~6.0 minutes including 3.5-min Live Demo)
    # =========================================================================

    # SLIDE 13: EMOTION-TO-MUSIC MAPPING & SPOTIFY ARCHITECTURE
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "Stage 4A: Valence–Arousal Matching & Spotify Architecture", "Member 4  |  ~1.0 min", 13, AMBER)
    add_card(
        s13, 0.55, 1.35, 6.0, 5.45,
        "Mathematical Emotion-to-Track Matching (src/music_player.py)",
        [
            "Continuous User Coordinate: Softmax probabilities P = [p_A, p_H, p_R, p_S] weight Russell quadrant anchors (±0.70, ±0.70) to yield exact user coordinates (V_u, A_u) ∈ [−1, +1]².",
            "Normalized Feature Space: User (V_u, A_u) is scaled to [0, 1]² to match Spotify's Valence & Energy audio metrics.",
            "Euclidean Distance Ranking: Every track s in the target quadrant is scored by d(u, s) = √[(V_u − V_s)² + (E_u − E_s)²]; top closest tracks are selected with variety.",
            "Example Matches: Happy → Pharrell 'Happy', Dua Lipa 'Levitating'; Angry → Linkin Park 'Numb', Metallica; Sad → Adele, Coldplay 'Fix You'; Relaxed → Ludovico Einaudi, Norah Jones.",
        ],
        font_size=12.8,
    )
    add_card(
        s13, 6.85, 1.35, 5.9, 5.45,
        "Engineering Around Spotify API Restrictions",
        [
            "Real-World API Challenge: Spotify restricted /v1/audio-features and /v1/recommendations (returning 403 Forbidden for new developer apps).",
            "Our Robust Solution — Official Spotify Embedded Player: Uses 16 curated, verified Spotify Track IDs rendered natively inside Streamlit via iframe.",
            "Zero OAuth walls, zero quota crashes, full album art, play controls, and direct 'Open in Spotify App' link!",
            "100% Offline Reliability Backup: Includes 12 royalty-free Pixabay MP3 tracks across data/music/{happy,angry,sad,relaxed}/ so playback works even without internet.",
        ],
        title_color=EMERALD,
        font_size=12.8,
    )
    add_notes(s13, "[Member 4 — ~1.0 min] Mention the practical engineering win: solving Spotify's 403 API deprecation cleanly with Official Spotify Embeds + Euclidean Valence-Energy matching + an offline royalty-free MP3 backup for classroom reliability.")

    # SLIDE 14: MOOD MATCHING VS REGULATION & WEB DASHBOARD
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "Stage 4B: Mood Regulation & Interactive Streamlit Dashboard", "Member 4  |  ~1.0 min", 14, AMBER)
    add_card(
        s14, 0.55, 1.35, 6.0, 5.45,
        "Two Psychological Recommendation Modes",
        [
            "Mode 1 — Mood Matching (Empathy / Isomorphic): Plays songs aligned with the detected quadrant (e.g., Sad → melancholic acoustic ballads; Angry → high-energy rock).",
            "Mode 2 — Mood Regulation (Therapeutic Uplift): When negative emotions (Angry or Sad) are detected, avoids jarring jumps and gently guides the user toward calming, warm Relaxed tracks.",
            "Positive states (Happy / Relaxed) are preserved seamlessly in both modes.",
            "Gives listeners personal control via a single sidebar switch.",
        ],
    )
    add_card(
        s14, 6.85, 1.35, 5.9, 5.45,
        "Interactive Web Dashboard Features (app.py)",
        [
            "3 Flexible Inputs: Random Dataset Sampler (with Ground Truth match indicator), Live Webcam Capture, and Photo Upload.",
            "Live Model Switcher: Switch instantaneously between ViT-Base (76.27% Acc) and TensorFlow MobileNetV2 (63.70% Acc).",
            "Live EEM463 DIP Showcase: Displays Detected Face, Raw Grayscale ROI, Global HE, Bilateral + CLAHE, and 3 comparative histograms in real time.",
            "Challenging Lighting Simulator: Inject synthetic Dark Room, Side Shadow, or Gaussian Noise live to watch CLAHE recover facial detail.",
        ],
        title_color=TEAL,
    )
    add_notes(s14, "[Member 4 — ~1.0 min] Explain Mood Matching vs Mood Regulation and preview the dashboard layout before switching to the live browser window.")

    # SLIDE 15: LIVE DEMO CHECKLIST
    s15 = prs.slides.add_slide(blank)
    set_slide_bg(s15, NAVY)
    band15 = s15.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    band15.fill.solid()
    band15.fill.fore_color.rgb = EMERALD
    band15.line.fill.background()

    tb15 = s15.shapes.add_textbox(Inches(0.8), Inches(0.65), Inches(11.7), Inches(1.1))
    tf15 = tb15.text_frame
    p15 = tf15.paragraphs[0]
    p15.text = "▶  LIVE SYSTEM DEMONSTRATION  (localhost:8501)"
    p15.font.name = "Segoe UI"
    p15.font.size = Pt(34)
    p15.font.bold = True
    p15.font.color.rgb = EMERALD

    p15s = tf15.add_paragraph()
    p15s.text = "Member 4  •  ~3.5 Minutes  •  Switch to Browser Window"
    p15s.font.name = "Segoe UI"
    p15s.font.size = Pt(16)
    p15s.font.color.rgb = RGBColor(198, 214, 232)

    demo_steps = [
        ("1. Random Dataset Verification (~45s)", "Click 'Pick New Random Photo' twice → show Ground Truth match, 4-quadrant probabilities & Valence–Arousal star marker."),
        ("2. Live EEM463 DIP & Lighting Simulator (~60s)", "Turn on 'Dark Room (γ=2.4)' and 'Gaussian Noise' in sidebar → compare Raw vs. Global HE vs. Bilateral + CLAHE and live histograms."),
        ("3. Live Webcam Emotion Capture (~45s)", "Switch to 'Webcam Capture', show smile vs. neutral/angry expression → inspect primary face box, eye alignment angle & ViT prediction."),
        ("4. Spotify Player, Mood Regulation & Offline MP3 (~60s)", "Play matched Spotify track → toggle 'Mood Regulation' on Angry/Sad → show 'Local Royalty-Free MP3' offline backup mode."),
    ]
    y_pos = 2.05
    for d_title, d_desc in demo_steps:
        box = s15.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(y_pos), Inches(11.7), Inches(1.1))
        box.fill.solid()
        box.fill.fore_color.rgb = SLATE
        box.line.color.rgb = EMERALD
        box.line.width = Pt(1.4)
        dtf = box.text_frame
        dtf.word_wrap = True
        dp0 = dtf.paragraphs[0]
        dp0.text = d_title
        dp0.font.name = "Segoe UI"
        dp0.font.size = Pt(15)
        dp0.font.bold = True
        dp0.font.color.rgb = EMERALD
        dp1 = dtf.add_paragraph()
        dp1.text = d_desc
        dp1.font.name = "Segoe UI"
        dp1.font.size = Pt(13)
        dp1.font.color.rgb = WHITE
        y_pos += 1.25

    add_notes(s15, "[Member 4 — ~3.5 min] Alt-Tab to localhost:8501 (opened beforehand via baslat_web_paneli.bat) and walk calmly through the 4 demo actions. Return to Slide 16 for the final wrap-up.")

    # SLIDE 16: CONCLUSION, FUTURE WORK & REFERENCES
    s16 = prs.slides.add_slide(blank)
    add_header(s16, "Conclusion, Future Work & Academic References", "All Members  |  ~1.0 min", 16, EMERALD)
    add_card(
        s16, 0.55, 1.32, 6.0, 2.55,
        "Key Project Achievements",
        [
            "Built a complete, modular Emotion-Based Music Player uniting EEM463 DIP, Vision Transformers, and Spotify.",
            "3-model progression boosted accuracy from 63.62% → 76.27% (90.0% Happy F1; +29.5% Sad Recall).",
            "Ablation proved Bilateral + CLAHE delivers up to +20.24 pts gain under sensor noise.",
        ],
        title_color=EMERALD,
        font_size=12.8,
    )
    add_card(
        s16, 6.85, 1.32, 5.9, 2.55,
        "Future Work",
        [
            "Train on 10-annotator Microsoft FERPlus crowd distributions (targeting 85–90% accuracy).",
            "Add temporal EMA smoothing & cooldown lock for continuous real-time video streams.",
            "Expand from 4 quadrants to 6–7 Russell Circumplex emotions (e.g., Surprise / Excited).",
        ],
        title_color=TEAL,
        font_size=12.8,
    )
    add_card(
        s16, 0.55, 4.1, 12.22, 2.8,
        "Academic References & Open-Source Repository",
        [
            "Gonzalez, R. C., & Woods, R. E., Digital Image Processing (3rd/4th Ed.), Pearson.  |  Zuiderveld, K. (1994), CLAHE, Graphics Gems IV.",
            "Viola, P., & Jones, M. (2001), Boosted Cascade Face Detection, IEEE CVPR.  |  Goodfellow et al. (2015), FER-2013, Neural Networks.",
            "Barsoum et al. (2016), FER+ Crowd-Sourced Label Distribution, ACM ICMI.  |  Russell, J. A. (1980), Circumplex Model of Affect.",
            "Sandler et al. (2018), MobileNetV2, IEEE CVPR.  |  Dosovitskiy et al. (2021), Vision Transformer (ViT), ICLR.",
            "Project GitHub Repository: https://github.com/yarencoskun000/Emotion-Based-Music-Player-Projectt   •   Thank You! Questions?",
        ],
        font_size=12.0,
    )
    add_notes(s16, "[All Members — ~1.0 min] Summarize the 3 headline takeaways, mention FERPlus as clear future work, share the GitHub link, and invite questions from the instructor and class.")

    out_path = REPORTS_DIR / "EEM463_Emotion_Music_Player_Presentation.pptx"
    prs.save(str(out_path))
    print(f"Saved 16-slide (20-min) PPTX: {out_path}")
    return out_path


if __name__ == "__main__":
    build_deck()
