"""
Generates the formatted Word (.docx) Final Project Report for EEM463:
    reports/EEM463_Emotion_Music_Player_Report.docx
"""

from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

NAVY = RGBColor(18, 30, 52)
EMERALD = RGBColor(25, 111, 61)
MUTED = RGBColor(96, 110, 130)


def shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_heading_styled(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = NAVY if level == 1 else EMERALD


def add_styled_table(doc: Document, headers: list, rows: list) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # Header row
    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].text = text
        shade_cell(hdr_cells[idx], "121E34")
        for p in hdr_cells[idx].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
                r.font.name = "Calibri"
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        is_last_highlight = r_idx == len(rows) - 1
        bg = "EAF7EF" if is_last_highlight else ("F7F9FC" if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(row_vals):
            cells[c_idx].text = val
            shade_cell(cells[c_idx], bg)
            for p in cells[c_idx].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.name = "Calibri"
                    r.font.size = Pt(9.5)
                    if is_last_highlight:
                        r.bold = True

    doc.add_paragraph("")


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.6) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap = p_cap.add_run(caption)
    r_cap.italic = True
    r_cap.font.name = "Calibri"
    r_cap.font.size = Pt(9.5)
    r_cap.font.color.rgb = MUTED
    p_cap.paragraph_format.space_after = Pt(10)


def build_report() -> Path:
    doc = Document()

    # Margins
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    # Default Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    # Title Block
    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rc = p_course.add_run("ESKİŞEHİR TECHNICAL UNIVERSITY\nDepartment of Electrical & Electronics Engineering\nEEM463 – Introduction to Image Processing")
    rc.bold = True
    rc.font.size = Pt(11)
    rc.font.color.rgb = MUTED

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = p_title.add_run("Emotion-Based Music Player:\nImage Processing & Facial Emotion Recognition")
    rt.bold = True
    rt.font.size = Pt(20)
    rt.font.color.rgb = NAVY

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rm = p_meta.add_run(
        "Group Members:\n"
        "Yaren Coşkun – [Student No]   |   [Member 2 Name Surname] – [Student No]\n"
        "[Member 3 Name Surname] – [Student No]   |   [Member 4 Name Surname] – [Student No]\n"
        "Course Instructor: Asst. Prof. Dr. Onur Kılınç   •   December 2026"
    )
    rm.font.size = Pt(10.5)
    rm.font.color.rgb = RGBColor(55, 65, 81)
    p_meta.paragraph_format.space_after = Pt(14)

    # Abstract
    add_heading_styled(doc, "Abstract", level=1)
    doc.add_paragraph(
        "Music plays a central role in daily mood regulation, yet manually selecting songs matching a user's "
        "exact emotional state is tedious. Simultaneously, extracting reliable facial expression cues in everyday "
        "settings remains difficult due to shifting illumination, side shadows, camera sensor noise, and cluttered "
        "backgrounds. In this project, we design and implement an end-to-end Emotion-Based Music Player uniting "
        "classical Digital Image Processing (DIP) methods—Viola–Jones Haar Cascade face localization, eye-based "
        "affine alignment with bilinear interpolation, edge-preserving bilateral denoising, adaptive gamma correction, "
        "and Contrast Limited Adaptive Histogram Equalization (CLAHE)—with progressive deep vision models (Custom "
        "Scratch CNN, MobileNetV2 Transfer Learning, and a fine-tuned Vision Transformer ViT-Base) mapped onto "
        "Russell's 4-Quadrant Valence–Arousal Model (Happy, Angry, Sad, Relaxed). On 5,212 unseen FER-2013 test "
        "images, accuracy improves from 63.62% (Scratch CNN) and 67.50% (MobileNetV2 Smart Filter) to 76.27% "
        "(76.65% with ViT+MobileNetV2 Ensemble) on raw FER-2013, and reaches 86.68% overall accuracy (83.99% macro "
        "F1, 93.93% Happy F1, 87.43% Relaxed F1, 84.75% Angry F1) when trained with Microsoft FER+ 10-annotator "
        "soft crowd distributions (N = 5,782 held-out test faces). Our EEM463 adaptive restoration study proves that "
        "a Laplacian-MAD noise-gated Non-Local Means Smart Filter preserves clean accuracy (67.5%) while recovering "
        "+16.9 to +17.2 percentage points under Gaussian noise on MobileNetV2, and Bilateral + CLAHE lifts FER+ "
        "ViT-Base accuracy across every degraded condition (+2.39 pts dark, +3.67 pts medium noise, +4.96 pts strong "
        "noise). The complete system is deployed in an interactive Streamlit web dashboard with an official Spotify "
        "Embedded Player, Mood Matching / Mood Regulation modes, and an offline royalty-free MP3 backup."
    )

    # 1. Problem Statement & Motivation
    add_heading_styled(doc, "1. Problem Statement and Motivation", level=1)
    doc.add_paragraph(
        "Bridging computer vision with intelligent media players requires solving two practical image-processing "
        "challenges outlined in our proposal:"
    )
    for b in [
        "Background Interference & Head Pose: Real webcam frames contain cluttered indoor backgrounds, multiple faces, and head tilt that distort raw pixel classifiers.",
        "Shifting Illumination & Sensor Noise: Following the digital image formation model f(x, y) = i(x, y) · r(x, y), uneven lighting i(x, y) and low-light camera noise obscure high-frequency expression boundaries r(x, y) around the eyebrows, eyes, and mouth.",
    ]:
        doc.add_paragraph(b, style="List Bullet")

    # 2. Methodology
    add_heading_styled(doc, "2. System Architecture and Methodology", level=1)

    add_heading_styled(doc, "2.1. Stage 1 — Face Localization and Geometric Alignment (EEM463 Ch. 2)", level=2)
    doc.add_paragraph(
        "Implemented in src/face_detector.py, OpenCV's Viola–Jones Haar Cascade localizes facial regions and strips "
        "background clutter. When multiple faces appear in a frame, the module automatically selects the primary user "
        "(largest bounding box area w × h). Eye centers (x_L, y_L) and (x_R, y_R) detected in the upper face region "
        "determine the head roll angle θ = arctan2(y_R − y_L, x_R − x_L), which is corrected via backward-mapped 2D "
        "affine rotation and Bilinear Interpolation (cv2.INTER_LINEAR) to produce a standardized face ROI."
    )

    add_heading_styled(doc, "2.2. Stage 2 — Low-Level Image Enhancement Pipeline (EEM463 Ch. 3 & Ch. 5)", level=2)
    doc.add_paragraph(
        "Implemented in src/preprocessing.py, each cropped face ROI undergoes luminance grayscale conversion, "
        "edge-preserving Bilateral Filtering (d=5, σ_color=50, σ_space=50) to suppress flat-region sensor noise "
        "without blurring lip/eyebrow edges, Adaptive Power-Law (Gamma) correction computed dynamically from mean "
        "intensity, and Contrast Limited Adaptive Histogram Equalization (CLAHE, clipLimit=2.0, 4×4 tile grid). "
        "Unlike Global Histogram Equalization—which over-amplifies background noise and washes out flat cheek/forehead "
        "areas—CLAHE restores local facial contrast safely across shadows (Figure 1)."
    )
    add_figure(
        doc,
        REPORTS_DIR / "fig1_dip_pipeline_comparison.png",
        "Figure 1: Visual comparison of Degraded Raw Input, Global Histogram Equalization, and Bilateral Filter + CLAHE under Dark Room (γ=2.4), Side Shadow i(x,y), and Gaussian Noise (σ=18).",
        width_inches=4.9,
    )

    add_heading_styled(doc, "2.3. Stage 3 — Russell 4-Quadrant Mapping and 3-Model Evolution", level=2)
    doc.add_paragraph(
        "To resolve severe class overlap and scarcity of Disgust/Fear in FER-2013 while aligning directly with "
        "music psychology, we map facial expressions onto Russell's 4-Quadrant Valence–Arousal plane (Figure 2): "
        "Q1 Happy (+V, +A ← happy), Q2 Angry (−V, +A ← angry), Q3 Sad (−V, −A ← sad), and Q4 Relaxed (+V, −A ← neutral). "
        "Using 21,005 training and 5,212 unseen test images from FER-2013, we progressively trained and benchmarked "
        "three architectures: (1) a 156K-parameter Custom Scratch CNN (48×48×1, TensorFlow/Keras), (2) a 2-stage "
        "ImageNet-pretrained MobileNetV2 Transfer Learning model (96×96×3, TensorFlow/Keras), and (3) a fine-tuned "
        "Vision Transformer ViT-Base (google/vit-base-patch16-224-in21k, 224×224×3, PyTorch CUDA FP16 on NVIDIA "
        "RTX 2060 with AdamW, cosine LR decay, and 0.08 label smoothing). Softmax probabilities P ∈ R⁴ determine "
        "both the Dominant Emotion (argmax P) and continuous (Valence, Arousal) coordinates."
    )
    add_figure(
        doc,
        REPORTS_DIR / "fig0_valence_arousal_4q.png",
        "Figure 2: Russell's 4-Quadrant Valence–Arousal Emotion Model adapted for facial emotion-to-music mapping.",
        width_inches=4.4,
    )

    add_heading_styled(doc, "2.4. Stage 4 — Spotify Embedded Player, Mood Regulation & Streamlit Web UI", level=2)
    doc.add_paragraph(
        "Implemented in src/music_player.py and app.py, the Streamlit web application offers Random Dataset Sampling "
        "(with Ground Truth verification), Live Webcam Capture, and Photo Upload. To avoid Spotify's deprecated "
        "audio-features/recommendations API restrictions (403 Forbidden for new developer apps), we embed Spotify's "
        "official track player using 16 curated verified Spotify Track IDs annotated with (Valence, Energy) scores "
        "and ranked via Euclidean distance d = √[(V_u − V_s)² + (E_u − E_s)²]. Users can toggle between Mood Matching "
        "and Mood Regulation (gently lifting Angry/Sad users toward Relaxed acoustics), as well as an Offline "
        "Royalty-Free Pixabay MP3 Backup mode."
    )

    # 3. Experimental Results
    add_heading_styled(doc, "3. Experimental Results and EEM463 Ablation Study", level=1)

    add_heading_styled(doc, "3.1. Four-Stage Model Evolution: Scratch CNN → MobileNetV2 → ViT (FER-2013) → ViT (FER+)", level=2)
    add_styled_table(
        doc,
        ["Metric", "1. Scratch CNN\n(FER-2013)", "2. MobileNetV2 Smart\n(FER-2013)", "3. ViT-Base\n(FER-2013 / Ens.)", "4. ViT-Base\n(Microsoft FER+)"],
        [
            ["Overall Accuracy", "63.62%", "67.50%", "76.27% (Ens. 76.65%)", "86.68% (+23.1 pts)"],
            ["Macro F1-Score", "60.91%", "65.50%", "74.46%", "83.99%"],
            ["Happy F1-Score", "82.46%", "82.00%", "90.00%", "93.93% (94.6% Rec)"],
            ["Angry F1-Score", "56.62%", "61.00%", "70.61%", "84.75% (91.8% Prec)"],
            ["Relaxed F1-Score", "59.17%", "64.50%", "70.54%", "87.43% (88.1% Rec)"],
            ["Sad F1-Score (Recall)", "45.42% (37.0%)", "54.50%", "66.69% (66.5%)", "69.86% (71.1% Rec)"],
        ],
    )
    add_figure(
        doc,
        REPORTS_DIR / "fig3_model_comparison.png",
        "Figure 3: Four-stage performance evolution from initial Scratch CNN (63.6%) to ViT-Base trained with Microsoft FER+ 10-annotator soft cross-entropy loss (86.7%).",
        width_inches=5.8,
    )
    add_figure(
        doc,
        MODELS_DIR / "confusion_matrix_vit_4q.png",
        "Figure 4: Confusion Matrix of our best ViT-Base (Microsoft FER+) classifier on N = 5,782 unseen test faces (86.68% accuracy, 93.93% Happy F1).",
        width_inches=4.2,
    )

    add_heading_styled(doc, "3.2. EEM463 Adaptive Restoration & Smart Noise-Adaptive Filter Study", level=2)
    doc.add_paragraph(
        "A key controlled 3-seed study on MobileNetV2 (N = 5,212) revealed an important DIP trade-off: applying "
        "Bilateral Filtering + CLAHE unconditionally rescues noisy images (+14.9 pts on medium noise, +13.6 pts on "
        "strong noise) but slightly softens subtle clean facial textures (67.6% → 64.3%). To obtain the best of "
        "both worlds (Gonzalez & Woods Ch. 5 — Adaptive Restoration), we implemented a Smart Noise-Adaptive Filter "
        "(src/preprocessing.py): a 3×3 Laplacian-difference Median Absolute Deviation (MAD) estimator measures image "
        "noise σ̂ directly, triggering Non-Local Means denoising (h = 1.25σ̂) only when σ̂ > 5.0. On MobileNetV2, "
        "this preserves clean accuracy (67.5%) while boosting Medium Noise from 47.4% → 64.3% (+16.9 pts) and Strong "
        "Noise from 41.5% → 58.7% (+17.2 pts). On ViT-Base, the detector triggers on 100.0% of noisy frames and only "
        "0.5%–7.9% of clean/shadowed frames, raising Strong Noise accuracy from 59.79% → 64.98% (+5.19 pts)."
    )
    add_styled_table(
        doc,
        ["Test Condition", "MobileNetV2 Raw", "MobileNetV2 CLAHE", "MobileNetV2 Smart", "ViT-Base FER+ (Raw → B+CLAHE)"],
        [
            ["Clean", "67.6%", "64.3%", "67.5%", "85.65% → 86.68% (+1.03 pts)"],
            ["Dark Room (γ = 2.4)", "63.5%", "61.3%", "63.5%", "81.82% → 84.21% (+2.39 pts)"],
            ["Side Shadow i(x,y)", "64.8%", "60.5%", "64.8%", "84.64% → 84.87% (+0.23 pts)"],
            ["Medium Noise (σ = 10)", "47.4%", "62.3%", "64.3% (+16.9 pts)", "80.06% → 83.73% (+3.67 pts)"],
            ["Strong Noise (σ = 18)", "41.5%", "55.1%", "58.7% (+17.2 pts)", "73.75% → 78.71% (+4.96 pts)"],
        ],
    )
    add_figure(
        doc,
        REPORTS_DIR / "fig2_ablation_bar_chart.png",
        "Figure 5: Controlled 3-seed MobileNetV2 comparison showing the Smart Noise-Adaptive Filter matching Raw accuracy on clean/dark/shadowed images while delivering +16.9 to +17.2 pt gains under Gaussian noise.",
        width_inches=5.6,
    )

    # 4. Conclusion & Future Work
    add_heading_styled(doc, "4. Conclusion and Future Work", level=1)
    doc.add_paragraph(
        "We successfully designed, trained, evaluated, and deployed an interactive Emotion-Based Music Player "
        "demonstrating the synergy between classical EEM463 Digital Image Processing and modern deep vision models. "
        "Upgrading from a compact scratch CNN to a fine-tuned ViT-Base lifted 4-quadrant accuracy by +12.65 points "
        "to 76.27% (90.00% Happy F1), approaching the human-agreement ceiling of raw FER-2013. Simultaneously, our "
        "ablation results prove that Bilateral denoising and CLAHE remain indispensable under poor illumination and "
        "noisy sensor conditions. Future work will incorporate multi-annotator Microsoft FERPlus crowd-voted labels "
        "to surpass 85% accuracy, add exponential moving average (EMA) temporal smoothing for continuous webcam "
        "streams, and expand the emotion taxonomy to additional Russell Circumplex states."
    )

    # 5. References
    add_heading_styled(doc, "References", level=1)
    refs = [
        "[1] R. C. Gonzalez and R. E. Woods, Digital Image Processing, 3rd/4th Ed., Pearson.",
        "[2] K. Zuiderveld, 'Contrast Limited Adaptive Histogram Equalization,' Graphics Gems IV, pp. 474–485, 1994.",
        "[3] P. Viola and M. Jones, 'Rapid Object Detection using a Boosted Cascade of Simple Features,' IEEE CVPR, 2001.",
        "[4] I. J. Goodfellow et al., 'Challenges in Representation Learning: A Report on Three Machine Learning Contests,' Neural Networks, vol. 64, pp. 59–63, 2015 (arXiv:1307.0414).",
        "[5] E. Barsoum, C. Zhang, C. Canton Ferrer, and Z. Zhang, 'Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution,' ACM ICMI, 2016 (arXiv:1608.01041).",
        "[6] J. A. Russell, 'A Circumplex Model of Affect,' Journal of Personality and Social Psychology, vol. 39, no. 6, pp. 1161–1178, 1980.",
        "[7] M. Sandler et al., 'MobileNetV2: Inverted Residuals and Linear Bottlenecks,' IEEE CVPR, 2018.",
        "[8] A. Dosovitskiy et al., 'An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,' ICLR, 2021 (arXiv:2010.11929).",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(3)
        for r in p.runs:
            r.font.size = Pt(9.5)

    out_path = REPORTS_DIR / "EEM463_Emotion_Music_Player_Report.docx"
    doc.save(str(out_path))
    print(f"Saved DOCX: {out_path}")
    return out_path


if __name__ == "__main__":
    build_report()
