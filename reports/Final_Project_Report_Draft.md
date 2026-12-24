# Emotion-Based Music Player: Image Processing & Facial Emotion Recognition
**Course:** EEM463 – Introduction to Image Processing (Eskişehir Technical University)  
**Group Members:** Yaren Coşkun & Team (4 Members)

---

## Abstract
Music plays a central role in daily mood regulation, yet manually selecting tracks that match a listener's emotional state is often tedious. Simultaneously, extracting reliable facial expression cues in real-world conditions remains challenging due to shifting illumination, side shadows, sensor noise, and background interference. In this project, we design and implement an end-to-end **Emotion-Based Music Player** that combines classical **Digital Image Processing (DIP)** techniques—including Haar Cascade face localization, eye-based affine alignment with bilinear interpolation, edge-preserving bilateral denoising, adaptive gamma correction, and Contrast Limited Adaptive Histogram Equalization (CLAHE)—with progressive deep learning classifiers (**Custom Scratch CNN**, **MobileNetV2 Transfer Learning**, and a fine-tuned **Vision Transformer `ViT-Base`**) mapped onto **Russell's 4-Quadrant Valence–Arousal Model** (*Happy, Angry, Sad, Relaxed*). Evaluated on 5,212 unseen test images from FER-2013, accuracy progresses from **63.62%** (Scratch CNN) and **63.70%** (MobileNetV2) to **76.27% overall accuracy (74.46% macro F1, 90.00% Happy F1)** with our fine-tuned **ViT-Base**—approaching the human-agreement ceiling on raw FER-2013. Moreover, our EEM463 ablation study proves that Bilateral Filtering + CLAHE consistently improves robustness across all three challenging conditions, rescuing up to **+20.24 percentage points** (+61% relative gain) on MobileNetV2 and **+3.72 points** on ViT-Base under low-light Gaussian sensor noise. The system is deployed in an interactive **Streamlit** web dashboard featuring live DIP histogram visualizations, a 2D Valence–Arousal coordinate plot, **Mood Matching vs. Mood Regulation**, an official **Spotify Embedded Player**, and an offline royalty-free MP3 backup mode.

---

## 1. Problem Statement & Motivation
Extracting emotional cues from everyday webcam images faces two core image-processing challenges:
1. **Background Interference & Head Tilt:** Uncropped scenes contain cluttered backgrounds and tilted faces that degrade classification accuracy.
2. **Shifting Illumination & Sensor Noise:** Under the image formation model $f(x,y) = i(x,y) \cdot r(x,y)$, uneven lighting $i(x,y)$ and low-light sensor noise obscure subtle facial expression boundaries $r(x,y)$ around eyebrows, eyes, and mouth corners.

Our motivation is to bridge classical low-level image enhancement (Gonzalez & Woods, Chapters 2, 3, and 5) with modern deep vision models in a practical, real-time Spotify-connected media player.

---

## 2. System Architecture & Methodology

### 2.1. Stage 1 — Face Localization & Geometric Alignment (`src/face_detector.py`)
* **ROI Isolation:** OpenCV's Viola–Jones Haar Cascade isolates facial regions and removes background clutter. When multiple faces appear in a frame, the system selects the **primary user** (largest bounding box area $w \times h$).
* **Affine Alignment & Bilinear Resampling:** Detected eye centers $(x_L, y_L)$ and $(x_R, y_R)$ define the roll angle $\theta = \arctan2(y_R - y_L, x_R - x_L)$, corrected via backward-mapped 2D affine rotation and **Bilinear Interpolation** (`cv2.INTER_LINEAR`).

### 2.2. Stage 2 — Low-Level Image Enhancement Pipeline (`src/preprocessing.py`)
* **Grayscale Conversion:** Eliminates chromatic shifts and focuses purely on luminance structure.
* **Edge-Preserving Denoising (Bilateral Filter):** Suppresses flat-region sensor noise while preserving sharp expression edges (eyebrows, lips).
* **Illumination Normalization (Adaptive Gamma + CLAHE):** Rather than Global Histogram Equalization (which amplifies background noise and over-saturates flat skin regions), **CLAHE** (`clipLimit=2.0`, `tileGridSize=(4,4)`) equalizes local contrast across tiles while clipping histogram peaks (`reports/fig1_dip_pipeline_comparison.png`).

### 2.3. Stage 3 — 4-Quadrant Classification & 3-Model Evolution (`src/model_tf.py`, `src/model_vit.py`)
* **Russell's 4-Quadrant Mapping:** To eliminate severe class overlap (e.g., *Disgust* and *Fear* in FER-2013) and align directly with music psychology, we map facial expressions onto Russell's 2D Valence–Arousal plane:
  * **Q1 — Happy** *(Positive Valence, High Arousal)* $\leftarrow$ `happy`
  * **Q2 — Angry** *(Negative Valence, High Arousal)* $\leftarrow$ `angry`
  * **Q3 — Sad** *(Negative Valence, Low Arousal)* $\leftarrow$ `sad`
  * **Q4 — Relaxed** *(Positive Valence, Low Arousal)* $\leftarrow$ `neutral`
* **Three Progressive Architectures Evaluated on Identical Split (21,005 Train / 5,212 Test):**
  1. **Model 1 — Custom Scratch CNN** (`48×48×1`, 156K params, TensorFlow/Keras, 25 epochs)
  2. **Model 2 — MobileNetV2 Transfer Learning** (`96×96×3`, `alpha=0.5`, ImageNet weights, TensorFlow/Keras, 2-stage frozen + fine-tuning)
  3. **Model 3 — Vision Transformer (`ViT-Base`)** (`224×224×3`, `google/vit-base-patch16-224-in21k`, PyTorch CUDA FP16 on NVIDIA RTX 2060, AdamW + Cosine LR + Label Smoothing `0.08`, 6 epochs)
* **Dominant Emotion Selection:** The softmax vector $P \in \mathbb{R}^4$ yields both the **dominant emotion** ($\arg\max P$) and a continuous probability-weighted $(V, A)$ coordinate.

### 2.4. Stage 4 — Spotify Player, Mood Regulation & Web Dashboard (`src/music_player.py`, `app.py`)
* **Dual Playback Architecture:**
  * **Online Mode — Official Spotify Embedded Player:** Uses verified Spotify Track IDs mapped with `(Valence, Energy)` coordinates and Euclidean distance matching $d = \sqrt{(V_u - V_s)^2 + (E_u - E_s)^2}$, embedded directly in Streamlit without hitting Spotify's deprecated `audio-features`/`recommendations` API restrictions.
  * **Offline Backup Mode — Royalty-Free Pixabay MP3s:** Guarantees 100% reliable audio playback even without internet access.
* **Recommendation Strategies:** Users can switch live between **Mood Matching** (plays tracks matching detected emotion) and **Mood Regulation** (gently transitions negative *Angry/Sad* states toward calming *Relaxed* acoustics).

---

## 3. Experimental Results & EEM463 Ablation Study

### 3.1. Three-Model Progression on FER-2013 4-Quadrant Test Set ($N = 5,212$)

| Metric | Scratch CNN (`48×48`) | MobileNetV2 (`96×96`) | **ViT-Base (`224×224`)** | Improvement (CNN $\rightarrow$ ViT) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | 63.62% | 63.70% | **76.27%** | **+12.65 pts** |
| **Weighted F1-Score** | 63.34% | 64.10% | **76.26%** | **+12.92 pts** |
| **Macro F1-Score** | 60.91% | 61.95% | **74.46%** | **+13.55 pts** |
| **Happy F1-Score** | 82.46% | 80.10% | **90.00%** | **+7.54 pts** |
| **Angry F1-Score** | 56.62% | 56.40% | **70.61%** | **+13.99 pts** |
| **Relaxed F1-Score** | 59.17% | 59.39% | **70.54%** | **+11.37 pts** |
| **Sad F1-Score (Recall)** | 45.42% (36.97%) | 51.91% (47.47%) | **66.69% (66.48%)** | **+21.27 pts (+29.51% Recall)** |

*(See `reports/fig3_model_comparison.png`, `models/confusion_matrix_vit_4q.png`, and `models/training_history_vit_4q.png`.)*

> **Scientific Note on Dataset Ceiling:** As documented by Barsoum et al. (Microsoft Research, FER+), original FER-2013 exhibits substantial crowd-sourced label noise (~65±5% human agreement across 7 classes). Achieving **76.27%** accuracy (and **90.00%** F1 on *Happy*) across 4 quadrants without label cleaning approaches the intrinsic human-agreement ceiling of FER-2013.

### 3.2. EEM463 Ablation Study Under Challenging Imaging Conditions

Evaluating both our lightweight **MobileNetV2** and heavy **ViT-Base** models across three synthetic degradation scenarios proves that **Bilateral Filtering + CLAHE** delivers consistent gains across architectures (`reports/fig2_ablation_bar_chart.png`):

| Degradation Scenario | MobileNetV2 (Raw $\rightarrow$ DIP) | MobileNetV2 Gain | ViT-Base (Raw $\rightarrow$ DIP) | ViT-Base Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Dark Room ($\gamma = 2.4$)** | 54.49% $\rightarrow$ **58.71%** | **+4.22 pts** | 71.16% $\rightarrow$ **72.37%** | **+1.21 pts** |
| **Side Shadow Gradient $i(x,y)$** | 55.35% $\rightarrow$ **58.38%** | **+3.03 pts** | 72.62% $\rightarrow$ **73.31%** | **+0.69 pts** |
| **Gaussian Sensor Noise ($\sigma = 18$)** | 33.17% $\rightarrow$ **53.42%** | **+20.24 pts** | 59.79% $\rightarrow$ **63.51%** | **+3.72 pts** |

---

## 4. Conclusion & Future Work
This project demonstrates a complete, interactive **Emotion-Based Music Player** linking EEM463 digital image processing with modern deep learning and Spotify playback. Our experiments prove two key takeaways: (1) upgrading from a compact scratch CNN to a fine-tuned **Vision Transformer (`ViT-Base`)** boosts 4-quadrant accuracy by **+12.65 percentage points** to **76.27%** (**90.0% F1 on Happy**), and (2) classical low-level image processing (**Bilateral denoising + CLAHE**) remains vital under degraded imaging conditions—recovering up to **+20.24 points** under sensor noise. Future work includes re-training on multi-annotator **FERPlus** crowd distributions and adding temporal smoothing for continuous video streams.

---

## 5. 4-Member Presentation Slide Plan (8–10 Minutes Total)

| Slide(s) | Presenter | Content & Live Visuals |
| :---: | :---: | :--- |
| **1–2** | **Member 1** | Problem Statement, Motivation, Face Localization (Haar Cascade), Primary User Selection, Affine Eye Alignment & Bilinear Interpolation (`src/face_detector.py`). |
| **3–4** | **Member 2** | EEM463 DIP Pipeline: $f(x,y)=i(x,y)r(x,y)$, Bilateral vs. Gaussian Filter, Adaptive Gamma, Global HE vs. CLAHE + **`fig1_dip_pipeline_comparison.png`**. |
| **5–6** | **Member 3** | 3-Model Evolution (CNN `63.6%` $\rightarrow$ MobileNetV2 `63.7%` $\rightarrow$ **ViT-Base `76.3%`**, Happy `90%` F1): **`fig3_model_comparison.png`**, **`confusion_matrix_vit_4q.png`**, and **Ablation (`fig2_ablation_bar_chart.png`)**. |
| **7–8** | **Member 4** | Russell Valence–Arousal Space, Mood Matching vs. Mood Regulation, **Live Streamlit Demo** (Webcam + Lighting Simulator + **Spotify Embedded Player** & Offline MP3) & Conclusion. |

---

## References
1. Gonzalez, R. C., & Woods, R. E., *Digital Image Processing*, 3rd/4th Ed., Pearson.
2. Zuiderveld, K. (1994). "Contrast Limited Adaptive Histogram Equalization." *Graphics Gems IV*, pp. 474–485.
3. Viola, P., & Jones, M. (2001). "Rapid object detection using a boosted cascade of simple features." *IEEE CVPR*.
4. Goodfellow, I. J., et al. (2015). "Challenges in Representation Learning: A report on three machine learning contests." *Neural Networks*, 64, 59–63 (`arXiv:1307.0414`).
5. Barsoum, E., et al. (2016). "Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution." *ACM ICMI* (`arXiv:1608.01041`).
6. Russell, J. A. (1980). "A circumplex model of affect." *Journal of Personality and Social Psychology*, 39(6), 1161–1178.
7. Sandler, M., et al. (2018). "MobileNetV2: Inverted Residuals and Linear Bottlenecks." *IEEE CVPR*.
8. Dosovitskiy, A., et al. (2021). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." *ICLR* (`arXiv:2010.11929`).
