# Emotion-Based Music Player: Image Processing & Facial Emotion Recognition
**Course:** EEM463 – Introduction to Image Processing (Eskişehir Technical University)  
**Group Members:** Yaren Coşkun & Team (4 Members)

---

## Abstract
Music plays a central role in daily mood regulation, yet manually selecting tracks that match a listener's current emotional state is often tedious. Simultaneously, extracting reliable facial expression cues in real-world conditions remains challenging due to shifting illumination, side shadows, sensor noise, and background interference. In this project, we design and implement an end-to-end **Emotion-Based Music Player** that combines classical **Digital Image Processing (DIP)** techniques—including Haar Cascade face localization, eye-based affine alignment with bilinear interpolation, edge-preserving bilateral denoising, adaptive gamma correction, and Contrast Limited Adaptive Histogram Equalization (CLAHE)—with a **TensorFlow/Keras MobileNetV2 Transfer Learning** classifier mapped onto **Russell's 4-Quadrant Valence–Arousal Model** (*Happy, Angry, Sad, Relaxed*). Evaluated on 5,212 test images from FER-2013, the system achieves **63.70% accuracy (64.10% weighted F1)** across the 4 quadrants. More importantly, our EEM463 ablation experiments demonstrate that the DIP preprocessing pipeline recovers **+4.22 percentage points** under dark-room illumination ($\gamma = 2.4$), **+3.03 points** under uneven side shadows, and **+20.24 points** (+61% relative gain) under low-light Gaussian sensor noise ($\sigma = 18$). The complete pipeline is deployed in an interactive **Streamlit** web dashboard featuring live DIP histogram visualizations, a 2D Valence–Arousal coordinate map, and automated royalty-free audio playback.

---

## 1. Problem Statement & Motivation
Extracting emotional cues from everyday webcam images faces two core image-processing challenges:
1. **Background Interference & Head Tilt:** Uncropped scenes contain cluttered backgrounds and tilted faces that degrade classification accuracy.
2. **Shifting Illumination & Sensor Noise:** Under the image formation model $f(x,y) = i(x,y) \cdot r(x,y)$, uneven lighting $i(x,y)$ and low-light sensor noise obscure subtle facial expression boundaries $r(x,y)$ around eyebrows, eyes, and mouth corners.

Our motivation is to bridge classical low-level image enhancement (Gonzalez & Woods, Chapters 2, 3, and 5) with modern lightweight deep learning in a practical, user-facing media player.

---

## 2. System Architecture & Methodology

### 2.1. Stage 1 — Face Localization & Geometric Alignment (`src/face_detector.py`)
* **ROI Isolation:** OpenCV's Viola–Jones Haar Cascade isolates facial regions and removes background clutter. When multiple faces appear in a frame, the system selects the **primary user** (largest bounding box area $w \times h$).
* **Affine Alignment & Bilinear Resampling:** Detected eye centers $(x_L, y_L)$ and $(x_R, y_R)$ define the roll angle $\theta = \arctan2(y_R - y_L, x_R - x_L)$, corrected via backward-mapped 2D affine rotation and **Bilinear Interpolation** (`cv2.INTER_LINEAR`).

### 2.2. Stage 2 — Low-Level Image Enhancement Pipeline (`src/preprocessing.py`)
* **Grayscale Conversion:** Eliminates chromatic shifts and focuses purely on luminance structure.
* **Edge-Preserving Denoising (Bilateral Filter):** Unlike isotropic Gaussian blur, bilateral filtering suppresses flat-region sensor noise while preserving sharp expression edges (eyebrows, lips).
* **Illumination Normalization (Adaptive Gamma + CLAHE):** Rather than Global Histogram Equalization (which amplifies background noise and over-saturates flat skin regions), **CLAHE** (`clipLimit=2.0`, `tileGridSize=(4,4)`) equalizes local contrast across tiles while clipping histogram peaks. Visual comparisons are shown in `reports/fig1_dip_pipeline_comparison.png`.

### 2.3. Stage 3 — 4-Quadrant Classification & Dominant Emotion (`src/model_tf.py`)
* **Russell's 4-Quadrant Mapping:** To eliminate severe class overlap (e.g., *Disgust* and *Fear* in FER-2013) and align directly with music psychology, we map facial expressions onto Russell's 2D Valence–Arousal plane:
  * **Q1 — Happy** *(Positive Valence, High Arousal)* $\leftarrow$ `happy`
  * **Q2 — Angry** *(Negative Valence, High Arousal)* $\leftarrow$ `angry`
  * **Q3 — Sad** *(Negative Valence, Low Arousal)* $\leftarrow$ `sad`
  * **Q4 — Relaxed** *(Positive Valence, Low Arousal)* $\leftarrow$ `neutral`
* **Two-Model Comparison:**
  1. **Baseline Custom CNN (from scratch, 156K params, `48×48×1`, 25 epochs)**
  2. **Transfer Learning MobileNetV2 (`alpha=0.5`, ImageNet weights, `96×96×3`, 2-stage training: 4 epochs frozen head + 12 epochs fine-tuning top 45 layers with label smoothing `0.05`)**
* **Dominant Emotion Selection:** The softmax vector $P \in \mathbb{R}^4$ yields both the **dominant emotion** ($\arg\max P$) and a continuous probability-weighted $(V, A)$ coordinate.

### 2.4. Stage 4 — Interactive Web Dashboard & Audio Playback (`src/music_player.py`, `app.py`)
* Built in **Streamlit**, supporting three input modes: **Random Dataset Sampling**, **Live Webcam Capture**, and **Photo Upload**.
* Displays real-time DIP intermediate frames, comparative intensity histograms (Input vs. Global HE vs. CLAHE), the 4-Quadrant Valence–Arousal plot, and automated playback of Creative Commons / royalty-free Pixabay MP3 tracks.

---

## 3. Experimental Results & EEM463 Ablation Study

### 3.1. Model Comparison on FER-2013 4-Quadrant Test Set ($N = 5,212$)

| Metric | Scratch Custom CNN (`48×48`) | **MobileNetV2 Transfer Learning (`96×96`)** |
| :--- | :---: | :---: |
| **Overall Accuracy** | 63.62% | **63.70%** |
| **Weighted F1-Score** | 63.34% | **64.10%** |
| **Macro F1-Score** | 60.91% | **61.95%** |
| **Happy Precision** | 84.76% | **85.68%** |
| **Sad Recall** | 36.97% | **47.47% (+10.50 pts)** |

*(See `models/confusion_matrix_4q.png` and `models/training_history_4q.png`.)*

### 3.2. Ablation Study Under Challenging Imaging Conditions

To quantify the real-world value of our DIP preprocessing pipeline, we evaluated the trained MobileNetV2 model on three synthetic degradation scenarios **with** vs. **without** Bilateral Filtering + CLAHE (`reports/fig2_ablation_bar_chart.png`):

| Degradation Scenario | Without DIP (Raw Input) | **With Bilateral + CLAHE** | **Accuracy Gain** |
| :--- | :---: | :---: | :---: |
| **Dark Room ($\gamma = 2.4$)** | 54.49% | **58.71%** | **+4.22 pts** |
| **Side Shadow Gradient $i(x,y)$** | 55.35% | **58.38%** | **+3.03 pts** |
| **Gaussian Sensor Noise ($\sigma = 18$)** | 33.17% | **53.42%** | **+20.24 pts (+61% rel.)** |

---

## 4. Conclusion & Future Work
This project confirms that integrating low-level image enhancement (Bilateral denoising + CLAHE) directly improves facial emotion recognition robustness under poor lighting and sensor noise—most notably yielding a **+20.24 percentage point** gain under noisy conditions. Future work includes training with multi-annotator **Microsoft FERPlus** clean labels to push 4-quadrant accuracy above 80%, expanding to additional Russell Circumplex emotions (*Surprise / Excited*), and adding an optional **Mood Regulation** mode alongside Spotify embed integration.

---

## 5. 4-Member Presentation Slide Plan (8–10 Minutes Total)

| Slide(s) | Presenter | Content & Live Visuals |
| :---: | :---: | :--- |
| **1–2** | **Member 1** | Problem Statement, Motivation, Face Localization (Haar Cascade), Primary User Selection, Affine Eye Alignment & Bilinear Interpolation (`src/face_detector.py`). |
| **3–4** | **Member 2** | EEM463 DIP Pipeline: $f(x,y)=i(x,y)r(x,y)$, Bilateral vs. Gaussian Filter, Adaptive Gamma, Global HE vs. CLAHE + **`fig1_dip_pipeline_comparison.png`**. |
| **5–6** | **Member 3** | Dataset (FER-2013 4-Quadrants), Scratch CNN vs. MobileNetV2 Transfer Learning, **`confusion_matrix_4q.png`**, **`training_history_4q.png`**, and the **+20.24 pt Ablation Chart (`fig2_ablation_bar_chart.png`)**. |
| **7–8** | **Member 4** | Russell Valence–Arousal Mapping, Dominant Emotion Selection, **Live Streamlit Demo** (Webcam + Lighting Simulator + Automated Music Playback) & Conclusion. |

---

## References
1. Gonzalez, R. C., & Woods, R. E., *Digital Image Processing*, 3rd/4th Ed., Pearson.
2. Zuiderveld, K. (1994). "Contrast Limited Adaptive Histogram Equalization." *Graphics Gems IV*, pp. 474–485.
3. Viola, P., & Jones, M. (2001). "Rapid object detection using a boosted cascade of simple features." *IEEE CVPR*.
4. Goodfellow, I. J., et al. (2015). "Challenges in Representation Learning: A report on three machine learning contests." *Neural Networks*, 64, 59–63 (`arXiv:1307.0414`).
5. Barsoum, E., et al. (2016). "Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution." *ACM ICMI* (`arXiv:1608.01041`).
6. Russell, J. A. (1980). "A circumplex model of affect." *Journal of Personality and Social Psychology*, 39(6), 1161–1178.
7. Sandler, M., et al. (2018). "MobileNetV2: Inverted Residuals and Linear Bottlenecks." *IEEE CVPR*.
