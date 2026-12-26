# Emotion-Based Music Player (EEM463 Image Processing Project)

An end-to-end **Emotion-Based Music Player** combining **Digital Image Processing (OpenCV: Face Localization, Affine Eye Alignment, Bilateral Denoising, Adaptive Gamma & CLAHE)** with **4-Quadrant Facial Emotion Recognition** (**Vision Transformer `ViT-Base`** + **TensorFlow MobileNetV2**) mapped onto **Russell's Valence–Arousal Plane** (`Happy`, `Angry`, `Sad`, `Relaxed`), complete with an **Official Spotify Embedded Player**, **Mood Regulation**, and an offline royalty-free MP3 backup mode.

---

## Key Results (FER-2013 4-Quadrant Test Set, $N = 5,212$)

| Model | Overall Accuracy | Macro F1 | Happy F1 | Sad Recall |
| :--- | :---: | :---: | :---: | :---: |
| Custom Scratch CNN (`48×48`) | 63.62% | 60.91% | 82.46% | 36.97% |
| MobileNetV2 Transfer Learning (`96×96`) | 63.70% | 61.95% | 80.10% | 47.47% |
| **ViT-Base Vision Transformer (`224×224`, RTX 2060)** | **76.27%** | **74.46%** | **90.00%** | **66.48%** |

**EEM463 DIP Ablation Impact (Bilateral Filter + CLAHE vs. Raw Input):**
* **Dark Room ($\gamma = 2.4$):** `+4.22 pts` on MobileNetV2 / `+1.21 pts` on ViT-Base
* **Side Shadow Gradient $i(x,y)$:** `+3.03 pts` on MobileNetV2 / `+0.69 pts` on ViT-Base
* **Low-Light Gaussian Sensor Noise ($\sigma = 18$):** **`+20.24 pts`** on MobileNetV2 / `+3.72 pts` on ViT-Base

### Smart Filter (MobileNetV2, mean of 3 trainings)

In the table above, one model trained only on CLAHE images is tested on raw and CLAHE inputs. For a like-for-like test we trained the same MobileNetV2 separately on raw and on Bilateral + CLAHE images. Fixed preprocessing then helps only on noisy images, so the smart filter estimates the noise first and applies Non-Local Means only when it is needed.

| Test images | Trained and tested on raw | Trained and tested on Bilateral + CLAHE | Raw model + Smart Filter |
| :--- | :---: | :---: | :---: |
| Clean | 67.59% | 64.25% | 67.53% |
| Dark Room | 63.51% | 61.28% | 63.50% |
| Side Shadow | 64.77% | 60.49% | 64.77% |
| Medium noise ($\sigma = 10$) | 47.42% | 62.26% | 64.30% |
| Strong noise ($\sigma = 18$) | 41.46% | 55.15% | 58.73% |

Reproduce with `notebooks/compare_raw_vs_clahe.py` and `notebooks/evaluate_smart_filter.py`. The noise is synthetic, and the ViT model has not been tested this way.

---

## Quick Start

```bash
git clone https://github.com/yarencoskun000/Emotion-Based-Music-Player-Projectt.git
cd Emotion-Based-Music-Player-Projectt
pip install -r requirements.txt
streamlit run app.py
```

**Optional — ViT-Base model:** its weights (`models/vit_emotion_4q/`) are not in the repo. Without that folder the app uses MobileNetV2 (63.70%). To use or train ViT-Base, also install its packages:

```bash
pip install -r requirements-vit.txt
```

*(The repo includes `models/emotion_cnn_4q.keras` and offline royalty-free MP3s in `data/music/`, plus the built-in Spotify Embedded Player. To train the local ViT-Base checkpoint on GPU, run `python notebooks/train_vit_4q_gpu.py`.)*

---

## Project Structure (4-Member Modular Design)

* **Member 1 (`src/face_detector.py`):** OpenCV Haar Cascade localization, primary user selection, eye-based Affine alignment, and Bilinear resampling.
* **Member 2 (`src/preprocessing.py`):** Grayscale conversion, Bilateral/Median/Gaussian filtering, Adaptive Gamma, Global HE vs. CLAHE, and degradation simulator.
* **Member 3 (`src/model_tf.py`, `src/model_vit.py`, `notebooks/`):** Scratch CNN, MobileNetV2 Transfer Learning, ViT-Base GPU fine-tuning, Confusion Matrices, and Ablation benchmarks.
* **Member 4 (`src/music_player.py`, `app.py`):** Russell 4-Quadrant Valence–Arousal map, Mood Matching vs. Mood Regulation, Spotify Embedded Player, offline MP3 player, and Streamlit web dashboard.
* **Report & Figures (`reports/`):** Publication-ready figures (`fig1`, `fig2`, `fig3`) and full English report draft ([Final_Project_Report_Draft.md](reports/Final_Project_Report_Draft.md)).
