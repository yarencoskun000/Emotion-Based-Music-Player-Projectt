"""
EEM463 Final Raporu ve Sunumu için yüksek çözünürlüklü (300 DPI) figür üretici:
1. reports/fig1_dip_pipeline_comparison.png — Zorlu ortamlarda Ham vs. Global HE vs. Bilateral+CLAHE
2. reports/fig2_ablation_bar_chart.png      — 3 senaryolu EEM463 Ablasyon Kazanç Grafiği
"""

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import apply_clahe, apply_denoise, apply_global_he, simulate_degradation


def generate_fig1_dip_comparison(reports_dir: Path) -> None:
    """4 ortam koşulu x 3 işleme sütunu görsel karşılaştırma paneli."""
    sample_path = next((PROJECT_ROOT / "archive" / "test" / "happy").glob("*.*"))
    raw = cv2.imread(str(sample_path), cv2.IMREAD_GRAYSCALE)
    raw = cv2.resize(raw, (96, 96), interpolation=cv2.INTER_LINEAR)

    scenarios = [
        ("none", "Clean Input"),
        ("dark", "Dark Room\n(Gamma = 2.4)"),
        ("shadow", "Side Shadow\nGradient i(x,y)"),
        ("noise", "Gaussian Noise\n(sigma = 18)"),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(8.2, 9.6), dpi=240)
    col_titles = [
        "1. Degraded Input (Raw)",
        "2. Global Histogram Eq. (HE)",
        "3. Bilateral Filter + CLAHE",
    ]

    for r_idx, (mode, row_label) in enumerate(scenarios):
        degraded = simulate_degradation(raw, mode=mode)
        he_img = apply_global_he(degraded)
        clahe_img = apply_clahe(
            apply_denoise(degraded, method="bilateral"),
            clip_limit=2.0,
            tile_grid_size=(4, 4),
        )

        imgs = [degraded, he_img, clahe_img]
        for c_idx, img in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10, fontweight="bold", labelpad=8)

    fig.suptitle(
        "EEM463 Image Enhancement Comparison Under Challenging Conditions",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = reports_dir / "fig1_dip_pipeline_comparison.png"
    plt.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_fig2_ablation_chart(reports_dir: Path) -> None:
    """Ölçülen MobileNetV2 EEM463 Ablasyon sonuçlarının çubuk grafiği."""
    scenarios = [
        "Dark Room\n(Gamma = 2.4)",
        "Side Shadow\nGradient i(x,y)",
        "Gaussian Noise\n(sigma = 18)",
    ]
    raw_scores = [54.49, 55.35, 33.17]
    dip_scores = [58.71, 58.38, 53.42]
    gains = [d - r for r, d in zip(raw_scores, dip_scores)]

    x = np.arange(len(scenarios))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=240)
    bars_raw = ax.bar(
        x - width / 2, raw_scores, width, label="Without DIP (Raw Input)", color="#95a5a6", edgecolor="#2c3e50"
    )
    bars_dip = ax.bar(
        x + width / 2, dip_scores, width, label="With Bilateral Filter + CLAHE", color="#2ecc71", edgecolor="#1e8449"
    )

    for bar in bars_raw:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.1,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#2c3e50",
        )

    for bar, gain in zip(bars_dip, gains):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.1,
            f"{h:.2f}%\n(+{gain:.2f} pts)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#196f3d",
        )

    ax.axhline(63.70, color="#2980b9", linestyle="--", linewidth=1.4, label="Clean Test Accuracy (63.70%)")
    ax.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "EEM463 Ablation Study: Impact of Bilateral Filtering + CLAHE (N = 5,212)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10.5)
    ax.set_ylim(0, 74)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    out_path = reports_dir / "fig2_ablation_bar_chart.png"
    plt.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_fig3_model_comparison(reports_dir: Path) -> None:
    """3 Modelin Genel Doğruluk, Macro-F1 ve Sınıf Bazlı F1 Karşılaştırma Grafiği."""
    metrics = ["Overall\nAccuracy", "Macro\nF1-Score", "Happy\nF1", "Angry\nF1", "Relaxed\nF1", "Sad\nF1"]
    cnn_scores = [63.62, 60.91, 82.46, 56.62, 59.17, 45.42]
    mobilenet_scores = [63.70, 61.95, 80.10, 56.40, 59.39, 51.91]
    vit_scores = [76.27, 74.46, 90.00, 70.61, 70.54, 66.69]

    x = np.arange(len(metrics))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=240)
    b1 = ax.bar(x - w, cnn_scores, w, label="Custom Scratch CNN (48x48)", color="#95a5a6")
    b2 = ax.bar(x, mobilenet_scores, w, label="MobileNetV2 Transfer Learning (96x96)", color="#3498db")
    b3 = ax.bar(x + w, vit_scores, w, label="ViT-Base Vision Transformer (224x224)", color="#2ecc71", edgecolor="#1e8449")

    for bars, is_bold in [(b1, False), (b2, False), (b3, True)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.9,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0 if not is_bold else 8.5,
                fontweight="bold" if is_bold else "normal",
                color="#196f3d" if is_bold else "#2c3e50",
            )

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Model Evolution on 4-Quadrant FER-2013 Test Set (N = 5,212, Bilateral + CLAHE)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    out_path = reports_dir / "fig3_model_comparison.png"
    plt.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    generate_fig1_dip_comparison(reports_dir)
    generate_fig2_ablation_chart(reports_dir)
    generate_fig3_model_comparison(reports_dir)
