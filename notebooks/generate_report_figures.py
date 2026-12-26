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
    """5-Condition Smart Noise-Adaptive Filter Comparison (3-seed MobileNetV2 avg, N=5,212)."""
    scenarios = [
        "Clean",
        "Dark Room\n(γ = 2.4)",
        "Side Shadow\ni(x,y)",
        "Medium Noise\n(σ = 10)",
        "Strong Noise\n(σ = 18)",
    ]
    no_filter = [67.6, 63.5, 64.8, 47.4, 41.5]
    always_clahe = [64.3, 61.3, 60.5, 62.3, 55.1]
    smart_filter = [67.5, 63.5, 64.8, 64.3, 58.7]

    x = np.arange(len(scenarios))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10.0, 5.1), dpi=240)
    b1 = ax.bar(x - width, no_filter, width, label="No Preprocessing (Raw)", color="#95a5a6", edgecolor="#2c3e50")
    b2 = ax.bar(x, always_clahe, width, label="Always Bilateral + CLAHE", color="#3498db", edgecolor="#1b4f72")
    b3 = ax.bar(x + width, smart_filter, width, label="Smart Noise-Adaptive Filter (NLM)", color="#2ecc71", edgecolor="#1e8449")

    for bars, bold in [(b1, False), (b2, False), (b3, True)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2 if not bold else 8.6,
                fontweight="bold" if bold else "normal",
                color="#196f3d" if bold else "#2c3e50",
            )

    ax.set_ylabel("Test Accuracy (%) — 3-Seed Mean", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "EEM463 Adaptive Restoration: Raw vs. Always CLAHE vs. Smart Noise-Adaptive Filter (MobileNetV2, N = 5,212)",
        fontsize=11.2,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=9.8)
    ax.set_ylim(0, 80)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    out_path = reports_dir / "fig2_ablation_bar_chart.png"
    plt.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_fig3_model_comparison(reports_dir: Path) -> None:
    """4-Stage Model Evolution: Scratch CNN -> MobileNetV2 -> ViT (FER-2013) -> ViT (Microsoft FER+)."""
    metrics = ["Overall\nAccuracy", "Macro\nF1-Score", "Happy\nF1", "Angry\nF1", "Relaxed\nF1", "Sad\nF1"]
    cnn_scores = [63.62, 60.91, 82.46, 56.62, 59.17, 45.42]
    mobilenet_scores = [67.50, 65.50, 82.00, 61.00, 64.50, 54.50]
    vit_fer_scores = [76.27, 74.46, 90.00, 70.61, 70.54, 66.69]
    vit_ferplus_scores = [86.68, 83.99, 93.93, 84.75, 87.43, 69.86]

    x = np.arange(len(metrics))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.0, 5.4), dpi=240)
    b1 = ax.bar(x - 1.5 * w, cnn_scores, w, label="1. Scratch CNN (FER-2013)", color="#95a5a6")
    b2 = ax.bar(x - 0.5 * w, mobilenet_scores, w, label="2. MobileNetV2 Smart (FER-2013)", color="#3498db")
    b3 = ax.bar(x + 0.5 * w, vit_fer_scores, w, label="3. ViT-Base (FER-2013)", color="#f39c12")
    b4 = ax.bar(x + 1.5 * w, vit_ferplus_scores, w, label="4. ViT-Base (Microsoft FER+ Soft CEL)", color="#2ecc71", edgecolor="#1e8449")

    for bars, is_bold in [(b1, False), (b2, False), (b3, False), (b4, True)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3 if not is_bold else 8.2,
                fontweight="bold" if is_bold else "normal",
                color="#196f3d" if is_bold else "#2c3e50",
            )

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "4-Stage Model Evolution: From Scratch CNN (63.6%) to ViT-Base on Microsoft FER+ (86.7%)",
        fontsize=12.2,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.8)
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
