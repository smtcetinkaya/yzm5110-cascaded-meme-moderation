#!/usr/bin/env python3
"""Generate all 6 publication-ready 300-DPI figures and LaTeX tables from results/*.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import ensure_dir, load_json, setup_logger

# Colorblind-safe academic palette (Okabe-Ito inspired)
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#595959",
    "dark": "#1F2937",
    "light_bg": "#F8FAFC",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def _save_fig(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    fig.savefig(figures_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(figures_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: System Architecture Diagram
# ---------------------------------------------------------------------------


def make_fig1_architecture(figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, text, fc, ec="#1F2937", tc="#111827", fs=9.2, bold=False, lw=1.4):
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            color=tc,
            fontweight="bold" if bold else "normal",
            linespacing=1.28,
        )

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, color="#374151", rad=0.0):
        arr = mpatches.FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=1.6,
        )
        ax.add_patch(arr)
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(
                tx,
                ty,
                label,
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9),
            )

    # Title banner
    ax.text(
        50,
        53.5,
        "Calibrated Cost-Aware Cascaded Multimodal Moderation (CMR + BCIM)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["dark"],
    )

    # Stage background containers
    s1_bg = mpatches.FancyBboxPatch(
        (16, 29.5), 49, 20.5, boxstyle="round,pad=0.5,rounding_size=1.5",
        facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.2, linestyle="--"
    )
    ax.add_patch(s1_bg)
    ax.text(17.5, 48.2, "STAGE-1: Fast Calibrated Text Exit", fontsize=9.5, fontweight="bold", color=PALETTE["blue"])

    s2_bg = mpatches.FancyBboxPatch(
        (16, 2.5), 67.5, 24.5, boxstyle="round,pad=0.5,rounding_size=1.5",
        facecolor="#FFF7ED", edgecolor="#FDBA74", linewidth=1.2, linestyle="--"
    )
    ax.add_patch(s2_bg)
    ax.text(17.5, 25.0, "STAGE-2: Conditional Visual Encoding + BCIM Cross-Modal Fusion", fontsize=9.5, fontweight="bold", color=PALETTE["red"])

    # Raw inputs (left)
    box(1.5, 36.5, 12.2, 8.2, "Meme Caption\n(OCR / Text)\n+ has_text", "#F3F4F6", bold=True)
    box(1.5, 11.0, 12.2, 8.2, "Raw Meme\nRGB Image\n(Lazy / On-Demand)", "#F3F4F6", bold=True)

    # Stage-1 blocks
    box(17.5, 36.5, 14.5, 8.2, "Frozen MiniLM-L6-v2\nText Encoder\nh_t ∈ R^384", "#DBEAFE", ec=PALETTE["blue"])
    box(34.5, 36.5, 13.5, 8.2, "Stage-1 Text MLP\n+ Temp. Scaling T₁\np_t = σ(l_1 / T₁)", "#BFDBFE", ec=PALETTE["blue"])
    box(50.5, 36.0, 13.0, 9.2, "Confidence Gate\nc_t = max(p_t, 1-p_t)\nc_t ≥ τ & has_text?", "#FEF3C7", ec=PALETTE["orange"], bold=True)

    # Early Exit Output
    box(70.5, 36.5, 27.5, 8.2, "FAST EARLY EXIT (No CLIP Invoked)\nReturn Stage-1 Calibrated Decision\n(Saves Visual Compute & Latency)", "#D1FAE5", ec=PALETTE["green"], bold=True)

    # Stage-2 blocks
    box(17.5, 11.0, 14.5, 8.2, "Frozen CLIP ViT-B/32\nVisual Encoder\nh_v ∈ R^512", "#FFEDD5", ec=PALETTE["red"])
    box(34.5, 14.5, 13.5, 7.6, "Shared Projections\nz_t, z_v ∈ R^256\n+ Modality Dropout", "#FED7AA", ec=PALETTE["red"])
    box(34.5, 4.5, 13.5, 7.6, "Explicit Interaction\nu = [z_t, z_v, z_t⊙z_v,\n|z_t - z_v|] ∈ R^1024", "#FED7AA", ec=PALETTE["red"])
    box(50.8, 9.2, 15.2, 12.6, "Reliability Gate (BCIM)\ng = σ(W_g u) ∈ (0,1)^256\nz_gated = g⊙z_t + (1-g)⊙z_v\n[z_gated, z_t⊙z_v, |z_t-z_v|]", "#FDE68A", ec="#B45309", bold=True, fs=8.4)
    box(68.2, 11.0, 13.8, 8.2, "BCIM Classifier\n+ Temp. Scaling T₂\np_s2 = σ(l_2 / T₂)", "#FED7AA", ec=PALETTE["red"])

    # Stage-2 Decision & Abstention
    box(85.2, 15.5, 13.5, 8.5, "Multimodal Decision\n(c_s2 ≥ τ_abstain)\nOffensive / Benign", "#D1FAE5", ec=PALETTE["green"], bold=True, fs=8.6)
    box(85.2, 4.2, 13.5, 8.5, "Human Review Flag\n(Abstain: c_s2 < 0.60)\nModerator Queue", "#FEE2E2", ec="#DC2626", bold=True, fs=8.6)

    # Arrows
    arrow(13.7, 40.6, 17.5, 40.6)
    arrow(32.0, 40.6, 34.5, 40.6)
    arrow(48.0, 40.6, 50.5, 40.6)
    arrow(63.5, 40.6, 70.5, 40.6, label="YES", lx=67.0, ly=42.8, color=PALETTE["green"])

    # Escalation arrow from Confidence Gate to Stage-2 CLIP trigger
    arrow(57.0, 36.0, 24.8, 19.2, label="NO (c_t < τ or missing text): Escalate", lx=42.5, ly=28.3, color=PALETTE["red"], rad=0.14)

    # Reuse h_t from MiniLM into Stage-2 Shared Projections
    arrow(24.8, 36.5, 38.0, 22.1, label="Reuse h_t", lx=29.2, ly=30.0, color=PALETTE["blue"], rad=-0.12)

    # Raw image -> CLIP
    arrow(13.7, 15.1, 17.5, 15.1)
    # CLIP -> Shared Projections
    arrow(32.0, 15.8, 34.5, 17.5)
    # Projections -> Interaction
    arrow(41.2, 14.5, 41.2, 12.1)
    # Interaction -> Gate
    arrow(48.0, 8.3, 50.8, 13.2)
    # Projections -> Gate
    arrow(48.0, 18.0, 50.8, 17.2)
    # Gate -> Classifier
    arrow(66.0, 15.1, 68.2, 15.1)
    # Classifier -> Outputs
    arrow(82.0, 16.5, 85.2, 19.2, color=PALETTE["green"])
    arrow(82.0, 13.5, 85.2, 8.8, color="#DC2626")

    _save_fig(fig, figures_dir, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Model Comparison & Ablations (Grouped Bar Chart with Error Bars)
# ---------------------------------------------------------------------------


def make_fig2_model_comparison(results_dir: Path, figures_dir: Path, default_tau: float) -> None:
    data = load_json(results_dir / "main_metrics.json")["aggregated"]
    cal_key = f"CalibratedCascade (tau={default_tau:.2f})"
    models = [
        ("TextOnly", "TextOnly\n(MiniLM)"),
        ("ImageOnly", "ImageOnly\n(CLIP)"),
        ("NaiveConcat", "NaiveConcat\n(Baseline)"),
        ("InteractionOnly", "Interaction\nOnly"),
        ("BCIM_NoModDrop", "BCIM\n(No ModDrop)"),
        ("BCIM_Full", "BCIM Full\n(Ours)"),
        (cal_key, f"Cal. Cascade\n(τ={default_tau:.2f})"),
    ]
    present = [(k, lbl) for k, lbl in models if k in data]
    labels = [lbl for _, lbl in present]

    f1_means = [data[k]["macro_f1"]["mean"] for k, _ in present]
    f1_stds = [data[k]["macro_f1"]["std"] for k, _ in present]
    auc_means = [data[k]["auroc"]["mean"] for k, _ in present]
    auc_stds = [data[k]["auroc"]["std"] for k, _ in present]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars1 = ax.bar(
        x - width / 2,
        f1_means,
        width,
        yerr=f1_stds,
        capsize=4,
        label="Macro-F1",
        color=PALETTE["blue"],
        edgecolor="white",
        linewidth=0.8,
    )
    bars2 = ax.bar(
        x + width / 2,
        auc_means,
        width,
        yerr=auc_stds,
        capsize=4,
        label="AUROC",
        color=PALETTE["orange"],
        edgecolor="white",
        linewidth=0.8,
    )

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (Mean ± Std across Seeds)")
    ax.set_title("Model Comparison & Architecture Ablations on Memotion 7k Test Set")
    ymin = max(0.0, min(v for v in (f1_means + auc_means) if not np.isnan(v)) - 0.08)
    ymax = min(1.0, max(v for v in (f1_means + auc_means) if not np.isnan(v)) + 0.08)
    ax.set_ylim(ymin, ymax)
    ax.legend(frameon=True, facecolor="white", loc="upper left")

    _save_fig(fig, figures_dir, "fig2_model_comparison")


# ---------------------------------------------------------------------------
# Figure 3: Pareto Curve (Quality vs. End-to-End Latency & Escalation Rate)
# ---------------------------------------------------------------------------


def make_fig3_pareto_latency_quality(results_dir: Path, figures_dir: Path) -> None:
    sweep = load_json(results_dir / "threshold_sweep.json")

    def _extract(mode: str):
        items = sorted(sweep[mode].items(), key=lambda kv: float(kv[0]))
        taus = [float(k) for k, _ in items]
        lat = [v["latency_bs1"]["mean_ms"] for _, v in items]
        f1 = [v["macro_f1"]["mean"] for _, v in items]
        f1_std = [v["macro_f1"]["std"] for _, v in items]
        rec = [v["offensive_recall"]["mean"] for _, v in items]
        esc = [v["escalation_rate"]["mean"] * 100.0 for _, v in items]
        fnr = [v["early_exit_fnr"]["mean"] * 100.0 for _, v in items]
        return taus, lat, f1, f1_std, rec, esc, fnr

    t_cal, lat_cal, f1_cal, f1s_cal, rec_cal, esc_cal, fnr_cal = _extract("calibrated")
    t_unc, lat_unc, f1_unc, f1s_unc, rec_unc, esc_unc, fnr_unc = _extract("uncalibrated")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left Panel: Quality vs True End-to-End Raw Latency (ms)
    ax1.errorbar(
        lat_cal, f1_cal, yerr=f1s_cal, marker="o", linewidth=2.2, markersize=6,
        capsize=3, color=PALETTE["blue"], label="Calibrated Cascade (Macro-F1)"
    )
    ax1.errorbar(
        lat_unc, f1_unc, yerr=f1s_unc, marker="s", linestyle="--", linewidth=1.8, markersize=5.5,
        capsize=3, color=PALETTE["gray"], label="Uncalibrated Cascade (Macro-F1)"
    )
    ax1.plot(
        lat_cal, rec_cal, marker="^", linestyle=":", linewidth=2.0, markersize=6,
        color=PALETTE["green"], label="Calibrated Cascade (Offensive Recall)"
    )

    for idx in range(0, len(t_cal), 2):
        ax1.annotate(
            f"τ={t_cal[idx]:.2f}",
            (lat_cal[idx], f1_cal[idx]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color=PALETTE["blue"],
        )

    ax1.set_xlabel("True End-to-End Raw-Input Latency (ms / sample, bs=1)")
    ax1.set_ylabel("Classification Score")
    ax1.set_title("Pareto Frontier: Quality vs. End-to-End Inference Latency")
    ax1.legend(frameon=True, facecolor="white", loc="best")

    # Right Panel: Threshold vs Visual Escalation Rate & Early-Exit FNR
    ax2.plot(
        t_cal, esc_cal, marker="o", linewidth=2.2, color=PALETTE["blue"],
        label="Calibrated Visual Escalation (%)"
    )
    ax2.plot(
        t_unc, esc_unc, marker="s", linestyle="--", linewidth=1.8, color=PALETTE["sky"],
        label="Uncalibrated Visual Escalation (%)"
    )
    ax2.plot(
        t_cal, fnr_cal, marker="D", linewidth=2.2, color=PALETTE["red"],
        label="Calibrated Early-Exit FNR (%)"
    )
    ax2.plot(
        t_unc, fnr_unc, marker="x", linestyle="--", linewidth=1.8, color=PALETTE["orange"],
        label="Uncalibrated Early-Exit FNR (%)"
    )
    ax2.set_xlabel("Stage-1 Confidence Threshold (τ)")
    ax2.set_ylabel("Percentage of Test Memes (%)")
    ax2.set_title("Compute Escalation vs. Implicit Toxicity Leakage across τ")
    ax2.set_ylim(-2, 105)
    ax2.legend(frameon=True, facecolor="white", loc="center left")

    fig.tight_layout()
    _save_fig(fig, figures_dir, "fig3_pareto_latency_quality")


# ---------------------------------------------------------------------------
# Figure 4: Stage-1 Calibration Reliability Diagram (Before vs. After Temp Scaling)
# ---------------------------------------------------------------------------


def make_fig4_calibration_reliability(results_dir: Path, figures_dir: Path) -> None:
    cal = load_json(results_dir / "calibration_ablation.json")["stage1_text"]
    rel_raw = cal["reliability_raw"]
    rel_cal = cal["reliability_cal"]
    agg = cal["aggregated"]
    t_mean = agg["temperature"]["mean"]
    ece_raw = rel_raw["ece"]
    ece_cal = rel_cal["ece"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    def _plot_rel(ax, rel_dict, title, color):
        edges = np.array(rel_dict["bin_edges"])
        centers = np.array(rel_dict["bin_centers"])
        accs = np.array(rel_dict["bin_accuracies"])
        confs = np.array(rel_dict["bin_confidences"])
        counts = np.array(rel_dict["bin_counts"])
        width = (edges[1] - edges[0]) * 0.88

        # Focus on [0.5, 1.0] where binary top-label confidence lives
        mask = (edges[1:] > 0.5) & (counts > 0)
        ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", color="black", linewidth=1.3, label="Perfect Calibration")
        ax.bar(
            centers[mask], accs[mask], width=width, color=color, alpha=0.82,
            edgecolor="white", label="Empirical Accuracy"
        )
        # Gap indicator
        for c, a, cf in zip(centers[mask], accs[mask], confs[mask]):
            gap_low, gap_high = min(a, cf), max(a, cf)
            ax.bar(
                c, gap_high - gap_low, bottom=gap_low, width=width,
                color=PALETTE["red"], alpha=0.22, hatch="//", edgecolor=PALETTE["red"], linewidth=0.6
            )

        ax.set_xlim(0.46, 1.01)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Stage-1 Top-Class Confidence max(p, 1 - p)")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(title)
        ax.text(
            0.53,
            0.12,
            f"ECE = {rel_dict['ece']:.4f}",
            fontsize=10.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=color, lw=1.3),
        )
        ax.legend(frameon=True, facecolor="white", loc="upper left")

    _plot_rel(ax1, rel_raw, "Stage-1 Before Temperature Scaling (T = 1.000)", PALETTE["gray"])
    _plot_rel(ax2, rel_cal, f"Stage-1 After Temperature Scaling (T = {t_mean:.3f})", PALETTE["blue"])

    fig.suptitle(
        f"Stage-1 Confidence Calibration Reliability Diagram (ECE: {ece_raw:.4f} → {ece_cal:.4f})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, figures_dir, "fig4_calibration_reliability")


# ---------------------------------------------------------------------------
# Figure 5: Robustness Stress Tests + Adaptive Escalation Rate under OCR Noise
# ---------------------------------------------------------------------------


def make_fig5_robustness_stress_tests(results_dir: Path, figures_dir: Path) -> None:
    stress = load_json(results_dir / "stress_tests.json")["aggregated"]
    cond_order = [
        "Clean",
        "Missing Text",
        "Missing Image",
        "OCR Noise 15%",
        "OCR Noise 30%",
        "Image Blur+Dark",
        "Conflicting Inputs",
    ]
    conds = [c for c in cond_order if c in stress]
    short_labels = [
        c.replace("Missing ", "No ")
        .replace("OCR Noise ", "OCR\n")
        .replace("Image Blur+Dark", "Blur+\nDark")
        .replace("Conflicting Inputs", "Conflict\nPair")
        for c in conds
    ]

    x = np.arange(len(conds))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    models_plot = [
        ("NaiveConcat", "NaiveConcat (Baseline)", PALETTE["gray"]),
        ("BCIM_Full", "BCIM Full (Always-MM)", PALETTE["blue"]),
        ("CalibratedCascade", "Calibrated Cascade (Ours)", PALETTE["green"]),
    ]

    for idx, (m_key, m_lbl, color) in enumerate(models_plot):
        means = [stress[c][m_key]["macro_f1"]["mean"] for c in conds]
        stds = [stress[c][m_key]["macro_f1"]["std"] for c in conds]
        offset = (idx - 1) * width
        ax1.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=m_lbl,
            color=color,
            edgecolor="white",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_ylabel("Macro-F1 (Mean ± Std across Seeds)")
    ax1.set_title("Robustness under Missing, Corrupted & Conflicting Raw Inputs")
    ax1.set_ylim(0.0, 1.0)
    ax1.legend(frameon=True, facecolor="white", loc="lower right")

    # Right Panel: Adaptive Stage-2 Escalation Rate of Calibrated Cascade
    esc_means = [stress[c]["CalibratedCascade"]["escalation_rate"]["mean"] * 100.0 for c in conds]
    esc_stds = [stress[c]["CalibratedCascade"]["escalation_rate"]["std"] * 100.0 for c in conds]
    bar_colors = [
        PALETTE["red"] if ("OCR" in c or "Missing Text" in c) else PALETTE["sky"]
        for c in conds
    ]
    bars = ax2.bar(x, esc_means, yerr=esc_stds, capsize=3, color=bar_colors, edgecolor="white")
    for b in bars:
        h = b.get_height()
        ax2.annotate(
            f"{h:.1f}%",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels)
    ax2.set_ylabel("Stage-2 Visual Escalation Rate (%)")
    ax2.set_title("Adaptive Routing Response to Degraded Evidence")
    ax2.set_ylim(0, 114)

    fig.tight_layout()
    _save_fig(fig, figures_dir, "fig5_robustness_stress_tests")


# ---------------------------------------------------------------------------
# Figure 6: Learned Reliability Gate Distribution Analysis
# ---------------------------------------------------------------------------


def make_fig6_gate_analysis(results_dir: Path, figures_dir: Path) -> None:
    gate_data = load_json(results_dir / "gate_distributions.json")["distributions"]
    cond_order = [
        "Clean",
        "OCR Noise 15%",
        "OCR Noise 30%",
        "Missing Text",
        "Image Blur+Dark",
        "Missing Image",
        "Conflicting Inputs",
    ]
    conds = [c for c in cond_order if c in gate_data and len(gate_data[c]) > 0]
    arrays = [np.asarray(gate_data[c], dtype=np.float64) for c in conds]
    # Add microscopic jitter if an array is constant so KDE in violinplot never fails
    rng_jit = np.random.default_rng(0)
    plot_arrays = [
        a + rng_jit.normal(0.0, 1e-4, size=len(a)) if float(np.std(a)) < 1e-5 else a
        for a in arrays
    ]
    short_labels = [
        c.replace("OCR Noise ", "OCR ")
        .replace("Image Blur+Dark", "Image\nBlur+Dark")
        .replace("Conflicting Inputs", "Conflicting\nInputs")
        .replace("Missing ", "Missing\n")
        for c in conds
    ]

    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    positions = np.arange(1, len(conds) + 1)

    vp = ax.violinplot(plot_arrays, positions=positions, showmeans=False, showmedians=False, widths=0.68)
    colors = [
        PALETTE["blue"],
        PALETTE["orange"],
        PALETTE["red"],
        "#991B1B",
        PALETTE["purple"],
        PALETTE["green"],
        PALETTE["gray"],
    ]
    for body, col in zip(vp["bodies"], colors[: len(conds)]):
        body.set_facecolor(col)
        body.set_edgecolor(PALETTE["dark"])
        body.set_alpha(0.65)
    for part in ("cbars", "cmins", "cmaxes"):
        if part in vp:
            vp[part].set_color(PALETTE["dark"])
            vp[part].set_linewidth(1.1)

    # Overlay crisp boxplot medians & mean annotations
    ax.boxplot(
        arrays,
        positions=positions,
        widths=0.18,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor="white", edgecolor=PALETTE["dark"], linewidth=1.2),
        medianprops=dict(color=PALETTE["dark"], linewidth=2.0),
        whiskerprops=dict(color=PALETTE["dark"], linewidth=1.0),
        capprops=dict(color=PALETTE["dark"], linewidth=1.0),
    )

    for pos, arr in zip(positions, arrays):
        m = float(np.mean(arr))
        ax.text(
            pos,
            min(0.98, float(np.max(arr)) + 0.03),
            f"μ={m:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["dark"],
        )

    ax.axhline(0.5, linestyle="--", color=PALETTE["gray"], linewidth=1.1, label="Balanced Text/Visual Weight (0.5)")
    ax.set_xticks(positions)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Mean Learned Reliability Gate ḡ  (Higher → Text, Lower → Visual)")
    ax.set_title("BCIM Reliability Gate Adaptation Across Clean, Corrupted & Conflicting Inputs")
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=True, facecolor="white", loc="lower right")

    fig.tight_layout()
    _save_fig(fig, figures_dir, "fig6_gate_analysis")


# ---------------------------------------------------------------------------
# Export LaTeX Tables
# ---------------------------------------------------------------------------


def export_latex_tables(results_dir: Path, default_tau: float) -> None:
    main_agg = load_json(results_dir / "main_metrics.json")["aggregated"]
    stress_agg = load_json(results_dir / "stress_tests.json")["aggregated"]

    lines: List[str] = []
    lines.append("% Auto-generated LaTeX tables for YZM5110 Practical Project Report\n")
    lines.append("\\begin{table}[t]\n\\centering\n\\caption{Main Model Comparison and Ablation Results (Mean $\\pm$ Std across 3 Seeds).}\n")
    lines.append("\\begin{tabular}{lcccccc}\n\\toprule\n")
    lines.append("Model & Macro-F1 & Off. F1 & Off. Recall & Accuracy & AUROC & ECE $\\downarrow$ \\\\\n\\midrule\n")

    order = [
        "MajorityClass",
        "TFIDF_LogReg",
        "TextOnly",
        "ImageOnly",
        "NaiveConcat",
        "InteractionOnly",
        "BCIM_NoModDrop",
        "BCIM_Full",
        f"UncalibratedCascade (tau={default_tau:.2f})",
        f"CalibratedCascade (tau={default_tau:.2f})",
    ]
    for m in order:
        if m not in main_agg:
            continue
        d = main_agg[m]
        esc_m = m.replace("_", "\\_")
        vals = [
            f"${d[k]['mean']:.4f} \\pm {d[k]['std']:.4f}$"
            for k in ["macro_f1", "offensive_f1", "offensive_recall", "accuracy", "auroc", "ece"]
        ]
        lines.append(f"{esc_m} & " + " & ".join(vals) + " \\\\\n")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    lines.append("\\begin{table}[t]\n\\centering\n\\caption{Stress-Test Robustness (Macro-F1, Mean $\\pm$ Std across 3 Seeds).}\n")
    lines.append("\\begin{tabular}{lccccc}\n\\toprule\n")
    lines.append("Condition & NaiveConcat & BCIM\\_NoModDrop & BCIM\\_Full & Cal. Cascade & Esc. Rate (\\%) \\\\\n\\midrule\n")
    for cond, d in stress_agg.items():
        esc_c = cond.replace("%", "\\%")
        row = [
            f"${d['NaiveConcat']['macro_f1']['mean']:.4f} \\pm {d['NaiveConcat']['macro_f1']['std']:.4f}$",
            f"${d['BCIM_NoModDrop']['macro_f1']['mean']:.4f} \\pm {d['BCIM_NoModDrop']['macro_f1']['std']:.4f}$",
            f"${d['BCIM_Full']['macro_f1']['mean']:.4f} \\pm {d['BCIM_Full']['macro_f1']['std']:.4f}$",
            f"${d['CalibratedCascade']['macro_f1']['mean']:.4f} \\pm {d['CalibratedCascade']['macro_f1']['std']:.4f}$",
            f"${d['CalibratedCascade']['escalation_rate']['mean']*100:.1f} \\pm {d['CalibratedCascade']['escalation_rate']['std']*100:.1f}$",
        ]
        lines.append(f"{esc_c} & " + " & ".join(row) + " \\\\\n")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    with open(results_dir / "latex_tables.tex", "w", encoding="utf-8") as f:
        f.writelines(lines)


def generate_all_figures_and_tables(
    results_dir: Path,
    figures_dir: Path,
    default_tau: float = 0.80,
) -> None:
    logger = setup_logger()
    ensure_dir(figures_dir)
    _configure_matplotlib()

    logger.info("Generating 6 publication-ready 300-DPI figures in %s ...", figures_dir)
    make_fig1_architecture(figures_dir)
    make_fig2_model_comparison(results_dir, figures_dir, default_tau=default_tau)
    make_fig3_pareto_latency_quality(results_dir, figures_dir)
    make_fig4_calibration_reliability(results_dir, figures_dir)
    make_fig5_robustness_stress_tests(results_dir, figures_dir)
    make_fig6_gate_analysis(results_dir, figures_dir)
    export_latex_tables(results_dir, default_tau=default_tau)
    logger.info("All 6 figures (PNG + PDF) and results/latex_tables.tex generated successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate YZM5110 publication figures from results/*.json")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--figures-dir", type=str, default="figures")
    parser.add_argument("--default-tau", type=float, default=0.80)
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)
    if not res_dir.is_absolute():
        res_dir = REPO_ROOT / res_dir
    if not fig_dir.is_absolute():
        fig_dir = REPO_ROOT / fig_dir

    generate_all_figures_and_tables(res_dir, fig_dir, default_tau=args.default_tau)


if __name__ == "__main__":
    main()
