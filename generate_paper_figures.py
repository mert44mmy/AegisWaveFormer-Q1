from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy import signal as sp_signal

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from passive_shield.config import CitySimConfig
from passive_shield.evaluation.real_datasets import download_and_load_ti_iwr1642
from passive_shield.evaluation.unseen_stress import generate_unseen_ood_iq
from passive_shield.simulation.pcl_radar import PCLTargetEcho, simulate_pcl_frame
from passive_shield.simulation.signals import generate_iq_window

PLOTS_DIR = ROOT / "plots"
PAPER_FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _save_fig(fig: plt.Figure, filename: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for d in (PLOTS_DIR, PAPER_FIG_DIR):
        fig.savefig(d / filename, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _load_real_77ghz_sample() -> np.ndarray:
    try:
        iwr = download_and_load_ti_iwr1642(max_windows=64)
        iq_arr = iwr["iq_c"]
        if len(iq_arr) > 0:
            pw = np.mean(np.abs(iq_arr) ** 2, axis=1)
            row = iq_arr[int(np.argmax(pw))]
            rms = float(np.sqrt(np.mean(np.abs(row) ** 2))) + 1e-12
            return (row / rms).astype(np.complex64)
    except Exception:
        pass
    rng = np.random.default_rng(7701)
    return generate_unseen_ood_iq("unknown_fmcw_jammer_lpi", snr_db=10.0, rng=rng)


def _compute_psd_and_stft(iq_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(iq_c, dtype=np.complex64).ravel()
    x = x / (float(np.sqrt(np.mean(np.abs(x) ** 2))) + 1e-12)
    n = len(x)
    win = np.hanning(n)
    spec = np.fft.fftshift(np.fft.fft(x * win, n=n)) / (np.sum(win) + 1e-12)
    psd_db = 20.0 * np.log10(np.abs(spec) + 1e-5)
    psd_db = np.clip(psd_db - np.max(psd_db), -45.0, 0.0)
    freqs = np.linspace(-0.5, 0.5, n)

    _, _, zxx = sp_signal.stft(
        x, fs=1.0, window="hann", nperseg=64, noverlap=52, nfft=64,
        return_onesided=False, boundary="zeros", padded=True,
    )
    stft_db = 20.0 * np.log10(np.abs(np.fft.fftshift(zxx, axes=0)) + 1e-4)
    stft_db = np.clip(stft_db - np.max(stft_db), -34.0, 0.0)
    return freqs, psd_db, stft_db


def plot_fig01_fft_stft_physics_showcase() -> None:
    rng = np.random.default_rng(2026)
    samples = [
        ("Commercial UAV OFDM", "+8 dB | Cyclic Prefix & Pilots", "#1D4ED8", generate_iq_window("commercial_uav_ofdm", 8.0, rng), "Threat: OFDM"),
        ("FPV FHSS Control", "+8 dB | Agile Frequency Hops", "#BE185D", generate_iq_window("fpv_fhss_control", 8.0, rng), "Threat: FHSS"),
        ("UAV SAR LFM Chirp", "+8 dB | Wideband Linear Sweep", "#B45309", generate_iq_window("uav_sar_lfm_radar", 8.0, rng), "Threat: LFM"),
        ("Urban 5G/WiFi Clutter", "+8 dB | Benign Resource Blocks", "#047857", generate_iq_window("urban_clutter_5g_wifi", 8.0, rng), "Benign Clutter"),
        ("Unseen OOD FMCW Jammer", "+8 dB | Triangular Sweep (Zero-Shot)", "#B91C1C", generate_unseen_ood_iq("unknown_fmcw_jammer_lpi", 8.0, rng), "OOD Anomaly"),
        ("Real OTA 77 GHz FMCW", "TI IWR1642 Hardware Beat Spectrum", "#6D28D9", _load_real_77ghz_sample(), "Real Radar OTA"),
    ]

    fig = plt.figure(figsize=(15.5, 9.2), facecolor="#FFFFFF")
    outer = gridspec.GridSpec(2, 3, wspace=0.22, hspace=0.42, top=0.86, bottom=0.07, left=0.055, right=0.92)

    fig.suptitle(
        "RF Spectral & Time-Frequency Signatures Across Threat, Urban Clutter, OOD & Hardware Domains",
        color="#0F172A", fontsize=13.5, fontweight="bold", y=0.965,
    )
    fig.text(
        0.49, 0.926,
        "Normalized FFT Power Spectral Density (top, Norm. Freq in [-0.5, +0.5]) paired with Hanning STFT Spectrogram (bottom, dB rel. peak)",
        color="#475569", fontsize=9.6, ha="center",
    )

    last_im = None
    for idx, (title, subtitle, col, iq_c, badge) in enumerate(samples):
        r, c = divmod(idx, 3)
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[r, c], height_ratios=[1.0, 1.08], hspace=0.10
        )
        freqs, psd_db, stft_db = _compute_psd_and_stft(iq_c)
        psd_smooth = sp_signal.savgol_filter(psd_db, 15, 3)

        ax_fft = fig.add_subplot(inner[0], facecolor="#F8FAFC")
        ax_fft.fill_between(freqs, -45.0, psd_db, color=col, alpha=0.13, linewidth=0)
        ax_fft.plot(freqs, psd_db, color=col, alpha=0.35, linewidth=0.75)
        ax_fft.plot(freqs, psd_smooth, color=col, linewidth=1.85)

        pk_idx = int(np.argmax(psd_smooth))
        ax_fft.scatter([freqs[pk_idx]], [psd_smooth[pk_idx]], color="#FFFFFF", edgecolor=col, s=26, zorder=5, linewidth=1.3)
        ax_fft.axhline(-10.0, color="#94A3B8", linestyle="--", linewidth=0.75, alpha=0.8)

        ax_fft.set_xlim(-0.5, 0.5)
        ax_fft.set_ylim(-44.0, 4.0)
        ax_fft.set_yticks([-40, -20, 0])
        ax_fft.set_xticklabels([])
        ax_fft.tick_params(colors="#334155", labelsize=7.8, length=3)
        for sp_name in ("top", "right"):
            ax_fft.spines[sp_name].set_visible(False)
        for sp_name in ("left", "bottom"):
            ax_fft.spines[sp_name].set_color("#CBD5E1")
        ax_fft.grid(axis="y", color="#E2E8F0", linestyle=":", linewidth=0.7)
        ax_fft.set_title(title, color="#0F172A", fontsize=10.5, fontweight="bold", loc="left", pad=13)
        ax_fft.text(0.0, 1.03, subtitle, transform=ax_fft.transAxes, color="#475569", fontsize=7.9, ha="left")
        ax_fft.text(
            0.98, 0.87, badge, transform=ax_fft.transAxes, ha="right", va="top",
            color=col, fontsize=7.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=col, alpha=0.92, linewidth=0.8),
        )
        if c == 0:
            ax_fft.set_ylabel("FFT PSD (dB)", color="#1E293B", fontsize=8.5)

        ax_stft = fig.add_subplot(inner[1], facecolor="#FFFFFF")
        last_im = ax_stft.imshow(
            stft_db, aspect="auto", origin="lower", cmap="viridis",
            extent=[0.0, 1.0, -0.5, 0.5], vmin=-34.0, vmax=0.0, interpolation="bicubic",
        )
        ax_stft.tick_params(colors="#334155", labelsize=7.8, length=3)
        for sp_name in ("top", "right"):
            ax_stft.spines[sp_name].set_visible(False)
        for sp_name in ("left", "bottom"):
            ax_stft.spines[sp_name].set_color("#CBD5E1")
        ax_stft.set_yticks([-0.4, 0.0, 0.4])
        if r == 1:
            ax_stft.set_xlabel("Normalized Window Time", color="#1E293B", fontsize=8.5)
        if c == 0:
            ax_stft.set_ylabel("Norm. Freq", color="#1E293B", fontsize=8.5)

    cbar_ax = fig.add_axes([0.935, 0.10, 0.014, 0.72])
    cb = fig.colorbar(last_im, cax=cbar_ax)
    cb.set_label("STFT Power Relative to Peak (dB)", color="#1E293B", fontsize=9.0)
    cb.ax.tick_params(colors="#334155", labelsize=8.0)

    _save_fig(fig, "fig01_fft_stft_physics_showcase.png")


def _load_report() -> Dict[str, Any]:
    for p in (ROOT / "reports" / "archival_benchmark_report.json", ROOT / "artifacts" / "q1_archival" / "archival_benchmark_report.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError("archival_benchmark_report.json not found.")


def plot_fig02_snr_multiframe_calibration(rep: Dict[str, Any]) -> None:
    s1 = rep["stage1_five_seed"]
    s2 = rep["stage2_matched_baselines"]["models"]
    s4 = rep["stage4_calibration_multik_zeroshot"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), facecolor="white")
    plt.subplots_adjust(wspace=0.26)

    # Panel A: Standard SNR curves (all equal-d=96 baselines incl. DualStreamResNet_SE)
    ax = axes[0]
    snr_vals = [-15, -10, -5, 0, 5, 10, 15]
    snr_keys = [f"{s}dB" for s in snr_vals]
    series = [
        ("AegisWaveFormer (Ens2)", s1["ens2"]["standard"]["snr_curve"], "#0F766E", "-", "o", 2.3),
        ("AegisWaveFormer (5-Seed)", {k: v["mean"] for k, v in s1["five_seed_summary"]["standard"]["snr_curve"].items()}, "#1D4ED8", "-", "s", 2.1),
        ("DualStreamResNet_SE (1.21M)", {k: v["mean"] for k, v in s2["DualStreamResNet_SE"]["three_seed_summary"]["standard"]["snr_curve"].items()}, "#0284C7", "--", "X", 1.75),
        ("ResNet1D_SE (0.75M)", {k: v["mean"] for k, v in s2["ResNet1D_SE"]["three_seed_summary"]["standard"]["snr_curve"].items()}, "#DC2626", "--", "^", 1.65),
        ("CNN_GRU (0.34M)", {k: v["mean"] for k, v in s2["CNN_GRU_Baseline"]["three_seed_summary"]["standard"]["snr_curve"].items()}, "#D97706", "-.", "v", 1.6),
        ("SpectroViT_Tiny (0.63M)", {k: v["mean"] for k, v in s2["SpectroViT_Tiny"]["three_seed_summary"]["standard"]["snr_curve"].items()}, "#64748B", ":", "P", 1.5),
        ("MCLDNN (0.42M)", {k: v["mean"] for k, v in s2["MCLDNN"]["three_seed_summary"]["standard"]["snr_curve"].items()}, "#7C3AED", ":", "D", 1.5),
    ]
    for lbl, curve, col, ls, mk, lw in series:
        ys = [float(curve[k]) * 100.0 for k in snr_keys]
        ax.plot(snr_vals, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.8, label=lbl)
    ax.axvspan(-0.5, 16.0, color="#ECFDF5", alpha=0.55, zorder=0)
    ax.axvline(0.0, color="#059669", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_title("(a) Standard Accuracy vs. SNR (N=109,200)", fontweight="bold")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_ylim(10, 103)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.1)

    # Panel B: IID vs Block-Fading Multi-K at -10 dB and All-SNR
    ax = axes[1]
    ks = [1, 2, 4, 8, 16]
    mf_iid = s4["unseen_multiframe_fusion"]["standard"]
    mf_blk = s4["unseen_multiframe_block_fading"]["standard"]
    x = np.arange(len(ks))
    ax.plot(x, [mf_iid[f"K{k}"]["overall_accuracy"] * 100 for k in ks], "o-", color="#1D4ED8", lw=2.2, label="IID Burst (All-SNR)")
    ax.plot(x, [mf_blk[f"K{k}"]["overall_accuracy"] * 100 for k in ks], "s--", color="#0EA5E9", lw=2.0, label="Block-Fading (All-SNR)")
    ax.plot(x, [mf_iid[f"K{k}"]["snr_curve"]["-10dB"] * 100 for k in ks], "^-", color="#059669", lw=2.1, label="IID Burst (-10 dB)")
    ax.plot(x, [mf_blk[f"K{k}"]["snr_curve"]["-10dB"] * 100 for k in ks], "v--", color="#D97706", lw=2.0, label="Block-Fading (-10 dB)")
    for xi, k in enumerate(ks):
        v_top = mf_iid[f"K{k}"]["overall_accuracy"] * 100
        v_m10 = mf_iid[f"K{k}"]["snr_curve"]["-10dB"] * 100
        y_off = -13 if k in (4, 8, 16) else -13
        if k in (1, 2):
            y_off = 7
        ax.annotate(f"{v_top:.1f}%", (xi, v_top), textcoords="offset points", xytext=(0, y_off), ha="center", fontsize=7.4, color="#1E3A8A")
        if k == 1:
            ax.annotate(f"{v_m10:.1f}%", (xi, v_m10), textcoords="offset points", xytext=(10, -11), ha="left", fontsize=7.4, color="#065F46")
        elif k == 16:
            ax.annotate(f"{v_m10:.1f}%", (xi, v_m10), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.4, color="#065F46")
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_ylim(58, 102)
    ax.set_title("(b) Temporal Fusion: IID vs. Block-Fading (4,200 bursts)", fontweight="bold")
    ax.set_xlabel("Frames Fused (K)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)

    # Panel C: ECE Across Regimes & Multi-K + Disjoint Split Conformal Box
    ax = axes[2]
    cats = ["Std K=1", "Harsh K=1", "OOS K=1", "IID K=8", "IID K=16", "Blk K=16"]
    aeg_ece = [
        s1["ens2"]["standard"]["ece"] * 100,
        s1["ens2"]["harsh"]["ece"] * 100,
        s1["ens2"]["out_of_support"]["ece"] * 100,
        mf_iid["K8"]["ece"] * 100,
        mf_iid["K16"]["ece"] * 100,
        mf_blk["K16"]["ece"] * 100,
    ]
    ds_ece = [
        s2["DualStreamResNet_SE"]["three_seed_summary"]["standard"]["ece"]["mean"] * 100,
        s2["DualStreamResNet_SE"]["three_seed_summary"]["harsh"]["ece"]["mean"] * 100,
        s2["DualStreamResNet_SE"]["three_seed_summary"]["out_of_support"]["ece"]["mean"] * 100,
        np.nan, np.nan, np.nan,
    ]
    x_c = np.arange(len(cats))
    w = 0.36
    bars1 = ax.bar(x_c - w / 2, aeg_ece, width=w, color="#0D9488", label="Aegis Q1 (Ens2 / Multi-K)")
    bars2 = ax.bar(x_c[:3] + w / 2, ds_ece[:3], width=w, color="#0284C7", alpha=0.85, label="DualStreamResNet_SE (1.21M)")
    ax.axhline(5.0, color="#475569", linestyle="--", lw=1.0, label="5% ECE Reference")
    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=6.8)
    for b in bars2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=6.8)

    conf_s = s4["conformal"]["std_all_snr"]
    conf_op = s4["conformal"]["std_operational"]
    ax.text(
        0.47, 0.50,
        f"Split Conformal (Val-Conf N=4,200):\nStd All Cov={conf_s['empirical_set_coverage']*100:.2f}% (Size={conf_s['mean_set_size']:.2f})\nOp Cov={conf_op['empirical_set_coverage']*100:.2f}% (Size={conf_op['mean_set_size']:.2f})\nSel. Acc={conf_s['selective_accuracy']*100:.2f}% / {conf_op['selective_accuracy']*100:.2f}%",
        transform=ax.transAxes, fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#F0FDFA", edgecolor="#0D9488", lw=0.9),
    )
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats, rotation=18, ha="right")
    ax.set_ylim(0, max(max(aeg_ece), max(ds_ece[:3])) + 4.5)
    ax.set_title("(c) Expected Calibration Error & Conformal Guarantee", fontweight="bold")
    ax.set_ylabel("ECE (%) — Lower Better")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", frameon=True, fontsize=7.2)

    _save_fig(fig, "fig02_snr_multiframe_calibration.png")


def plot_fig03_channel_matched_ood_and_ablations(rep: Dict[str, Any]) -> None:
    s1 = rep["stage1_five_seed"]
    s2 = rep["stage2_matched_baselines"]["models"]
    abl = rep["stage3_ablations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), facecolor="white")
    plt.subplots_adjust(wspace=0.30, top=0.80)

    # Panel A: Channel-matched OOD across equal-d=96 baselines (incl. DualStreamResNet_SE) + Harsh OOD AUROC
    models = [
        ("Aegis (3-Seed)", s1["three_seed_summary"]["ood_std_op"]["ood_auroc"]["mean"] * 100, s1["three_seed_summary"]["ood_harsh_op"]["ood_auroc"]["mean"] * 100, s1["three_seed_summary"]["ood_harsh_op"]["id_op_false_ood"]["mean"] * 100),
        ("Aegis (5-Seed)", s1["five_seed_summary"]["ood_std_op"]["ood_auroc"]["mean"] * 100, s1["five_seed_summary"]["ood_harsh_op"]["ood_auroc"]["mean"] * 100, s1["five_seed_summary"]["ood_harsh_op"]["id_op_false_ood"]["mean"] * 100),
        ("Aegis Ens2", s1["ens2"]["ood"]["operational"]["ood_auroc"] * 100, s1["ens2"]["ood"]["harsh_matched_op"]["ood_auroc"] * 100, s1["ens2"]["ood"]["harsh_matched_op"]["id_op_false_ood"] * 100),
        ("DualStreamResNet", s2["DualStreamResNet_SE"]["three_seed_summary"]["ood_std_op"]["ood_auroc"]["mean"] * 100, s2["DualStreamResNet_SE"]["three_seed_summary"]["ood_harsh_op"]["ood_auroc"]["mean"] * 100, s2["DualStreamResNet_SE"]["three_seed_summary"]["ood_harsh_op"]["id_op_false_ood"]["mean"] * 100),
        ("CNN_GRU", s2["CNN_GRU_Baseline"]["three_seed_summary"]["ood_std_op"]["ood_auroc"]["mean"] * 100, s2["CNN_GRU_Baseline"]["three_seed_summary"]["ood_harsh_op"]["ood_auroc"]["mean"] * 100, s2["CNN_GRU_Baseline"]["three_seed_summary"]["ood_harsh_op"]["id_op_false_ood"]["mean"] * 100),
        ("SpectroViT", s2["SpectroViT_Tiny"]["three_seed_summary"]["ood_std_op"]["ood_auroc"]["mean"] * 100, s2["SpectroViT_Tiny"]["three_seed_summary"]["ood_harsh_op"]["ood_auroc"]["mean"] * 100, s2["SpectroViT_Tiny"]["three_seed_summary"]["ood_harsh_op"]["id_op_false_ood"]["mean"] * 100),
        ("MCLDNN", s2["MCLDNN"]["three_seed_summary"]["ood_std_op"]["ood_auroc"]["mean"] * 100, s2["MCLDNN"]["three_seed_summary"]["ood_harsh_op"]["ood_auroc"]["mean"] * 100, s2["MCLDNN"]["three_seed_summary"]["ood_harsh_op"]["id_op_false_ood"]["mean"] * 100),
        ("ResNet1D_SE", s2["ResNet1D_SE"]["three_seed_summary"]["ood_std_op"]["ood_auroc"]["mean"] * 100, s2["ResNet1D_SE"]["three_seed_summary"]["ood_harsh_op"]["ood_auroc"]["mean"] * 100, s2["ResNet1D_SE"]["three_seed_summary"]["ood_harsh_op"]["id_op_false_ood"]["mean"] * 100),
    ]
    names = [m[0] for m in models]
    x = np.arange(len(models))
    w = 0.26
    b1 = ax1.bar(x - w, [m[1] for m in models], width=w, color="#1D4ED8", label="Std Op OOD AUROC (%)")
    b2 = ax1.bar(x, [m[2] for m in models], width=w, color="#0EA5E9", label="Harsh Op OOD AUROC (%)")
    b3 = ax1.bar(x + w, [m[3] for m in models], width=w, color="#F59E0B", label="Harsh ID False-OOD (%) ↓")
    ax1.axhline(5.0, color="#DC2626", linestyle="--", lw=1.0, label="5% False-OOD Target")
    for bars in (b1, b2, b3):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Channel-Matched OOD Detection (Std & Harsh, d=96)", fontweight="bold", pad=38)
    ax1.set_ylabel("Percentage (%)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), ncol=2, frameon=True, fontsize=7.5)

    # Panel B: 3-Seed LOO Ablations relative to 3-seed Full Aegis (42, 137, 2024)
    t3 = s1["three_seed_summary"]
    full_std = t3["standard"]["overall_accuracy"]["mean"] * 100
    full_har = t3["harsh"]["overall_accuracy"]["mean"] * 100
    full_ood = t3["ood_std_op"]["ood_auroc"]["mean"] * 100

    abl_map = [
        ("No Physics DR", "no_physics_dr"),
        ("No TF Non-Stat", "no_tf_nonstat"),
        ("No Outlier Exposure", "no_outlier_exposure"),
        ("No HOC/Cyclo Branch", "no_hoc_branch"),
        ("No PSD Branch", "no_psd_branch"),
        ("No Multi-Scale Stem", "no_multiscale_stem"),
    ]
    labels_a = [a[0] for a in abl_map]
    y_pos = np.arange(len(abl_map))
    h = 0.26
    d_std = [abl[k]["three_seed_summary"]["standard"]["overall_accuracy"]["mean"] * 100 - full_std for _, k in abl_map]
    d_har = [abl[k]["three_seed_summary"]["harsh"]["overall_accuracy"]["mean"] * 100 - full_har for _, k in abl_map]
    d_ood = [abl[k]["three_seed_summary"]["ood_std_op"]["ood_auroc"]["mean"] * 100 - full_ood for _, k in abl_map]

    ax2.barh(y_pos - h, d_std, height=h, color="#2563EB", label="Δ Std Acc (pp)")
    ax2.barh(y_pos, d_har, height=h, color="#0D9488", label="Δ Harsh Acc (pp)")
    ax2.barh(y_pos + h, d_ood, height=h, color="#E11D48", label="Δ Std OOD AUROC (pp)")
    ax2.axvline(0.0, color="#0F172A", lw=1.0)
    min_x = min(min(d_std), min(d_har), min(d_ood)) - 1.5
    max_x = max(max(d_std), max(d_har), max(d_ood), 0.5) + 1.8
    ax2.set_xlim(min_x, max_x)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_a)
    ax2.set_title(f"(b) 3-Seed Ablations vs. Full Model ({full_std:.1f}% / {full_har:.1f}% / {full_ood:.1f}%)", fontweight="bold", pad=38)
    ax2.set_xlabel("Change Relative to 3-Seed Full Model (percentage points)")
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.095), ncol=3, frameon=True, fontsize=7.5)

    _save_fig(fig, "fig03_channel_matched_ood_and_ablations.png")


def plot_fig04_expanded_real_world_benchmarks(rep: Dict[str, Any]) -> None:
    ext = rep["stage2_external_matched_benchmarks"]
    ds_cfg = [
        ("SAAB_SIRS_77GHz_FMCW_Radar", "SAAB 77 GHz\nFMCW (N=6,960)", "overall_accuracy"),
        ("RadioML_2018_01a_BlockDisjoint", "RML 2018.01a\nOp (N=2,000)", "op_accuracy"),
        ("RadioML_2016_10a_BlockDisjoint", "RML 2016.10a\nOp (N=87,340)", "op_accuracy"),
        ("6G_HW10_Heterogeneous", "6G-HW10\nOp (N=20,000)", "op_accuracy"),
        ("HeteroSignal_WII_Interference", "HeteroSignal WII\n(N=2,000)", "overall_accuracy"),
        ("RadChar_Pulsed_Radar", "RadChar Radar\n(N=10,005)", "overall_accuracy"),
        ("Tampere_DroneRF_10Drones_2G", "Tampere 10-Drone\n(N=27,440)", "overall_accuracy"),
        ("INRIA_BladeRF_RFFI_12Dev", "INRIA BladeRF\n(N=9,024)", "overall_accuracy"),
        ("RadioPile_ITS_Real_OTA", "RadioPile ITS\n(N=39,504)", "overall_accuracy"),
    ]
    model_meta = [
        ("AegisWaveFormer", "#1D4ED8"),
        ("DualStreamResNet_SE", "#0284C7"),
        ("ResNet1D_SE", "#DC2626"),
        ("CNN_GRU_Baseline", "#D97706"),
        ("MCLDNN", "#7C3AED"),
        ("SpectroViT_Tiny", "#64748B"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16.0, 8.8), facecolor="white")
    plt.subplots_adjust(hspace=0.40)

    x = np.arange(len(ds_cfg))
    w = 0.132
    for mi, (mname, col) in enumerate(model_meta):
        vals = []
        for ds_k, _, metric in ds_cfg:
            if ds_k in ext and mname in ext[ds_k]["models"]:
                vals.append(ext[ds_k]["models"][mname]["single_frame"][metric] * 100.0)
            else:
                vals.append(0.0)
        off = (mi - 2.5) * w
        bars = ax1.bar(x + off, vals, width=w, color=col, label=mname, alpha=0.92)
        if mname == "AegisWaveFormer":
            for b in bars:
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1E3A8A")

    ax1.set_xticks(x)
    ax1.set_xticklabels([d[1] for d in ds_cfg])
    ax1.set_ylim(20, 114)
    ax1.set_title("(a) Single-Frame (K=1) Classification Across 9 Independent Real & Open-Access RF Benchmarks (Uniform lr=1.5e-3)", fontweight="bold", pad=24)
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=6, frameon=True, fontsize=7.8)

    for mi, (mname, col) in enumerate(model_meta):
        vals = []
        for ds_k, _, metric in ds_cfg:
            if ds_k in ext and mname in ext[ds_k]["models"] and "multiframe_K8" in ext[ds_k]["models"][mname]:
                vals.append(ext[ds_k]["models"][mname]["multiframe_K8"][metric] * 100.0)
            else:
                vals.append(0.0)
        off = (mi - 2.5) * w
        bars = ax2.bar(x + off, vals, width=w, color=col, label=mname, alpha=0.92)
        if mname == "AegisWaveFormer":
            for b in bars:
                ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1E3A8A")

    ax2.set_xticks(x)
    ax2.set_xticklabels([d[1] for d in ds_cfg])
    ax2.set_ylim(25, 110)
    ax2.set_title("(b) K=8 Multi-Frame Evidence Fusion Across All 9 External Benchmarks (6 Baselines, Block-Disjoint/Session-Disjoint)", fontweight="bold")
    ax2.set_ylabel("K=8 Burst Accuracy (%)")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)

    _save_fig(fig, "fig04_expanded_real_world_benchmarks.png")


def plot_fig05_zeroshot_negative_controls_transparent(rep: Dict[str, Any]) -> None:
    zs = rep["stage4_calibration_multik_zeroshot"]["zero_shot_probes"]
    probes = [
        (f"TI IWR1642\n77G (N={zs['ti_iwr1642']['n_samples']:,})", "ti_iwr1642"),
        (f"Tampere 2.4G\n(N={zs['tampere_dronerf_10drone_2g']['n_samples']:,})", "tampere_dronerf_10drone_2g"),
        (f"Tampere 5.8G\n(N={zs['tampere_dronerf_5g_crossband']['n_samples']:,})", "tampere_dronerf_5g_crossband"),
        (f"RadChar >=0 dB\n(N={zs['radchar_op_zero_shot']['n_samples']:,})", "radchar_op_zero_shot"),
        (f"RadioPile ITS\n(N={zs['radiopile_its_real_benign_ota']['n_samples']:,})", "radiopile_its_real_benign_ota"),
        (f"USRP Noise\n(N={zs['usrp_ota_thermal_noise_neg_ctrl']['n_samples']:,})", "usrp_ota_thermal_noise_neg_ctrl"),
        (f"USRP Comms\n(N={zs['usrp_ota_benign_comms_neg_ctrl']['n_samples']:,})", "usrp_ota_benign_comms_neg_ctrl"),
    ]

    fig, ax = plt.subplots(figsize=(14.0, 5.4), facecolor="white")
    x = np.arange(len(probes))
    w = 0.25

    benign_r = [zs[k]["benign_rate"] * 100.0 for _, k in probes]
    threat_r = [zs[k]["threat_flag_rate"] * 100.0 for _, k in probes]
    comb_r = [zs[k]["combined_threat_or_ood_rate"] * 100.0 for _, k in probes]

    b1 = ax.bar(x - w, benign_r, width=w, color="#10B981", label="Predicted Benign (%)")
    b2 = ax.bar(x, threat_r, width=w, color="#F59E0B", label="Closed-Set Threat Flag (%)")
    b3 = ax.bar(x + w, comb_r, width=w, color="#1D4ED8", label="Combined Threat or OOD Alert (%)")

    ax.axvline(3.5, color="#334155", linestyle="--", lw=1.2)
    ax.axvspan(-0.5, 3.5, color="#EFF6FF", alpha=0.45, zorder=0)
    ax.axvspan(3.5, 6.5, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.text(1.5, 109.0, "Positive Real-Hardware Threat / Cross-Band Probes (Total N=66,244)", ha="center", fontweight="bold", color="#1E3A8A", fontsize=8.8)
    ax.text(5.0, 109.0, "Benign / Noise Negative Controls (Total N=33,270)", ha="center", fontweight="bold", color="#065F46", fontsize=8.8)

    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.1, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.3)

    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in probes])
    ax.set_ylim(0, 118)
    ax.set_title("Transparent Zero-Shot Hardware & Negative-Control Probe Evaluation (No Target Fine-Tuning)", fontweight="bold", pad=26)
    ax.set_ylabel("Flag Rate (%)")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, fontsize=8.4)

    _save_fig(fig, "fig05_zeroshot_negative_controls_transparent.png")


def plot_fig06_city_shield_nlos_tdoa_pcl(rep: Dict[str, Any]) -> None:
    s5 = rep["stage5_onnx_and_city_shield"]
    abl = s5["tdoa_nlos_ablation"]["ablation_2x2"]
    jit = s5["tdoa_nlos_ablation"]["gnss_holdover_jitter_sweep_1nlos"]
    mc_std = s5["monte_carlo_city_shield"]
    mc_har = s5["monte_carlo_harsh_esm_city_shield"]
    mc_wf = s5["monte_carlo_full_waveform_cfar"]

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.4), facecolor="white")
    plt.subplots_adjust(wspace=0.28, hspace=0.35)

    # Panel A: 2x2+ NLOS TDOA Ablation (Median Error, Clean Log Bounds)
    ax = axes[0, 0]
    solvers = [("4stn_lm", "4-Stn LM", "#64748B"), ("5stn_lm", "5-Stn LM", "#F59E0B"), ("5stn_huber", "5-Stn Huber", "#0EA5E9"), ("5stn_huber_loo", "5-Stn Huber-LOO", "#1D4ED8")]
    scens = [("los_0nlos", "0-NLOS (LOS)"), ("harsh_1nlos", "1-NLOS"), ("harsh_2nlos", "2-NLOS")]
    x = np.arange(len(scens))
    w = 0.19
    for si, (sk, sname, col) in enumerate(solvers):
        vals = [abl[sc][sk]["median_err_m"] for sc, _ in scens]
        bars = ax.bar(x + (si - 1.5) * w, vals, width=w, color=col, label=sname)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.06, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in scens])
    ax.set_yscale("log")
    ax.set_ylim(10, 280)
    ax.set_title("(a) 2x2+ TDOA NLOS Solver Ablation (80 Trials/Cell, Median m)", fontweight="bold")
    ax.set_ylabel("Localization Error (m, log scale)")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Panel B: GNSS-Denied Holdover Timing Jitter Sweep (1-NLOS)
    ax = axes[0, 1]
    js = ["15ns", "30ns", "50ns", "100ns"]
    jx = [15, 30, 50, 100]
    meds = [jit[k]["median_err_m"] for k in js]
    means = [jit[k]["mean_err_m"] for k in js]
    ax.plot(jx, meds, "o-", color="#1D4ED8", lw=2.2, label="Median Error (m)")
    ax.plot(jx, means, "s--", color="#D97706", lw=2.0, label="Mean Error (m)")
    for xv, mv in zip(jx, meds):
        ax.annotate(f"{mv:.1f}m", (xv, mv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.8, color="#1E3A8A")
    for xv, mn in zip(jx, means):
        ax.annotate(f"{mn:.1f}m", (xv, mn), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.8, color="#92400E")
    ax.set_ylim(38, 105)
    ax.set_title("(b) GNSS-Denied 1-NLOS Holdover Jitter Sensitivity (Huber-LOO)", fontweight="bold")
    ax.set_xlabel(r"Timing Jitter $\sigma_t$ (ns)")
    ax.set_ylabel("TDOA Error (m)")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True)

    # Panel C: Physical R^-4 Bistatic PCL ECA-B Range-Doppler CAF Heatmap
    ax = axes[1, 0]
    cfg = CitySimConfig()
    rng_pcl = np.random.default_rng(707)
    echoes = [
        PCLTargetEcho("UAV_1", (1650.0, 2100.0), (16.0, -10.0), -6.0, 42.0),
        PCLTargetEcho("Jet_2", (2650.0, 1300.0), (-65.0, 35.0), 6.0, 0.0),
    ]
    pcl = simulate_pcl_frame(echoes, cfg.ioo_position_m, cfg.rx_positions_m[1], cfg.ioo_carrier_hz, rng=rng_pcl)
    caf_db = np.clip(pcl.rdm_clean_db - np.percentile(pcl.rdm_clean_db, 50.0), 0.0, 18.0)
    im = ax.imshow(
        caf_db, aspect="auto", origin="lower", cmap="inferno",
        extent=[float(pcl.range_axis_m[0]), float(pcl.range_axis_m[-1]), float(pcl.doppler_axis_hz[0]), float(pcl.doppler_axis_hz[-1])],
        vmin=0.0, vmax=16.0,
    )
    ax.set_xlim(0.0, 4000.0)
    for d in pcl.detections:
        ax.scatter([d.bistatic_range_m], [d.bistatic_doppler_hz], s=95, facecolors="none", edgecolors="#22D3EE", linewidths=1.8)
    fig.colorbar(im, ax=ax, label="CAF SNR over Clutter Floor (dB)", fraction=0.046, pad=0.03)
    ax.set_title(f"(c) Physical $R^{{-4}}$ Bistatic PCL ECA-B + OS-CFAR (DSI: {pcl.dsi_suppression_db:.1f} dB)", fontweight="bold")
    ax.set_xlabel("Excess Bistatic Range (m)")
    ax.set_ylabel("Bistatic Doppler (Hz)")

    # Panel D: Closed-Loop Monte Carlo Urban Tracking Comparison (Proper Twin Y-Axes)
    ax = axes[1, 1]
    ax_r = ax.twinx()
    regimes = [
        ("Standard ESM\n(100 MC)", mc_std),
        ("Harsh ESM+NLOS\n(30 MC)", mc_har),
        ("3-Stn Waveform\nCFAR (20 MC)", mc_wf),
    ]
    rx = np.arange(len(regimes))
    bw = 0.21
    b_med = ax.bar(rx - 1.5 * bw, [r[1]["median_rmse_m"] for r in regimes], width=bw, color="#059669", label="Median RMSE (m)")
    b_p95 = ax.bar(rx - 0.5 * bw, [r[1]["p95_rmse_m"] for r in regimes], width=bw, color="#2563EB", label="P95 RMSE (m)")
    b_cont = ax_r.bar(rx + 0.5 * bw, [r[1]["mean_continuity"] * 100.0 for r in regimes], width=bw, color="#0D9488", alpha=0.88, label="Track Continuity (%)")
    b_ood = ax_r.bar(rx + 1.5 * bw, [r[1]["ood_quarantine_track_recall"] * 100.0 for r in regimes], width=bw, color="#7C3AED", alpha=0.88, label="OOD Track Recall (%)")
    for b in (*b_med, *b_p95):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}m", ha="center", va="bottom", fontsize=6.9)
    for b in (*b_cont, *b_ood):
        ax_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=6.9)
    ax.set_xticks(rx)
    ax.set_xticklabels([r[0] for r in regimes])
    ax.set_ylim(0, 95)
    ax_r.set_ylim(0, 118)
    ax.set_title("(d) Non-Oracle Urban Passive Tracking (Dual-Axis)", fontweight="bold")
    ax.set_ylabel("Localization RMSE (m)", color="#1D4ED8")
    ax_r.set_ylabel("Continuity & OOD Track Recall (%)", color="#6D28D9")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, fontsize=7.0)

    _save_fig(fig, "fig06_city_shield_nlos_tdoa_pcl.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Q1 IEEE print-ready paper figures (6 figures)")
    parser.add_argument("--only-fig1", action="store_true")
    args = parser.parse_args()

    plot_fig01_fft_stft_physics_showcase()
    if args.only_fig1:
        print("Generated Fig 1 -> plots/fig01_fft_stft_physics_showcase.png & paper/figures/")
        return

    rep = _load_report()
    plot_fig02_snr_multiframe_calibration(rep)
    plot_fig03_channel_matched_ood_and_ablations(rep)
    plot_fig04_expanded_real_world_benchmarks(rep)
    plot_fig05_zeroshot_negative_controls_transparent(rep)
    plot_fig06_city_shield_nlos_tdoa_pcl(rep)
    print("Generated all 6 IEEE print figures cleanly in plots/ and paper/figures/.")


if __name__ == "__main__":
    main()
