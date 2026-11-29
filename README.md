# AegisWaveFormer (Q1 Archival Release — KALKAN-PASIF)

[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24648604.svg)](https://doi.org/10.5281/zenodo.24648604) [![Prior Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24603690.svg)](https://doi.org/10.5281/zenodo.24603690) — **[Read Q1 Preprint on Zenodo](https://zenodo.org/records/24648604)**

**Physics-Informed Multi-Branch RF Threat Recognition, Calibrated Open-Set OOD Sensing, Correlated Multi-Frame Evidence Fusion & NLOS-Resilient Passive Urban Shield**

<p align="center">
  <img src="plots/fig01_fft_stft_physics_showcase.png" alt="FFT and STFT Physics Showcase" width="95%"/>
</p>

AegisWaveFormer pairs a balanced multi-scale complex I/Q stem ($k \in \{5,13\}$, dilated DW-SE $\{1,2,2\}$, $T'=16$), multi-resolution STFT filterbanks ($N_{\mathrm{FFT}} \in \{32,128\}$ inside the ONNX graph + external $64$-point input), $768$-D spectral non-stationarity encoders, and a **100% CFO-invariant $76$-D physics HOC ($M_{42}, C_{42}^{\mathrm{circ}}, C_{63}^{\mathrm{circ}}$) + cyclostationary branch** ($<10^{-4}$ drift across all 76 dimensions) inside a shared $d=96$ Conformer manifold (`1,132,789` parameters; `4.89 MB` FP32 / `2.96 MB` INT8 ONNX; `2.19 ms` CPU p50 latency).

Evaluated strictly without validation leakage (`val_select` / `val_cal` / `val_conformal`) across **770,373 strictly unique unseen test windows (841,387 total evaluations)** and **10 real-world & open-access RF/radar/UAV datasets**.

---

## Key Quantitative Summary (Equal $d=96$, Zero-Leakage Q1 Protocol)

| Metric / Benchmark | **DualStreamResNet\_SE** (`1.21M` Matched) | **AegisWaveFormer** (`1.13M`) | **Ens2 (`777+2024`)** |
|---|---:|---:|---:|
| **Standard All-SNR (`109,200`, 3-seed)** | 80.14 ± 0.08% | **80.99 ± 0.58%** (`81.24%` 5-seed) | **81.90%** (`98.71%` Op) |
| **Harsh Equal-Grid (`33,600`, $-15..+15$ dB)** | 79.17 ± 0.24% | **78.95 ± 0.36%** (`78.98%` 5-seed) | **79.21%** (`99.58%` Op) |
| **7-Tap OOS Channel (`16,800`)** | 76.32% (`98.64%` Op) | **76.49%** (`97.69%` Op) | **77.02%** (`98.46%` Op) |
| **Std Operational OOD AUROC (Equal $d=96$)** | 73.09 ± 3.29% | **93.08 ± 1.28%** (**+19.99 pp**) | **91.76%** (`98.91%` FMCW) |
| **Harsh Operational OOD AUROC / False-OOD** | 65.12% / 2.52% | **83.91%** / 4.69% | **82.00%** / 4.03% |
| **Multi-Frame Burst ($K=16$, Std-Fit Only)** | — | IID **89.71%** / Blk **89.10%** (`-10 dB`: **94.17% / 92.17%**) | — |
| **Split Conformal ($\alpha=0.05$, `val_conformal`)** | — | Cov **94.89%** All / **94.91%** Op (Sel. Acc **99.51%**) | — |
| **Tampere 10-Drone 2.4 GHz ($K=1 / K=8$)** | 75.10% / 89.94% | **83.44% / 96.56%** (**#1**, +8.34 pp) | — |
| **SAAB 77 GHz FMCW Radar ($K=1 / K=8$)** | 87.70% / 97.24% | **88.65% / 99.31%** (**#1** $K=1$) | — |
| **6G-HW10 Operational ($K=1 / K=8$)** | 68.62% / 87.08% | **73.50% / 89.00%** (**#1** $K=1$ Op) | — |
| **CPU ONNX (`8T i7-14700HX`, FP32 / INT8)** | — | **2.19 ms / 2.50 ms** p50 (`1,748 sps` b=256) | HOC delta: **+0.19 ms** unprofiled |

---

## Real-World & Open-Access Benchmark Highlights (Uniform `lr=1.5e-3`, 6 Equal-$d=96$ Models)

<p align="center">
  <img src="plots/fig04_expanded_real_world_benchmarks.png" alt="9 External Real Benchmarks" width="95%"/>
</p>

- **Tampere DroneRF 2.4 GHz (10 UAVs)** (`27,440` chronological test): **83.44%** $K=1$ / **96.56%** $K=8$ (**#1**, +8.34 pp over `DualStreamResNet_SE` at $K=1$).
- **SAAB SIRS 77 GHz FMCW Radar** (`6,960` test, 130 session-disjoint runs): **88.65%** $K=1$ / **99.31%** $K=8$ (**#1** at $K=1$).
- **6G-HW10 Heterogeneous (10 cls)** (`20,000` test): **46.92% All / 73.50% Op** ($K=8$: 57.58% All / 89.00% Op, **#1** $K=1$ Op; `MCLDNN` 47.46% All / 73.06% Op / 90.25% $K=8$ Op).
- **RadioML 2018.01a USRP OTA (24 cls)** (`2,000` test): **42.85% All / 62.38% Op** (`MCLDNN` 43.30% / 63.27%).
- **HeteroSignal WII Interference (9 cls)** (`2,000` test): **74.35% All** ($K=8$ **98.16%**, `CNN_GRU` 74.80% $K=1$).
- **INRIA BladeRF RFFI (12 SDRs)** (`9,024` chronological test): **93.26% All** ($K=8$ **99.91%**, `ResNet1D_SE` 94.59%).
- **RadChar Pulsed Radar (5 cls)** (`10,005` test): **85.63% All / 100.0% Op** ($K=8$ **93.34% / 100.0%**).
- **RadioPile ITS Real OTA (6 cls)** (`39,504` recording-disjoint test): **99.58% All** ($K=8$ **100.0%**, `DualStreamResNet_SE` 99.78%).
- **RadioML 2016.10a (11 cls)** (`87,340` block-disjoint test): **61.57% All / 90.41% Op** ($K=8$ **70.76% / 99.68%**).
- **TI IWR1642 77 GHz Mutual Interference** (`24,000` zero-shot windows): **99.98% OOD** / **99.99% threat $\cup$ OOD**.
- **2×2+ TDOA NLOS & City-Shield MC**: 1-NLOS median **54.97 m** (`huber_loo`, vs `64.89 m` 4-stn LM); `8.22 m` Std / `9.21 m` Harsh / `19.30 m` 3-Stn Waveform CFAR median RMSE with un-floored $R^{-4}$ PCL detection physics.

---

## Standalone CPU ONNX Quickstart (Zero PyTorch Required)

```bash
# Single-frame FP32 inference self-test
python inference_standalone.py --multiframe 1

# K=8 calibrated multi-frame burst fusion + burst OOD
python inference_standalone.py --multiframe 8

# Dynamic INT8 quantized inference (2.96 MB)
python inference_standalone.py --int8

# 2-seed score-space ensemble (ens2_score_avg) across K=1/8/16 bursts
python inference_standalone.py --ensemble --multiframe 8

# Classify a saved .npy / .npz complex I/Q window or burst
python inference_standalone.py --input path/to/iq_burst.npy
```

---

## Repository Structure

```text
AegisWaveFormer-Q1/
├── passive_shield/
│   ├── config.py                     # Dual-rate ESM (2.048 MHz) & TDOA (16.384 MHz) config
│   ├── models/
│   │   ├── aegis_waveformer.py       # Four-branch Conformer + 100% CFO-invariant 76-D physics
│   │   ├── baselines.py              # Equal d=96 CNN_GRU & SVM baselines
│   │   ├── modern_nets.py            # Equal d=96 DualStreamResNet_SE, ResNet1D_SE, ViT, MCLDNN
│   │   └── calibration.py            # Grouped 5-fold OOF OOD, ens2_score_avg, Multi-K & Conformal
│   ├── benchmark/                    # Training recipe, ONNX FP32/INT8 exporter & ORT workers
│   ├── simulation/                   # Baseband signals (M42), linear-delay NLOS TDOA, R^-4 PCL, IMM
│   └── evaluation/                   # 10 real-dataset loaders, block-fading bursts, CPU profiler
├── models/                           # Deployed ONNX (FP32/INT8/Ens2), .pt & calibrator JSONs
├── plots/                            # 6 IEEE print-ready 300 DPI figures (white background)
├── paper/                            # Preprint manuscript (distributed via Zenodo DOI; excluded from Git)
├── reports/archival_benchmark_report.json
├── run_archival_suite.py
├── generate_paper_figures.py
├── inference_standalone.py
├── CITATION.cff                      # GitHub citation metadata (CFF 1.2.0)
├── LICENSE                           # Apache License 2.0 (source code & models)
├── NOTICE                            # Mandatory Apache-2.0 Section 4(d) attribution notice
└── tests/                            # Automated simulation, ONNX parity, & deployment tests
```

---

## Reproducibility & Paper Build

```bash
# Run automated unit, physics, and deployed ONNX parity suite
pytest tests -v

# Re-generate all 6 IEEE print 300 DPI figures into plots/ and paper/figures/
python generate_paper_figures.py

# Compile IEEEtran manuscript into paper/AegisWaveFormer_Q1_Paper.pdf
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Citation & Licensing

- **Research Manuscript / Preprint (Zenodo):** Licensed under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** — attribution is mandatory, and commercial use or derivative modifications of the manuscript are prohibited (`paper/` is excluded from Git and hosted separately via Zenodo).
- **Source Code, Benchmarks & ONNX Models (GitHub):** Licensed under **Apache License, Version 2.0** ([LICENSE](LICENSE)), requiring preservation of copyright notices and the [NOTICE](NOTICE) attribution file per Section 4(d).

If you use this codebase, models, benchmarks, or methodology, please cite the Q1 manuscript and foundational software release:

```bibtex
@misc{yigit2026aegiswaveformer_q1,
  author       = {Yigit, Mustafa Mert},
  title        = {AegisWaveFormer: Physics-Informed Multi-Branch {RF} Threat Recognition, Calibrated Open-Set Detection, and Resilient Passive Urban Sensor Fusion},
  howpublished = {Zenodo Preprint (CC BY-NC-ND 4.0)},
  year         = {2026},
  doi          = {10.5281/zenodo.24648604},
  url          = {https://zenodo.org/records/24648604},
  note         = {Continues archival software release DOI: 10.5281/zenodo.24603690}
}

@software{yigit2026aegisv33,
  author       = {Yigit, Mustafa Mert},
  title        = {{AegisWaveFormer} v3.3: Physics-Guided Four-Branch Conformer and Non-Oracle Passive Urban Shield},
  year         = {2026},
  doi          = {10.5281/zenodo.24603690}
}
```
