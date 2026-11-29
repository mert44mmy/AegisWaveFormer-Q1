from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from scipy import signal as sp_signal

SIGNAL_CLASSES = [
    "ambient_noise",
    "urban_clutter_5g_wifi",
    "commercial_uav_ofdm",
    "fpv_fhss_control",
    "uav_sar_lfm_radar",
    "aircraft_pulse_doppler",
]
BENIGN_CLASS_IDS = (0, 1)
THREAT_CLASS_IDS = {2, 3, 4, 5}
IQ_LENGTH = 1024

DEFAULT_BLEND_CFG: Dict[str, float] = {
    "hi_snr_bayes_max_p": 0.80,
    "hi_snr_mean_max_p": 0.65,
    "benign_sum_p": 0.80,
    "benign_mean_max_p": 0.58,
    "hi_snr_bayes_weight": 0.95,
}


def _softplus(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 30.0, x64, np.log1p(np.exp(np.clip(x64, -50.0, 30.0))))


def _softmax_1d(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z_s = np.asarray(z, dtype=np.float64) / max(float(temperature), 1e-4)
    z_s = z_s - float(np.max(z_s))
    e = np.exp(z_s)
    return (e / (float(np.sum(e)) + 1e-12)).astype(np.float32)


def _noncoherent_iq_burst_stats(iq_burst: np.ndarray, dim: int = 44) -> np.ndarray:
    k_f, _, length = iq_burst.shape
    sqrt_k = float(np.sqrt(max(k_f, 1)))
    x = iq_burst[:, 0, :].astype(np.float64) + 1j * iq_burst[:, 1, :].astype(np.float64)
    win = np.hanning(length)[None, :]
    psd = np.abs(np.fft.fftshift(np.fft.fft(x * win, axis=-1), axes=-1)) ** 2
    psd_avg = np.mean(psd, axis=0) + 1e-12
    psd_norm = psd_avg / float(np.sum(psd_avg))
    mu_p = float(np.mean(psd_avg))
    sd_p = float(np.std(psd_avg))

    sb16_sorted = np.sort(np.sum(psd_norm.reshape(16, length // 16), axis=1))
    spec_cv = (sd_p / mu_p) * sqrt_k
    spec_max_z = (float(np.max(psd_avg)) / mu_p - 1.0) * sqrt_k
    spec_p95_z = (float(np.percentile(psd_avg, 95)) / mu_p - 1.0) * sqrt_k
    spec_ent = float(-np.sum(psd_norm * np.log(psd_norm + 1e-12)) / np.log(length))
    spec_flat = float(np.exp(np.mean(np.log(psd_avg))) / mu_p)
    occ_bw = float(np.mean(psd_avg > (1.0 + 1.2 / sqrt_k) * mu_p))

    p_sort = np.sort(psd_avg)
    top4_z = (float(np.mean(p_sort[-4:])) / mu_p - 1.0) * sqrt_k
    top16_z = (float(np.mean(p_sort[-16:])) / mu_p - 1.0) * sqrt_k
    top64_z = (float(np.mean(p_sort[-64:])) / mu_p - 1.0) * sqrt_k
    bot256_z = (float(np.mean(p_sort[:256])) / mu_p - 1.0) * sqrt_k
    spec_rough = float(np.std(np.diff(psd_avg / mu_p))) * sqrt_k
    r1 = np.mean(x[:, 1:] * np.conj(x[:, :-1]), axis=-1)
    r1_coh = float(np.abs(np.mean(r1))) * sqrt_k
    q4 = length // 4
    center_bw = float(np.mean(psd_avg[q4 : 3 * q4]))
    outer_bw = 0.5 * (float(np.mean(psd_avg[:q4])) + float(np.mean(psd_avg[3 * q4 :])))
    spec_bw_ratio = float(np.log((center_bw + 1e-12) / (outer_bw + 1e-12))) * sqrt_k

    ac_k = np.fft.ifft(np.abs(np.fft.fft(x, n=2 * length, axis=-1)) ** 2, axis=-1)[:, :240]
    ac_k = ac_k / (np.abs(ac_k[:, :1]) + 1e-12)
    ac_sq = np.mean(np.abs(ac_k) ** 2, axis=0)
    ac_coh = np.abs(np.mean(ac_k, axis=0)) * sqrt_k
    ac_32 = float(np.max(ac_sq[31:34]))
    ac_64 = float(np.max(ac_sq[63:66]))
    ac_32_64_ratio = float(np.log((ac_32 + 1e-6) / (ac_64 + 1e-6)))

    pow_t = x.real**2 + x.imag**2
    env_c = pow_t - np.mean(pow_t, axis=-1, keepdims=True)
    eac_k = np.fft.ifft(np.abs(np.fft.fft(env_c, n=2 * length, axis=-1)) ** 2, axis=-1).real[:, :240]
    eac_k = eac_k / (np.abs(eac_k[:, :1]) + 1e-12)
    eac_avg = np.mean(eac_k, axis=0) * sqrt_k
    eac_sq = np.mean(eac_k**2, axis=0)

    papr_avg = float(np.log1p(np.mean(np.max(pow_t, axis=-1) / (np.mean(pow_t, axis=-1) + 1e-12))))
    kurt_avg = float(np.log1p(np.mean(np.mean((pow_t / (np.mean(pow_t, axis=-1, keepdims=True) + 1e-12)) ** 2, axis=-1))))
    burstiness = float(np.mean(np.std(np.mean(pow_t.reshape(k_f, 16, length // 16), axis=-1), axis=-1)))

    base36 = np.concatenate(
        [
            sb16_sorted,
            np.array(
                [
                    spec_cv, spec_max_z, spec_p95_z, spec_ent, spec_flat, occ_bw,
                    float(np.max(ac_sq[1:16])), float(np.max(ac_coh[1:16])),
                    float(np.max(ac_sq[28:70])), ac_32, ac_64,
                    float(np.max(ac_sq[70:140])), float(np.max(ac_sq[140:235])),
                    float(np.max(eac_avg[28:70])), float(np.max(eac_avg[55:135])),
                    float(np.max(eac_avg[135:235])), float(np.max(eac_sq[55:235])),
                    papr_avg, kurt_avg, burstiness,
                ],
                dtype=np.float64,
            ),
        ]
    )
    if dim == 36:
        return np.nan_to_num(base36, nan=0.0, posinf=20.0, neginf=-20.0)
    extra8 = np.array([top4_z, top16_z, top64_z, bot256_z, spec_rough, r1_coh, spec_bw_ratio, ac_32_64_ratio], dtype=np.float64)
    return np.nan_to_num(np.concatenate([base36, extra8]), nan=0.0, posinf=20.0, neginf=-20.0)


def iq_to_dual_representation(iq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    iq_c = np.asarray(iq, dtype=np.complex64).ravel()
    if iq_c.shape[0] != IQ_LENGTH:
        raise ValueError(f"Expected {IQ_LENGTH} complex I/Q samples, got {iq_c.shape[0]}")
    if not (np.all(np.isfinite(iq_c.real)) and np.all(np.isfinite(iq_c.imag))):
        raise ValueError("Input I/Q window contains non-finite (NaN/Inf) values.")
    rms = float(np.sqrt(np.mean(np.abs(iq_c) ** 2))) + 1e-12
    iq_c = (iq_c / rms).astype(np.complex64)
    iq_2ch = np.stack([iq_c.real, iq_c.imag], axis=0).astype(np.float32)

    _, _, zxx = sp_signal.stft(
        iq_c, fs=1.0, window="hann", nperseg=64, noverlap=48, nfft=64,
        return_onesided=False, boundary="zeros", padded=True,
    )
    zxx = np.fft.fftshift(zxx, axes=0)[:, :64]
    mag = np.abs(zxx)
    log_pow = np.log1p((mag**2) * 25.0)
    log_pow = (log_pow - np.mean(log_pow)) / (np.std(log_pow) + 1e-6)

    phase_diff = np.zeros_like(mag, dtype=np.float32)
    cross = zxx[:, 1:] * np.conj(zxx[:, :-1])
    weight = mag[:, 1:] / (np.max(mag) + 1e-6)
    phase_diff[:, 1:] = np.sin(np.angle(cross)) * weight
    phase_diff = (phase_diff - np.mean(phase_diff)) / (np.std(phase_diff) + 1e-6)

    return iq_2ch, np.stack([log_pow, phase_diff], axis=0).astype(np.float32)


class AegisWaveFormerStandalone:
    def __init__(
        self,
        onnx_path: Path,
        ood_json_path: Path,
        conformal_json_path: Optional[Path] = None,
        multiframe_json_path: Optional[Path] = None,
    ) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        ood_cfg = json.loads(ood_json_path.read_text(encoding="utf-8"))
        self.ens_members: Optional[List["AegisWaveFormerStandalone"]] = None
        self.ens_splits: Optional[Tuple[int, int]] = None
        if ood_cfg.get("version") == "ens2_score_avg" and "members" in ood_cfg:
            self._init_ood_from_dict(ood_cfg["members"][0])
            m0 = AegisWaveFormerStandalone.__new__(AegisWaveFormerStandalone)
            m0.session = self.session
            m0.conformal_q_hat = None
            m0.mf_bank = None
            m0.ens_members = None
            m0.ens_splits = None
            m0._init_ood_from_dict(ood_cfg["members"][0])
            m1 = AegisWaveFormerStandalone.__new__(AegisWaveFormerStandalone)
            m1.session = self.session
            m1.conformal_q_hat = None
            m1.mf_bank = None
            m1.ens_members = None
            m1.ens_splits = None
            m1._init_ood_from_dict(ood_cfg["members"][1])
            self.ens_members = [m0, m1]
            sp_raw = ood_cfg.get("embed_splits", [96, 96])
            self.ens_splits = (int(sp_raw[0]), int(sp_raw[1]))
            self.temperature = float(ood_cfg.get("temperature", 1.0))
            self.threshold = float(ood_cfg.get("threshold", 1.65))
            self.burst_thresholds = {int(k): float(v) for k, v in ood_cfg.get("burst_thresholds", {}).items()}
            self.burst_low_offsets = {int(k): float(v) for k, v in ood_cfg.get("burst_low_offsets", {}).items()}
            self.burst_low_alpha = float(ood_cfg.get("burst_low_alpha", 0.50))
            self.burst_op_var_ref = float(ood_cfg["burst_op_var_ref"]) if ood_cfg.get("burst_op_var_ref") is not None else None
        else:
            self._init_ood_from_dict(ood_cfg)

        self.conformal_q_hat: Optional[float] = None
        if conformal_json_path is not None and conformal_json_path.exists():
            cc = json.loads(conformal_json_path.read_text(encoding="utf-8"))
            self.conformal_q_hat = float(cc.get("all_snr", {}).get("q_hat", 0.95))

        self.mf_bank: Optional[Dict[str, Any]] = None
        if multiframe_json_path is not None and multiframe_json_path.exists():
            raw_mf = json.loads(multiframe_json_path.read_text(encoding="utf-8"))
            if raw_mf.get("format") in ("multi_k_q1", "multi_k_v3_4", "multi_k_v3_2") and "calibrators" in raw_mf:
                self.mf_bank = raw_mf
            else:
                k_leg = str(int(raw_mf.get("k_frames", 8)))
                self.mf_bank = {
                    "format": "legacy_single_k",
                    "base_temperature": float(raw_mf.get("base_temperature", self.temperature)),
                    "class_marginals": raw_mf.get("class_marginals"),
                    "calibrators": {k_leg: raw_mf},
                }

    def _init_ood_from_dict(self, ood_cfg: Dict[str, Any]) -> None:
        self.means = np.asarray(ood_cfg["means"], dtype=np.float64)
        self.unit_means = self.means / (np.linalg.norm(self.means, axis=1, keepdims=True) + 1e-12)
        self.precision = np.asarray(ood_cfg["precision"], dtype=np.float64)
        self.class_precisions = np.asarray(ood_cfg["class_precisions"], dtype=np.float64) if "class_precisions" in ood_cfg else None
        self.knn_bank = np.asarray(ood_cfg["knn_bank"], dtype=np.float32) if "knn_bank" in ood_cfg else None
        self.knn_k = int(ood_cfg.get("knn_k", 12))

        self.e_mean, self.e_std = float(ood_cfg["e_mean"]), float(ood_cfg["e_std"])
        self.m_mean, self.m_std = float(ood_cfg["m_mean"]), float(ood_cfg["m_std"])
        self.v3_enabled = "c_mean" in ood_cfg and "v_mean" in ood_cfg
        if self.v3_enabled:
            self.c_mean, self.c_std = float(ood_cfg["c_mean"]), float(ood_cfg["c_std"])
            self.v_mean, self.v_std = float(ood_cfg["v_mean"]), float(ood_cfg["v_std"])
            w = ood_cfg.get("weights", [0.18, 0.42, 0.28, 0.12])
            self.weights = (float(w[0]), float(w[1]), float(w[2]), float(w[3]))
        else:
            self.weights = (0.20, 0.80, 0.0, 0.0)

        self.v4_mixture = "low_means" in ood_cfg and "low_precision" in ood_cfg and "low_knn_bank" in ood_cfg
        if self.v4_mixture:
            self.low_means = np.asarray(ood_cfg["low_means"], dtype=np.float64)
            self.low_precision = np.asarray(ood_cfg["low_precision"], dtype=np.float64)
            self.low_knn_bank = np.asarray(ood_cfg["low_knn_bank"], dtype=np.float32)
            self.low_m_mean, self.low_m_std = float(ood_cfg["low_m_mean"]), float(ood_cfg["low_m_std"])
            self.low_c_mean, self.low_c_std = float(ood_cfg["low_c_mean"]), float(ood_cfg["low_c_std"])
            self.low_e_mean, self.low_e_std = float(ood_cfg["low_e_mean"]), float(ood_cfg["low_e_std"])
            self.low_scale, self.low_offset = float(ood_cfg["low_scale"]), float(ood_cfg["low_offset"])
            self.noise_prox_tau = float(ood_cfg["noise_prox_tau"]) if "noise_prox_tau" in ood_cfg else None
            self.noise_prox_scale = float(ood_cfg.get("noise_prox_scale", 2.0))
        else:
            self.low_means = self.low_precision = self.low_knn_bank = None
            self.noise_prox_tau = None
            self.noise_prox_scale = 2.0

        self.all_snr_knn_bank = np.asarray(ood_cfg["all_snr_knn_bank"], dtype=np.float32) if "all_snr_knn_bank" in ood_cfg else None
        self.all_snr_knn_threshold = float(ood_cfg["all_snr_knn_threshold"]) if "all_snr_knn_threshold" in ood_cfg else None
        self.burst_thresholds = {int(k): float(v) for k, v in ood_cfg.get("burst_thresholds", {}).items()}
        self.burst_low_offsets = {int(k): float(v) for k, v in ood_cfg.get("burst_low_offsets", {}).items()}
        self.burst_low_alpha = float(ood_cfg.get("burst_low_alpha", 0.50))
        self.burst_op_var_ref = float(ood_cfg["burst_op_var_ref"]) if ood_cfg.get("burst_op_var_ref") is not None else None
        self.temperature = float(ood_cfg.get("temperature", 1.0))
        self.threshold = float(ood_cfg.get("threshold", 1.65))

    @staticmethod
    def _mahalanobis_min(emb64: np.ndarray, means: np.ndarray, precision: np.ndarray, class_precisions: Optional[np.ndarray] = None) -> np.ndarray:
        dists = []
        for c, mu in enumerate(means):
            diff = emb64 - mu[None, :]
            prec = class_precisions[c] if class_precisions is not None else precision
            dists.append(np.sqrt(np.maximum(np.sum((diff @ prec) * diff, axis=1), 0.0)))
        return np.min(np.stack(dists, axis=1), axis=1)

    def _knn_dist(self, emb64: np.ndarray, bank: np.ndarray) -> np.ndarray:
        emb_u = (emb64 / (np.linalg.norm(emb64, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        k = max(1, min(self.knn_k, len(bank) - 2))
        sims = emb_u @ bank.T
        part = np.partition(sims, sims.shape[1] - k, axis=1)[:, -k:]
        return (1.0 - np.mean(part, axis=1)).astype(np.float64)

    def _score_manifolds(
        self, logits: np.ndarray, emb: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        t = max(self.temperature, 1e-4)
        z = logits.astype(np.float64) / t
        z_shift = z - np.max(z, axis=1, keepdims=True)
        e_z = np.exp(z_shift)
        probs = (e_z / (np.sum(e_z, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

        lse = np.max(z, axis=1) + np.log(np.sum(np.exp(z_shift), axis=1) + 1e-12)
        free_energy = -t * lse
        alpha = _softplus(z) + 1.0
        vacuity = (float(z.shape[1]) / (np.sum(alpha, axis=1) + 1e-12)).astype(np.float32)

        emb64 = emb.astype(np.float64)
        m_min = self._mahalanobis_min(emb64, self.means, self.precision, self.class_precisions)
        ez = (free_energy - self.e_mean) / self.e_std
        mz = (m_min - self.m_mean) / self.m_std
        if not self.v3_enabled:
            s_op = (0.20 * ez + 0.80 * mz).astype(np.float32)
        else:
            if self.knn_bank is not None and len(self.knn_bank) >= self.knn_k:
                c_min = self._knn_dist(emb64, self.knn_bank)
            else:
                emb_u = emb64 / (np.linalg.norm(emb64, axis=1, keepdims=True) + 1e-12)
                c_min = 1.0 - np.max(emb_u @ self.unit_means.T, axis=1)
            cz = (c_min - self.c_mean) / self.c_std
            vz = (vacuity.astype(np.float64) - self.v_mean) / self.v_std
            we, wm, wc, wv = self.weights
            s_op = (we * ez + wm * mz + wc * cz + wv * vz).astype(np.float32)

        s_low: Optional[np.ndarray] = None
        if self.v4_mixture and self.low_means is not None and self.low_precision is not None and self.low_knn_bank is not None:
            lm_z = (self._mahalanobis_min(emb64, self.low_means, self.low_precision, None) - self.low_m_mean) / self.low_m_std
            lc_z = (self._knn_dist(emb64, self.low_knn_bank) - self.low_c_mean) / self.low_c_std
            s_low = (self.low_scale * (0.85 * lm_z + 0.15 * lc_z) + self.low_offset).astype(np.float32)
        return probs, vacuity, s_op, s_low

    def _score_batch(self, logits: np.ndarray, emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.ens_members is not None and self.ens_splits is not None:
            d1, d2 = self.ens_splits
            probs, vac, s1, _ = self.ens_members[0]._score_batch(logits, emb[:, :d1])
            _, _, s2, _ = self.ens_members[1]._score_batch(logits, emb[:, d1 : d1 + d2])
            ood_s = (0.5 * (s1 + s2)).astype(np.float32)
            t = max(self.temperature, 1e-4)
            z = logits.astype(np.float64) / t
            z_s = z - np.max(z, axis=1, keepdims=True)
            e_z = np.exp(z_s)
            probs = (e_z / (np.sum(e_z, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
            vac = (float(z.shape[1]) / (np.sum(_softplus(z) + 1.0, axis=1) + 1e-12)).astype(np.float32)
            return probs, vac, ood_s, (ood_s >= self.threshold)
        probs, vacuity, s_op, s_low = self._score_manifolds(logits, emb)
        if s_low is not None:
            s_min = np.minimum(s_op, s_low)
            if self.noise_prox_tau is not None:
                emb64 = emb.astype(np.float64)
                prec0 = self.class_precisions[0] if self.class_precisions is not None else self.precision
                diff0 = emb64 - self.means[0][None, :]
                d0 = np.sqrt(np.maximum(np.sum((diff0 @ prec0) * diff0, axis=1), 0.0))
                g_low = 1.0 / (1.0 + np.exp(np.clip((d0 - self.noise_prox_tau) / max(self.noise_prox_scale, 1e-3), -20.0, 20.0)))
                ood_s = ((1.0 - g_low) * s_op + g_low * s_min).astype(np.float32)
            else:
                ood_s = s_min.astype(np.float32)
            is_ood = ood_s >= self.threshold
        else:
            ood_s = s_op
            is_ood = ood_s >= self.threshold
            if self.all_snr_knn_bank is not None and self.all_snr_knn_threshold is not None:
                is_ood = is_ood & (self._knn_dist(emb.astype(np.float64), self.all_snr_knn_bank) >= self.all_snr_knn_threshold)
        return probs, vacuity, ood_s, is_ood

    def _score_burst_ood(self, logits: np.ndarray, emb: np.ndarray, k: int) -> float:
        if self.ens_members is not None and self.ens_splits is not None:
            d1, d2 = self.ens_splits
            s1 = self.ens_members[0]._score_burst_ood(logits, emb[:, :d1], k)
            s2 = self.ens_members[1]._score_burst_ood(logits, emb[:, d1 : d1 + d2], k)
            return 0.5 * (s1 + s2)
        _, vac_ood, s_op_k, s_low_k = self._score_manifolds(logits, emb)
        w_b_ood = np.clip(1.0 - 0.65 * vac_ood, 0.35, 1.0)
        w_b_ood = w_b_ood / (float(np.sum(w_b_ood)) + 1e-8)
        emb_bar = np.sum(emb.astype(np.float64) * w_b_ood[:, None], axis=0, keepdims=True)
        lg_bar = np.sum(logits.astype(np.float64) * w_b_ood[:, None], axis=0, keepdims=True)
        _, _, s_op_bar, s_low_bar = self._score_manifolds(lg_bar, emb_bar)
        s_op_b = 0.60 * float(s_op_bar[0]) + 0.40 * float(np.mean(s_op_k))
        burst_thr = self._resolve_burst_threshold(k)
        if k > 1 and self.burst_op_var_ref is not None and self.burst_op_var_ref > 0.0 and self.burst_thresholds:
            v_op = self._burst_op_intra_var(emb)
            r_op = float(np.clip(v_op / max(self.burst_op_var_ref, 1e-6), 0.0, 1.0))
            k_eff = float(k) / (1.0 + float(k - 1) * (1.0 - r_op))
            s_op_adj = s_op_b + (burst_thr - self._resolve_burst_threshold(k_eff))
        else:
            s_op_adj = s_op_b
        if s_low_bar is not None and s_low_k is not None:
            a_lo = float(np.clip(self.burst_low_alpha, 0.0, 1.0))
            s_low_b = a_lo * float(s_low_bar[0]) + (1.0 - a_lo) * float(np.mean(s_low_k))
            return float(min(s_op_adj, s_low_b - self._resolve_burst_low_offset(k)))
        return float(s_op_adj)

    def _format_result(
        self,
        probs: np.ndarray,
        vacuity: float,
        ood_score: float,
        ood_threshold: float,
        is_ood: bool,
        latency_ms: float,
        n_frames: int,
    ) -> Dict[str, Any]:
        pred_idx = int(np.argmax(probs))
        conformal_set = None
        abstain = bool(is_ood)
        if self.conformal_q_hat is not None:
            mask = (1.0 - probs) <= (self.conformal_q_hat + 1e-12)
            conformal_set = [SIGNAL_CLASSES[i] for i in range(len(SIGNAL_CLASSES)) if mask[i]]
            abstain = bool(is_ood or len(conformal_set) != 1)
        return {
            "predicted_class": "UNKNOWN_OOD_THREAT" if is_ood else SIGNAL_CLASSES[pred_idx],
            "closed_set_class": SIGNAL_CLASSES[pred_idx],
            "n_frames_fused": n_frames,
            "confidence": round(float(probs[pred_idx]), 4),
            "evidential_vacuity": round(float(vacuity), 4),
            "threat_probability": round(float(sum(probs[i] for i in THREAT_CLASS_IDS)), 4),
            "ood_score": round(float(ood_score), 4),
            "ood_threshold": round(float(ood_threshold), 4),
            "is_ood_anomaly": bool(is_ood),
            "conformal_set": conformal_set,
            "abstain_recommended": abstain,
            "onnx_latency_ms": round(latency_ms, 3),
            "probabilities": {cls: round(float(p), 4) for cls, p in zip(SIGNAL_CLASSES, probs)},
        }

    def predict(self, iq_complex: np.ndarray) -> Dict[str, Any]:
        iq_2ch, spec_2ch = iq_to_dual_representation(iq_complex)
        t0 = time.perf_counter()
        logits, emb = self.session.run(["logits", "embedding"], {"iq": iq_2ch[None, ...], "spec": spec_2ch[None, ...]})
        latency_ms = (time.perf_counter() - t0) * 1000.0
        probs, vac, ood_s, is_ood = self._score_batch(logits, emb)
        return self._format_result(probs[0], float(vac[0]), float(ood_s[0]), self.threshold, bool(is_ood[0]), latency_ms, n_frames=1)

    @staticmethod
    def _log2_interp(mapping: Dict[int, float], k_f: float, base_val: float) -> float:
        k_v = float(k_f)
        if k_v <= 1.0 or not mapping:
            return float(base_val)
        k_i = int(round(k_v))
        if abs(k_v - k_i) < 1e-9 and k_i in mapping:
            return float(mapping[k_i])
        ks = sorted(mapping.keys())
        if k_v <= ks[0]:
            t_lo, k_lo = float(base_val), 1.0
            t_hi, k_hi = float(mapping[ks[0]]), float(ks[0])
        elif k_v >= ks[-1]:
            return float(mapping[ks[-1]])
        else:
            idx = int(np.searchsorted(ks, k_v))
            k_lo, k_hi = float(ks[idx - 1]), float(ks[idx])
            t_lo, t_hi = float(mapping[ks[idx - 1]]), float(mapping[ks[idx]])
        alpha = float((np.log2(k_v) - np.log2(k_lo)) / max(np.log2(k_hi) - np.log2(k_lo), 1e-6))
        return float(t_lo + alpha * (t_hi - t_lo))

    def _resolve_burst_threshold(self, k_f: float) -> float:
        return self._log2_interp(self.burst_thresholds, k_f, self.threshold)

    def _resolve_burst_low_offset(self, k_f: float) -> float:
        return self._log2_interp(self.burst_low_offsets, k_f, 0.0)

    def _burst_op_intra_var(self, emb: np.ndarray) -> float:
        emb64 = np.asarray(emb, dtype=np.float64)
        k_f, d_e = emb64.shape
        if k_f <= 1:
            return 0.0
        mu_e = np.mean(emb64, axis=0)
        best_c, best_d2 = 0, float("inf")
        for c in range(self.means.shape[0]):
            df = mu_e - self.means[c]
            pr = self.class_precisions[c] if self.class_precisions is not None else self.precision
            d2 = float(df @ pr @ df)
            if d2 < best_d2:
                best_d2, best_c = d2, c
        pr = self.class_precisions[best_c] if self.class_precisions is not None else self.precision
        diff = emb64 - mu_e[None, :]
        return float(np.sum((diff @ pr) * diff)) / float(max((k_f - 1) * d_e, 1))

    def predict_burst(self, iq_windows: List[np.ndarray]) -> Dict[str, Any]:
        k = len(iq_windows)
        if k == 0:
            raise ValueError("iq_windows must contain at least one I/Q frame.")
        if k == 1:
            return self.predict(iq_windows[0])
        iq_list, sp_list = [], []
        for w in iq_windows:
            i2, s2 = iq_to_dual_representation(w)
            iq_list.append(i2)
            sp_list.append(s2)
        iq_b = np.stack(iq_list, axis=0)
        t0 = time.perf_counter()
        logits, emb = self.session.run(["logits", "embedding"], {"iq": iq_b, "spec": np.stack(sp_list, axis=0)})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        cal_cfg: Optional[Dict[str, Any]] = None
        marg_raw = None
        base_temp = self.temperature
        if self.mf_bank is not None:
            marg_raw = self.mf_bank.get("class_marginals")
            base_temp = float(self.mf_bank.get("base_temperature", self.temperature))
            cal_cfg = self.mf_bank.get("calibrators", {}).get(str(k))
            if cal_cfg is not None:
                base_temp = float(cal_cfg.get("base_temperature", base_temp))
                if cal_cfg.get("class_marginals") is not None:
                    marg_raw = cal_cfg["class_marginals"]

        # Recompute frame probabilities/vacuity using exact calibrator base_temperature for bit-level parity
        z_k = logits.astype(np.float64) / max(base_temp, 1e-4)
        z_k_s = z_k - np.max(z_k, axis=1, keepdims=True)
        e_k = np.exp(z_k_s)
        probs_k = (e_k / (np.sum(e_k, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        alpha_k = _softplus(z_k) + 1.0
        vac_k = (float(z_k.shape[1]) / (np.sum(alpha_k, axis=1) + 1e-12)).astype(np.float32)

        w_k = np.clip(1.0 - 0.75 * vac_k, 0.25, 1.0)
        w_k = w_k / (float(np.mean(w_k)) + 1e-8)
        log_p = np.sum(np.log(np.clip(probs_k, 1e-8, 1.0)) * w_k[:, None], axis=0)
        if marg_raw is not None:
            marg = np.clip(np.asarray(marg_raw, dtype=np.float64), 1e-4, 1.0)
            marg = marg / float(np.sum(marg))
            log_p = log_p - float(k - 1) * np.log(marg)

        bayes_temp = float(cal_cfg.get("bayes_temperature", 1.0)) if cal_cfg is not None else max(1.0, float(np.sqrt(k)))
        bayes_probs = _softmax_1d(log_p, temperature=bayes_temp)
        mean_max_p = float(np.mean(np.max(probs_k, axis=1)))

        if cal_cfg is not None:
            bayes_logp = np.log(np.clip(bayes_probs, 1e-6, 1.0))
            mean_lg = np.mean(logits, axis=0)
            max_lg = np.max(logits, axis=0)
            std_lg = np.std(logits, axis=0)
            mean_p = np.mean(probs_k, axis=0)
            max_p = np.max(probs_k, axis=0)
            log_mean_p = np.log(np.clip(mean_p, 1e-4, 1.0))
            mean_vac = np.array([float(np.mean(vac_k))], dtype=np.float64)
            parts: List[np.ndarray] = [bayes_logp, mean_lg, max_lg, std_lg, mean_p, max_p, log_mean_p, mean_vac]
            if cal_cfg.get("uses_emb", False):
                parts.append(np.mean(emb.astype(np.float64), axis=0))
            mu = np.asarray(cal_cfg["scaler_mean"], dtype=np.float64)
            sd = np.asarray(cal_cfg["scaler_std"], dtype=np.float64)
            cur_dim = sum(len(p) for p in parts)
            if len(mu) == cur_dim + 44:
                parts.append(_noncoherent_iq_burst_stats(iq_b, dim=44))
            elif len(mu) == cur_dim + 36:
                parts.append(_noncoherent_iq_burst_stats(iq_b, dim=36))
            feat = np.concatenate(parts).astype(np.float64)
            if len(feat) == len(mu):
                xs = (feat - mu) / sd
                if cal_cfg.get("model_type") == "mlp_bag" and "bag_nets" in cal_cfg:
                    z_acc = None
                    for net in cal_cfg["bag_nets"]:
                        h = xs
                        for l_i, layer in enumerate(net):
                            h = h @ np.asarray(layer["w"], dtype=np.float64) + np.asarray(layer["b"], dtype=np.float64)
                            if l_i < len(net) - 1:
                                h = np.maximum(0.0, h)
                        z_acc = h if z_acc is None else (z_acc + h)
                    z_f = z_acc / float(len(cal_cfg["bag_nets"]))
                elif cal_cfg.get("model_type") == "mlp" and "w1" in cal_cfg:
                    h = np.maximum(0.0, xs @ np.asarray(cal_cfg["w1"], dtype=np.float64) + np.asarray(cal_cfg["b1"], dtype=np.float64))
                    z_f = h @ np.asarray(cal_cfg["w2"], dtype=np.float64) + np.asarray(cal_cfg["b2"], dtype=np.float64)
                else:
                    z_f = xs @ np.asarray(cal_cfg["coef"], dtype=np.float64).T + np.asarray(cal_cfg["intercept"], dtype=np.float64)
                cal_probs = _softmax_1d(z_f, temperature=float(cal_cfg.get("out_temperature", 1.0)))

                bcfg = cal_cfg.get("blend_cfg", DEFAULT_BLEND_CFG)
                bayes_pred = int(np.argmax(bayes_probs))
                bayes_benign_p = float(sum(bayes_probs[i] for i in BENIGN_CLASS_IDS))
                hi_snr = (
                    (float(np.max(bayes_probs)) >= bcfg["hi_snr_bayes_max_p"] and mean_max_p >= bcfg["hi_snr_mean_max_p"])
                    or (bayes_pred in BENIGN_CLASS_IDS and bayes_benign_p >= bcfg["benign_sum_p"] and mean_max_p >= bcfg["benign_mean_max_p"])
                )
                w_b = float(bcfg["hi_snr_bayes_weight"])
                blended = (w_b * bayes_probs + (1.0 - w_b) * cal_probs) if hi_snr else cal_probs
                fused_probs = _softmax_1d(np.log(np.clip(blended, 1e-8, 1.0)), temperature=float(cal_cfg.get("final_temperature", 1.0)))
            else:
                fused_probs = bayes_probs
        else:
            fused_probs = bayes_probs

        burst_thr = self._resolve_burst_threshold(k)
        fused_ood = self._score_burst_ood(logits, emb, k)
        fused_is_ood = bool(fused_ood >= burst_thr)

        ev_k = _softplus(z_k)
        fused_vac = float(len(SIGNAL_CLASSES) / (np.sum(1.0 + np.sum(ev_k, axis=0)) + 1e-12))
        return self._format_result(fused_probs, fused_vac, fused_ood, burst_thr, fused_is_ood, latency_ms, n_frames=k)


def _load_predictor(base_dir: Path, model_variant: str = "fp32") -> Tuple[AegisWaveFormerStandalone, str]:
    name_map = {"fp32": "AegisWaveFormer.onnx", "int8": "AegisWaveFormer_int8.onnx", "ens2": "AegisWaveFormer_ens2.onnx"}
    onnx_name = name_map[model_variant]
    models_dir = base_dir / "models"
    if model_variant == "ens2":
        ood_p = models_dir / ("ood_detector_ens2.json" if (models_dir / "ood_detector_ens2.json").exists() else "ood_detector.json")
        conf_p = models_dir / "conformal_calibrator_ens2.json"
        mf_p = models_dir / "multiframe_calibrator_ens2.json"
    else:
        ood_p = models_dir / "ood_detector.json"
        conf_p = models_dir / "conformal_calibrator.json"
        mf_p = models_dir / "multiframe_calibrator.json"
    return (
        AegisWaveFormerStandalone(
            models_dir / onnx_name,
            ood_p,
            conformal_json_path=conf_p if conf_p.exists() else None,
            multiframe_json_path=mf_p if mf_p.exists() else None,
        ),
        onnx_name,
    )


def _load_iq_input(input_path: Path) -> List[np.ndarray]:
    if input_path.suffix.lower() == ".npz":
        with np.load(input_path) as data:
            key = "iq" if "iq" in data.files else data.files[0]
            arr = np.asarray(data[key])
    else:
        arr = np.asarray(np.load(input_path))

    if np.iscomplexobj(arr):
        if arr.ndim == 1 and arr.shape[0] == IQ_LENGTH:
            return [arr.astype(np.complex64)]
        if arr.ndim == 2 and arr.shape[1] == IQ_LENGTH:
            return [arr[i].astype(np.complex64) for i in range(arr.shape[0])]
    else:
        if arr.ndim == 2 and arr.shape == (2, IQ_LENGTH):
            return [(arr[0] + 1j * arr[1]).astype(np.complex64)]
        if arr.ndim == 3 and arr.shape[1:] == (2, IQ_LENGTH):
            return [(arr[i, 0] + 1j * arr[i, 1]).astype(np.complex64) for i in range(arr.shape[0])]
    raise ValueError(f"Unsupported IQ shape/dtype {arr.shape} ({arr.dtype}).")


def _self_test(base_dir: Path, model_variant: str = "fp32", n_frames: int = 8) -> None:
    predictor, onnx_name = _load_predictor(base_dir, model_variant=model_variant)
    rng = np.random.default_rng(2026)
    t = np.arange(IQ_LENGTH, dtype=np.float64)

    def _make_pulsed_sar(snr_db: float) -> np.ndarray:
        pri, pw = 160, 64
        tp = np.arange(pw, dtype=np.float64) - (pw - 1) / 2.0
        pulse = sp_signal.windows.tukey(pw, alpha=0.25) * np.exp(1j * 2.0 * np.pi * (0.04 * tp + 0.5 * (0.34 / pw) * (tp**2)))
        clean = np.zeros(IQ_LENGTH, dtype=np.complex128)
        pos, p_idx = int(rng.integers(0, pri)), 0
        while pos < IQ_LENGTH:
            end = min(IQ_LENGTH, pos + pw)
            clean[pos:end] += pulse[: end - pos] * np.exp(1j * 0.12 * p_idx)
            pos += pri
            p_idx += 1
        clean /= np.sqrt(np.mean(np.abs(clean) ** 2)) + 1e-12
        noise = (rng.standard_normal(IQ_LENGTH) + 1j * rng.standard_normal(IQ_LENGTH)) / np.sqrt(2.0)
        return (clean * np.sqrt(10.0 ** (snr_db / 10.0)) + noise).astype(np.complex64)

    sar_hi = _make_pulsed_sar(6.0)
    sar_low_burst = [_make_pulsed_sar(-10.0) for _ in range(n_frames)]
    inst_f = 0.28 * np.sin(2.0 * np.pi * t / 140.0)
    jammer = np.exp(1j * 2.0 * np.pi * np.cumsum(inst_f))
    noise2 = (rng.standard_normal(IQ_LENGTH) + 1j * rng.standard_normal(IQ_LENGTH)) / np.sqrt(2.0)
    ood_sig = (jammer * np.sqrt(10**0.8) + noise2).astype(np.complex64)

    _ = predictor.predict(sar_hi)
    print(f"[Standalone Q1 Self-Test ({onnx_name})]")
    print("  1) LFM SAR (+6 dB, K=1)    :", json.dumps(predictor.predict(sar_hi), ensure_ascii=False))
    print("  2) LFM SAR (-10 dB, K=1)   :", json.dumps(predictor.predict(sar_low_burst[0]), ensure_ascii=False))
    print(f"  3) LFM SAR (-10 dB, K={n_frames})   :", json.dumps(predictor.predict_burst(sar_low_burst), ensure_ascii=False))
    print("  4) Unseen FMCW (+8 dB, OOD):", json.dumps(predictor.predict(ood_sig), ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone AegisWaveFormer ONNX Inference")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--multiframe", type=int, default=8)
    parser.add_argument("--input", type=Path, default=None)
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent
    variant = "ens2" if args.ensemble else ("int8" if args.int8 else "fp32")
    if args.input is not None:
        predictor, _ = _load_predictor(base_dir, model_variant=variant)
        windows = _load_iq_input(args.input)
        res = predictor.predict(windows[0]) if len(windows) == 1 else predictor.predict_burst(windows)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    _self_test(base_dir, model_variant=variant, n_frames=max(1, args.multiframe))


if __name__ == "__main__":
    main()
