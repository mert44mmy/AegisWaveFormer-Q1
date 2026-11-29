from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

SPEED_OF_LIGHT_MPS: float = 299_792_458.0


@dataclass
class PCLTargetEcho:
    target_id: str
    position_m: Tuple[float, float]
    velocity_mps: Tuple[float, float]
    rcs_dbsm: float
    rotor_blade_hz: float = 0.0


@dataclass
class PCLDetection:
    bistatic_range_m: float
    bistatic_doppler_hz: float
    snr_db: float
    range_bin: int
    doppler_bin: int


@dataclass
class PCLFrameResult:
    rdm_raw_db: np.ndarray
    rdm_clean_db: np.ndarray
    range_axis_m: np.ndarray
    doppler_axis_hz: np.ndarray
    dsi_suppression_db: float
    detections: List[PCLDetection]


def compute_bistatic_kinematics(
    target_xy: Tuple[float, float],
    target_vxy: Tuple[float, float],
    ioo_xy: Tuple[float, float],
    rx_xy: Tuple[float, float],
    carrier_hz: float,
) -> Tuple[float, float]:
    p = np.asarray(target_xy, dtype=np.float64)
    v = np.asarray(target_vxy, dtype=np.float64)
    tx = np.asarray(ioo_xy, dtype=np.float64)
    rx = np.asarray(rx_xy, dtype=np.float64)

    r_tx = max(float(np.linalg.norm(p - tx)), 1.0)
    r_rx = max(float(np.linalg.norm(p - rx)), 1.0)
    baseline = float(np.linalg.norm(rx - tx))
    bistatic_range_m = max(r_tx + r_rx - baseline, 0.0)

    range_rate = float(np.dot((p - tx) / r_tx + (p - rx) / r_rx, v))
    bistatic_doppler_hz = -range_rate / (SPEED_OF_LIGHT_MPS / carrier_hz)
    return bistatic_range_m, bistatic_doppler_hz


def eca_b_clutter_cancel(
    s_ref: np.ndarray,
    s_surv: np.ndarray,
    num_clutter_taps: int = 16,
    num_batches: int = 4,
    reg: float = 1e-4,
) -> Tuple[np.ndarray, float]:
    n = s_ref.shape[0]
    s_clean = np.zeros_like(s_surv, dtype=np.complex128)
    batch_len = n // num_batches

    X_full = np.zeros((n, num_clutter_taps), dtype=np.complex128)
    for k in range(num_clutter_taps):
        if k == 0:
            X_full[:, 0] = s_ref
        else:
            X_full[k:, k] = s_ref[:-k]

    for b in range(num_batches):
        a = b * batch_len
        e = n if b == num_batches - 1 else (b + 1) * batch_len
        Xb = X_full[a:e]
        yb = s_surv[a:e]
        gram = Xb.conj().T @ Xb + reg * np.eye(num_clutter_taps, dtype=np.complex128)
        w = np.linalg.solve(gram, Xb.conj().T @ yb)
        s_clean[a:e] = yb - Xb @ w

    pow_before = float(np.mean(np.abs(s_surv) ** 2)) + 1e-15
    pow_after = float(np.mean(np.abs(s_clean) ** 2)) + 1e-15
    return s_clean, float(10.0 * np.log10(pow_before / pow_after))


def compute_range_doppler_caf(
    s_ref: np.ndarray,
    s_surv: np.ndarray,
    fs_hz: float,
    max_range_bins: int = 96,
    n_doppler_bins: int = 128,
    max_doppler_hz: float = 220.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = s_ref.shape[0]
    m_blocks = n_doppler_bins
    block_len = n // m_blocks
    n_fft = 1 << int(np.ceil(np.log2(block_len + max_range_bins)))

    rd_complex = np.zeros((m_blocks, max_range_bins), dtype=np.complex128)
    for m in range(m_blocks):
        a = m * block_len
        b = a + block_len
        R = np.fft.ifft(np.fft.fft(s_surv[a:b], n=n_fft) * np.conj(np.fft.fft(s_ref[a:b], n=n_fft)))
        rd_complex[m, :] = R[:max_range_bins]

    rd_doppler = np.fft.fftshift(np.fft.fft(rd_complex * np.hanning(m_blocks)[:, None], axis=0), axes=0)
    rdm_db = 10.0 * np.log10(np.abs(rd_doppler) ** 2 + 1e-15)

    range_axis_m = np.arange(max_range_bins, dtype=np.float64) * (SPEED_OF_LIGHT_MPS / fs_hz)
    doppler_axis_hz = np.fft.fftshift(np.fft.fftfreq(m_blocks, d=float(block_len) / fs_hz))
    valid_d = np.abs(doppler_axis_hz) <= max_doppler_hz
    if np.sum(valid_d) >= 16:
        rdm_db = rdm_db[valid_d, :]
        doppler_axis_hz = doppler_axis_hz[valid_d]
    return rdm_db, range_axis_m, doppler_axis_hz


def ca_cfar_2d(
    rdm_db: np.ndarray,
    range_axis_m: np.ndarray,
    doppler_axis_hz: np.ndarray,
    guard_d: int = 2,
    guard_r: int = 2,
    train_d: int = 4,
    train_r: int = 4,
    threshold_db: float = 12.5,
    min_doppler_notch_hz: float = 6.0,
) -> List[PCLDetection]:
    lin_pow = 10.0 ** (rdm_db / 10.0)
    nd, nr = lin_pow.shape
    win_d, win_r = guard_d + train_d, guard_r + train_r
    alpha = 10.0 ** (threshold_db / 10.0)

    integ = np.pad(lin_pow, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)

    def rect_sum(r0: int, r1: int, c0: int, c1: int) -> float:
        return float(integ[r1, c1] - integ[r0, c1] - integ[r1, c0] + integ[r0, c0])

    snr_map = np.full((nd, nr), -np.inf, dtype=np.float64)
    for d in range(nd):
        if abs(doppler_axis_hz[d]) < min_doppler_notch_hz:
            continue
        d_out0, d_out1 = max(0, d - win_d), min(nd, d + win_d + 1)
        d_in0, d_in1 = max(0, d - guard_d), min(nd, d + guard_d + 1)
        for r in range(2, nr - 2):
            r_out0, r_out1 = max(0, r - win_r), min(nr, r + win_r + 1)
            r_in0, r_in1 = max(0, r - guard_r), min(nr, r + guard_r + 1)
            outer = rect_sum(d_out0, d_out1, r_out0, r_out1)
            inner = rect_sum(d_in0, d_in1, r_in0, r_in1)
            n_train = (d_out1 - d_out0) * (r_out1 - r_out0) - (d_in1 - d_in0) * (r_in1 - r_in0)
            noise_est = max((outer - inner) / float(max(n_train, 1)), 1e-15)
            cut = lin_pow[d, r]
            if cut > alpha * noise_est:
                snr_map[d, r] = 10.0 * np.log10(cut / noise_est)

    detections: List[PCLDetection] = []
    for d in range(nd):
        d0, d1 = max(0, d - 1), min(nd, d + 2)
        for r in range(1, nr - 1):
            val = snr_map[d, r]
            if val > 0 and val >= np.max(snr_map[d0:d1, r - 1 : r + 2]):
                detections.append(
                    PCLDetection(
                        bistatic_range_m=float(range_axis_m[r]),
                        bistatic_doppler_hz=float(doppler_axis_hz[d]),
                        snr_db=float(val),
                        range_bin=r,
                        doppler_bin=d,
                    )
                )
    detections.sort(key=lambda det: det.snr_db, reverse=True)
    return detections


def anisotropic_os_cfar_2d(
    rdm_db: np.ndarray,
    range_axis_m: np.ndarray,
    doppler_axis_hz: np.ndarray,
    guard_d: int = 2,
    guard_r: int = 2,
    train_d: int = 4,
    train_r: int = 4,
    threshold_db: float = 11.8,
    min_doppler_notch_hz: float = 7.0,
) -> List[PCLDetection]:
    nd, nr = rdm_db.shape
    score_map = np.full((nd, nr), -np.inf, dtype=np.float64)
    snr_out = np.full((nd, nr), -np.inf, dtype=np.float64)
    win_d, win_r = guard_d + train_d, guard_r + train_r

    for d in range(nd):
        fd_abs = abs(float(doppler_axis_hz[d]))
        if fd_abs < min_doppler_notch_hz:
            continue
        notch_margin = min(1.0, (fd_abs - min_doppler_notch_hz) / 14.0)
        d_lo, d_hi = max(0, d - win_d), min(nd, d + win_d + 1)
        dg_lo, dg_hi = max(0, d - guard_d), min(nd, d + guard_d + 1)

        for r in range(2, nr - 2):
            cut_db = float(rdm_db[d, r])
            r_lo, r_hi = max(0, r - win_r), min(nr, r + win_r + 1)
            rg_lo, rg_hi = max(0, r - guard_r), min(nr, r + guard_r + 1)
            r_ref = np.concatenate([rdm_db[d, r_lo:rg_lo], rdm_db[d, rg_hi:r_hi]])
            d_ref = np.concatenate([rdm_db[d_lo:dg_lo, r], rdm_db[dg_hi:d_hi, r]])
            if r_ref.size < 2 or d_ref.size < 2:
                continue
            ch0_range_snr = cut_db - float(np.percentile(r_ref, 65))
            ch1_doppler_snr = cut_db - float(np.percentile(d_ref, 65))
            if min(ch0_range_snr, ch1_doppler_snr) < threshold_db - 4.5:
                continue

            patch = rdm_db[max(0, d - 2) : min(nd, d + 3), max(0, r - 2) : min(nr, r + 3)]
            ch2_sharpness = cut_db - float(np.median(patch))
            aniso_min = min(ch0_range_snr, ch1_doppler_snr)
            aniso_mean = 0.5 * (ch0_range_snr + ch1_doppler_snr)
            fused_db = 0.55 * aniso_mean + 0.45 * aniso_min + 0.12 * max(ch2_sharpness - 4.0, 0.0) - 1.5 * (1.0 - notch_margin)
            if fused_db >= threshold_db and ch2_sharpness >= 5.0:
                score_map[d, r] = fused_db
                snr_out[d, r] = aniso_mean

    detections: List[PCLDetection] = []
    for d in range(nd):
        d0, d1 = max(0, d - 1), min(nd, d + 2)
        for r in range(1, nr - 1):
            val = score_map[d, r]
            if val > 0.0 and val >= np.max(score_map[d0:d1, r - 1 : r + 2]):
                detections.append(
                    PCLDetection(
                        bistatic_range_m=float(range_axis_m[r]),
                        bistatic_doppler_hz=float(doppler_axis_hz[d]),
                        snr_db=float(snr_out[d, r]),
                        range_bin=r,
                        doppler_bin=d,
                    )
                )
    detections.sort(key=lambda det: det.snr_db, reverse=True)
    return detections


anisotropic_deep_cfar_2d = anisotropic_os_cfar_2d


def compute_pcl_bistatic_snr_db(
    target_xy: Tuple[float, float],
    rcs_dbsm: float,
    ioo_xy: Tuple[float, float],
    rx_xy: Tuple[float, float],
    ref_snr_db: float = 25.0,
) -> float:
    p = np.asarray(target_xy, dtype=np.float64)
    r_tx = max(float(np.linalg.norm(p - np.asarray(ioo_xy))), 150.0)
    r_rx = max(float(np.linalg.norm(p - np.asarray(rx_xy))), 150.0)
    path_term = (1500.0 * 1500.0) / (r_tx * r_rx)
    # Physical R^-4 bistatic radar equation (P_r ~ RCS / (R_tx^2 * R_rx^2))
    return float(ref_snr_db + float(rcs_dbsm) + 20.0 * np.log10(max(path_term, 0.05)))


def compute_pcl_detection_prob(
    target_xy: Tuple[float, float],
    rcs_dbsm: float,
    ioo_xy: Tuple[float, float],
    rx_xy: Tuple[float, float],
    cfar_threshold_db: float = 12.0,
) -> float:
    snr_post = compute_pcl_bistatic_snr_db(target_xy, rcs_dbsm, ioo_xy, rx_xy)
    p_det = 1.0 / (1.0 + np.exp(-np.clip((snr_post - cfar_threshold_db) / 2.2, -20.0, 20.0)))
    return float(np.clip(p_det, 0.0, 0.995))


def compute_range_doppler_caf_decimated(
    s_ref: np.ndarray,
    s_surv: np.ndarray,
    fs_hz: float,
    max_range_bins: int = 80,
    n_doppler_bins: int = 64,
    cpi_duration_s: float = 0.16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = s_ref.shape[0]
    m_blocks = n_doppler_bins
    block_len = n // m_blocks
    n_fft = 1 << int(np.ceil(np.log2(block_len + max_range_bins)))

    rd_complex = np.zeros((m_blocks, max_range_bins), dtype=np.complex128)
    for m in range(m_blocks):
        a = m * block_len
        b = a + block_len
        R = np.fft.ifft(np.fft.fft(s_surv[a:b], n=n_fft) * np.conj(np.fft.fft(s_ref[a:b], n=n_fft)))
        rd_complex[m, :] = R[:max_range_bins]

    rd_doppler = np.fft.fftshift(np.fft.fft(rd_complex * np.hanning(m_blocks)[:, None], axis=0), axes=0)
    rdm_db = 10.0 * np.log10(np.abs(rd_doppler) ** 2 + 1e-15)
    range_axis_m = np.arange(max_range_bins, dtype=np.float64) * (SPEED_OF_LIGHT_MPS / fs_hz)
    doppler_axis_hz = np.fft.fftshift(np.fft.fftfreq(m_blocks, d=cpi_duration_s / float(m_blocks)))
    return rdm_db, range_axis_m, doppler_axis_hz


def simulate_pcl_frame(
    targets: List[PCLTargetEcho],
    ioo_xy: Tuple[float, float],
    rx_xy: Tuple[float, float],
    carrier_hz: float,
    rng: np.random.Generator,
    fs_hz: float = 8_000_000.0,
    cpi_samples: int = 32768,
    dsi_power_db: float = 45.0,
    clutter_power_db: float = 28.0,
    cfar_threshold_db: float = 12.0,
    use_deep_cfar: bool = True,
) -> PCLFrameResult:
    n_fft = 256
    n_syms = cpi_samples // n_fft
    ref_blocks = []
    for _ in range(n_syms):
        freq = (rng.choice([-1.0, 1.0], size=n_fft) + 1j * rng.choice([-1.0, 1.0], size=n_fft)) / np.sqrt(2.0)
        freq[0] = 0.0
        ref_blocks.append(np.fft.ifft(freq) * np.sqrt(n_fft))
    s_ref = np.concatenate(ref_blocks).astype(np.complex128)
    s_ref /= np.sqrt(np.mean(np.abs(s_ref) ** 2)) + 1e-12

    s_surv = (rng.standard_normal(cpi_samples) + 1j * rng.standard_normal(cpi_samples)) / np.sqrt(2.0)
    s_surv += (10.0 ** (dsi_power_db / 20.0)) * np.exp(1j * rng.uniform(-np.pi, np.pi)) * s_ref

    clutter_base = 10.0 ** (clutter_power_db / 20.0)
    for tap in [1, 2, 3, 5, 7, 10]:
        amp = clutter_base * rng.uniform(0.15, 0.65) / np.sqrt(tap)
        s_surv[tap:] += amp * np.exp(1j * rng.uniform(-np.pi, np.pi)) * s_ref[:-tap]

    n_doppler_bins = 64
    cpi_duration_s = 0.16
    block_len = cpi_samples // n_doppler_bins
    dt_slow = cpi_duration_s / float(n_doppler_bins)
    t_phys = np.repeat(np.arange(n_doppler_bins, dtype=np.float64), block_len) * dt_slow + np.tile(
        np.arange(block_len, dtype=np.float64) / fs_hz, n_doppler_bins
    )

    range_res_m = SPEED_OF_LIGHT_MPS / fs_hz
    max_range_bins = 128

    for tgt in targets:
        r_b, f_d = compute_bistatic_kinematics(tgt.position_m, tgt.velocity_mps, ioo_xy, rx_xy, carrier_hz)
        delay_bins = int(np.round(r_b / range_res_m))
        if delay_bins <= 1 or delay_bins >= max_range_bins - 4:
            continue
        post_caf_snr_db = compute_pcl_bistatic_snr_db(tgt.position_m, tgt.rcs_dbsm, ioo_xy, rx_xy, ref_snr_db=25.0)
        caf_gain_db = 10.0 * np.log10(float(cpi_samples)) - 1.76
        pre_caf_snr_db = post_caf_snr_db - caf_gain_db
        echo_amp = 10.0 ** (pre_caf_snr_db / 20.0)

        delayed = np.zeros(cpi_samples, dtype=np.complex128)
        delayed[delay_bins:] = s_ref[:-delay_bins]
        doppler_mod = np.exp(1j * (2.0 * np.pi * f_d * t_phys + rng.uniform(-np.pi, np.pi)))
        if tgt.rotor_blade_hz > 0.0:
            doppler_mod = doppler_mod * (1.0 + 0.18 * np.cos(2.0 * np.pi * tgt.rotor_blade_hz * t_phys))
        s_surv += echo_amp * delayed * doppler_mod

    rdm_raw, r_axis, d_axis = compute_range_doppler_caf_decimated(
        s_ref, s_surv, fs_hz=fs_hz, max_range_bins=max_range_bins, n_doppler_bins=n_doppler_bins, cpi_duration_s=cpi_duration_s
    )
    s_clean, supp_db = eca_b_clutter_cancel(s_ref, s_surv, num_clutter_taps=14, num_batches=4, reg=1e-3)
    rdm_clean, r_axis, d_axis = compute_range_doppler_caf_decimated(
        s_ref, s_clean, fs_hz=fs_hz, max_range_bins=max_range_bins, n_doppler_bins=n_doppler_bins, cpi_duration_s=cpi_duration_s
    )
    if use_deep_cfar:
        detections = anisotropic_os_cfar_2d(
            rdm_clean, r_axis, d_axis, guard_d=2, guard_r=2, train_d=4, train_r=4, threshold_db=cfar_threshold_db, min_doppler_notch_hz=7.0
        )
    else:
        detections = ca_cfar_2d(
            rdm_clean, r_axis, d_axis, guard_d=2, guard_r=2, train_d=3, train_r=3, threshold_db=cfar_threshold_db, min_doppler_notch_hz=7.0
        )

    return PCLFrameResult(
        rdm_raw_db=rdm_raw,
        rdm_clean_db=rdm_clean,
        range_axis_m=r_axis,
        doppler_axis_hz=d_axis,
        dsi_suppression_db=supp_db,
        detections=detections,
    )
