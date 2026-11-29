from __future__ import annotations

from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from passive_shield.config import (
    CitySimConfig,
    EVAL_SNR_LEVELS_DB,
    IQ_LENGTH,
    OOD_CLASS_NAME,
    SIGNAL_CLASSES,
    SPEC_FREQ_BINS,
    SPEC_TIME_FRAMES,
)
from passive_shield.simulation.city_scenario import CitySimulationReport, SimEntity, run_city_shield_simulation
from passive_shield.simulation.signals import (
    RFDatasetSplit,
    _apply_urban_channel,
    _gen_aircraft_pulse_doppler,
    _gen_civilian_single_carrier,
    _gen_commercial_uav_ofdm,
    _gen_fpv_fhss_control,
    _gen_ood_fmcw_jammer,
    _gen_uav_sar_lfm_radar,
    _gen_urban_clutter_5g_wifi,
    _generate_urban_noise,
    extract_rf_handcrafted_features,
    generate_iq_window,
    iq_to_dual_representation,
)

HARSH_OFFGRID_SNRS_DB: List[float] = list(EVAL_SNR_LEVELS_DB)
OOD_FAMILIES: List[str] = [
    "unknown_fmcw_jammer_lpi",
    "unknown_costas_hopped_radar",
    "unknown_barrage_swept_jammer",
]


def _apply_harsh_unseen_channel(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = sig.shape[0]
    out = sig.astype(np.complex128, copy=True)

    delays = [0, int(rng.integers(2, 6)), int(rng.integers(7, 14)), int(rng.integers(15, 24)), int(rng.integers(25, 36))]
    h = np.zeros(max(delays) + 1, dtype=np.complex128)
    h[delays[0]] = rng.uniform(0.55, 0.85)
    for d, lo, hi in zip(delays[1:], [0.22, 0.14, 0.08, 0.04], [0.45, 0.30, 0.20, 0.12]):
        h[d] = rng.uniform(lo, hi) * np.exp(1j * rng.uniform(-np.pi, np.pi))
    h /= np.sqrt(np.sum(np.abs(h) ** 2)) + 1e-12
    out = np.convolve(out, h, mode="full")[:n]

    cfo_norm = rng.uniform(-0.15, 0.15)
    init_phase = rng.uniform(-np.pi, np.pi)
    phase_rw = np.cumsum(rng.normal(0.0, 0.010, size=n))
    t = np.arange(n, dtype=np.float64)
    out = out * np.exp(1j * (2.0 * np.pi * cfo_norm * t + init_phase + phase_rw))

    gain_imb = rng.uniform(-0.06, 0.06)
    phase_imb = rng.uniform(-0.08, 0.08)
    re = np.real(out) * (1.0 + gain_imb)
    im = np.imag(out) * np.cos(phase_imb) + np.real(out) * np.sin(phase_imb)
    out = re + 1j * im

    clip_lim = 2.4 * (float(np.sqrt(np.mean(np.abs(out) ** 2))) + 1e-12)
    return np.clip(np.real(out), -clip_lim, clip_lim) + 1j * np.clip(np.imag(out), -clip_lim, clip_lim)


def _generate_harsh_urban_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    awgn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    rho = rng.uniform(0.18, 0.38)
    colored = np.empty(n, dtype=np.complex128)
    colored[0] = awgn[0]
    scale = np.sqrt(1.0 - rho**2)
    for k in range(1, n):
        colored[k] = rho * colored[k - 1] + scale * awgn[k]
    imp_mask = rng.random(n) < 0.012
    if np.any(imp_mask):
        amp = rng.uniform(2.5, 4.5, size=int(np.sum(imp_mask)))
        colored[imp_mask] += amp * np.exp(1j * rng.uniform(-np.pi, np.pi, size=amp.shape[0]))
    return colored


def generate_harsh_domain_shift_iq(
    class_name: str,
    snr_db: float,
    rng: np.random.Generator,
    length: int = IQ_LENGTH,
) -> np.ndarray:
    noise = _generate_harsh_urban_noise(length, rng)
    noise = noise / (np.sqrt(np.mean(np.abs(noise) ** 2)) + 1e-12)
    if class_name == "ambient_noise":
        return noise.astype(np.complex64)

    gen_map = {
        "urban_clutter_5g_wifi": _gen_urban_clutter_5g_wifi,
        "commercial_uav_ofdm": _gen_commercial_uav_ofdm,
        "fpv_fhss_control": _gen_fpv_fhss_control,
        "uav_sar_lfm_radar": _gen_uav_sar_lfm_radar,
        "aircraft_pulse_doppler": _gen_aircraft_pulse_doppler,
    }
    if class_name not in gen_map:
        raise ValueError(f"Unknown class for harsh domain shift: {class_name}")

    clean = _apply_harsh_unseen_channel(gen_map[class_name](length, rng), rng)
    clean = clean / (np.sqrt(np.mean(np.abs(clean) ** 2)) + 1e-12)
    combined = clean * np.sqrt(10.0 ** (snr_db / 10.0)) + noise
    return (combined / (np.sqrt(np.mean(np.abs(combined) ** 2)) + 1e-12)).astype(np.complex64)


def _apply_out_of_support_channel(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = sig.shape[0]
    out = sig.astype(np.complex128, copy=True)

    delays = [
        0, int(rng.integers(2, 6)), int(rng.integers(7, 14)), int(rng.integers(15, 24)),
        int(rng.integers(25, 36)), int(rng.integers(36, 46)), int(rng.integers(46, 56)),
    ]
    h = np.zeros(max(delays) + 1, dtype=np.complex128)
    h[0] = rng.uniform(0.35, 0.65)
    for d, lo, hi in zip(delays[1:], [0.25, 0.18, 0.12, 0.08, 0.05, 0.03], [0.48, 0.36, 0.25, 0.18, 0.12, 0.08]):
        h[d] = rng.uniform(lo, hi) * np.exp(1j * rng.uniform(-np.pi, np.pi))
    h /= np.sqrt(np.sum(np.abs(h) ** 2)) + 1e-12
    out = np.convolve(out, h, mode="full")[:n]

    cfo_norm = rng.uniform(-0.20, 0.20)
    init_phase = rng.uniform(-np.pi, np.pi)
    phase_rw = np.cumsum(rng.normal(0.0, 0.015, size=n))
    t = np.arange(n, dtype=np.float64)
    out = out * np.exp(1j * (2.0 * np.pi * cfo_norm * t + init_phase + phase_rw))

    gain_imb = rng.uniform(-0.09, 0.09)
    phase_imb = rng.uniform(-0.12, 0.12)
    re = np.real(out) * (1.0 + gain_imb)
    im = np.imag(out) * np.cos(phase_imb) + np.real(out) * np.sin(phase_imb)
    out = re + 1j * im

    clip_lim = 1.8 * (float(np.sqrt(np.mean(np.abs(out) ** 2))) + 1e-12)
    return np.clip(np.real(out), -clip_lim, clip_lim) + 1j * np.clip(np.imag(out), -clip_lim, clip_lim)


def _generate_out_of_support_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    awgn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    rho = rng.uniform(0.35, 0.50)
    colored = np.empty(n, dtype=np.complex128)
    colored[0] = awgn[0]
    scale = np.sqrt(1.0 - rho**2)
    for k in range(1, n):
        colored[k] = rho * colored[k - 1] + scale * awgn[k]
    imp_mask = rng.random(n) < 0.022
    if np.any(imp_mask):
        amp = rng.uniform(3.0, 5.5, size=int(np.sum(imp_mask)))
        colored[imp_mask] += amp * np.exp(1j * rng.uniform(-np.pi, np.pi, size=amp.shape[0]))
    return colored


def generate_out_of_support_shift_iq(
    class_name: str,
    snr_db: float,
    rng: np.random.Generator,
    length: int = IQ_LENGTH,
) -> np.ndarray:
    noise = _generate_out_of_support_noise(length, rng)
    noise = noise / (np.sqrt(np.mean(np.abs(noise) ** 2)) + 1e-12)
    if class_name == "ambient_noise":
        return noise.astype(np.complex64)
    gen_map = {
        "urban_clutter_5g_wifi": _gen_urban_clutter_5g_wifi,
        "commercial_uav_ofdm": _gen_commercial_uav_ofdm,
        "fpv_fhss_control": _gen_fpv_fhss_control,
        "uav_sar_lfm_radar": _gen_uav_sar_lfm_radar,
        "aircraft_pulse_doppler": _gen_aircraft_pulse_doppler,
    }
    if class_name not in gen_map:
        raise ValueError(f"Unknown class for out-of-support shift: {class_name}")
    clean = _apply_out_of_support_channel(gen_map[class_name](length, rng), rng)
    clean = clean / (np.sqrt(np.mean(np.abs(clean) ** 2)) + 1e-12)
    combined = clean * np.sqrt(10.0 ** (snr_db / 10.0)) + noise
    return (combined / (np.sqrt(np.mean(np.abs(combined) ** 2)) + 1e-12)).astype(np.complex64)


def _sample_channel_state(rng: np.random.Generator, harsh: bool = False) -> Dict[str, Any]:
    if harsh:
        delays = [0, int(rng.integers(2, 6)), int(rng.integers(7, 14)), int(rng.integers(15, 24)), int(rng.integers(25, 36))]
        h = np.zeros(max(delays) + 1, dtype=np.complex128)
        h[delays[0]] = rng.uniform(0.55, 0.85)
        for d, lo, hi in zip(delays[1:], [0.22, 0.14, 0.08, 0.04], [0.45, 0.30, 0.20, 0.12]):
            h[d] = rng.uniform(lo, hi) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        h /= np.sqrt(np.sum(np.abs(h) ** 2)) + 1e-12
        return {
            "h": h,
            "cfo_norm": float(rng.uniform(-0.15, 0.15)),
            "init_phase": float(rng.uniform(-np.pi, np.pi)),
            "rw_sigma": 0.010,
            "gain_imb": float(rng.uniform(-0.06, 0.06)),
            "phase_imb": float(rng.uniform(-0.08, 0.08)),
            "clip_sigma": 2.4,
            "noise_rho": float(rng.uniform(0.18, 0.38)),
            "imp_p": 0.012,
        }
    delays = [0, int(rng.integers(2, 7)), int(rng.integers(8, 18))]
    h = np.zeros(max(delays) + 1, dtype=np.complex128)
    h[delays[0]] = rng.uniform(0.75, 1.0)
    h[delays[1]] = rng.uniform(0.12, 0.35) * np.exp(1j * rng.uniform(-np.pi, np.pi))
    h[delays[2]] = rng.uniform(0.05, 0.20) * np.exp(1j * rng.uniform(-np.pi, np.pi))
    h /= np.sqrt(np.sum(np.abs(h) ** 2)) + 1e-12
    return {
        "h": h,
        "cfo_norm": float(rng.uniform(-0.08, 0.08)),
        "init_phase": float(rng.uniform(-np.pi, np.pi)),
        "rw_sigma": 0.004,
        "gain_imb": float(rng.uniform(-0.03, 0.03)),
        "phase_imb": float(rng.uniform(-0.04, 0.04)),
        "clip_sigma": None,
        "noise_rho": float(rng.uniform(0.05, 0.22)),
        "imp_p": 0.0035,
    }


def _apply_fixed_channel(sig: np.ndarray, ch: Dict[str, Any], rng: np.random.Generator, frame_offset: int = 0) -> np.ndarray:
    n = sig.shape[0]
    out = np.convolve(sig.astype(np.complex128, copy=True), ch["h"], mode="full")[:n]
    t = np.arange(n, dtype=np.float64) + float(frame_offset * n)
    phase_rw = np.cumsum(rng.normal(0.0, ch["rw_sigma"], size=n))
    out = out * np.exp(1j * (2.0 * np.pi * ch["cfo_norm"] * t + ch["init_phase"] + phase_rw))
    re = np.real(out) * (1.0 + ch["gain_imb"])
    im = np.imag(out) * np.cos(ch["phase_imb"]) + np.real(out) * np.sin(ch["phase_imb"])
    out = re + 1j * im
    if ch["clip_sigma"] is not None:
        clip_lim = ch["clip_sigma"] * (float(np.sqrt(np.mean(np.abs(out) ** 2))) + 1e-12)
        out = np.clip(np.real(out), -clip_lim, clip_lim) + 1j * np.clip(np.imag(out), -clip_lim, clip_lim)
    return out


def _generate_noise_with_rho(n: int, rng: np.random.Generator, rho: float, imp_p: float, harsh: bool = False) -> np.ndarray:
    awgn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    colored = np.empty(n, dtype=np.complex128)
    colored[0] = awgn[0]
    scale = np.sqrt(1.0 - rho**2)
    for k in range(1, n):
        colored[k] = rho * colored[k - 1] + scale * awgn[k]
    imp_mask = rng.random(n) < imp_p
    if np.any(imp_mask):
        amp = rng.uniform(2.5, 4.5, size=int(np.sum(imp_mask))) if harsh else rng.uniform(1.8, 3.2, size=int(np.sum(imp_mask)))
        colored[imp_mask] += amp * np.exp(1j * rng.uniform(-np.pi, np.pi, size=amp.shape[0]))
    return colored


def _gen_fmcw_ood_raw(n: int, rng: np.random.Generator) -> np.ndarray:
    sweep_period = int(rng.integers(85, 190))
    bw = rng.uniform(0.32, 0.65)
    f0 = rng.uniform(-0.22, 0.22)
    triangular = bool(rng.random() < 0.65)
    t = np.arange(n, dtype=np.float64)
    phase_cycle = (t % sweep_period) / float(sweep_period)
    if triangular:
        inst_f = f0 + bw * (1.0 - 2.0 * np.abs(phase_cycle - 0.5)) - 0.5 * bw
    else:
        inst_f = f0 + bw * (phase_cycle - 0.5)
    phase = 2.0 * np.pi * np.cumsum(inst_f)
    return np.exp(1j * phase) + rng.uniform(0.20, 0.45) * np.exp(-1j * 0.5 * phase)


def _gen_costas_hopped_raw(n: int, rng: np.random.Generator) -> np.ndarray:
    costas_7 = np.array([1, 3, 2, 6, 4, 5, 0], dtype=np.float64)
    costas_10 = np.array([2, 4, 8, 5, 10, 9, 7, 3, 6, 1], dtype=np.float64) - 1.0
    seq = costas_7 if rng.random() < 0.5 else costas_10
    chip_len = int(rng.integers(14, 24))
    pw = len(seq) * chip_len
    pri = int(rng.integers(pw + 40, pw + 120))
    bw = rng.uniform(0.30, 0.62)
    f0 = rng.uniform(-0.15, 0.15)

    freqs = f0 + ((seq / max(len(seq) - 1, 1.0)) - 0.5) * bw
    base_pulse = np.exp(1j * 2.0 * np.pi * np.cumsum(np.repeat(freqs, chip_len)))

    sig = np.zeros(n, dtype=np.complex128)
    pos = int(rng.integers(0, min(pri, 80)))
    while pos < n:
        end = min(n, pos + pw)
        sig[pos:end] += base_pulse[: end - pos] * np.exp(1j * rng.uniform(-np.pi, np.pi))
        pos += pri
    return sig


def _gen_barrage_swept_raw(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float64)
    raw_mod = rng.normal(0.0, 1.0, size=n) + 1j * rng.normal(0.0, 1.0, size=n)
    kernel = np.ones(5, dtype=np.float64) / 5.0
    smooth_mod = np.convolve(raw_mod.real, kernel, mode="same") + 1j * np.convolve(raw_mod.imag, kernel, mode="same")
    sweep_rate = rng.uniform(0.0004, 0.0012)
    f_start = rng.uniform(-0.35, 0.05)
    return smooth_mod * np.exp(1j * 2.0 * np.pi * (f_start * t + 0.5 * sweep_rate * (t**2)))


def _gen_costas_hopped_radar(n: int, rng: np.random.Generator, channel_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray] = _apply_urban_channel) -> np.ndarray:
    return channel_fn(_gen_costas_hopped_raw(n, rng), rng)


def _gen_barrage_swept_jammer(n: int, rng: np.random.Generator, channel_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray] = _apply_urban_channel) -> np.ndarray:
    return channel_fn(_gen_barrage_swept_raw(n, rng), rng)


def generate_unseen_ood_iq(
    family: str,
    snr_db: float,
    rng: np.random.Generator,
    length: int = IQ_LENGTH,
    channel_mode: str = "standard",
) -> np.ndarray:
    if channel_mode not in ("standard", "harsh"):
        raise ValueError(f"Unsupported channel_mode: {channel_mode}")

    is_harsh = channel_mode == "harsh"
    ch_fn = _apply_harsh_unseen_channel if is_harsh else _apply_urban_channel
    noise = _generate_harsh_urban_noise(length, rng) if is_harsh else _generate_urban_noise(length, rng)
    noise = noise / (np.sqrt(np.mean(np.abs(noise) ** 2)) + 1e-12)

    if family == OOD_CLASS_NAME:
        raw = _gen_fmcw_ood_raw(length, rng)
    elif family == "unknown_costas_hopped_radar":
        raw = _gen_costas_hopped_raw(length, rng)
    elif family == "unknown_barrage_swept_jammer":
        raw = _gen_barrage_swept_raw(length, rng)
    else:
        raise ValueError(f"Unknown OOD family: {family}")

    clean = ch_fn(raw, rng)
    clean = clean / (np.sqrt(np.mean(np.abs(clean) ** 2)) + 1e-12)
    combined = clean * np.sqrt(10.0 ** (snr_db / 10.0)) + noise
    return (combined / (np.sqrt(np.mean(np.abs(combined) ** 2)) + 1e-12)).astype(np.complex64)


def _iter_synthetic_chunks(
    samples_per_class: int,
    chunk_size: int,
    seed: int,
    snr_grid: List[float],
    gen_fn: Callable[[str, float, np.random.Generator], np.ndarray],
    include_features: bool = True,
) -> Iterator[RFDatasetSplit]:
    rng = np.random.default_rng(seed)
    n_classes = len(SIGNAL_CLASSES)
    n_snrs = len(snr_grid)
    per_cell = samples_per_class // n_snrs
    total = n_classes * n_snrs * per_cell

    cell_c = np.repeat(np.arange(n_classes, dtype=np.int64), n_snrs * per_cell)
    cell_s = np.tile(np.repeat(np.asarray(snr_grid, dtype=np.float32), per_cell), n_classes)
    perm = rng.permutation(total)
    cell_c, cell_s = cell_c[perm], cell_s[perm]

    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        m = end - start
        iq_arr = np.empty((m, 2, IQ_LENGTH), dtype=np.float32)
        spec_arr = np.empty((m, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES), dtype=np.float32)
        feat_arr = np.empty((m, 32), dtype=np.float32) if include_features else np.empty((0, 32), dtype=np.float32)
        lbl_arr = cell_c[start:end].copy()
        snr_arr = cell_s[start:end].copy()
        for i in range(m):
            iq_c = gen_fn(SIGNAL_CLASSES[int(lbl_arr[i])], float(snr_arr[i]), rng)
            iq_arr[i], spec_arr[i] = iq_to_dual_representation(iq_c)
            if include_features:
                feat_arr[i] = extract_rf_handcrafted_features(iq_c)
        yield RFDatasetSplit(iq=iq_arr, spec=spec_arr, features=feat_arr, labels=lbl_arr, snrs=snr_arr)


def iter_unseen_standard_chunks(
    samples_per_class: int = 16800,
    chunk_size: int = 4200,
    seed: int = 900_000,
    include_features: bool = True,
) -> Iterator[RFDatasetSplit]:
    return _iter_synthetic_chunks(
        samples_per_class, chunk_size, seed, EVAL_SNR_LEVELS_DB,
        lambda c, s, r: generate_iq_window(c, snr_db=s, rng=r),
        include_features=include_features,
    )


def iter_unseen_harsh_chunks(
    samples_per_class: int = 4200,
    chunk_size: int = 4200,
    seed: int = 950_000,
    include_features: bool = True,
) -> Iterator[RFDatasetSplit]:
    return _iter_synthetic_chunks(
        samples_per_class, chunk_size, seed, HARSH_OFFGRID_SNRS_DB,
        lambda c, s, r: generate_harsh_domain_shift_iq(c, snr_db=s, rng=r),
        include_features=include_features,
    )


def iter_out_of_support_chunks(
    samples_per_class: int = 2800,
    chunk_size: int = 4200,
    seed: int = 960_000,
    include_features: bool = False,
) -> Iterator[RFDatasetSplit]:
    return _iter_synthetic_chunks(
        samples_per_class, chunk_size, seed, EVAL_SNR_LEVELS_DB,
        lambda c, s, r: generate_out_of_support_shift_iq(c, snr_db=s, rng=r),
        include_features=include_features,
    )


def iter_unseen_ood_chunks(
    samples_per_family: int = 7000,
    chunk_size: int = 5000,
    seed: int = 980_000,
    include_features: bool = True,
    channel_mode: str = "standard",
) -> Iterator[Tuple[RFDatasetSplit, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n_fam = len(OOD_FAMILIES)
    snr_grid = HARSH_OFFGRID_SNRS_DB if channel_mode == "harsh" else EVAL_SNR_LEVELS_DB
    n_snrs = len(snr_grid)
    per_cell = samples_per_family // n_snrs
    total = n_fam * n_snrs * per_cell

    fam_arr = np.repeat(np.arange(n_fam, dtype=np.int64), n_snrs * per_cell)
    snr_all = np.tile(np.repeat(np.asarray(snr_grid, dtype=np.float32), per_cell), n_fam)
    perm = rng.permutation(total)
    fam_arr, snr_all = fam_arr[perm], snr_all[perm]

    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        m = end - start
        iq_arr = np.empty((m, 2, IQ_LENGTH), dtype=np.float32)
        spec_arr = np.empty((m, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES), dtype=np.float32)
        feat_arr = np.empty((m, 32), dtype=np.float32) if include_features else np.empty((0, 32), dtype=np.float32)
        lbl_arr = np.full(m, -1, dtype=np.int64)
        snr_arr = snr_all[start:end].copy()
        f_chunk = fam_arr[start:end].copy()
        for i in range(m):
            iq_c = generate_unseen_ood_iq(OOD_FAMILIES[int(f_chunk[i])], snr_db=float(snr_arr[i]), rng=rng, channel_mode=channel_mode)
            iq_arr[i], spec_arr[i] = iq_to_dual_representation(iq_c)
            if include_features:
                feat_arr[i] = extract_rf_handcrafted_features(iq_c)
        yield RFDatasetSplit(iq=iq_arr, spec=spec_arr, features=feat_arr, labels=lbl_arr, snrs=snr_arr), f_chunk


def _build_randomized_trajectories(
    cfg: CitySimConfig,
    mc_rng: np.random.Generator,
    include_ood_jammer: bool = False,
) -> List[SimEntity]:
    T, dt = cfg.num_steps, cfg.dt_s

    def _random_uav(eid: str, emits_rf: bool, rf_class: Optional[str], rcs_base: float, rotor_hz: float, speed_range: Tuple[float, float], turn_amp: float) -> SimEntity:
        x0, y0 = float(mc_rng.uniform(750.0, 3250.0)), float(mc_rng.uniform(750.0, 3250.0))
        tx, ty = float(mc_rng.uniform(1200.0, 2800.0)), float(mc_rng.uniform(1200.0, 2800.0))
        ang = float(mc_rng.uniform(-np.pi, np.pi)) if abs(tx - x0) + abs(ty - y0) < 600.0 else float(np.arctan2(ty - y0, tx - x0))
        spd = float(mc_rng.uniform(*speed_range))
        pos, vel = [], []
        p = np.array([x0, y0], dtype=np.float64)
        for k in range(T):
            cur_ang = ang + turn_amp * np.sin(0.22 * k)
            vx, vy = spd * np.cos(cur_ang), spd * np.sin(cur_ang)
            pos.append((float(p[0]), float(p[1])))
            vel.append((float(vx), float(vy)))
            p = np.clip(p + np.array([vx, vy]) * dt, 550.0, cfg.city_size_m - 550.0)
        return SimEntity(eid, True, emits_rf, rf_class, rcs_base + float(mc_rng.uniform(-1.5, 1.5)), rotor_hz, pos, vel)

    entities = [
        _random_uav("UAV-SAR-01", True, "uav_sar_lfm_radar", 2.5, 0.0, (28.0, 42.0), 0.18),
        _random_uav("STEALTH-UAV-02", False, None, -4.5, 55.0, (22.0, 36.0), 0.14),
        _random_uav("FPV-SCOUT-03", True, "fpv_fhss_control", -6.0, 72.0, (24.0, 38.0), 0.28),
        SimEntity(
            "URBAN-5G-CONFUSER", False, True, "urban_clutter_5g_wifi", -40.0, 0.0,
            [(float(mc_rng.uniform(1400.0, 2600.0)), float(mc_rng.uniform(1400.0, 2600.0)))] * T, [(0.0, 0.0)] * T,
        ),
    ]
    if include_ood_jammer:
        entities.append(_random_uav("OOD-JAMMER-04", True, OOD_CLASS_NAME, -1.5, 0.0, (22.0, 34.0), 0.15))
    return entities


def run_randomized_city_scenario(
    seed: int,
    classifier_fn: Callable[[np.ndarray, np.ndarray], Tuple[int, float, float]],
    ood_threshold: float,
    include_ood_jammer: bool,
    harsh_esm_channel: bool = False,
    verify_waveform_pcl: bool = False,
    use_full_waveform_pcl: bool = False,
) -> Dict:
    cfg = CitySimConfig(num_steps=32, seed=seed)
    mc_rng = np.random.default_rng(seed + 10_000)
    entities = _build_randomized_trajectories(cfg, mc_rng, include_ood_jammer=include_ood_jammer)
    rep: CitySimulationReport = run_city_shield_simulation(
        cfg=cfg,
        classifier_fn=classifier_fn,
        ood_threshold=ood_threshold,
        include_ood_jammer=include_ood_jammer,
        entities_override=entities,
        harsh_esm_channel=harsh_esm_channel,
        verify_waveform_pcl=verify_waveform_pcl,
        use_full_waveform_pcl=use_full_waveform_pcl,
    )
    ood_tracked = any(tr.get("ood_score", 0.0) >= ood_threshold for tr in rep.confirmed_tracks) if include_ood_jammer else False
    out: Dict = {
        "seed": seed,
        "include_ood_jammer": include_ood_jammer,
        "overall_rmse_m": rep.overall_position_rmse_m,
        "stealth_rmse_m": rep.rmse_by_entity_m.get("STEALTH-UAV-02", float("nan")),
        "sar_rmse_m": rep.rmse_by_entity_m.get("UAV-SAR-01", float("nan")),
        "fpv_rmse_m": rep.rmse_by_entity_m.get("FPV-SCOUT-03", float("nan")),
        "mean_continuity": float(np.mean(list(rep.detection_continuity.values()))),
        "avg_tdoa_error_m": rep.avg_tdoa_error_m,
        "avg_dsi_suppression_db": rep.avg_dsi_suppression_db,
        "confirmed_tracks": len(rep.confirmed_tracks),
        "false_alarm_tracks": rep.false_alarm_tracks,
        "ood_tracked": ood_tracked,
    }
    if rep.waveform_cfar_stats is not None:
        out["waveform_cfar_stats"] = rep.waveform_cfar_stats
    return out


def _generate_burst_window_with_state(
    cname: str,
    snr_db: float,
    rng: np.random.Generator,
    ch: Dict[str, Any],
    frame_offset: int,
    is_harsh: bool,
    is_ood: bool,
) -> np.ndarray:
    n = IQ_LENGTH
    noise = _generate_noise_with_rho(n, rng, ch["noise_rho"], ch["imp_p"], harsh=is_harsh)
    noise = noise / (np.sqrt(np.mean(np.abs(noise) ** 2)) + 1e-12)
    if cname == "ambient_noise":
        return noise.astype(np.complex64)

    if is_ood:
        raw_fn_map = {
            OOD_CLASS_NAME: _gen_fmcw_ood_raw,
            "unknown_costas_hopped_radar": _gen_costas_hopped_raw,
            "unknown_barrage_swept_jammer": _gen_barrage_swept_raw,
        }
        raw = raw_fn_map[cname](n, rng)
    else:
        id_fn_map = {
            "urban_clutter_5g_wifi": _gen_urban_clutter_5g_wifi,
            "commercial_uav_ofdm": _gen_commercial_uav_ofdm,
            "fpv_fhss_control": _gen_fpv_fhss_control,
            "uav_sar_lfm_radar": _gen_uav_sar_lfm_radar,
            "aircraft_pulse_doppler": _gen_aircraft_pulse_doppler,
        }
        raw = id_fn_map[cname](n, rng, apply_channel=False)
    clean = _apply_fixed_channel(raw, ch, rng, frame_offset=frame_offset)
    clean = clean / (np.sqrt(np.mean(np.abs(clean) ** 2)) + 1e-12)
    combined = clean * np.sqrt(10.0 ** (snr_db / 10.0)) + noise
    return (combined / (np.sqrt(np.mean(np.abs(combined) ** 2)) + 1e-12)).astype(np.complex64)


def generate_unseen_multiframe_bursts(
    mode: str = "standard",
    bursts_per_cell: int = 120,
    k_frames: int = 8,
    seed: int = 990_000,
    channel_correlation: str = "iid",
    coherence_frames: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if mode == "standard":
        classes, snrs_grid = list(SIGNAL_CLASSES), list(EVAL_SNR_LEVELS_DB)
    elif mode == "harsh":
        classes, snrs_grid = list(SIGNAL_CLASSES), list(HARSH_OFFGRID_SNRS_DB)
    elif mode in ("ood", "ood_harsh"):
        classes = list(OOD_FAMILIES)
        snrs_grid = list(HARSH_OFFGRID_SNRS_DB if mode == "ood_harsh" else EVAL_SNR_LEVELS_DB)
    else:
        raise ValueError(f"Unsupported multiframe mode: {mode}")

    n_bursts = len(classes) * len(snrs_grid) * bursts_per_cell
    iq_arr = np.empty((n_bursts, k_frames, 2, IQ_LENGTH), dtype=np.float32)
    spec_arr = np.empty((n_bursts, k_frames, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES), dtype=np.float32)
    labels = np.empty(n_bursts, dtype=np.int64)
    snrs = np.empty(n_bursts, dtype=np.float32)

    is_harsh = mode in ("harsh", "ood_harsh")
    is_ood = mode in ("ood", "ood_harsh")
    idx = 0
    for c_idx, cname in enumerate(classes):
        for s_db in snrs_grid:
            for _ in range(bursts_per_cell):
                ch = None
                for k in range(k_frames):
                    if channel_correlation == "block_fading":
                        if k % max(1, coherence_frames) == 0:
                            ch = _sample_channel_state(rng, harsh=is_harsh)
                        assert ch is not None
                        iq_c = _generate_burst_window_with_state(cname, float(s_db), rng, ch, k % max(1, coherence_frames), is_harsh, is_ood)
                    elif mode == "standard":
                        iq_c = generate_iq_window(cname, snr_db=float(s_db), rng=rng)
                    elif mode == "harsh":
                        iq_c = generate_harsh_domain_shift_iq(cname, snr_db=float(s_db), rng=rng)
                    else:
                        iq_c = generate_unseen_ood_iq(cname, snr_db=float(s_db), rng=rng, channel_mode="harsh" if is_harsh else "standard")
                    iq_arr[idx, k], spec_arr[idx, k] = iq_to_dual_representation(iq_c)
                labels[idx] = -1 if is_ood else c_idx
                snrs[idx] = float(s_db)
                idx += 1
    return iq_arr, spec_arr, labels, snrs
