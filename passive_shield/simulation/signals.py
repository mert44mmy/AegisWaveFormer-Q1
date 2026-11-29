from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from passive_shield.config import (
    EVAL_SNR_LEVELS_DB,
    IQ_LENGTH,
    OOD_CLASS_NAME,
    SIGNAL_CLASSES,
    SPEC_FREQ_BINS,
    SPEC_TIME_FRAMES,
    STFT_HOP,
    STFT_N_FFT,
    TRAIN_SNR_RANGE_DB,
)

BARKER_7 = np.array([1, 1, 1, -1, -1, 1, -1], dtype=np.float64)
BARKER_13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=np.float64)


def _apply_urban_channel(sig: np.ndarray, rng: np.random.Generator, apply_multipath: bool = True) -> np.ndarray:
    n = sig.shape[0]
    out = sig.astype(np.complex128, copy=True)

    if apply_multipath:
        delays = [0, int(rng.integers(2, 7)), int(rng.integers(8, 18))]
        h = np.zeros(max(delays) + 1, dtype=np.complex128)
        h[delays[0]] = rng.uniform(0.75, 1.0)
        h[delays[1]] = rng.uniform(0.12, 0.35) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        h[delays[2]] = rng.uniform(0.05, 0.20) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        h /= np.sqrt(np.sum(np.abs(h) ** 2))
        out = np.convolve(out, h, mode="full")[:n]

    cfo_norm = rng.uniform(-0.08, 0.08)
    init_phase = rng.uniform(-np.pi, np.pi)
    phase_rw = np.cumsum(rng.normal(0.0, 0.004, size=n))
    t = np.arange(n, dtype=np.float64)
    out = out * np.exp(1j * (2.0 * np.pi * cfo_norm * t + init_phase + phase_rw))

    gain_imb = rng.uniform(-0.03, 0.03)
    phase_imb = rng.uniform(-0.04, 0.04)
    re = np.real(out) * (1.0 + gain_imb)
    im = np.imag(out) * np.cos(phase_imb) + np.real(out) * np.sin(phase_imb)
    return re + 1j * im


def _generate_urban_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    awgn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    rho = rng.uniform(0.05, 0.22)
    colored = np.empty(n, dtype=np.complex128)
    colored[0] = awgn[0]
    scale = np.sqrt(1.0 - rho**2)
    for k in range(1, n):
        colored[k] = rho * colored[k - 1] + scale * awgn[k]
    imp_mask = rng.random(n) < 0.0035
    if np.any(imp_mask):
        amp = rng.uniform(1.8, 3.2, size=int(np.sum(imp_mask)))
        ph = rng.uniform(-np.pi, np.pi, size=amp.shape[0])
        colored[imp_mask] += amp * np.exp(1j * ph)
    return colored


def _gen_civilian_single_carrier(n: int, rng: np.random.Generator) -> np.ndarray:
    # Non-hopping linear single-carrier telecom clutter (BPSK/QPSK/16QAM/64QAM, disjoint from GFSK FHSS)
    mode = int(rng.integers(0, 4))
    sps = int(rng.choice([4, 6, 8, 12]))
    n_syms = int(np.ceil(n / sps)) + 8
    if mode == 0:
        syms = rng.choice([-1.0, 1.0], size=n_syms).astype(np.complex128)
    elif mode == 1:
        syms = (rng.choice([-1.0, 1.0], size=n_syms) + 1j * rng.choice([-1.0, 1.0], size=n_syms)) / np.sqrt(2.0)
    elif mode == 2:
        lv = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(10.0)
        syms = rng.choice(lv, size=n_syms) + 1j * rng.choice(lv, size=n_syms)
    else:
        lv = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0]) / np.sqrt(42.0)
        syms = rng.choice(lv, size=n_syms) + 1j * rng.choice(lv, size=n_syms)

    up = np.zeros(n_syms * sps, dtype=np.complex128)
    up[::sps] = syms
    span = 4 * sps
    t_r = np.arange(-span, span + 1, dtype=np.float64) / float(sps)
    beta = rng.uniform(0.22, 0.45)
    sinc = np.sinc(t_r)
    denom = 1.0 - (2.0 * beta * t_r) ** 2
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    rc = sinc * np.cos(np.pi * beta * t_r) / denom
    rc /= np.sqrt(np.sum(rc**2)) + 1e-12
    shaped = np.convolve(up, rc, mode="same")
    offset = int(rng.integers(0, max(1, len(shaped) - n)))
    sig = shaped[offset : offset + n]
    f_c = rng.uniform(-0.22, 0.22)
    sig = sig * np.exp(1j * 2.0 * np.pi * f_c * np.arange(n, dtype=np.float64))
    return _apply_urban_channel(sig, rng)


def _gen_urban_clutter_5g_wifi(n: int, rng: np.random.Generator, apply_channel: bool = True) -> np.ndarray:
    n_fft = 64
    cp_len = 16
    sym_len = n_fft + cp_len
    n_syms = int(np.ceil(n / sym_len)) + 1
    out = np.zeros(n_syms * sym_len, dtype=np.complex128)

    active_half = int(rng.integers(20, 29))
    use_16qam = bool(rng.random() < 0.5)
    qam16_levels = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(10.0)

    for s in range(n_syms):
        freq = np.zeros(n_fft, dtype=np.complex128)
        idx = np.concatenate([np.arange(1, active_half + 1), np.arange(n_fft - active_half, n_fft)])
        if use_16qam:
            syms = rng.choice(qam16_levels, size=len(idx)) + 1j * rng.choice(qam16_levels, size=len(idx))
        else:
            syms = (rng.choice([-1.0, 1.0], size=len(idx)) + 1j * rng.choice([-1.0, 1.0], size=len(idx))) / np.sqrt(2.0)
        freq[idx] = syms
        td = np.fft.ifft(freq) * np.sqrt(n_fft)
        out[s * sym_len : (s + 1) * sym_len] = np.concatenate([td[-cp_len:], td])

    offset = int(rng.integers(0, sym_len))
    sig = out[offset : offset + n]

    if rng.random() < 0.35:
        f_tone = rng.uniform(-0.42, 0.42)
        t = np.arange(n, dtype=np.float64)
        sig = sig + rng.uniform(0.15, 0.35) * np.exp(1j * 2.0 * np.pi * f_tone * t)

    return _apply_urban_channel(sig, rng) if apply_channel else sig


def _gen_commercial_uav_ofdm(n: int, rng: np.random.Generator, apply_channel: bool = True) -> np.ndarray:
    n_fft = 32
    cp_len = 8
    sym_len = n_fft + cp_len
    n_syms = int(np.ceil(n / sym_len)) + 2
    out = np.zeros(n_syms * sym_len, dtype=np.complex128)

    active_half = int(rng.integers(4, 9))
    subband_shift = rng.uniform(-0.26, 0.26)
    zc_root = int(rng.choice([3, 5, 7, 11]))

    for s in range(n_syms):
        freq = np.zeros(n_fft, dtype=np.complex128)
        idx = np.concatenate([np.arange(1, active_half + 1), np.arange(n_fft - active_half, n_fft)])
        if s % 6 == 0:
            k = np.arange(len(idx), dtype=np.float64)
            syms = np.exp(-1j * np.pi * zc_root * k * (k + 1) / (len(idx) + 1))
        else:
            syms = (rng.choice([-1.0, 1.0], size=len(idx)) + 1j * rng.choice([-1.0, 1.0], size=len(idx))) / np.sqrt(2.0)
        freq[idx] = syms
        td = np.fft.ifft(freq) * np.sqrt(n_fft)
        out[s * sym_len : (s + 1) * sym_len] = np.concatenate([td[-cp_len:], td])

    sig = out[:n]
    burst_len = int(rng.integers(int(0.38 * n), int(0.72 * n)))
    start = int(rng.integers(0, max(1, n - burst_len)))
    env = np.zeros(n, dtype=np.float64)
    ramp = min(16, burst_len // 6)
    win = np.ones(burst_len, dtype=np.float64)
    if ramp > 1:
        r = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
        win[:ramp] = r
        win[-ramp:] = r[::-1]
    env[start : start + burst_len] = win

    t = np.arange(n, dtype=np.float64)
    rotor_fm = rng.uniform(0.002, 0.009) * np.sin(2.0 * np.pi * rng.uniform(0.004, 0.015) * t)
    sig = sig * env * np.exp(1j * (2.0 * np.pi * subband_shift * t + rotor_fm))
    return _apply_urban_channel(sig, rng) if apply_channel else sig


def _gen_fpv_fhss_control(n: int, rng: np.random.Generator, apply_channel: bool = True) -> np.ndarray:
    num_hops = int(rng.integers(3, 8))
    hop_boundaries = np.linspace(0, n, num_hops + 1, dtype=int)
    min_seg = min(40, max(12, n // (num_hops + 2)))
    jitter = min(25, max(2, min_seg // 2))
    for i in range(1, num_hops):
        low = hop_boundaries[i - 1] + min_seg
        high = max(low, n - (num_hops - i) * min_seg)
        hop_boundaries[i] = int(np.clip(hop_boundaries[i] + rng.integers(-jitter, jitter + 1), low, high))

    sig = np.zeros(n, dtype=np.complex128)
    prev_freq = None
    sps = int(rng.choice([8, 12, 16]))
    bt_mod = rng.uniform(0.03, 0.07)

    for h_idx in range(num_hops):
        a, b = int(hop_boundaries[h_idx]), int(hop_boundaries[h_idx + 1])
        seg_len = b - a
        if seg_len <= 10:
            continue
        for _ in range(10):
            f_hop = rng.uniform(-0.40, 0.40)
            if prev_freq is None or abs(f_hop - prev_freq) > 0.10:
                break
        prev_freq = f_hop

        n_bits = int(np.ceil(seg_len / sps)) + 2
        bits = rng.choice([-1.0, 1.0], size=n_bits)
        inst_f = np.repeat(bits, sps)[:seg_len]
        k_t = np.linspace(-2.0, 2.0, 7)
        gauss = np.exp(-0.5 * k_t**2)
        gauss /= np.sum(gauss)
        inst_f = np.convolve(inst_f, gauss, mode="same")
        phase = 2.0 * np.pi * np.cumsum(f_hop + bt_mod * inst_f) + rng.uniform(-np.pi, np.pi)

        env = np.ones(seg_len, dtype=np.float64)
        guard = min(8, seg_len // 5)
        if guard > 1:
            r = 0.5 * (1.0 - np.cos(np.pi * np.arange(guard) / guard))
            env[:guard] = r
            env[-guard:] = r[::-1]
        sig[a:b] = env * np.exp(1j * phase)

    return _apply_urban_channel(sig, rng) if apply_channel else sig


def _gen_uav_sar_lfm_radar(n: int, rng: np.random.Generator, apply_channel: bool = True) -> np.ndarray:
    pri = int(rng.integers(110, 240))
    pw = int(rng.integers(32, min(96, pri - 25)))
    bw = rng.uniform(0.20, 0.52)
    direction = float(rng.choice([-1.0, 1.0]))
    f_center = rng.uniform(-0.18, 0.18)
    start_offset = int(rng.integers(0, pri))

    sig = np.zeros(n, dtype=np.complex128)
    t_p = np.arange(pw, dtype=np.float64) - (pw - 1) / 2.0
    chirp_rate = direction * bw / pw
    pulse_win = sp_signal.windows.tukey(pw, alpha=0.25)
    base_pulse = pulse_win * np.exp(1j * 2.0 * np.pi * (f_center * t_p + 0.5 * chirp_rate * (t_p**2)))

    pulse_doppler_step = rng.uniform(-0.35, 0.35)
    pos = start_offset
    p_idx = 0
    while pos < n:
        end = min(n, pos + pw)
        seg = end - pos
        sig[pos:end] += base_pulse[:seg] * np.exp(1j * p_idx * pulse_doppler_step)
        pos += pri
        p_idx += 1

    if p_idx < 2:
        pos = 10
        sig[pos : pos + pw] += base_pulse
        if pos + pri + pw <= n:
            sig[pos + pri : pos + pri + pw] += base_pulse * np.exp(1j * pulse_doppler_step)

    return _apply_urban_channel(sig, rng) if apply_channel else sig


def _gen_aircraft_pulse_doppler(n: int, rng: np.random.Generator, apply_channel: bool = True) -> np.ndarray:
    barker = BARKER_13 if rng.random() < 0.55 else BARKER_7
    chip_len = int(rng.choice([2, 3, 4]))
    pw = len(barker) * chip_len
    pri = int(rng.integers(max(pw + 22, 58), max(pw + 75, 130)))
    f_carrier = rng.uniform(-0.30, 0.30)
    doppler_shift = rng.uniform(-0.015, 0.015)
    start_offset = int(rng.integers(0, pri))

    chips = np.repeat(barker, chip_len)
    pulse_env = sp_signal.windows.tukey(pw, alpha=0.15)
    t_local = np.arange(pw, dtype=np.float64)
    base_pulse = pulse_env * chips * np.exp(1j * 2.0 * np.pi * f_carrier * t_local)

    sig = np.zeros(n, dtype=np.complex128)
    pos = start_offset
    while pos < n:
        end = min(n, pos + pw)
        seg = end - pos
        coh_phase = np.exp(1j * 2.0 * np.pi * (f_carrier + doppler_shift) * pos)
        sig[pos:end] += base_pulse[:seg] * coh_phase
        pos += pri

    return _apply_urban_channel(sig, rng) if apply_channel else sig


def _gen_ood_fmcw_jammer(n: int, rng: np.random.Generator) -> np.ndarray:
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
    sig = np.exp(1j * phase) + rng.uniform(0.20, 0.45) * np.exp(-1j * 0.5 * phase)
    return _apply_urban_channel(sig, rng)


def generate_iq_window(
    class_name: str,
    snr_db: float,
    rng: np.random.Generator,
    length: int = IQ_LENGTH,
    civilian_single_carrier_prob: float = 0.0,
) -> np.ndarray:
    noise = _generate_urban_noise(length, rng)
    noise = noise / (np.sqrt(np.mean(np.abs(noise) ** 2)) + 1e-12)

    if class_name == "ambient_noise":
        return noise.astype(np.complex64)

    generators = {
        "urban_clutter_5g_wifi": _gen_urban_clutter_5g_wifi,
        "commercial_uav_ofdm": _gen_commercial_uav_ofdm,
        "fpv_fhss_control": _gen_fpv_fhss_control,
        "uav_sar_lfm_radar": _gen_uav_sar_lfm_radar,
        "aircraft_pulse_doppler": _gen_aircraft_pulse_doppler,
        OOD_CLASS_NAME: _gen_ood_fmcw_jammer,
    }
    if class_name not in generators:
        raise ValueError(f"Unknown signal class: {class_name}")

    if class_name == "urban_clutter_5g_wifi" and civilian_single_carrier_prob > 0.0 and rng.random() < civilian_single_carrier_prob:
        clean = _gen_civilian_single_carrier(length, rng)
    else:
        clean = generators[class_name](length, rng)

    sig_power = float(np.mean(np.abs(clean) ** 2)) + 1e-12
    clean = clean / np.sqrt(sig_power)

    combined = clean * np.sqrt(10.0 ** (snr_db / 10.0)) + noise
    rms = np.sqrt(np.mean(np.abs(combined) ** 2)) + 1e-12
    return (combined / rms).astype(np.complex64)


def iq_to_dual_representation(iq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    iq_c = np.asarray(iq, dtype=np.complex64)
    iq_2ch = np.stack([iq_c.real, iq_c.imag], axis=0).astype(np.float32)

    _, _, zxx = sp_signal.stft(
        iq_c,
        fs=1.0,
        window="hann",
        nperseg=STFT_N_FFT,
        noverlap=STFT_N_FFT - STFT_HOP,
        nfft=STFT_N_FFT,
        return_onesided=False,
        boundary="zeros",
        padded=True,
    )
    zxx = np.fft.fftshift(zxx, axes=0)
    if zxx.shape[1] >= SPEC_TIME_FRAMES:
        zxx = zxx[:, :SPEC_TIME_FRAMES]
    else:
        zxx = np.pad(zxx, ((0, 0), (0, SPEC_TIME_FRAMES - zxx.shape[1])), mode="edge")

    mag = np.abs(zxx)
    log_pow = np.log1p(mag**2 * 25.0)
    log_pow = (log_pow - np.mean(log_pow)) / (np.std(log_pow) + 1e-6)

    phase_diff = np.zeros_like(mag, dtype=np.float32)
    cross = zxx[:, 1:] * np.conj(zxx[:, :-1])
    weight = mag[:, 1:] / (np.max(mag) + 1e-6)
    phase_diff[:, 1:] = np.sin(np.angle(cross)) * weight
    phase_diff = (phase_diff - np.mean(phase_diff)) / (np.std(phase_diff) + 1e-6)

    return iq_2ch, np.stack([log_pow, phase_diff], axis=0).astype(np.float32)


def extract_rf_handcrafted_features(iq: np.ndarray) -> np.ndarray:
    x = np.asarray(iq, dtype=np.complex128)
    n = x.shape[0]
    amp = np.abs(x)
    pow_t = amp**2
    mean_p = float(np.mean(pow_t)) + 1e-12

    amp_mean = float(np.mean(amp))
    amp_std = float(np.std(amp))
    papr = float(np.max(pow_t) / mean_p)
    p95_p50 = float(np.percentile(pow_t, 95) / (np.percentile(pow_t, 50) + 1e-9))
    kurt_amp = float(np.mean(((amp - amp_mean) / (amp_std + 1e-9)) ** 4))
    duty_proxy = float(np.mean(pow_t > 1.5 * mean_p))
    m20 = np.mean(x**2)
    m21 = np.mean(np.abs(x) ** 2)
    m40 = np.mean(x**4)
    m42 = np.mean(np.abs(x) ** 4)
    c40 = float(np.abs(m40 - 3.0 * (m20**2)) / (m21**2 + 1e-12))
    c42 = float(np.abs(m42 - np.abs(m20) ** 2 - 2.0 * (m21**2)) / (m21**2 + 1e-12))

    dphi = np.angle(x[1:] * np.conj(x[:-1]))
    dphi_mean = float(np.mean(dphi))
    dphi_std = float(np.std(dphi))
    ddphi = np.diff(dphi)
    ddphi_abs_mean = float(np.mean(np.abs(ddphi)))
    ddphi_std = float(np.std(ddphi))
    w = pow_t[1:] / (np.sum(pow_t[1:]) + 1e-12)
    w_dphi_mean = float(np.sum(w * dphi))
    w_dphi_std = float(np.sqrt(np.sum(w * (dphi - w_dphi_mean) ** 2)))

    fft_x = np.fft.fftshift(np.fft.fft(x * np.hanning(n)))
    psd = (np.abs(fft_x) ** 2) + 1e-12
    psd_norm = psd / np.sum(psd)
    spec_entropy = float(-np.sum(psd_norm * np.log(psd_norm + 1e-12)) / np.log(n))
    spec_flatness = float(np.exp(np.mean(np.log(psd))) / np.mean(psd))
    spec_peak_ratio = float(np.max(psd) / np.mean(psd))
    occ_bw = float(np.mean(psd > 2.5 * np.mean(psd)))
    subband_e = [float(np.sum(sb)) for sb in np.array_split(psd_norm, 8)]

    ac = np.fft.ifft(np.abs(np.fft.fft(x, n=2 * n)) ** 2).real[:256]
    ac = ac / (ac[0] + 1e-12)
    ac_short = float(np.max(np.abs(ac[1:16])))
    ac_ofdm = float(np.max(np.abs(ac[28:70])))
    ac_pri = float(np.max(np.abs(ac[70:240])))

    env_centered = pow_t - mean_p
    env_ac = np.fft.ifft(np.abs(np.fft.fft(env_centered, n=2 * n)) ** 2).real[:256]
    env_ac = env_ac / (env_ac[0] + 1e-12)
    env_pri_peak = float(np.max(env_ac[40:240]))
    env_pri_lag = float(np.argmax(env_ac[40:240]) + 40) / 240.0
    _, spec_2ch = iq_to_dual_representation(x.astype(np.complex64))
    tf_max = float(np.max(spec_2ch[0]))

    feats = np.array(
        [
            amp_mean, amp_std, papr, p95_p50, kurt_amp, duty_proxy, c40, c42,
            dphi_mean, dphi_std, ddphi_abs_mean, ddphi_std, w_dphi_mean, w_dphi_std,
            spec_entropy, spec_flatness, spec_peak_ratio, occ_bw, *subband_e,
            ac_short, ac_ofdm, ac_pri, env_pri_peak, env_pri_lag, tf_max,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0)


@dataclass
class RFDatasetSplit:
    iq: np.ndarray
    spec: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    snrs: np.ndarray


def build_split(
    samples_per_class: int,
    seed: int,
    snr_grid: Optional[list] = None,
    snr_range: Tuple[float, float] = TRAIN_SNR_RANGE_DB,
    include_features: bool = True,
    civilian_single_carrier_prob: float = 0.0,
) -> RFDatasetSplit:
    rng = np.random.default_rng(seed)
    n_classes = len(SIGNAL_CLASSES)
    total = n_classes * samples_per_class

    iq_arr = np.empty((total, 2, IQ_LENGTH), dtype=np.float32)
    spec_arr = np.empty((total, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES), dtype=np.float32)
    feat_arr = np.empty((total, 32), dtype=np.float32) if include_features else np.empty((0, 32), dtype=np.float32)
    labels = np.empty(total, dtype=np.int64)
    snrs = np.empty(total, dtype=np.float32)

    idx = 0
    for c_idx, c_name in enumerate(SIGNAL_CLASSES):
        for s_i in range(samples_per_class):
            snr_db = float(snr_grid[s_i % len(snr_grid)]) if snr_grid is not None else float(rng.uniform(snr_range[0], snr_range[1]))
            iq_c = generate_iq_window(
                c_name,
                snr_db=snr_db,
                rng=rng,
                civilian_single_carrier_prob=civilian_single_carrier_prob,
            )
            iq_2, sp_2 = iq_to_dual_representation(iq_c)
            iq_arr[idx] = iq_2
            spec_arr[idx] = sp_2
            if include_features:
                feat_arr[idx] = extract_rf_handcrafted_features(iq_c)
            labels[idx] = c_idx
            snrs[idx] = snr_db
            idx += 1

    perm = rng.permutation(total)
    return RFDatasetSplit(
        iq=iq_arr[perm],
        spec=spec_arr[perm],
        features=feat_arr[perm] if include_features else feat_arr,
        labels=labels[perm],
        snrs=snrs[perm],
    )


def build_ood_split(
    num_samples: int,
    seed: int,
    snr_grid: Optional[list] = None,
    include_features: bool = True,
) -> RFDatasetSplit:
    rng = np.random.default_rng(seed)
    grid = snr_grid if snr_grid is not None else EVAL_SNR_LEVELS_DB
    iq_arr = np.empty((num_samples, 2, IQ_LENGTH), dtype=np.float32)
    spec_arr = np.empty((num_samples, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES), dtype=np.float32)
    feat_arr = np.empty((num_samples, 32), dtype=np.float32) if include_features else np.empty((0, 32), dtype=np.float32)
    labels = np.full(num_samples, -1, dtype=np.int64)
    snrs = np.empty(num_samples, dtype=np.float32)

    for i in range(num_samples):
        snr_db = float(grid[i % len(grid)])
        iq_c = generate_iq_window(OOD_CLASS_NAME, snr_db=snr_db, rng=rng)
        iq_2, sp_2 = iq_to_dual_representation(iq_c)
        iq_arr[i] = iq_2
        spec_arr[i] = sp_2
        if include_features:
            feat_arr[i] = extract_rf_handcrafted_features(iq_c)
        snrs[i] = snr_db

    return RFDatasetSplit(iq=iq_arr, spec=spec_arr, features=feat_arr, labels=labels, snrs=snrs)
