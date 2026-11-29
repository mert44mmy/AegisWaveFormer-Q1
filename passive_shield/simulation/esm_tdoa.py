from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

SPEED_OF_LIGHT_MPS: float = 299_792_458.0


@dataclass
class TDOAResult:
    estimated_xy_m: Tuple[float, float]
    gdop: float
    residual_m: float
    converged: bool
    range_diffs_m: np.ndarray
    nlos_mitigated: bool = False


def _fractional_delay(sig: np.ndarray, delay_samples: float) -> np.ndarray:
    n = sig.shape[0]
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    padded = np.zeros(n_fft, dtype=np.complex128)
    padded[:n] = sig
    freqs = np.fft.fftfreq(n_fft)
    shifted = np.fft.ifft(np.fft.fft(padded) * np.exp(-1j * 2.0 * np.pi * freqs * delay_samples))
    return shifted[:n]


def _bandlimited_upsample(sig: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return np.asarray(sig, dtype=np.complex128)
    n = sig.shape[0]
    X = np.fft.fft(sig)
    out = np.zeros(n * factor, dtype=np.complex128)
    half = n // 2
    out[:half] = X[:half]
    out[-half:] = X[-half:]
    if n % 2 == 0:
        out[half] = 0.5 * X[half]
        out[-half] = 0.5 * X[half]
    return np.fft.ifft(out) * float(factor)


def gcc_phat_delay_samples(x_ref: np.ndarray, x_i: np.ndarray, max_lag: int = 256) -> float:
    n = x_ref.shape[0]
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    X1 = np.fft.fft(x_i, n=n_fft)
    X0 = np.fft.fft(x_ref, n=n_fft)
    R = X1 * np.conj(X0)
    denom = np.abs(R) + 1e-6 * np.max(np.abs(R) + 1e-12)
    cc = np.abs(np.fft.ifft(R / denom))

    max_lag = min(max_lag, n_fft // 2 - 2)
    cc_win = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.float64)

    peak_idx = int(np.argmax(cc_win))
    frac = 0.0
    if 0 < peak_idx < len(cc_win) - 1:
        y_m, y_0, y_p = cc_win[peak_idx - 1], cc_win[peak_idx], cc_win[peak_idx + 1]
        denom_p = y_m - 2.0 * y_0 + y_p
        if abs(denom_p) > 1e-12:
            frac = float(np.clip(0.5 * (y_m - y_p) / denom_p, -0.5, 0.5))
    return float(lags[peak_idx] + frac)


def _solve_tdoa_lm_core(
    rx: np.ndarray,
    dr: np.ndarray,
    initial_guess: Optional[np.ndarray],
    max_iter: int,
    tol: float,
    huber_delta_m: float,
) -> TDOAResult:
    p = np.mean(rx, axis=0).astype(np.float64) if initial_guess is None else np.asarray(initial_guess, dtype=np.float64).copy()
    r0 = rx[0]
    lam = 1e-2
    converged = False
    prev_cost = float("inf")
    m_eq = rx.shape[0] - 1

    def _eval_res(pt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        d0 = max(float(np.linalg.norm(pt - r0)), 1e-6)
        u0 = (pt - r0) / d0
        res_v = np.empty(m_eq, dtype=np.float64)
        jac = np.empty((m_eq, 2), dtype=np.float64)
        for i in range(1, rx.shape[0]):
            di = max(float(np.linalg.norm(pt - rx[i])), 1e-6)
            res_v[i - 1] = (di - d0) - dr[i - 1]
            jac[i - 1] = (pt - rx[i]) / di - u0
        return res_v, jac

    def _huber_cost(res_v: np.ndarray) -> float:
        a = np.abs(res_v)
        return float(np.sum(np.where(a <= huber_delta_m, 0.5 * res_v**2, huber_delta_m * (a - 0.5 * huber_delta_m))))

    for _ in range(max_iter):
        res, J = _eval_res(p)
        abs_r = np.abs(res)
        w = np.where(abs_r <= huber_delta_m, 1.0, huber_delta_m / np.maximum(abs_r, 1e-9))
        cost = _huber_cost(res)
        Jw = J * w[:, None]
        try:
            step = np.linalg.solve(Jw.T @ J + lam * np.eye(2), -(Jw.T @ res))
        except np.linalg.LinAlgError:
            break

        p_new = p + step
        res_n, _ = _eval_res(p_new)
        cost_n = _huber_cost(res_n)
        if cost_n < cost:
            p = p_new
            lam = max(lam * 0.5, 1e-6)
            if abs(prev_cost - cost_n) < tol or float(np.linalg.norm(step)) < 0.05:
                converged = True
                prev_cost = cost_n
                break
            prev_cost = cost_n
        else:
            lam = min(lam * 5.0, 1e6)

    res, J = _eval_res(p)
    try:
        # Correlated TDOA measurement covariance Q = I + 1*1^T -> Q^{-1} = I - (1/M)*1*1^T
        q_inv = np.eye(m_eq, dtype=np.float64) - np.ones((m_eq, m_eq), dtype=np.float64) / float(m_eq + 1)
        cov = np.linalg.inv(J.T @ q_inv @ J + 1e-8 * np.eye(2))
        gdop = float(np.sqrt(max(np.trace(cov), 0.0)))
    except np.linalg.LinAlgError:
        gdop = 99.0

    rms_res = float(np.sqrt(np.mean(res**2)))
    return TDOAResult(
        estimated_xy_m=(float(p[0]), float(p[1])),
        gdop=gdop,
        residual_m=rms_res,
        converged=converged,
        range_diffs_m=dr,
        nlos_mitigated=bool(np.any(np.abs(res) > huber_delta_m)),
    )


def solve_tdoa_position(
    rx_positions_m: np.ndarray,
    range_diffs_m: np.ndarray,
    initial_guess: Optional[np.ndarray] = None,
    max_iter: int = 40,
    tol: float = 1e-3,
    huber_delta_m: float = 35.0,
    solver_mode: str = "huber_loo",
) -> TDOAResult:
    rx = np.asarray(rx_positions_m, dtype=np.float64)
    dr = np.asarray(range_diffs_m, dtype=np.float64)
    if rx.shape[0] < 3 or dr.shape[0] != rx.shape[0] - 1:
        raise ValueError("Need at least 3 receivers and (M-1) range differences.")

    eff_delta = 1e9 if solver_mode == "lm" else huber_delta_m
    base = _solve_tdoa_lm_core(rx, dr, initial_guess, max_iter, tol, eff_delta)
    if solver_mode == "huber_loo" and rx.shape[0] >= 5 and (base.residual_m > 22.0 or base.nlos_mitigated):
        best_cand: Optional[TDOAResult] = None
        for drop_i in range(rx.shape[0]):
            if drop_i == 0:
                keep_rx = rx[1:]
                keep_dr = dr[1:] - dr[0]
            else:
                keep_rx = np.delete(rx, drop_i, axis=0)
                keep_dr = np.delete(dr, drop_i - 1, axis=0)
            cand = _solve_tdoa_lm_core(keep_rx, keep_dr, np.asarray(base.estimated_xy_m), max_iter, tol, huber_delta_m)
            if cand.converged and cand.gdop <= 2.5 * max(base.gdop, 0.5) and (best_cand is None or cand.residual_m < best_cand.residual_m):
                best_cand = cand
        if best_cand is not None and best_cand.residual_m < 0.35 * base.residual_m:
            return TDOAResult(
                estimated_xy_m=best_cand.estimated_xy_m,
                gdop=best_cand.gdop,
                residual_m=best_cand.residual_m,
                converged=True,
                range_diffs_m=dr,
                nlos_mitigated=True,
            )
    return base


def simulate_tdoa_measurement(
    emitter_xy_m: Tuple[float, float],
    rx_positions_m: List[Tuple[float, float]],
    base_signal: np.ndarray,
    fs_hz: float,
    snr_db: float,
    rng: np.random.Generator,
    timing_jitter_ns: float = 12.0,
    nlos_prob: float = 0.0,
    nlos_excess_m: Tuple[float, float] = (35.0, 160.0),
    base_fs_hz: float = 2_048_000.0,
    nlos_count: Optional[int] = None,
    solver_mode: str = "huber_loo",
) -> TDOAResult:
    rx = np.asarray(rx_positions_m, dtype=np.float64)
    pos = np.asarray(emitter_xy_m, dtype=np.float64)
    dists = np.linalg.norm(rx - pos[None, :], axis=1)

    raw_base = np.asarray(base_signal, dtype=np.complex128)
    raw_base = raw_base / (np.sqrt(np.mean(np.abs(raw_base) ** 2)) + 1e-12)
    up_factor = max(1, int(round(fs_hz / max(base_fs_hz, 1.0))))
    clean = _bandlimited_upsample(raw_base, up_factor)
    clean = clean / (np.sqrt(np.mean(np.abs(clean) ** 2)) + 1e-12)
    n = clean.shape[0]
    snr_lin = 10.0 ** (snr_db / 10.0)

    if nlos_count is not None:
        k_nlos = int(np.clip(nlos_count, 0, rx.shape[0] - 1))
    else:
        k_nlos = 1 if (nlos_prob > 0.0 and rng.random() < nlos_prob) else 0
    nlos_stations = set(rng.choice(rx.shape[0], size=k_nlos, replace=False).tolist()) if k_nlos > 0 else set()
    nlos_biases = {s: float(rng.uniform(*nlos_excess_m)) for s in nlos_stations}

    jitters = rng.normal(0.0, timing_jitter_ns * 1e-9, size=rx.shape[0])
    captures = []
    for i in range(rx.shape[0]):
        rel_dist = (dists[i] + nlos_biases.get(i, 0.0)) - (dists[0] + nlos_biases.get(0, 0.0))
        delay_s = rel_dist / SPEED_OF_LIGHT_MPS + (jitters[i] - jitters[0])
        delayed = _fractional_delay(clean, delay_s * fs_hz)
        if i in nlos_stations:
            sec_delay = float(rng.uniform(1.5, 5.0)) * float(up_factor)
            delayed = 0.78 * delayed + 0.45 * np.exp(1j * rng.uniform(-np.pi, np.pi)) * _fractional_delay(delayed, sec_delay)
        if i > 0:
            delayed = delayed * np.exp(1j * rng.uniform(-np.pi, np.pi))
        atten = float(np.clip(dists[0] / max(dists[i], 50.0), 0.35, 2.5))
        noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
        captures.append(delayed * np.sqrt(snr_lin) * atten + noise)

    est_dr = np.empty(rx.shape[0] - 1, dtype=np.float64)
    max_possible_lag = int(np.ceil((np.max(np.linalg.norm(rx - rx[0], axis=1)) + nlos_excess_m[1]) / SPEED_OF_LIGHT_MPS * fs_hz)) + 16
    for i in range(1, rx.shape[0]):
        lag_samp = gcc_phat_delay_samples(captures[0], captures[i], max_lag=max_possible_lag)
        est_dr[i - 1] = (lag_samp / fs_hz) * SPEED_OF_LIGHT_MPS

    return solve_tdoa_position(rx, est_dr, solver_mode=solver_mode)
