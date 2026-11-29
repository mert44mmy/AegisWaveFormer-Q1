from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from passive_shield.simulation.pcl_radar import SPEED_OF_LIGHT_MPS, compute_bistatic_kinematics


@dataclass
class Track:
    track_id: int
    state: np.ndarray
    cov: np.ndarray
    hits: int = 1
    scan_hits: int = 1
    step_pcl_stations: int = 0
    updated_this_step: bool = True
    misses: int = 0
    age: int = 1
    confirmed: bool = False
    sensor_modes: set = field(default_factory=set)
    emitter_class: str = "rf_silent_pcl_only"
    threat_score: float = 0.5
    ood_score: float = 0.0
    history_xy: List[Tuple[float, float]] = field(default_factory=list)
    imm_states: List[np.ndarray] = field(default_factory=list)
    imm_covs: List[np.ndarray] = field(default_factory=list)
    mode_probs: np.ndarray = field(default_factory=lambda: np.array([0.50, 0.25, 0.25], dtype=np.float64))


def _pcl_measurement_and_jacobian(
    state: np.ndarray,
    ioo_xy: Tuple[float, float],
    rx_xy: Tuple[float, float],
    carrier_hz: float,
) -> Tuple[np.ndarray, np.ndarray]:
    dim = int(state.shape[0])
    x, y, vx, vy = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    r_b, f_d = compute_bistatic_kinematics((x, y), (vx, vy), ioo_xy, rx_xy, carrier_hz)
    z_pred = np.array([r_b, f_d], dtype=np.float64)

    H = np.zeros((2, dim), dtype=np.float64)
    eps = 1e-2
    for j in range(4):
        s_p, s_m = state.copy(), state.copy()
        s_p[j] += eps
        s_m[j] -= eps
        zp = np.array(compute_bistatic_kinematics((s_p[0], s_p[1]), (s_p[2], s_p[3]), ioo_xy, rx_xy, carrier_hz))
        zm = np.array(compute_bistatic_kinematics((s_m[0], s_m[1]), (s_m[2], s_m[3]), ioo_xy, rx_xy, carrier_hz))
        H[:, j] = (zp - zm) / (2.0 * eps)
    return z_pred, H


def _ct_transition_matrix(dt: float, omega: float) -> np.ndarray:
    F = np.eye(6, dtype=np.float64)
    if abs(omega) < 1e-3:
        F[0, 2] = F[1, 3] = dt
        F[0, 4] = F[1, 5] = 0.5 * dt * dt
        F[2, 4] = F[3, 5] = dt
        F[4, 4] = F[5, 5] = 0.70
        return F
    s, c = float(np.sin(omega * dt)), float(np.cos(omega * dt))
    F[0, 2], F[0, 3] = s / omega, -(1.0 - c) / omega
    F[1, 2], F[1, 3] = (1.0 - c) / omega, s / omega
    F[2, 2], F[2, 3] = c, -s
    F[3, 2], F[3, 3] = s, c
    F[4, 4], F[4, 5] = 0.85 * c, -0.85 * s
    F[5, 4], F[5, 5] = 0.85 * s, 0.85 * c
    return F


def _combine_imm_moments(states: List[np.ndarray], covs: List[np.ndarray], probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p = probs / (float(np.sum(probs)) + 1e-12)
    x_comb = sum(p[m] * states[m] for m in range(3))
    P_comb = np.zeros((6, 6), dtype=np.float64)
    for m in range(3):
        diff = states[m] - x_comb
        P_comb += p[m] * (covs[m] + np.outer(diff, diff))
    return x_comb, 0.5 * (P_comb + P_comb.T)


class MultiSensorEKFTracker:
    def __init__(
        self,
        dt_s: float = 0.5,
        ioo_xy: Tuple[float, float] = (500.0, 2000.0),
        pcl_rx_xy: Tuple[float, float] = (3750.0, 300.0),
        carrier_hz: float = 650e6,
        process_noise_acc: float = 1.8,
        confirm_hits: int = 3,
        max_misses: int = 5,
        tentative_max_misses: int = 2,
        tentative_gate_chi2: float = 11.5,
    ) -> None:
        self.dt = float(dt_s)
        self.ioo_xy = ioo_xy
        self.pcl_rx_xy = pcl_rx_xy
        self.carrier_hz = carrier_hz
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.tentative_max_misses = tentative_max_misses
        self.tentative_gate_chi2 = float(tentative_gate_chi2)

        dt = self.dt
        self.imm_pi = np.array([[0.88, 0.06, 0.06], [0.08, 0.84, 0.08], [0.08, 0.08, 0.84]], dtype=np.float64)

        self.F_cv = np.array(
            [
                [1.0, 0.0, dt, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.25, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.25],
            ],
            dtype=np.float64,
        )
        q_cv = (0.55 * process_noise_acc) ** 2
        self.Q_cv = np.diag([q_cv * (dt**4) / 4.0, q_cv * (dt**4) / 4.0, q_cv * (dt**2), q_cv * (dt**2), 0.25, 0.25])
        self.Q_cv[0, 2] = self.Q_cv[2, 0] = q_cv * (dt**3) / 2.0
        self.Q_cv[1, 3] = self.Q_cv[3, 1] = q_cv * (dt**3) / 2.0

        self.F_ca = np.array(
            [
                [1.0, 0.0, dt, 0.0, 0.5 * dt * dt, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, 0.5 * dt * dt],
                [0.0, 0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.0, 0.0, 0.85, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.85],
            ],
            dtype=np.float64,
        )
        q_j = (1.6 * process_noise_acc) ** 2
        self.Q_ca = np.zeros((6, 6), dtype=np.float64)
        for offset in (0, 1):
            idx = [offset, offset + 2, offset + 4]
            g = np.array([dt**3 / 6.0, dt**2 / 2.0, dt], dtype=np.float64)
            self.Q_ca[np.ix_(idx, idx)] = q_j * np.outer(g, g)
        self.Q_ca += np.diag([0.5, 0.5, 0.25, 0.25, 0.6, 0.6])

        q_ct = (1.25 * process_noise_acc) ** 2
        self.Q_ct = np.diag([q_ct * (dt**4) / 4.0 + 0.5, q_ct * (dt**4) / 4.0 + 0.5, q_ct * (dt**2) + 0.4, q_ct * (dt**2) + 0.4, 2.2, 2.2])
        self.Q_ct[0, 2] = self.Q_ct[2, 0] = q_ct * (dt**3) / 2.0
        self.Q_ct[1, 3] = self.Q_ct[3, 1] = q_ct * (dt**3) / 2.0

        self.H_xy = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        self.tracks: List[Track] = []
        self._next_id = 1
        self.rejected_outliers = 0

    def _init_imm_track(
        self,
        init_state_4d: np.ndarray,
        init_cov_4d: np.ndarray,
        sensor_modes: set,
        emitter_class: str,
        threat_score: float,
        ood_score: float = 0.0,
    ) -> Track:
        x6 = np.zeros(6, dtype=np.float64)
        x6[:4] = init_state_4d
        P6 = np.eye(6, dtype=np.float64) * 16.0
        P6[:4, :4] = init_cov_4d
        tr = Track(
            track_id=self._next_id,
            state=init_state_4d.copy(),
            cov=init_cov_4d.copy(),
            sensor_modes=sensor_modes,
            emitter_class=emitter_class,
            threat_score=threat_score,
            ood_score=ood_score,
            imm_states=[x6.copy(), x6.copy(), x6.copy()],
            imm_covs=[P6.copy(), P6.copy(), P6.copy()],
            mode_probs=np.array([0.50, 0.25, 0.25], dtype=np.float64),
        )
        self._next_id += 1
        return tr

    def predict(self) -> None:
        dt = self.dt
        for tr in self.tracks:
            c_bar = np.maximum(self.imm_pi.T @ tr.mode_probs, 1e-8)
            mixed_states, mixed_covs = [], []
            for j in range(3):
                w = (self.imm_pi[:, j] * tr.mode_probs) / c_bar[j]
                x0 = sum(w[i] * tr.imm_states[i] for i in range(3))
                P0 = np.zeros((6, 6), dtype=np.float64)
                for i in range(3):
                    d = tr.imm_states[i] - x0
                    P0 += w[i] * (tr.imm_covs[i] + np.outer(d, d))
                mixed_states.append(x0)
                mixed_covs.append(0.5 * (P0 + P0.T))

            x_cv = self.F_cv @ mixed_states[0]
            P_cv = self.F_cv @ mixed_covs[0] @ self.F_cv.T + self.Q_cv
            x_ca = self.F_ca @ mixed_states[1]
            P_ca = self.F_ca @ mixed_covs[1] @ self.F_ca.T + self.Q_ca

            vx, vy, ax, ay = mixed_states[2][2], mixed_states[2][3], mixed_states[2][4], mixed_states[2][5]
            omega = float(np.clip((vx * ay - vy * ax) / (vx * vx + vy * vy + 25.0), -0.35, 0.35))
            F_ct = _ct_transition_matrix(dt, omega)
            x_ct = F_ct @ mixed_states[2]
            P_ct = F_ct @ mixed_covs[2] @ F_ct.T + self.Q_ct

            tr.imm_states = [x_cv, x_ca, x_ct]
            tr.imm_covs = [0.5 * (P_cv + P_cv.T), 0.5 * (P_ca + P_ca.T), 0.5 * (P_ct + P_ct.T)]
            tr.mode_probs = c_bar / float(np.sum(c_bar))

            x_comb, P_comb = _combine_imm_moments(tr.imm_states, tr.imm_covs, tr.mode_probs)
            tr.state, tr.cov = x_comb[:4], P_comb[:4, :4]
            tr.age += 1
            tr.misses += 1
            tr.updated_this_step = False
            tr.step_pcl_stations = 0

    def _imm_linear_update(self, tr: Track, z: np.ndarray, H: np.ndarray, R: np.ndarray) -> None:
        log_liks = np.zeros(3, dtype=np.float64)
        I6 = np.eye(6, dtype=np.float64)
        for m in range(3):
            xm, Pm = tr.imm_states[m], tr.imm_covs[m]
            S = H @ Pm @ H.T + R
            S_inv = np.linalg.inv(S)
            innov = z - H @ xm
            sign, logdet = np.linalg.slogdet(S)
            log_liks[m] = -0.5 * (float(innov.T @ S_inv @ innov) + (logdet if sign > 0 else 0.0))

            K = Pm @ H.T @ S_inv
            x_upd = xm + K @ innov
            spd = float(np.hypot(x_upd[2], x_upd[3]))
            if spd > 65.0:
                x_upd[2:4] *= 65.0 / spd
            acc = float(np.hypot(x_upd[4], x_upd[5]))
            if acc > 12.0:
                x_upd[4:6] *= 12.0 / acc
            tr.imm_states[m] = x_upd
            IKH = I6 - K @ H
            Pm_new = IKH @ Pm @ IKH.T + K @ R @ K.T
            tr.imm_covs[m] = 0.5 * (Pm_new + Pm_new.T)

        ll_shift = log_liks - float(np.max(log_liks))
        unnorm = tr.mode_probs * np.exp(np.clip(ll_shift, -30.0, 0.0))
        unnorm = np.maximum(unnorm, 0.02 * float(np.sum(unnorm) + 1e-12))
        tr.mode_probs = unnorm / float(np.sum(unnorm))
        x_comb, P_comb = _combine_imm_moments(tr.imm_states, tr.imm_covs, tr.mode_probs)
        tr.state, tr.cov = x_comb[:4], P_comb[:4, :4]

    def _imm_pcl_update(self, tr: Track, z: np.ndarray, rx_xy: Tuple[float, float], R: np.ndarray) -> None:
        log_liks = np.zeros(3, dtype=np.float64)
        I6 = np.eye(6, dtype=np.float64)
        for m in range(3):
            xm, Pm = tr.imm_states[m], tr.imm_covs[m]
            z_pred, H = _pcl_measurement_and_jacobian(xm, self.ioo_xy, rx_xy, self.carrier_hz)
            S = H @ Pm @ H.T + R
            S_inv = np.linalg.inv(S)
            innov = z - z_pred
            sign, logdet = np.linalg.slogdet(S)
            log_liks[m] = -0.5 * (float(innov.T @ S_inv @ innov) + (logdet if sign > 0 else 0.0))

            K = Pm @ H.T @ S_inv
            x_upd = xm + K @ innov
            spd = float(np.hypot(x_upd[2], x_upd[3]))
            if spd > 65.0:
                x_upd[2:4] *= 65.0 / spd
            acc = float(np.hypot(x_upd[4], x_upd[5]))
            if acc > 12.0:
                x_upd[4:6] *= 12.0 / acc
            tr.imm_states[m] = x_upd
            IKH = I6 - K @ H
            Pm_new = IKH @ Pm @ IKH.T + K @ R @ K.T
            tr.imm_covs[m] = 0.5 * (Pm_new + Pm_new.T)

        ll_shift = log_liks - float(np.max(log_liks))
        unnorm = tr.mode_probs * np.exp(np.clip(ll_shift, -30.0, 0.0))
        unnorm = np.maximum(unnorm, 0.02 * float(np.sum(unnorm) + 1e-12))
        tr.mode_probs = unnorm / float(np.sum(unnorm))
        x_comb, P_comb = _combine_imm_moments(tr.imm_states, tr.imm_covs, tr.mode_probs)
        tr.state, tr.cov = x_comb[:4], P_comb[:4, :4]

    def update_esm_tdoa(self, detections: List[Dict], meas_std_m: float = 35.0, gate_chi2: float = 16.0) -> None:
        if not detections:
            return
        H4 = self.H_xy[:, :4]
        matched_det = set()
        if self.tracks:
            for stage_confirmed in (True, False):
                stage_tracks = [(idx, tr) for idx, tr in enumerate(self.tracks) if tr.confirmed == stage_confirmed]
                unmatched = [j for j in range(len(detections)) if j not in matched_det]
                if not stage_tracks or not unmatched:
                    continue
                eff_gate = gate_chi2 if stage_confirmed else min(gate_chi2, self.tentative_gate_chi2)
                cost = np.full((len(stage_tracks), len(unmatched)), 1e6, dtype=np.float64)
                for r_i, (_, tr) in enumerate(stage_tracks):
                    z_pred = H4 @ tr.state
                    for c_j, j in enumerate(unmatched):
                        det = detections[j]
                        std_m = float(det.get("std_m", meas_std_m))
                        S = H4 @ tr.cov @ H4.T + np.diag([std_m**2, std_m**2])
                        innov = np.asarray(det["xy"], dtype=np.float64) - z_pred
                        d2 = float(innov.T @ np.linalg.inv(S) @ innov)
                        if d2 <= eff_gate:
                            cost[r_i, c_j] = d2
                row_idx, col_idx = linear_sum_assignment(cost)
                for r_i, c_j in zip(row_idx, col_idx):
                    if cost[r_i, c_j] <= eff_gate:
                        _, tr = stage_tracks[r_i]
                        j = unmatched[c_j]
                        det = detections[j]
                        std_m = float(det.get("std_m", meas_std_m))
                        self._imm_linear_update(tr, np.asarray(det["xy"], dtype=np.float64), self.H_xy, np.diag([std_m**2, std_m**2]))
                        tr.hits += 1
                        if not tr.updated_this_step:
                            tr.scan_hits += 1
                            tr.updated_this_step = True
                        tr.misses = 0
                        if tr.scan_hits >= self.confirm_hits:
                            tr.confirmed = True
                        tr.sensor_modes.add("ESM_TDOA")
                        tr.emitter_class = det.get("class_name", tr.emitter_class)
                        tr.threat_score = 0.6 * tr.threat_score + 0.4 * float(det.get("threat_score", 0.5))
                        tr.ood_score = 0.6 * tr.ood_score + 0.4 * float(det.get("ood_score", tr.ood_score))
                        matched_det.add(j)

        for j, det in enumerate(detections):
            if j in matched_det:
                continue
            xy = np.asarray(det["xy"], dtype=np.float64)
            if any(tr.confirmed and float(np.linalg.norm(tr.state[:2] - xy)) < 95.0 for tr in self.tracks):
                continue
            std_m = float(det.get("std_m", meas_std_m))
            self.tracks.append(
                self._init_imm_track(
                    init_state_4d=np.array([xy[0], xy[1], 0.0, 0.0], dtype=np.float64),
                    init_cov_4d=np.diag([std_m**2 * 2.0, std_m**2 * 2.0, 35.0**2, 35.0**2]),
                    sensor_modes={"ESM_TDOA"},
                    emitter_class=det.get("class_name", "unknown"),
                    threat_score=float(det.get("threat_score", 0.5)),
                    ood_score=float(det.get("ood_score", 0.0)),
                )
            )

    def update_pcl_bistatic(
        self,
        pcl_detections: List[Dict],
        range_std_m: float = 32.0,
        doppler_std_hz: float = 3.2,
        gate_chi2: float = 11.5,
        rx_xy_override: Optional[Tuple[float, float]] = None,
    ) -> None:
        if not pcl_detections:
            return
        rx_xy = rx_xy_override if rx_xy_override is not None else self.pcl_rx_xy
        R = np.diag([range_std_m**2, doppler_std_hz**2])
        matched_det = set()

        if self.tracks:
            for stage_confirmed in (True, False):
                stage_tracks = [(idx, tr) for idx, tr in enumerate(self.tracks) if tr.confirmed == stage_confirmed]
                unmatched = [j for j in range(len(pcl_detections)) if j not in matched_det]
                if not stage_tracks or not unmatched:
                    continue
                eff_gate = gate_chi2 if stage_confirmed else min(gate_chi2, self.tentative_gate_chi2 * 0.85)
                cost = np.full((len(stage_tracks), len(unmatched)), 1e6, dtype=np.float64)
                for r_i, (_, tr) in enumerate(stage_tracks):
                    z_pred, H4 = _pcl_measurement_and_jacobian(tr.state, self.ioo_xy, rx_xy, self.carrier_hz)
                    S_inv = np.linalg.inv(H4 @ tr.cov @ H4.T + R)
                    for c_j, j in enumerate(unmatched):
                        det = pcl_detections[j]
                        xy_obs = det.get("xy_init")
                        if xy_obs is not None:
                            dist_xy = float(np.hypot(tr.state[0] - float(xy_obs[0]), tr.state[1] - float(xy_obs[1])))
                            if dist_xy > 240.0:
                                continue
                            vxy_obs = det.get("vxy_init")
                            if vxy_obs is not None and tr.scan_hits >= 2:
                                dv = float(np.hypot(tr.state[2] - float(vxy_obs[0]), tr.state[3] - float(vxy_obs[1])))
                                if dv > 35.0 and dist_xy > 110.0:
                                    continue
                        z = np.array([det["bistatic_range_m"], det["bistatic_doppler_hz"]], dtype=np.float64)
                        innov = z - z_pred
                        d2 = float(innov.T @ S_inv @ innov)
                        if d2 <= eff_gate:
                            if xy_obs is not None:
                                dist_xy = float(np.hypot(tr.state[0] - float(xy_obs[0]), tr.state[1] - float(xy_obs[1])))
                                cost[r_i, c_j] = d2 + (dist_xy / 90.0) ** 2
                            else:
                                cost[r_i, c_j] = d2

                row_idx, col_idx = linear_sum_assignment(cost)
                for r_i, c_j in zip(row_idx, col_idx):
                    if cost[r_i, c_j] < 1e5:
                        _, tr = stage_tracks[r_i]
                        j = unmatched[c_j]
                        det = pcl_detections[j]
                        z = np.array([det["bistatic_range_m"], det["bistatic_doppler_hz"]], dtype=np.float64)
                        self._imm_pcl_update(tr, z, rx_xy, R)
                        tr.hits += 1
                        tr.step_pcl_stations += 1
                        # Keep already-deghosted tentative tracks alive on single-station hits while requiring >=2 coherent stations for confirmation count
                        if tr.confirmed or ("ESM_TDOA" in tr.sensor_modes) or (tr.step_pcl_stations >= 2):
                            if not tr.updated_this_step:
                                tr.scan_hits += 1
                                tr.updated_this_step = True
                            tr.misses = 0
                            if tr.scan_hits >= self.confirm_hits:
                                tr.confirmed = True
                        else:
                            tr.misses = 0
                        tr.sensor_modes.add("PCL_PASSIVE_RADAR")
                        matched_det.add(j)

        for j, det in enumerate(pcl_detections):
            if j in matched_det:
                continue
            if "xy_init" in det and det["xy_init"] is not None:
                x0, y0 = float(det["xy_init"][0]), float(det["xy_init"][1])
                if any(tr.confirmed and float(np.hypot(tr.state[0] - x0, tr.state[1] - y0)) < 110.0 for tr in self.tracks):
                    continue
                vxy = det.get("vxy_init")
                if vxy is not None:
                    vx0, vy0 = float(vxy[0]), float(vxy[1])
                    init_cov = np.diag([55.0**2, 55.0**2, 12.0**2, 12.0**2])
                else:
                    vx0, vy0 = 0.0, 0.0
                    init_cov = np.diag([80.0**2, 80.0**2, 30.0**2, 30.0**2])
                self.tracks.append(
                    self._init_imm_track(
                        init_state_4d=np.array([x0, y0, vx0, vy0], dtype=np.float64),
                        init_cov_4d=init_cov,
                        sensor_modes={"PCL_PASSIVE_RADAR"},
                        emitter_class="rf_silent_pcl_only",
                        threat_score=0.72,
                        ood_score=0.0,
                    )
                )
            else:
                self.rejected_outliers += 1

    def finalize_step(self) -> List[Track]:
        kept = [tr for tr in self.tracks if tr.misses <= (self.max_misses if tr.confirmed else self.tentative_max_misses)]
        kept.sort(key=lambda t: (int(t.confirmed), t.hits, -t.track_id), reverse=True)
        deduped: List[Track] = []
        for tr in kept:
            is_dup = False
            for prev in deduped:
                if float(np.linalg.norm(tr.state[:2] - prev.state[:2])) < 85.0 and float(np.linalg.norm(tr.state[2:4] - prev.state[2:4])) < 16.0:
                    prev.sensor_modes |= tr.sensor_modes
                    is_dup = True
                    break
            if not is_dup:
                tr.history_xy.append((float(tr.state[0]), float(tr.state[1])))
                deduped.append(tr)
        self.tracks = deduped
        return [t for t in self.tracks if t.confirmed]


def solve_bistatic_velocity(
    pos_xy: Tuple[float, float],
    ioo_xy: Tuple[float, float],
    rx_doppler_pairs: List[Tuple[Tuple[float, float], float]],
    carrier_hz: float,
    max_speed_mps: float = 95.0,
) -> Optional[Tuple[float, float]]:
    if len(rx_doppler_pairs) < 2:
        return None
    p = np.asarray(pos_xy, dtype=np.float64)
    tx = np.asarray(ioo_xy, dtype=np.float64)
    u_tx = (p - tx) / max(float(np.linalg.norm(p - tx)), 1.0)
    wavelength = SPEED_OF_LIGHT_MPS / float(carrier_hz)

    rows, rhs = [], []
    for rx_xy, fd_hz in rx_doppler_pairs:
        rx = np.asarray(rx_xy, dtype=np.float64)
        rows.append(u_tx + (p - rx) / max(float(np.linalg.norm(p - rx)), 1.0))
        rhs.append(-wavelength * float(fd_hz))

    A = np.vstack(rows)
    svals = np.linalg.svd(A, compute_uv=False)
    if len(svals) < 2 or svals[1] / (svals[0] + 1e-12) < 0.08:
        return None
    v, _, _, _ = np.linalg.lstsq(A, np.asarray(rhs, dtype=np.float64), rcond=None)
    if not np.all(np.isfinite(v)) or float(np.linalg.norm(v)) > max_speed_mps:
        return None
    return (float(v[0]), float(v[1]))


def triangulate_two_bistatic_ranges(
    ioo_xy: Tuple[float, float],
    rx1_xy: Tuple[float, float],
    rx2_xy: Tuple[float, float],
    rb1_m: float,
    rb2_m: float,
    city_size_m: float = 4000.0,
    extra_rx_rb: Optional[List[Tuple[Tuple[float, float], float]]] = None,
) -> Optional[Tuple[float, float]]:
    tx = np.asarray(ioo_xy, dtype=np.float64)
    rx_list = [np.asarray(rx1_xy, dtype=np.float64), np.asarray(rx2_xy, dtype=np.float64)]
    rb_list = [float(rb1_m), float(rb2_m)]
    if extra_rx_rb:
        for rx_k, rb_k in extra_rx_rb:
            rx_list.append(np.asarray(rx_k, dtype=np.float64))
            rb_list.append(float(rb_k))
    baselines = [float(np.linalg.norm(r - tx)) for r in rx_list]

    xs = np.linspace(100.0, city_size_m - 100.0, 45)
    ys = np.linspace(100.0, city_size_m - 100.0, 45)
    gx, gy = np.meshgrid(xs, ys)
    d_tx = np.hypot(gx - tx[0], gy - tx[1])
    err = np.zeros_like(d_tx)
    for r, b, rb in zip(rx_list, baselines, rb_list):
        err += (d_tx + np.hypot(gx - r[0], gy - r[1]) - b - rb) ** 2
    idx = int(np.argmin(err))
    p = np.array([gx.ravel()[idx], gy.ravel()[idx]], dtype=np.float64)

    for _ in range(18):
        dt = max(float(np.linalg.norm(p - tx)), 1.0)
        res_list, J_list = [], []
        for r, b, rb in zip(rx_list, baselines, rb_list):
            dk = max(float(np.linalg.norm(p - r)), 1.0)
            res_list.append(dt + dk - b - rb)
            J_list.append((p - tx) / dt + (p - r) / dk)
        J = np.vstack(J_list)
        try:
            step = np.linalg.solve(J.T @ J + 1e-3 * np.eye(2), -J.T @ np.asarray(res_list, dtype=np.float64))
        except np.linalg.LinAlgError:
            break
        p = np.clip(p + step, 0.0, city_size_m)
        if float(np.linalg.norm(step)) < 0.25:
            break

    final_res = [np.linalg.norm(p - tx) + np.linalg.norm(p - r) - b - rb for r, b, rb in zip(rx_list, baselines, rb_list)]
    if float(np.sqrt(np.mean(np.square(final_res)))) > 180.0:
        return None
    return (float(p[0]), float(p[1]))
