from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from passive_shield.config import CitySimConfig, ESM_SAMPLE_RATE_HZ, OOD_CLASS_NAME, SIGNAL_CLASSES, THREAT_CLASS_IDS
from passive_shield.simulation.esm_tdoa import simulate_tdoa_measurement
from passive_shield.simulation.pcl_radar import (
    PCLFrameResult,
    PCLTargetEcho,
    compute_bistatic_kinematics,
    compute_pcl_detection_prob,
    simulate_pcl_frame,
)
from passive_shield.simulation.signals import generate_iq_window, iq_to_dual_representation
from passive_shield.simulation.tracker import MultiSensorEKFTracker, solve_bistatic_velocity, triangulate_two_bistatic_ranges


@dataclass
class SimEntity:
    entity_id: str
    is_threat: bool
    emits_rf: bool
    rf_class: Optional[str]
    rcs_dbsm: float
    rotor_blade_hz: float
    positions: List[Tuple[float, float]] = field(default_factory=list)
    velocities: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class CitySimulationReport:
    config: CitySimConfig
    entities: List[SimEntity]
    confirmed_tracks: List[Dict]
    rmse_by_entity_m: Dict[str, float]
    overall_position_rmse_m: float
    detection_continuity: Dict[str, float]
    false_alarm_tracks: int
    avg_dsi_suppression_db: float
    avg_tdoa_error_m: float
    sample_pcl_frame: PCLFrameResult
    rmse_timeline_m: List[float]
    step_threat_scores: List[Dict]
    waveform_cfar_stats: Optional[Dict[str, float]] = None


def deghost_multistatic_pcl(
    raw_rx1: List[Dict],
    raw_rx2: List[Dict],
    raw_rx3: List[Dict],
    ioo_xy: Tuple[float, float],
    rx1_xy: Tuple[float, float],
    rx2_xy: Tuple[float, float],
    rx3_xy: Tuple[float, float],
    carrier_hz: float,
    city_size_m: float = 4000.0,
    max_range_res_m: float = 75.0,
    max_doppler_res_hz: float = 7.0,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    d1_out = [dict(d, xy_init=None, vxy_init=None) for d in raw_rx1]
    d2_out = [dict(d, xy_init=None, vxy_init=None) for d in raw_rx2]
    d3_out = [dict(d, xy_init=None, vxy_init=None) for d in raw_rx3]

    # Stage A: 3-of-3 coherent bistatic range + Doppler association
    candidates_3: List[Tuple[float, int, int, int, Tuple[float, float], Tuple[float, float]]] = []
    if d1_out and d2_out and d3_out:
        for i1, a in enumerate(d1_out):
            rb1, fd1 = float(a["bistatic_range_m"]), float(a["bistatic_doppler_hz"])
            for i2, b in enumerate(d2_out):
                rb2, fd2 = float(b["bistatic_range_m"]), float(b["bistatic_doppler_hz"])
                for i3, c in enumerate(d3_out):
                    rb3, fd3 = float(c["bistatic_range_m"]), float(c["bistatic_doppler_hz"])
                    xy_cand = triangulate_two_bistatic_ranges(
                        ioo_xy, rx1_xy, rx2_xy, rb1, rb2, city_size_m, extra_rx_rb=[(rx3_xy, rb3)]
                    )
                    if xy_cand is None:
                        continue
                    rb1_p, _ = compute_bistatic_kinematics(xy_cand, (0.0, 0.0), ioo_xy, rx1_xy, carrier_hz)
                    rb2_p, _ = compute_bistatic_kinematics(xy_cand, (0.0, 0.0), ioo_xy, rx2_xy, carrier_hz)
                    rb3_p, _ = compute_bistatic_kinematics(xy_cand, (0.0, 0.0), ioo_xy, rx3_xy, carrier_hz)
                    r_errs = (abs(rb1_p - rb1), abs(rb2_p - rb2), abs(rb3_p - rb3))
                    r_err = float(np.sqrt(sum(e * e for e in r_errs) / 3.0))
                    if r_err > max_range_res_m or max(r_errs) > 1.35 * max_range_res_m:
                        continue
                    vxy_cand = solve_bistatic_velocity(
                        xy_cand, ioo_xy, [(rx1_xy, fd1), (rx2_xy, fd2), (rx3_xy, fd3)], carrier_hz
                    )
                    if vxy_cand is None:
                        continue
                    _, fd1_p = compute_bistatic_kinematics(xy_cand, vxy_cand, ioo_xy, rx1_xy, carrier_hz)
                    _, fd2_p = compute_bistatic_kinematics(xy_cand, vxy_cand, ioo_xy, rx2_xy, carrier_hz)
                    _, fd3_p = compute_bistatic_kinematics(xy_cand, vxy_cand, ioo_xy, rx3_xy, carrier_hz)
                    fd_errs = (abs(fd1_p - fd1), abs(fd2_p - fd2), abs(fd3_p - fd3))
                    fd_err = float(np.sqrt(sum(e * e for e in fd_errs) / 3.0))
                    if fd_err > max_doppler_res_hz or max(fd_errs) > 1.40 * max_doppler_res_hz:
                        continue
                    candidates_3.append(((r_err / 24.0) ** 2 + (fd_err / 2.5) ** 2, i1, i2, i3, xy_cand, vxy_cand))

    candidates_3.sort(key=lambda item: item[0])
    used1, used2, used3 = set(), set(), set()
    for _, i1, i2, i3, xy_cand, vxy_cand in candidates_3:
        if i1 in used1 or i2 in used2 or i3 in used3:
            continue
        used1.add(i1)
        used2.add(i2)
        used3.add(i3)
        d1_out[i1]["xy_init"] = xy_cand
        d1_out[i1]["vxy_init"] = vxy_cand

    # Stage B: True 2-of-3 geometric/Doppler fallback for stealth low-SNR single-station dropouts
    station_specs = [
        (0, d1_out, rx1_xy, used1),
        (1, d2_out, rx2_xy, used2),
        (2, d3_out, rx3_xy, used3),
    ]
    candidates_2: List[Tuple[float, int, int, int, int, Tuple[float, float], Tuple[float, float]]] = []
    for a_idx, d_a, rx_a, u_a in station_specs:
        for b_idx, d_b, rx_b, u_b in station_specs:
            if b_idx <= a_idx:
                continue
            for ia, da in enumerate(d_a):
                if ia in u_a:
                    continue
                rba, fda = float(da["bistatic_range_m"]), float(da["bistatic_doppler_hz"])
                for ib, db in enumerate(d_b):
                    if ib in u_b:
                        continue
                    rbb, fdb = float(db["bistatic_range_m"]), float(db["bistatic_doppler_hz"])
                    xy_cand = triangulate_two_bistatic_ranges(ioo_xy, rx_a, rx_b, rba, rbb, city_size_m)
                    if xy_cand is None:
                        continue
                    rba_p, _ = compute_bistatic_kinematics(xy_cand, (0.0, 0.0), ioo_xy, rx_a, carrier_hz)
                    rbb_p, _ = compute_bistatic_kinematics(xy_cand, (0.0, 0.0), ioo_xy, rx_b, carrier_hz)
                    r_err = float(np.hypot(rba_p - rba, rbb_p - rbb) / np.sqrt(2.0))
                    if r_err > 0.75 * max_range_res_m:
                        continue
                    vxy_cand = solve_bistatic_velocity(xy_cand, ioo_xy, [(rx_a, fda), (rx_b, fdb)], carrier_hz)
                    if vxy_cand is None:
                        continue
                    _, fda_p = compute_bistatic_kinematics(xy_cand, vxy_cand, ioo_xy, rx_a, carrier_hz)
                    _, fdb_p = compute_bistatic_kinematics(xy_cand, vxy_cand, ioo_xy, rx_b, carrier_hz)
                    fd_err = float(np.hypot(fda_p - fda, fdb_p - fdb) / np.sqrt(2.0))
                    if fd_err > 0.85 * max_doppler_res_hz:
                        continue
                    score = (r_err / 24.0) ** 2 + (fd_err / 2.5) ** 2 + 0.5
                    candidates_2.append((score, a_idx, ia, b_idx, ib, xy_cand, vxy_cand))

    candidates_2.sort(key=lambda item: item[0])
    for _, a_idx, ia, b_idx, ib, xy_cand, vxy_cand in candidates_2:
        if ia in station_specs[a_idx][3] or ib in station_specs[b_idx][3]:
            continue
        station_specs[a_idx][3].add(ia)
        station_specs[b_idx][3].add(ib)
        station_specs[a_idx][1][ia]["xy_init"] = xy_cand
        station_specs[a_idx][1][ia]["vxy_init"] = vxy_cand

    return d1_out, d2_out, d3_out


def _build_urban_trajectories(cfg: CitySimConfig, include_ood_jammer: bool = False) -> List[SimEntity]:
    T, dt = cfg.num_steps, cfg.dt_s

    sar_pos, sar_vel = [], []
    p = np.array([700.0, 3100.0], dtype=np.float64)
    for k in range(T):
        vx, vy = 38.0, -12.0 * np.sin(2.0 * np.pi * k / T) - 8.0
        sar_pos.append((float(p[0]), float(p[1])))
        sar_vel.append((float(vx), float(vy)))
        p = p + np.array([vx, vy]) * dt

    stealth_pos, stealth_vel = [], []
    p = np.array([3200.0, 950.0], dtype=np.float64)
    for k in range(T):
        vx, vy = -26.0, 22.0 + 4.0 * np.cos(2.0 * np.pi * k / T)
        stealth_pos.append((float(p[0]), float(p[1])))
        stealth_vel.append((float(vx), float(vy)))
        p = p + np.array([vx, vy]) * dt

    fpv_pos, fpv_vel = [], []
    p = np.array([1050.0, 900.0], dtype=np.float64)
    for k in range(T):
        vx, vy = 20.0 + 9.0 * np.cos(0.18 * k), 28.0 + 6.0 * np.sin(0.18 * k)
        fpv_pos.append((float(p[0]), float(p[1])))
        fpv_vel.append((float(vx), float(vy)))
        p = p + np.array([vx, vy]) * dt

    entities = [
        SimEntity("UAV-SAR-01", True, True, "uav_sar_lfm_radar", 2.5, 0.0, sar_pos, sar_vel),
        SimEntity("STEALTH-UAV-02", True, False, None, -4.5, 55.0, stealth_pos, stealth_vel),
        SimEntity("FPV-SCOUT-03", True, True, "fpv_fhss_control", -6.0, 72.0, fpv_pos, fpv_vel),
        SimEntity("URBAN-5G-CONFUSER", False, True, "urban_clutter_5g_wifi", -40.0, 0.0, [(2100.0, 1950.0)] * T, [(0.0, 0.0)] * T),
    ]
    if include_ood_jammer:
        ood_pos, ood_vel = [], []
        p = np.array([2950.0, 3250.0], dtype=np.float64)
        for _ in range(T):
            ood_pos.append((float(p[0]), float(p[1])))
            ood_vel.append((-18.0, -24.0))
            p = p + np.array([-18.0, -24.0]) * dt
        entities.append(SimEntity("OOD-JAMMER-04", True, True, OOD_CLASS_NAME, -1.5, 0.0, ood_pos, ood_vel))
    return entities


def run_city_shield_simulation(
    cfg: Optional[CitySimConfig] = None,
    classifier_fn: Optional[Callable[[np.ndarray, np.ndarray], Tuple[int, float, float]]] = None,
    ood_threshold: float = 1.65,
    include_ood_jammer: bool = False,
    entities_override: Optional[List[SimEntity]] = None,
    harsh_esm_channel: bool = False,
    verify_waveform_pcl: bool = False,
    use_full_waveform_pcl: bool = False,
) -> CitySimulationReport:
    cfg = cfg or CitySimConfig()
    rng = np.random.default_rng(cfg.seed)
    entities = entities_override if entities_override is not None else _build_urban_trajectories(cfg, include_ood_jammer=include_ood_jammer)

    rx1_xy = cfg.rx_positions_m[cfg.pcl_rx_index]
    rx2_xy = cfg.rx_positions_m[2]
    rx3_xy = cfg.rx_positions_m[0]

    tracker = MultiSensorEKFTracker(
        dt_s=cfg.dt_s,
        ioo_xy=cfg.ioo_position_m,
        pcl_rx_xy=rx1_xy,
        carrier_hz=cfg.ioo_carrier_hz,
        process_noise_acc=2.2,
        confirm_hits=3,
        max_misses=6,
    )

    dsi_suppressions: List[float] = []
    tdoa_errors_m: List[float] = []
    sample_pcl_frame: Optional[PCLFrameResult] = None
    rmse_timeline: List[float] = []
    step_threat_scores: List[Dict] = []
    seen_false_track_ids = set()

    entity_step_errors: Dict[str, List[float]] = {e.entity_id: [] for e in entities if e.is_threat}
    entity_detected_steps: Dict[str, int] = {e.entity_id: 0 for e in entities if e.is_threat}
    snapshot_steps = (8, 16, 24) if cfg.num_steps <= 35 else (15, 30, 45)
    mid_snapshot = snapshot_steps[1]
    wf_cfar_stats: Optional[Dict[str, float]] = None

    nlos_prob = min(0.35, cfg.tdoa_nlos_prob * (2.0 if harsh_esm_channel else 1.0))

    for step in range(cfg.num_steps):
        tracker.predict()
        esm_dets = []
        step_scores_entry = {"step": step, "time_s": step * cfg.dt_s}

        for ent in entities:
            if not ent.emits_rf or ent.rf_class is None:
                continue
            if harsh_esm_channel:
                from passive_shield.evaluation.unseen_stress import generate_harsh_domain_shift_iq, generate_unseen_ood_iq
                snr_db = float(rng.uniform(-3.0, 6.0)) if ent.is_threat else float(rng.uniform(-1.0, 7.0))
                iq_c = generate_unseen_ood_iq(ent.rf_class, snr_db=snr_db, rng=rng, channel_mode="harsh") if ent.rf_class == OOD_CLASS_NAME else generate_harsh_domain_shift_iq(ent.rf_class, snr_db=snr_db, rng=rng)
            else:
                snr_db = float(rng.uniform(2.0, 11.0)) if ent.is_threat else float(rng.uniform(4.0, 12.0))
                iq_c = generate_iq_window(ent.rf_class, snr_db=snr_db, rng=rng)
            iq_2ch, spec_2ch = iq_to_dual_representation(iq_c)

            if classifier_fn is not None:
                pred_idx, threat_prob, ood_score = classifier_fn(iq_2ch, spec_2ch)
            else:
                if ent.rf_class == OOD_CLASS_NAME:
                    pred_idx, threat_prob, ood_score = 0, 0.35, ood_threshold + 1.2
                else:
                    pred_idx = SIGNAL_CLASSES.index(ent.rf_class)
                    threat_prob = 0.96 if pred_idx in THREAT_CLASS_IDS else 0.03
                    ood_score = -0.4

            is_ood_det = bool(ood_score >= ood_threshold)
            assigned_class = OOD_CLASS_NAME if is_ood_det else SIGNAL_CLASSES[pred_idx]
            triggered = (pred_idx in THREAT_CLASS_IDS) or is_ood_det

            # 2-frame dwell confirmation (1.0 ms total) suppresses isolated single-window triggers
            if triggered and classifier_fn is not None:
                if harsh_esm_channel:
                    iq_c2 = generate_unseen_ood_iq(ent.rf_class, snr_db=snr_db, rng=rng, channel_mode="harsh") if ent.rf_class == OOD_CLASS_NAME else generate_harsh_domain_shift_iq(ent.rf_class, snr_db=snr_db, rng=rng)
                else:
                    iq_c2 = generate_iq_window(ent.rf_class, snr_db=snr_db, rng=rng)
                iq_2ch2, spec_2ch2 = iq_to_dual_representation(iq_c2)
                pred_idx2, threat_prob2, ood_score2 = classifier_fn(iq_2ch2, spec_2ch2)
                is_ood_det2 = bool(ood_score2 >= ood_threshold)
                triggered2 = (pred_idx2 in THREAT_CLASS_IDS) or is_ood_det2
                threat_prob = 0.5 * (float(threat_prob) + float(threat_prob2))
                ood_score = 0.5 * (float(ood_score) + float(ood_score2))
                if not triggered2:
                    triggered = False
                    is_ood_det = False
                    pred_idx = pred_idx2
                    assigned_class = SIGNAL_CLASSES[pred_idx]
                else:
                    is_ood_det = bool((is_ood_det and is_ood_det2) or (ood_score >= ood_threshold))
                    assigned_class = OOD_CLASS_NAME if is_ood_det else SIGNAL_CLASSES[pred_idx]

            step_scores_entry[ent.entity_id] = {
                "pred_class": assigned_class,
                "threat_prob": float(threat_prob),
                "ood_score": float(ood_score),
                "is_ood": is_ood_det,
            }

            if triggered:
                # Independent clean reference waveform ensures per-receiver noise is uncorrelated across TDOA sensors
                clean_ref = generate_iq_window(ent.rf_class, snr_db=60.0, rng=rng)
                tdoa_res = simulate_tdoa_measurement(
                    emitter_xy_m=ent.positions[step],
                    rx_positions_m=cfg.rx_positions_m,
                    base_signal=clean_ref,
                    fs_hz=cfg.tdoa_fs_hz,
                    snr_db=snr_db,
                    rng=rng,
                    timing_jitter_ns=15.0,
                    nlos_prob=nlos_prob,
                    nlos_excess_m=cfg.tdoa_nlos_excess_m,
                    base_fs_hz=ESM_SAMPLE_RATE_HZ,
                )
                est_p = np.asarray(tdoa_res.estimated_xy_m)
                if ent.is_threat:
                    tdoa_errors_m.append(float(np.linalg.norm(est_p - np.asarray(ent.positions[step]))))

                in_bounds = -200.0 <= est_p[0] <= cfg.city_size_m + 200.0 and -200.0 <= est_p[1] <= cfg.city_size_m + 200.0
                if tdoa_res.converged and tdoa_res.residual_m < 30.0 and tdoa_res.gdop < 8.0 and in_bounds:
                    std_base = 42.0 if tdoa_res.nlos_mitigated else 28.0
                    esm_dets.append(
                        {
                            "xy": tdoa_res.estimated_xy_m,
                            "class_name": assigned_class,
                            "threat_score": max(float(threat_prob), 0.78) if is_ood_det else float(threat_prob),
                            "ood_score": float(ood_score),
                            "std_m": max(std_base, 18.0 * tdoa_res.gdop),
                        }
                    )

        tracker.update_esm_tdoa(esm_dets)

        moving_echoes = [
            PCLTargetEcho(ent.entity_id, ent.positions[step], ent.velocities[step], ent.rcs_dbsm, ent.rotor_blade_hz)
            for ent in entities
            if ent.is_threat
        ]

        if use_full_waveform_pcl:
            pcl_res = simulate_pcl_frame(moving_echoes, cfg.ioo_position_m, rx1_xy, cfg.ioo_carrier_hz, rng=rng)
            pcl_res2 = simulate_pcl_frame(moving_echoes, cfg.ioo_position_m, rx2_xy, cfg.ioo_carrier_hz, rng=rng)
            pcl_res3 = simulate_pcl_frame(moving_echoes, cfg.ioo_position_m, rx3_xy, cfg.ioo_carrier_hz, rng=rng)
            dsi_suppressions.append(float(np.mean([pcl_res.dsi_suppression_db, pcl_res2.dsi_suppression_db, pcl_res3.dsi_suppression_db])))
            if step == mid_snapshot:
                sample_pcl_frame = pcl_res
            raw_rx1 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res.detections]
            raw_rx2 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res2.detections]
            raw_rx3 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res3.detections]
            pcl_dets_rx1, pcl_dets_rx2, pcl_dets_rx3 = deghost_multistatic_pcl(
                raw_rx1, raw_rx2, raw_rx3, cfg.ioo_position_m, rx1_xy, rx2_xy, rx3_xy, cfg.ioo_carrier_hz, cfg.city_size_m,
                max_range_res_m=150.0, max_doppler_res_hz=12.0,
            )
            tracker.update_pcl_bistatic(pcl_dets_rx1, range_std_m=42.0, doppler_std_hz=4.0, rx_xy_override=rx1_xy)
            tracker.update_pcl_bistatic(pcl_dets_rx2, range_std_m=42.0, doppler_std_hz=4.0, rx_xy_override=rx2_xy)
            tracker.update_pcl_bistatic(pcl_dets_rx3, range_std_m=42.0, doppler_std_hz=4.0, rx_xy_override=rx3_xy)
        else:
            if step in snapshot_steps:
                pcl_res = simulate_pcl_frame(moving_echoes, cfg.ioo_position_m, rx1_xy, cfg.ioo_carrier_hz, rng=rng)
                dsi_suppressions.append(pcl_res.dsi_suppression_db)
                if step == mid_snapshot:
                    sample_pcl_frame = pcl_res
                    if verify_waveform_pcl:
                        pcl_res2 = simulate_pcl_frame(moving_echoes, cfg.ioo_position_m, rx2_xy, cfg.ioo_carrier_hz, rng=rng)
                        pcl_res3 = simulate_pcl_frame(moving_echoes, cfg.ioo_position_m, rx3_xy, cfg.ioo_carrier_hz, rng=rng)
                        wf1 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res.detections]
                        wf2 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res2.detections]
                        wf3 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res3.detections]
                        wf1_dg, _, _ = deghost_multistatic_pcl(
                            wf1, wf2, wf3, cfg.ioo_position_m, rx1_xy, rx2_xy, rx3_xy, cfg.ioo_carrier_hz, cfg.city_size_m,
                            max_range_res_m=160.0, max_doppler_res_hz=12.0,
                        )
                        deghosted_xys = [d["xy_init"] for d in wf1_dg if d.get("xy_init") is not None]
                        threat_ps = [np.asarray(e.positions[step]) for e in entities if e.is_threat]
                        matched_errs = []
                        for tp in threat_ps:
                            if deghosted_xys:
                                best = min(float(np.linalg.norm(np.asarray(xy) - tp)) for xy in deghosted_xys)
                                if best <= 220.0:
                                    matched_errs.append(best)
                        wf_cfar_stats = {
                            "mean_dsi_db": round(float(np.mean([pcl_res.dsi_suppression_db, pcl_res2.dsi_suppression_db, pcl_res3.dsi_suppression_db])), 2),
                            "rx1_cfar_dets": float(len(wf1)),
                            "rx2_cfar_dets": float(len(wf2)),
                            "rx3_cfar_dets": float(len(wf3)),
                            "deghosted_targets": float(len(deghosted_xys)),
                            "waveform_recall": round(float(len(matched_errs)) / max(len(threat_ps), 1), 4),
                            "waveform_mean_err_m": round(float(np.mean(matched_errs)), 2) if matched_errs else float("nan"),
                        }

            raw_rx1, raw_rx2, raw_rx3 = [], [], []
            for ent in entities:
                if not ent.is_threat:
                    continue
                for rx_xy, raw_list in ((rx1_xy, raw_rx1), (rx2_xy, raw_rx2), (rx3_xy, raw_rx3)):
                    rb, fd = compute_bistatic_kinematics(ent.positions[step], ent.velocities[step], cfg.ioo_position_m, rx_xy, cfg.ioo_carrier_hz)
                    p_det = compute_pcl_detection_prob(ent.positions[step], ent.rcs_dbsm, cfg.ioo_position_m, rx_xy)
                    if rng.random() < p_det:
                        raw_list.append({"bistatic_range_m": max(0.0, rb + rng.normal(0.0, 24.0)), "bistatic_doppler_hz": fd + rng.normal(0.0, 2.5)})

            for raw_list in (raw_rx1, raw_rx2, raw_rx3):
                if rng.random() < 0.20:
                    raw_list.append({"bistatic_range_m": float(rng.uniform(400.0, 3200.0)), "bistatic_doppler_hz": float(rng.uniform(-90.0, 90.0))})
                rng.shuffle(raw_list)

            pcl_dets_rx1, pcl_dets_rx2, pcl_dets_rx3 = deghost_multistatic_pcl(
                raw_rx1, raw_rx2, raw_rx3, cfg.ioo_position_m, rx1_xy, rx2_xy, rx3_xy, cfg.ioo_carrier_hz, cfg.city_size_m
            )
            tracker.update_pcl_bistatic(pcl_dets_rx1, rx_xy_override=rx1_xy)
            tracker.update_pcl_bistatic(pcl_dets_rx2, rx_xy_override=rx2_xy)
            tracker.update_pcl_bistatic(pcl_dets_rx3, rx_xy_override=rx3_xy)
        confirmed = tracker.finalize_step()

        threat_step_positions = [np.asarray(e.positions[step]) for e in entities if e.is_threat]
        for tr in confirmed:
            if min(float(np.linalg.norm(tr.state[:2] - tp)) for tp in threat_step_positions) > 300.0:
                seen_false_track_ids.add(tr.track_id)

        step_errs = []
        for ent in entities:
            if not ent.is_threat:
                continue
            true_p = np.asarray(ent.positions[step])
            if confirmed:
                best_d = min(float(np.linalg.norm(tr.state[:2] - true_p)) for tr in confirmed)
                if best_d < 220.0:
                    entity_step_errors[ent.entity_id].append(best_d)
                    entity_detected_steps[ent.entity_id] += 1
                    step_errs.append(best_d)
        rmse_timeline.append(float(np.sqrt(np.mean(np.square(step_errs)))) if step_errs else float("nan"))
        step_threat_scores.append(step_scores_entry)

    final_confirmed = [tr for tr in tracker.tracks if tr.confirmed]
    threat_final_positions = [np.asarray(e.positions[-1]) for e in entities if e.is_threat]
    for tr in final_confirmed:
        if min(float(np.linalg.norm(tr.state[:2] - tp)) for tp in threat_final_positions) > 300.0:
            seen_false_track_ids.add(tr.track_id)

    track_summaries = [
        {
            "track_id": tr.track_id,
            "final_xy_m": [round(float(tr.state[0]), 2), round(float(tr.state[1]), 2)],
            "final_vxy_mps": [round(float(tr.state[2]), 2), round(float(tr.state[3]), 2)],
            "speed_mps": round(float(np.hypot(tr.state[2], tr.state[3])), 2),
            "sensor_modes": sorted(list(tr.sensor_modes)),
            "emitter_class": tr.emitter_class,
            "threat_score": round(float(tr.threat_score), 4),
            "ood_score": round(float(tr.ood_score), 4),
            "hits": tr.hits,
            "history_xy": tr.history_xy,
        }
        for tr in final_confirmed
    ]
    rmse_by_entity = {
        eid: round(float(np.sqrt(np.mean(np.square(errs)))), 2) if errs else float("nan")
        for eid, errs in entity_step_errors.items()
    }
    all_errs = [e for errs in entity_step_errors.values() for e in errs]
    overall_rmse = round(float(np.sqrt(np.mean(np.square(all_errs)))), 2) if all_errs else float("nan")
    continuity = {eid: round(cnt / float(cfg.num_steps), 4) for eid, cnt in entity_detected_steps.items()}

    assert sample_pcl_frame is not None
    return CitySimulationReport(
        config=cfg,
        entities=entities,
        confirmed_tracks=track_summaries,
        rmse_by_entity_m=rmse_by_entity,
        overall_position_rmse_m=overall_rmse,
        detection_continuity=continuity,
        false_alarm_tracks=len(seen_false_track_ids),
        avg_dsi_suppression_db=round(float(np.mean(dsi_suppressions)), 2),
        avg_tdoa_error_m=round(float(np.mean(tdoa_errors_m)), 2) if tdoa_errors_m else float("nan"),
        sample_pcl_frame=sample_pcl_frame,
        rmse_timeline_m=rmse_timeline,
        step_threat_scores=step_threat_scores,
        waveform_cfar_stats=wf_cfar_stats,
    )


def run_tdoa_nlos_ablation_suite(num_trials: int = 80, seed: int = 7700) -> Dict:
    cfg = CitySimConfig()
    rng = np.random.default_rng(seed)
    rx5 = list(cfg.rx_positions_m)
    rx4 = rx5[:4]

    def _run_case(rx_list: List[Tuple[float, float]], solver_mode: str, nlos_cnt: int, jitter_ns: float) -> Dict[str, float]:
        errs, gdops, convs = [], [], []
        for t in range(num_trials):
            xy = (float(rng.uniform(700.0, 3300.0)), float(rng.uniform(700.0, 3300.0)))
            snr_db = float(rng.uniform(0.0, 10.0))
            iq_c = generate_iq_window("uav_sar_lfm_radar", snr_db=60.0, rng=rng)
            res = simulate_tdoa_measurement(
                emitter_xy_m=xy,
                rx_positions_m=rx_list,
                base_signal=iq_c,
                fs_hz=cfg.tdoa_fs_hz,
                snr_db=snr_db,
                rng=rng,
                timing_jitter_ns=jitter_ns,
                nlos_count=nlos_cnt,
                nlos_excess_m=cfg.tdoa_nlos_excess_m,
                base_fs_hz=ESM_SAMPLE_RATE_HZ,
                solver_mode=solver_mode,
            )
            err = float(np.linalg.norm(np.asarray(res.estimated_xy_m) - np.asarray(xy)))
            errs.append(err)
            gdops.append(res.gdop)
            convs.append(1.0 if res.converged else 0.0)
        e_arr = np.asarray(errs, dtype=np.float64)
        return {
            "median_err_m": round(float(np.median(e_arr)), 2),
            "mean_err_m": round(float(np.mean(e_arr)), 2),
            "p95_err_m": round(float(np.percentile(e_arr, 95)), 2),
            "mean_gdop": round(float(np.mean(gdops)), 3),
            "conv_rate": round(float(np.mean(convs)), 4),
        }

    scenarios = {"los_0nlos": 0, "harsh_1nlos": 1, "harsh_2nlos": 2}
    configs = [
        ("4stn_lm", rx4, "lm"),
        ("5stn_lm", rx5, "lm"),
        ("5stn_huber", rx5, "huber"),
        ("5stn_huber_loo", rx5, "huber_loo"),
    ]
    ablation_2x2: Dict[str, Dict[str, Dict[str, float]]] = {}
    for s_name, nlos_c in scenarios.items():
        ablation_2x2[s_name] = {}
        for m_name, rx_l, sm in configs:
            ablation_2x2[s_name][m_name] = _run_case(rx_l, sm, nlos_c, jitter_ns=15.0)

    jitter_sweep = {
        f"{int(j)}ns": _run_case(rx5, "huber_loo", 1, jitter_ns=float(j))
        for j in (15, 30, 50, 100)
    }
    return {"num_trials": num_trials, "tdoa_fs_hz": cfg.tdoa_fs_hz, "ablation_2x2": ablation_2x2, "gnss_holdover_jitter_sweep_1nlos": jitter_sweep}
