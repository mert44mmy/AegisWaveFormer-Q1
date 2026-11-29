from __future__ import annotations

import numpy as np
import pytest

from passive_shield.config import CitySimConfig, ESM_SAMPLE_RATE_HZ, IQ_LENGTH, OOD_CLASS_NAME, SIGNAL_CLASSES, TDOA_SAMPLE_RATE_HZ
from passive_shield.simulation.city_scenario import run_city_shield_simulation, run_tdoa_nlos_ablation_suite
from passive_shield.simulation.esm_tdoa import (
    _fractional_delay,
    gcc_phat_delay_samples,
    simulate_tdoa_measurement,
    solve_tdoa_position,
)
from passive_shield.simulation.pcl_radar import (
    PCLTargetEcho,
    ca_cfar_2d,
    compute_bistatic_kinematics,
    compute_pcl_bistatic_snr_db,
    simulate_pcl_frame,
)
from passive_shield.simulation.signals import extract_rf_handcrafted_features, generate_iq_window, iq_to_dual_representation
from passive_shield.simulation.tracker import MultiSensorEKFTracker, triangulate_two_bistatic_ranges


def test_dual_rate_config_and_signal_classes_unit_rms():
    assert ESM_SAMPLE_RATE_HZ == 2_048_000.0
    assert TDOA_SAMPLE_RATE_HZ == 16_384_000.0
    rng = np.random.default_rng(7)
    for cls in SIGNAL_CLASSES + [OOD_CLASS_NAME]:
        iq = generate_iq_window(cls, snr_db=5.0, rng=rng)
        assert iq.shape == (IQ_LENGTH,) and np.iscomplexobj(iq) and np.all(np.isfinite(iq))
        assert abs(float(np.sqrt(np.mean(np.abs(iq) ** 2))) - 1.0) < 1e-3
        iq2, sp2 = iq_to_dual_representation(iq)
        assert iq2.shape == (2, IQ_LENGTH) and sp2.shape == (2, 64, 64)
        feats = extract_rf_handcrafted_features(iq)
        assert feats.shape == (32,) and np.all(np.isfinite(feats))

    # True M42 = E[|x|^4] must make C42 vanish for constant-modulus PSK
    n = 4096
    qpsk = np.exp(1j * (np.pi / 4.0 + (np.pi / 2.0) * np.random.default_rng(9).integers(0, 4, size=n)))
    feats_qpsk = extract_rf_handcrafted_features(qpsk.astype(np.complex64))
    assert abs(float(feats_qpsk[7]) - 1.0) < 0.05

    # Civilian single-carrier clutter diversity mode
    iq_civ = generate_iq_window("urban_clutter_5g_wifi", snr_db=8.0, rng=rng, civilian_single_carrier_prob=1.0)
    assert iq_civ.shape == (IQ_LENGTH,) and np.all(np.isfinite(iq_civ))
    assert abs(float(np.sqrt(np.mean(np.abs(iq_civ) ** 2))) - 1.0) < 1e-3


def test_signal_determinism_and_unknown_class():
    iq1 = generate_iq_window("uav_sar_lfm_radar", snr_db=0.0, rng=np.random.default_rng(123))
    iq2 = generate_iq_window("uav_sar_lfm_radar", snr_db=0.0, rng=np.random.default_rng(123))
    np.testing.assert_allclose(iq1, iq2, atol=1e-6)
    with pytest.raises(ValueError):
        generate_iq_window("nonexistent_waveform", snr_db=5.0, rng=np.random.default_rng(1))


def test_tdoa_los_and_nlos_huber_mitigation():
    cfg = CitySimConfig()
    rng = np.random.default_rng(55)
    base_sig = generate_iq_window("uav_sar_lfm_radar", snr_db=20.0, rng=rng)
    true_xy = (1850.0, 2300.0)
    res_los = simulate_tdoa_measurement(
        emitter_xy_m=true_xy, rx_positions_m=cfg.rx_positions_m, base_signal=base_sig,
        fs_hz=TDOA_SAMPLE_RATE_HZ, snr_db=12.0, rng=rng, timing_jitter_ns=10.0, nlos_prob=0.0,
    )
    assert res_los.converged
    assert float(np.hypot(res_los.estimated_xy_m[0] - true_xy[0], res_los.estimated_xy_m[1] - true_xy[1])) < 50.0

    # With 5 stations, leave-one-out consensus eliminates a +180 m single-station NLOS outlier on any receiver (including station 0)
    rx5 = np.asarray(cfg.rx_positions_m, dtype=np.float64)
    dists5 = np.linalg.norm(rx5 - np.asarray(true_xy)[None, :], axis=1)
    dr_base = dists5[1:] - dists5[0]
    dr_nlos = dr_base.copy()
    dr_nlos[1] += 180.0
    res_mit = solve_tdoa_position(rx5, dr_nlos, huber_delta_m=25.0)
    err_mit = float(np.hypot(res_mit.estimated_xy_m[0] - true_xy[0], res_mit.estimated_xy_m[1] - true_xy[1]))
    assert res_mit.nlos_mitigated
    assert err_mit < 5.0, f"5-station leave-one-out failed to eliminate NLOS outlier: {err_mit:.1f} m"

    dr_nlos_ref = dr_base - 120.0
    res_ref = solve_tdoa_position(rx5, dr_nlos_ref, huber_delta_m=25.0)
    err_ref = float(np.hypot(res_ref.estimated_xy_m[0] - true_xy[0], res_ref.estimated_xy_m[1] - true_xy[1]))
    assert res_ref.nlos_mitigated
    assert err_ref < 5.0, f"5-station leave-one-out failed on reference station 0 NLOS: {err_ref:.1f} m"

    with pytest.raises(ValueError):
        solve_tdoa_position(np.array([[0.0, 0.0], [100.0, 0.0]]), np.array([10.0]))


def test_pcl_eca_clutter_cancellation_and_target_recovery():
    cfg = CitySimConfig()
    rng = np.random.default_rng(88)
    rx_xy = cfg.rx_positions_m[cfg.pcl_rx_index]
    tgt = PCLTargetEcho("TEST-STEALTH-UAV", (2100.0, 1800.0), (-30.0, 25.0), 1.0, 50.0)
    true_rb, true_fd = compute_bistatic_kinematics(tgt.position_m, tgt.velocity_mps, cfg.ioo_position_m, rx_xy, cfg.ioo_carrier_hz)
    frame = simulate_pcl_frame([tgt], cfg.ioo_position_m, rx_xy, cfg.ioo_carrier_hz, rng=rng, dsi_power_db=42.0, clutter_power_db=28.0)
    assert frame.dsi_suppression_db > 28.0
    assert any(abs(d.bistatic_range_m - true_rb) < 160.0 and abs(d.bistatic_doppler_hz - true_fd) < 16.0 for d in frame.detections)


def test_bistatic_triangulation_and_ekf_outlier_gating():
    cfg = CitySimConfig()
    rx1, rx2 = cfg.rx_positions_m[1], cfg.rx_positions_m[2]
    true_xy = (2400.0, 1600.0)
    rb1, _ = compute_bistatic_kinematics(true_xy, (0.0, 0.0), cfg.ioo_position_m, rx1, cfg.ioo_carrier_hz)
    rb2, _ = compute_bistatic_kinematics(true_xy, (0.0, 0.0), cfg.ioo_position_m, rx2, cfg.ioo_carrier_hz)
    est = triangulate_two_bistatic_ranges(cfg.ioo_position_m, rx1, rx2, rb1, rb2, cfg.city_size_m)
    assert est is not None and np.hypot(est[0] - true_xy[0], est[1] - true_xy[1]) < 30.0

    tracker = MultiSensorEKFTracker(dt_s=0.5, ioo_xy=cfg.ioo_position_m, pcl_rx_xy=rx1, carrier_hz=cfg.ioo_carrier_hz)
    p, v = np.array([1500.0, 1500.0]), np.array([25.0, 15.0])
    for _ in range(10):
        tracker.predict()
        tracker.update_esm_tdoa([{"xy": tuple(p), "class_name": "uav_sar_lfm_radar", "threat_score": 0.95}])
        rb, fd = compute_bistatic_kinematics(tuple(p), tuple(v), cfg.ioo_position_m, rx1, cfg.ioo_carrier_hz)
        tracker.update_pcl_bistatic([{"bistatic_range_m": rb, "bistatic_doppler_hz": fd}, {"bistatic_range_m": rb + 1800.0, "bistatic_doppler_hz": fd - 120.0}])
        confirmed = tracker.finalize_step()
        p = p + v * 0.5
    assert len(confirmed) == 1 and tracker.rejected_outliers >= 5
    assert float(np.linalg.norm(confirmed[0].state[:2] - (p - v * 0.5))) < 35.0


def test_full_city_simulation_and_ood_forwarding():
    report = run_city_shield_simulation(cfg=CitySimConfig(num_steps=60, seed=202), classifier_fn=None)
    assert report.false_alarm_tracks == 0 and report.overall_position_rmse_m < 65.0
    assert report.detection_continuity["UAV-SAR-01"] > 0.70
    assert report.detection_continuity["FPV-SCOUT-03"] > 0.70
    assert report.detection_continuity["STEALTH-UAV-02"] >= 0.35

    rep_ood = run_city_shield_simulation(cfg=CitySimConfig(num_steps=35, seed=303), classifier_fn=None, ood_threshold=1.65, include_ood_jammer=True)
    assert rep_ood.false_alarm_tracks == 0 and rep_ood.detection_continuity["OOD-JAMMER-04"] > 0.70
    assert any(t["emitter_class"] == OOD_CLASS_NAME and t["ood_score"] >= 1.65 for t in rep_ood.confirmed_tracks)


def test_gcc_phat_phase_invariance_and_cfar_edges():
    rng = np.random.default_rng(17)
    sig = generate_iq_window("uav_sar_lfm_radar", snr_db=18.0, rng=rng)
    base_delayed = _fractional_delay(sig, 17.35)
    for phi in (0.0, np.pi / 2.0, np.pi, -3.0 * np.pi / 4.0):
        assert abs(gcc_phat_delay_samples(sig, base_delayed * np.exp(1j * phi)) - 17.35) < 0.35

    rdm = np.zeros((64, 128), dtype=np.float64)
    r_axis = np.arange(128, dtype=np.float64) * 37.5
    d_axis = np.fft.fftshift(np.fft.fftfreq(64, d=0.16 / 64.0))
    rdm[2, 40] = rdm[61, 60] = rdm[50, 45] = 25.0
    det_bins = {(d.doppler_bin, d.range_bin) for d in ca_cfar_2d(rdm, r_axis, d_axis, guard_d=2, guard_r=2, train_d=3, train_r=3, threshold_db=12.0)}
    assert {(2, 40), (61, 60), (50, 45)}.issubset(det_bins)

    # Verify physical R^-4 and 1.0*RCS bistatic SNR scaling
    s_near = compute_pcl_bistatic_snr_db((1500.0, 2000.0), 0.0, (0.0, 2000.0), (3000.0, 2000.0))
    s_far = compute_pcl_bistatic_snr_db((3000.0, 2000.0), 0.0, (0.0, 2000.0), (0.0, 2000.0))
    assert abs((s_near - s_far) - 20.0 * np.log10(4.0)) < 0.05

    # Verify linear fractional delay has zero circular wrap-around
    pulse = np.zeros(256, dtype=np.complex128)
    pulse[-16:] = 1.0
    delayed_p = _fractional_delay(pulse, 20.0)
    assert float(np.max(np.abs(delayed_p[:32]))) < 0.05

    # Verify TDOA 2x2 NLOS ablation runs cleanly with sufficient Monte Carlo sample size
    abl = run_tdoa_nlos_ablation_suite(num_trials=40, seed=7701)
    assert abl["ablation_2x2"]["harsh_1nlos"]["5stn_huber_loo"]["median_err_m"] < abl["ablation_2x2"]["harsh_1nlos"]["4stn_lm"]["median_err_m"]
