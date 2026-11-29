from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from inference_standalone import AegisWaveFormerStandalone
from passive_shield.benchmark.onnx_pipeline import export_model_to_onnx
from passive_shield.benchmark.v4_training import (
    apply_physics_domain_randomization_gpu,
    asymmetric_defense_risk_loss,
    energy_margin_oe_loss,
    evidential_dirichlet_loss,
    generate_auxiliary_oe_batch_gpu,
    gpu_iq_to_dual_tensors,
    supervised_contrastive_loss,
)
from passive_shield.config import CitySimConfig, IQ_LENGTH
from passive_shield.models.aegis_waveformer import AegisWaveFormer, FixedComplexSTFT1D, PhysicsHOCAndCycloBranch
from passive_shield.models.calibration import (
    ConformalCalibrator,
    CosinePrototypeOOD,
    MultiFrameCalibratorBank,
    MultiFrameEvidenceCalibrator,
    TemporalEvidenceFuser,
    evidential_dirichlet_from_logits,
)
from passive_shield.simulation.pcl_radar import anisotropic_deep_cfar_2d, compute_bistatic_kinematics
from passive_shield.simulation.signals import generate_iq_window, iq_to_dual_representation
from passive_shield.simulation.tracker import MultiSensorEKFTracker, solve_bistatic_velocity, triangulate_two_bistatic_ranges


def test_v4_physics_76d_branch_and_ablation_flags():
    stft32 = FixedComplexSTFT1D(n_fft=32, hop_length=16, out_frames=64)
    stft128 = FixedComplexSTFT1D(n_fft=128, hop_length=16, out_frames=64)
    phys = PhysicsHOCAndCycloBranch(out_dim=96)

    iq_batch = torch.cat([
        torch.randn(2, 2, IQ_LENGTH),
        torch.ones(1, 2, IQ_LENGTH),
        torch.zeros(1, 2, IQ_LENGTH),
        torch.randn(1, 2, IQ_LENGTH) * 1e-5,
    ], dim=0)
    iq_batch[3, 0, 512] = 100.0

    assert stft32(iq_batch).shape == (5, 2, 32, 64) and torch.all(torch.isfinite(stft32(iq_batch)))
    assert stft128(iq_batch).shape == (5, 2, 128, 64) and torch.all(torch.isfinite(stft128(iq_batch)))
    feats = phys.compute_physics_features(iq_batch)
    assert feats.shape == (5, 76) and torch.all(torch.isfinite(feats))
    assert phys(iq_batch).shape == (5, 96) and torch.all(torch.isfinite(phys(iq_batch)))

    # Verify strict algebraic CFO + phase invariance across ALL 76 physics dimensions
    t_idx = torch.arange(IQ_LENGTH, dtype=torch.float32)
    chirp = torch.exp(1j * (0.25 * t_idx + 0.001 * t_idx * t_idx))
    torch.manual_seed(11)
    rand_cplx = torch.randn(IQ_LENGTH) + 1j * torch.randn(IQ_LENGTH)
    rot = torch.exp(1j * (2.0 * np.pi * 0.14 * t_idx + 0.7))
    b_pair = torch.stack([
        torch.stack([chirp.real, chirp.imag], dim=0),
        torch.stack([(chirp * rot).real, (chirp * rot).imag], dim=0),
        torch.stack([rand_cplx.real, rand_cplx.imag], dim=0),
        torch.stack([(rand_cplx * rot).real, (rand_cplx * rot).imag], dim=0),
    ], dim=0)
    f_pair = phys.compute_physics_features(b_pair)
    assert float(torch.max(torch.abs(f_pair[0] - f_pair[1])).item()) < 1e-4
    assert float(torch.max(torch.abs(f_pair[2] - f_pair[3])).item()) < 1e-4

    # Verify all ablation flags execute cleanly
    sp = torch.randn(2, 2, 64, 64)
    for kwargs in [
        {"use_multiscale_stem": False},
        {"use_tf_nonstat": False},
        {"use_hoc_branch": False},
        {"use_multires_stft": False},
        {"use_psd_branch": False},
    ]:
        m = AegisWaveFormer(num_classes=6, **kwargs).eval()
        out = m(iq_batch[:2], sp)
        assert out.shape == (2, 6) and torch.all(torch.isfinite(out))


def test_dual_manifold_mixture_ood_preserves_low_snr_and_recovers_op_tpr():
    rng = np.random.default_rng(55)
    n_op, n_low, n_ood, d = 300, 300, 150, 24
    y_op = np.repeat(np.arange(6), n_op // 6)
    y_low = np.repeat(np.arange(6), n_low // 6)

    emb_op = np.zeros((n_op, d), dtype=np.float32)
    lg_op = np.full((n_op, 6), -1.0, dtype=np.float32)
    for i in range(n_op):
        emb_op[i, y_op[i] * 3 : y_op[i] * 3 + 3] = 3.0
        lg_op[i, y_op[i]] = 4.5
    emb_op += rng.normal(0.0, 0.15, size=emb_op.shape).astype(np.float32)

    emb_low = np.zeros((n_low, d), dtype=np.float32)
    lg_low = np.full((n_low, 6), -0.3, dtype=np.float32)
    for i in range(n_low):
        emb_low[i, 0:3] = 1.4
        emb_low[i, y_low[i] * 3 : y_low[i] * 3 + 3] += 1.0
        lg_low[i, y_low[i]] = 1.2
    emb_low += rng.normal(0.0, 0.18, size=emb_low.shape).astype(np.float32)

    emb_all = np.concatenate([emb_op, emb_low], axis=0)
    y_all = np.concatenate([y_op, y_low], axis=0)
    lg_all = np.concatenate([lg_op, lg_low], axis=0)
    snr_all = np.concatenate([np.full(n_op, 5.0), np.full(n_low, -10.0)]).astype(np.float32)

    emb_ood = rng.normal(0.0, 0.25, size=(n_ood, d)).astype(np.float32)
    emb_ood[:, 18:24] = 3.0
    lg_ood = rng.normal(-0.5, 0.3, size=(n_ood, 6)).astype(np.float32)

    det = CosinePrototypeOOD(knn_k=10).fit(
        emb_op, y_op, lg_op, temperature=1.0, target_id_percentile=95.0,
        all_snr_embeddings=emb_all, all_snr_labels=y_all, all_snr_logits=lg_all, all_snr_snrs=snr_all, all_snr_percentile=96.0,
    )
    restored = CosinePrototypeOOD.from_dict(det.to_dict())
    assert restored.v4_mixture

    f_low, s_low = restored.is_ood_snr_aware(emb_low[:90] + rng.normal(0, 0.08, size=(90, d)), lg_low[:90])
    f_ood, s_ood = restored.is_ood_snr_aware(emb_ood, lg_ood)
    assert float(np.mean(f_low)) < 0.10, f"Low-SNR ID false OOD too high: {np.mean(f_low):.3f}"
    assert float(np.mean(f_ood)) > 0.95, f"Operational OOD TPR too low: {np.mean(f_ood):.3f}"

    # Burst-level OOD aggregation
    b_flags_id, _ = restored.score_burst(emb_low[:80].reshape(10, 8, d), lg_low[:80].reshape(10, 8, 6))
    b_flags_ood, _ = restored.score_burst(emb_ood[:80].reshape(10, 8, d), lg_ood[:80].reshape(10, 8, 6))
    assert float(np.mean(b_flags_id)) <= 0.10 and float(np.mean(b_flags_ood)) >= 0.90

    # Score-space ensemble serialization and threshold monotonicity
    det2 = CosinePrototypeOOD(knn_k=10).fit(
        emb_op, y_op, lg_op, temperature=1.0, target_id_percentile=95.0,
        all_snr_embeddings=emb_all, all_snr_labels=y_all, all_snr_logits=lg_all, all_snr_snrs=snr_all, all_snr_percentile=95.0,
    )
    ens_ood = CosinePrototypeOOD.build_score_ensemble(
        restored, det2, emb_all, lg_all, emb_all, lg_all, y_all, snr_all, temperature=1.0, target_id_percentile=95.0, all_snr_percentile=95.0
    )
    ens_ood.fit_burst_thresholds(np.concatenate([emb_op[:120].reshape(15, 8, d), emb_op[:120].reshape(15, 8, d)], axis=-1), lg_op[:120].reshape(15, 8, 6), k_list=(2, 4, 8))
    ens_rt = CosinePrototypeOOD.from_dict(ens_ood.to_dict())
    cat_ood = np.concatenate([emb_ood, emb_ood], axis=1)
    f_e, s_e = ens_rt.is_ood_snr_aware(cat_ood, lg_ood)
    assert float(np.mean(f_e)) > 0.95 and ens_rt.ens_splits == (d, d)


def test_exact_multik_and_ood_parity_between_calibration_and_standalone(tmp_path: Path):
    # Regression guard for v3.3 Bug #1: standalone ONNX predict_burst must match MultiFrameCalibratorBank bit-for-bit
    torch.manual_seed(42)
    model = AegisWaveFormer(num_classes=6).eval()
    onnx_p = tmp_path / "model.onnx"
    export_model_to_onnx(model, onnx_p, opset_version=17, verify_parity=True)

    rng = np.random.default_rng(77)
    n_cal, max_k = 120, 8
    iq_val = np.empty((n_cal, max_k, 2, IQ_LENGTH), dtype=np.float32)
    sp_val = np.empty((n_cal, max_k, 2, 64, 64), dtype=np.float32)
    y_val = np.empty(n_cal, dtype=np.int64)
    for i in range(n_cal):
        c = i % 6
        y_val[i] = c
        snr = -10.0 if (i % 2 == 0) else 6.0
        for k in range(max_k):
            iq_c = generate_iq_window(["ambient_noise", "urban_clutter_5g_wifi", "commercial_uav_ofdm", "fpv_fhss_control", "uav_sar_lfm_radar", "aircraft_pulse_doppler"][c], snr, rng)
            iq_val[i, k], sp_val[i, k] = iq_to_dual_representation(iq_c)

    with torch.no_grad():
        emb_f = model.extract_embedding(
            torch.from_numpy(iq_val.reshape(-1, 2, IQ_LENGTH)),
            torch.from_numpy(sp_val.reshape(-1, 2, 64, 64)),
        )
        lg_f = model.head(emb_f).numpy()
        emb_np = emb_f.numpy()

    lg_seq = lg_f.reshape(n_cal, max_k, 6)
    emb_seq = emb_np.reshape(n_cal, max_k, -1)
    y_rep = np.repeat(y_val, max_k)
    snr_rep = np.repeat(np.where((np.arange(n_cal) % 2) == 0, -10.0, 6.0), max_k).astype(np.float32)
    op_m = snr_rep >= 0.0

    ood = CosinePrototypeOOD(knn_k=8).fit(
        emb_np[op_m], y_rep[op_m], lg_f[op_m], temperature=1.15,
        all_snr_embeddings=emb_np, all_snr_labels=y_rep, all_snr_logits=lg_f, all_snr_snrs=snr_rep,
    )
    ood.fit_burst_thresholds(emb_seq, lg_seq, k_list=(2, 4, 8))
    ood_p = tmp_path / "ood.json"
    ood.save(ood_p)

    marg = np.full(6, 1.0 / 6.0, dtype=np.float64)
    cals = {
        kf: MultiFrameEvidenceCalibrator(c_reg=0.5, use_mlp=False).fit(
            lg_seq[:, :kf, :], emb_seq[:, :kf, :], y_val,
            base_temperature=1.15, class_marginals=marg, val_iq_bursts=iq_val[:, :kf, :, :],
        )
        for kf in (2, 4, 8)
    }
    bank = MultiFrameCalibratorBank(cals, base_temperature=1.15, class_marginals=marg)
    mf_p = tmp_path / "mf.json"
    bank.save(mf_p)

    standalone = AegisWaveFormerStandalone(onnx_p, ood_p, multiframe_json_path=mf_p)
    for kf in (2, 4, 8):
        flips = 0
        max_p_diff = 0.0
        max_ood_diff = 0.0
        for b_i in range(18):
            iq_win_c = [iq_val[b_i, k, 0] + 1j * iq_val[b_i, k, 1] for k in range(kf)]
            res_st = standalone.predict_burst(iq_win_c)
            ref_mf = bank.predict(lg_seq[b_i : b_i + 1, :kf], emb_seq[b_i : b_i + 1, :kf], iq_bursts=iq_val[b_i : b_i + 1, :kf])
            ref_ood_f, ref_ood_s = ood.score_burst(emb_seq[b_i : b_i + 1, :kf], lg_seq[b_i : b_i + 1, :kf])

            st_probs = np.array([res_st["probabilities"][c] for c in ["ambient_noise", "urban_clutter_5g_wifi", "commercial_uav_ofdm", "fpv_fhss_control", "uav_sar_lfm_radar", "aircraft_pulse_doppler"]])
            max_p_diff = max(max_p_diff, float(np.max(np.abs(st_probs - ref_mf["probs"][0]))))
            max_ood_diff = max(max_ood_diff, abs(res_st["ood_score"] - float(ref_ood_s[0])))
            if int(np.argmax(st_probs)) != int(ref_mf["preds"][0]):
                flips += 1
            assert res_st["is_ood_anomaly"] == bool(ref_ood_f[0])
        assert flips == 0, f"Class flips detected at K={kf}: {flips}"
        assert max_p_diff < 5e-4, f"Probability mismatch at K={kf}: {max_p_diff}"
        assert max_ood_diff < 5e-3, f"Burst OOD mismatch at K={kf}: {max_ood_diff}"


def test_v4_losses_dr_oe_and_conformal():
    iq_b = torch.randn(32, 2, IQ_LENGTH)
    y_b = torch.randint(0, 6, (32,))
    snr_b = torch.linspace(-12.0, 15.0, 32)
    aug_c = apply_physics_domain_randomization_gpu(iq_b, y_b, noise_class_idx=0, strength=1.0)
    assert aug_c.shape == (32, IQ_LENGTH) and torch.all(torch.isfinite(aug_c.real))
    oe_c = generate_auxiliary_oe_batch_gpu(aug_c, y_b, n_oe=18, snrs_id=snr_b)
    assert oe_c.shape == (18, IQ_LENGTH) and torch.all(torch.isfinite(oe_c.real))

    logits = torch.randn(32, 6, requires_grad=True)
    oe_logits = torch.randn(18, 6, requires_grad=True)
    emb = torch.randn(32, 96, requires_grad=True)
    loss = (
        evidential_dirichlet_loss(logits, y_b, 6, 0.1)
        + supervised_contrastive_loss(emb, y_b)
        + asymmetric_defense_risk_loss(logits, y_b, snrs=snr_b)
        + energy_margin_oe_loss(logits, oe_logits, id_snrs=snr_b)
    )
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None and oe_logits.grad is not None

    rng = np.random.default_rng(77)
    iq_c = generate_iq_window("uav_sar_lfm_radar", snr_db=5.0, rng=rng)
    iq_ref, sp_ref = iq_to_dual_representation(iq_c)
    iq_g, sp_g = gpu_iq_to_dual_tensors(torch.from_numpy(iq_c[None, :]), torch.hann_window(64, periodic=True))
    assert float(np.max(np.abs(iq_ref - iq_g[0].numpy()))) < 1e-5
    assert float(np.max(np.abs(sp_ref - sp_g[0].numpy()))) < 1e-4

    # Conformal coverage check
    y_v, y_t = rng.integers(0, 6, 1000), rng.integers(0, 6, 2000)
    def _mk(y):
        lg = rng.normal(0.0, 1.2, size=(len(y), 6))
        lg[np.arange(len(y) // 2), y[: len(y) // 2]] += 4.5
        lg[np.arange(len(y) // 2, len(y)), y[len(y) // 2 :]] += 0.9
        p = np.exp(lg - np.max(lg, axis=1, keepdims=True))
        return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)
    res = ConformalCalibrator(0.05).fit(_mk(y_v), y_v).evaluate(_mk(y_t), y_t)
    assert res["empirical_set_coverage"] >= 0.93


def test_imm_kalman_and_deep_cfar_and_temporal_fuser():
    cfg = CitySimConfig()
    rx1, rx2, rx3 = cfg.rx_positions_m[1], cfg.rx_positions_m[2], cfg.rx_positions_m[0]
    true_xy, true_vxy = (2250.0, 1850.0), (-28.5, 21.0)
    fds = [compute_bistatic_kinematics(true_xy, true_vxy, cfg.ioo_position_m, rx, cfg.ioo_carrier_hz)[1] for rx in (rx1, rx2, rx3)]
    est_v = solve_bistatic_velocity(true_xy, cfg.ioo_position_m, list(zip((rx1, rx2, rx3), fds)), cfg.ioo_carrier_hz)
    assert est_v is not None and np.hypot(est_v[0] - true_vxy[0], est_v[1] - true_vxy[1]) < 1e-3

    rdm = np.zeros((64, 128), dtype=np.float64)
    r_axis = np.arange(128, dtype=np.float64) * 37.5
    d_axis = np.fft.fftshift(np.fft.fftfreq(64, d=0.16 / 64.0))
    rdm[50, 45] = 24.0
    rdm[32, 10:90] = 28.0
    dets = anisotropic_deep_cfar_2d(rdm, r_axis, d_axis, threshold_db=11.8, min_doppler_notch_hz=7.0)
    assert (50, 45) in {(d.doppler_bin, d.range_bin) for d in dets}
    assert all(d.doppler_bin != 32 for d in dets)

    rng = np.random.default_rng(42)
    y = rng.integers(0, 6, 300)
    lg = rng.normal(0.0, 1.35, size=(300, 8, 6)).astype(np.float32)
    for i in range(300):
        lg[i, :, y[i]] += 1.65
    r1 = TemporalEvidenceFuser.fuse_burst_logits(lg[:, :1, :])
    r8 = TemporalEvidenceFuser.fuse_burst_logits(lg)
    assert float(np.mean(r8["preds"] == y)) > float(np.mean(r1["preds"] == y)) + 0.10
