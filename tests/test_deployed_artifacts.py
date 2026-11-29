from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from passive_shield.config import EVAL_SNR_LEVELS_DB, IQ_LENGTH, SIGNAL_CLASSES
from passive_shield.models.calibration import CosinePrototypeOOD, MultiFrameCalibratorBank
from passive_shield.simulation.signals import generate_iq_window, iq_to_dual_representation

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def _artifacts_ready() -> bool:
    req = [
        MODELS_DIR / "AegisWaveFormer.onnx",
        MODELS_DIR / "AegisWaveFormer_int8.onnx",
        MODELS_DIR / "AegisWaveFormer_ens2.onnx",
        MODELS_DIR / "ood_detector.json",
        MODELS_DIR / "ood_detector_ens2.json",
        MODELS_DIR / "conformal_calibrator.json",
        MODELS_DIR / "conformal_calibrator_ens2.json",
        MODELS_DIR / "multiframe_calibrator.json",
        MODELS_DIR / "multiframe_calibrator_ens2.json",
    ]
    return all(p.exists() for p in req)


@pytest.mark.skipif(not _artifacts_ready(), reason="Deployed Q1 models not exported yet")
def test_deployed_onnx_exact_multik_and_ood_parity():
    from inference_standalone import AegisWaveFormerStandalone

    clf = AegisWaveFormerStandalone(
        onnx_path=MODELS_DIR / "AegisWaveFormer.onnx",
        ood_json_path=MODELS_DIR / "ood_detector.json",
        conformal_json_path=MODELS_DIR / "conformal_calibrator.json",
        multiframe_json_path=MODELS_DIR / "multiframe_calibrator.json",
    )
    bank = MultiFrameCalibratorBank.load(MODELS_DIR / "multiframe_calibrator.json")
    ood = CosinePrototypeOOD.load(MODELS_DIR / "ood_detector.json")

    rng = np.random.default_rng(7777)
    for k_frames in (2, 4, 8, 16):
        bursts_c = []
        for cname in SIGNAL_CLASSES:
            for snr_db in (-10.0, 5.0):
                frames = [generate_iq_window(cname, snr_db=snr_db, rng=rng) for _ in range(k_frames)]
                bursts_c.append(np.stack(frames, axis=0))

        flips = 0
        max_pdiff = 0.0
        max_odiff = 0.0
        for burst_c in bursts_c:
            iq_b = np.empty((k_frames, 2, IQ_LENGTH), dtype=np.float32)
            sp_b = np.empty((k_frames, 2, 64, 64), dtype=np.float32)
            for i in range(k_frames):
                iq_b[i], sp_b[i] = iq_to_dual_representation(burst_c[i])
            lg, emb = clf.session.run(["logits", "embedding"], {"iq": iq_b, "spec": sp_b})

            ref_mf = bank.predict(lg[None, :, :], emb[None, :, :], iq_bursts=iq_b[None, :, :])
            ref_fl, ref_sc = ood.score_burst(emb[None, :, :], lg[None, :, :])
            st = clf.predict_burst(burst_c)

            st_probs = np.array([st["probabilities"][c] for c in SIGNAL_CLASSES], dtype=np.float32)
            ref_probs = ref_mf["probs"][0]
            if int(np.argmax(st_probs)) != int(np.argmax(ref_probs)):
                flips += 1
            max_pdiff = max(max_pdiff, float(np.max(np.abs(st_probs - ref_probs))))
            max_odiff = max(max_odiff, abs(float(st["ood_score"]) - float(ref_sc[0])))
            assert bool(st["is_ood_anomaly"]) == bool(ref_fl[0])

        assert flips == 0, f"K={k_frames} had {flips} class flips between standalone and calibration.py"
        assert max_pdiff < 1e-3, f"K={k_frames} max prob diff={max_pdiff}"
        assert max_odiff < 1e-3, f"K={k_frames} max OOD diff={max_odiff}"


@pytest.mark.skipif(not _artifacts_ready(), reason="Deployed Q1 models not exported yet")
def test_standalone_cli_modes_fp32_int8_ensemble_multiframe(tmp_path):
    for extra in ([], ["--multiframe", "8"], ["--multiframe", "16"], ["--int8"], ["--ensemble"], ["--ensemble", "--multiframe", "8"], ["--ensemble", "--multiframe", "16"]):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "inference_standalone.py"), *extra],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if "{" in ln]
        assert len(lines) == 4, f"Expected 4 self-test JSON lines for {extra}, got {len(lines)}"
        parsed_rows = [json.loads(ln[ln.index("{") :]) for ln in lines]
        assert parsed_rows[0]["predicted_class"] == "uav_sar_lfm_radar" and not parsed_rows[0]["is_ood_anomaly"]
        assert parsed_rows[1]["predicted_class"] == "uav_sar_lfm_radar" and not parsed_rows[1]["is_ood_anomaly"]
        assert parsed_rows[2]["predicted_class"] == "uav_sar_lfm_radar" and not parsed_rows[2]["is_ood_anomaly"]
        assert parsed_rows[3]["predicted_class"] == "UNKNOWN_OOD_THREAT" and parsed_rows[3]["is_ood_anomaly"]
    rng = np.random.default_rng(123)
    burst_file = tmp_path / "burst_k4.npy"
    np.save(burst_file, np.stack([generate_iq_window("fpv_fhss_control", 5.0, rng) for _ in range(4)], axis=0))
    proc_in = subprocess.run(
        [sys.executable, str(ROOT / "inference_standalone.py"), "--input", str(burst_file)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc_in.stdout)
    assert parsed["predicted_class"] == "fpv_fhss_control"
    assert parsed["n_frames_fused"] == 4


@pytest.mark.skipif(not (REPORTS_DIR / "archival_benchmark_report.json").exists(), reason="Archival report not generated yet")
def test_archival_report_completeness_and_unseen_budget():
    rep = json.loads((REPORTS_DIR / "archival_benchmark_report.json").read_text(encoding="utf-8"))
    for key in (
        "stage1_five_seed",
        "stage2_matched_baselines",
        "stage2_external_matched_benchmarks",
        "stage3_ablations",
        "stage4_calibration_multik_zeroshot",
        "stage5_onnx_and_city_shield",
    ):
        assert key in rep
    assert int(rep["unique_unseen_test_samples"]) >= 500_000
    ext = rep["stage2_external_matched_benchmarks"]
    assert "Tampere_DroneRF_10Drones_2G" in ext
    assert "SAAB_SIRS_77GHz_FMCW_Radar" in ext
    assert "INRIA_BladeRF_RFFI_12Dev" in ext
    assert ext["RadChar_Pulsed_Radar"]["models"]["MCLDNN"]["single_frame"]["overall_accuracy"] > 0.65
    assert "tdoa_nlos_ablation" in rep["stage5_onnx_and_city_shield"]


@pytest.mark.skipif(not _artifacts_ready(), reason="Deployed Q1 models not exported yet")
def test_deployed_ens2_exact_multik_parity_and_edge_cases():
    from inference_standalone import _load_predictor

    clf_ens, _ = _load_predictor(ROOT, model_variant="ens2")
    bank_ens = MultiFrameCalibratorBank.load(MODELS_DIR / "multiframe_calibrator_ens2.json")
    ood_ens = CosinePrototypeOOD.load(MODELS_DIR / "ood_detector_ens2.json")

    rng = np.random.default_rng(8888)
    for k_frames in (2, 3, 4, 8, 16):
        flips = 0
        max_pdiff = 0.0
        max_odiff = 0.0
        op_ok, op_tot = 0, 0
        for cname in SIGNAL_CLASSES:
            for snr_db in (-10.0, 5.0):
                burst_c = np.stack([generate_iq_window(cname, snr_db=snr_db, rng=rng) for _ in range(k_frames)], axis=0)
                iq_b = np.empty((k_frames, 2, IQ_LENGTH), dtype=np.float32)
                sp_b = np.empty((k_frames, 2, 64, 64), dtype=np.float32)
                for i in range(k_frames):
                    iq_b[i], sp_b[i] = iq_to_dual_representation(burst_c[i])
                lg, emb = clf_ens.session.run(["logits", "embedding"], {"iq": iq_b, "spec": sp_b})
                ref_mf = bank_ens.predict(lg[None, :, :], emb[None, :, :], iq_bursts=iq_b[None, :, :])
                ref_fl, ref_sc = ood_ens.score_burst(emb[None, :, :], lg[None, :, :])
                st = clf_ens.predict_burst(burst_c)

                st_probs = np.array([st["probabilities"][c] for c in SIGNAL_CLASSES], dtype=np.float32)
                if int(np.argmax(st_probs)) != int(np.argmax(ref_mf["probs"][0])):
                    flips += 1
                max_pdiff = max(max_pdiff, float(np.max(np.abs(st_probs - ref_mf["probs"][0]))))
                max_odiff = max(max_odiff, abs(float(st["ood_score"]) - float(ref_sc[0])))
                assert bool(st["is_ood_anomaly"]) == bool(ref_fl[0])
                assert abs(float(st["ood_threshold"]) - round(ood_ens.resolve_burst_threshold(k_frames), 4)) < 1e-4
                if snr_db >= 0.0:
                    op_tot += 1
                    op_ok += int(st["closed_set_class"] == cname)
        assert flips == 0, f"Ens2 K={k_frames} had {flips} flips"
        assert max_pdiff < 1e-3 and max_odiff < 1e-3
        assert op_ok == op_tot, f"Ens2 K={k_frames} op accuracy dropped: {op_ok}/{op_tot}"

    with pytest.raises(ValueError, match="non-finite"):
        clf_ens.predict(np.full(IQ_LENGTH, np.nan + 0j, dtype=np.complex64))
    with pytest.raises(ValueError, match="at least one"):
        clf_ens.predict_burst([])
    assert ood_ens.resolve_burst_threshold(3) < ood_ens.threshold
    assert ood_ens.resolve_burst_threshold(6) < ood_ens.resolve_burst_threshold(2)
    assert ood_ens.resolve_burst_low_offset(8) > 0.0
    assert ood_ens.resolve_burst_low_offset(6) > 0.0
    assert ood_ens.burst_op_var_ref is not None and ood_ens.burst_op_var_ref > 0.0


@pytest.mark.skipif(not _artifacts_ready(), reason="Deployed Q1 models not exported yet")
def test_deployed_low_snr_burst_ood_specificity_and_op_ood_recall():
    from inference_standalone import _load_predictor
    from passive_shield.evaluation.unseen_stress import generate_unseen_ood_iq

    for variant in ("fp32", "ens2"):
        clf, _ = _load_predictor(ROOT, model_variant=variant)
        ood = CosinePrototypeOOD.load(MODELS_DIR / ("ood_detector_ens2.json" if variant == "ens2" else "ood_detector.json"))
        rng = np.random.default_rng(4242)
        low_flags = []
        for cname in SIGNAL_CLASSES:
            for snr_db in (-10.0, -5.0):
                for _ in range(3):
                    burst = [generate_iq_window(cname, snr_db=snr_db, rng=rng) for _ in range(8)]
                    low_flags.append(bool(clf.predict_burst(burst)["is_ood_anomaly"]))
        assert float(np.mean(low_flags)) <= 0.08, f"{variant} low-SNR K=8 false-OOD too high: {np.mean(low_flags):.3f}"

        # Degenerate persistent emitter: repeating an identical operational ID frame K=16 times must not collapse threshold
        rep_flags = []
        for cname in SIGNAL_CLASSES:
            for snr_db in (5.0, 10.0):
                frame = generate_iq_window(cname, snr_db=snr_db, rng=rng)
                res_rep = clf.predict_burst([frame] * 16)
                iq_1, sp_1 = iq_to_dual_representation(frame)
                lg_1, em_1 = clf.session.run(["logits", "embedding"], {"iq": np.repeat(iq_1[None], 16, axis=0), "spec": np.repeat(sp_1[None], 16, axis=0)})
                ref_fl, ref_sc = ood.score_burst(em_1[None], lg_1[None])
                assert bool(res_rep["is_ood_anomaly"]) == bool(ref_fl[0])
                assert abs(float(res_rep["ood_score"]) - float(ref_sc[0])) < 1e-3
                rep_flags.append(bool(res_rep["is_ood_anomaly"]))
        assert float(np.mean(rep_flags)) <= 0.12, f"{variant} repeated-frame K=16 false-OOD too high: {np.mean(rep_flags):.3f}"

        from sklearn.metrics import roc_auc_score

        id_op_scores = []
        for cname in SIGNAL_CLASSES[1:]:
            for snr_db in (5.0, 10.0):
                burst = [generate_iq_window(cname, snr_db=snr_db, rng=rng) for _ in range(8)]
                id_op_scores.append(float(clf.predict_burst(burst)["ood_score"]))

        struct_flags, ood_flags, ood_scores = [], [], []
        for fam in ("unknown_fmcw_jammer_lpi", "unknown_costas_hopped_radar", "unknown_barrage_swept_jammer"):
            for snr_db in (5.0, 10.0):
                burst = [generate_unseen_ood_iq(fam, snr_db=snr_db, rng=rng) for _ in range(8)]
                res_ood = clf.predict_burst(burst)
                flag = bool(res_ood["is_ood_anomaly"])
                ood_flags.append(flag)
                ood_scores.append(float(res_ood["ood_score"]))
                if fam != "unknown_barrage_swept_jammer":
                    struct_flags.append(flag)
        assert float(np.mean(struct_flags)) >= 0.90, f"{variant} structured K=8 OOD recall too low: {np.mean(struct_flags):.3f}"
        assert float(np.mean(ood_flags)) >= 0.65, f"{variant} operational K=8 OOD recall too low: {np.mean(ood_flags):.3f}"
        auroc_k8 = float(roc_auc_score(
            np.concatenate([np.zeros(len(id_op_scores)), np.ones(len(ood_scores))]),
            np.concatenate([id_op_scores, ood_scores]),
        ))
        assert auroc_k8 >= 0.90, f"{variant} operational K=8 OOD AUROC too low: {auroc_k8:.3f}"
