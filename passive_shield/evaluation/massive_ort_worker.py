from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from passive_shield.config import BENIGN_CLASS_IDS, THREAT_CLASS_IDS
from passive_shield.evaluation.unseen_stress import (
    iter_unseen_harsh_chunks,
    iter_unseen_ood_chunks,
    iter_unseen_standard_chunks,
    run_randomized_city_scenario,
)
from passive_shield.models.calibration import CosinePrototypeOOD, compute_ece, evaluate_ood_detection, softmax_np
from passive_shield.simulation.city_scenario import run_tdoa_nlos_ablation_suite


def _make_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _eval_onnx_on_stream(
    sess: ort.InferenceSession,
    ood_detector: CosinePrototypeOOD,
    chunk_iter,
    has_emb: bool,
    batch_size: int = 512,
) -> Dict[str, Any]:
    probs_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    snrs_all: List[np.ndarray] = []
    ood_all: List[np.ndarray] = []
    ood_flags_all: List[np.ndarray] = []

    t0 = time.perf_counter()
    total_samples = 0
    for chunk in chunk_iter:
        n = len(chunk.labels)
        total_samples += n
        for i in range(0, n, batch_size):
            feed = {"iq": chunk.iq[i : i + batch_size], "spec": chunk.spec[i : i + batch_size]}
            if has_emb:
                logits, emb = sess.run(["logits", "embedding"], feed)
                flags, ood_s = ood_detector.is_ood_snr_aware(emb, logits, temperature=ood_detector.temperature)
            else:
                logits = sess.run(["logits"], feed)[0]
                ood_s = np.zeros(len(logits), dtype=np.float32)
                flags = np.zeros(len(logits), dtype=bool)
            probs_all.append(softmax_np(logits, temperature=ood_detector.temperature))
            ood_all.append(ood_s.astype(np.float32))
            ood_flags_all.append(flags.astype(bool))
        labels_all.append(chunk.labels)
        snrs_all.append(chunk.snrs)

    infer_s = time.perf_counter() - t0
    probs_np = np.concatenate(probs_all, axis=0)
    labels_np = np.concatenate(labels_all, axis=0)
    snrs_np = np.concatenate(snrs_all, axis=0)
    ood_np = np.concatenate(ood_all, axis=0)
    flags_np = np.concatenate(ood_flags_all, axis=0)
    preds = np.argmax(probs_np, axis=1)

    op_mask = snrs_np >= 0.0
    low_mask = snrs_np <= -5.0
    is_true_threat = np.isin(labels_np, THREAT_CLASS_IDS)
    is_pred_threat = np.isin(preds, THREAT_CLASS_IDS)
    is_true_benign = np.isin(labels_np, BENIGN_CLASS_IDS)

    return {
        "n_samples": int(total_samples),
        "inference_only_sec": round(infer_s, 3),
        "sustained_sps": round(total_samples / max(infer_s, 1e-6), 1),
        "overall_accuracy": round(float(np.mean(preds == labels_np)), 4),
        "macro_f1": round(float(f1_score(labels_np, preds, average="macro")), 4),
        "op_accuracy": round(float(np.mean(preds[op_mask] == labels_np[op_mask])), 4),
        "low_snr_accuracy": round(float(np.mean(preds[low_mask] == labels_np[low_mask])), 4),
        "operational_threat_miss_rate": round(float(np.mean(~is_pred_threat[is_true_threat & op_mask])), 4) if np.any(is_true_threat & op_mask) else 0.0,
        "operational_false_alarm_rate": round(float(np.mean(is_pred_threat[is_true_benign & op_mask])), 4) if np.any(is_true_benign & op_mask) else 0.0,
        "ece": round(compute_ece(probs_np, labels_np), 4),
        "id_low_snr_false_ood_rate": round(float(np.mean(flags_np[low_mask])), 4) if np.any(low_mask) else 0.0,
        "id_op_false_ood_rate": round(float(np.mean(flags_np[op_mask])), 4) if np.any(op_mask) else 0.0,
        "ood_scores": ood_np,
        "snrs": snrs_np,
    }


def run_massive_onnx_and_mc(cfg: Dict[str, Any]) -> Dict[str, Any]:
    fp32_path = Path(cfg["fp32_onnx_path"])
    int8_path = Path(cfg["int8_onnx_path"])
    ood_detector = CosinePrototypeOOD.load(Path(cfg["ood_detector_path"]))

    sess_fp32 = _make_session(fp32_path)
    has_emb_fp32 = "embedding" in {o.name for o in sess_fp32.get_outputs()}

    std_per_cls = int(cfg.get("std_per_class", 16800))
    harsh_per_cls = int(cfg.get("harsh_per_class", 4200))
    ood_per_fam = int(cfg.get("ood_per_family", 7000))

    std_fp32 = _eval_onnx_on_stream(
        sess_fp32, ood_detector,
        iter_unseen_standard_chunks(samples_per_class=std_per_cls, chunk_size=4200, seed=900_000, include_features=False),
        has_emb=has_emb_fp32,
    )
    harsh_fp32 = _eval_onnx_on_stream(
        sess_fp32, ood_detector,
        iter_unseen_harsh_chunks(samples_per_class=harsh_per_cls, chunk_size=4200, seed=950_000, include_features=False),
        has_emb=has_emb_fp32,
    )

    def _eval_ood_stream(sess: ort.InferenceSession, has_emb: bool, channel_mode: str = "standard"):
        if not has_emb:
            return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
        sc_l, snr_l, fl_l = [], [], []
        seed_base = 980_000 if channel_mode == "standard" else 985_000
        for chunk, _ in iter_unseen_ood_chunks(
            samples_per_family=ood_per_fam, chunk_size=5000, seed=seed_base, include_features=False, channel_mode=channel_mode
        ):
            for i in range(0, len(chunk.labels), 512):
                logits, emb = sess.run(["logits", "embedding"], {"iq": chunk.iq[i : i + 512], "spec": chunk.spec[i : i + 512]})
                flags, ood_s = ood_detector.is_ood_snr_aware(emb, logits, temperature=ood_detector.temperature)
                sc_l.append(ood_s)
                fl_l.append(flags)
            snr_l.append(chunk.snrs)
        return np.concatenate(sc_l), np.concatenate(snr_l), np.concatenate(fl_l)

    ood_s_np, ood_snr_np, ood_flags_np = _eval_ood_stream(sess_fp32, has_emb_fp32, "standard")
    ood_std_all = evaluate_ood_detection(std_fp32["ood_scores"], ood_s_np)
    ood_std_op = evaluate_ood_detection(std_fp32["ood_scores"][std_fp32["snrs"] >= 0.0], ood_s_np[ood_snr_np >= 0.0])
    ood_std_op["snr_aware_op_tpr"] = round(float(np.mean(ood_flags_np[ood_snr_np >= 0.0])), 4)

    ood_hs_np, ood_hsnr_np, ood_hfl_np = _eval_ood_stream(sess_fp32, has_emb_fp32, "harsh")
    ood_harsh_all = evaluate_ood_detection(harsh_fp32["ood_scores"], ood_hs_np)
    ood_harsh_op = evaluate_ood_detection(harsh_fp32["ood_scores"][harsh_fp32["snrs"] >= 0.0], ood_hs_np[ood_hsnr_np >= 0.0])
    ood_harsh_op["snr_aware_op_tpr"] = round(float(np.mean(ood_hfl_np[ood_hsnr_np >= 0.0])), 4)

    sess_int8 = _make_session(int8_path)
    has_emb_int8 = "embedding" in {o.name for o in sess_int8.get_outputs()}
    std_int8 = _eval_onnx_on_stream(
        sess_int8, ood_detector,
        iter_unseen_standard_chunks(samples_per_class=std_per_cls, chunk_size=4200, seed=900_000, include_features=False),
        has_emb=has_emb_int8,
    )
    harsh_int8 = _eval_onnx_on_stream(
        sess_int8, ood_detector,
        iter_unseen_harsh_chunks(samples_per_class=harsh_per_cls, chunk_size=4200, seed=950_000, include_features=False),
        has_emb=has_emb_int8,
    )
    i8_s, i8_snr, i8_fl = _eval_ood_stream(sess_int8, has_emb_int8, "standard")
    int8_ood_all_m = evaluate_ood_detection(std_int8["ood_scores"], i8_s)
    int8_ood_op_m = evaluate_ood_detection(std_int8["ood_scores"][std_int8["snrs"] >= 0.0], i8_s[i8_snr >= 0.0])
    int8_ood_op_m["snr_aware_op_tpr"] = round(float(np.mean(i8_fl[i8_snr >= 0.0])), 4)

    i8_hs, i8_hsnr, i8_hfl = _eval_ood_stream(sess_int8, has_emb_int8, "harsh")
    int8_ood_harsh_all = evaluate_ood_detection(harsh_int8["ood_scores"], i8_hs)
    int8_ood_harsh_op = evaluate_ood_detection(harsh_int8["ood_scores"][harsh_int8["snrs"] >= 0.0], i8_hs[i8_hsnr >= 0.0])
    int8_ood_harsh_op["snr_aware_op_tpr"] = round(float(np.mean(i8_hfl[i8_hsnr >= 0.0])), 4)

    rng = np.random.default_rng(12345)
    f_b1 = {"iq": rng.standard_normal((1, 2, 1024)).astype(np.float32), "spec": rng.standard_normal((1, 2, 64, 64)).astype(np.float32)}
    f_b256 = {"iq": rng.standard_normal((256, 2, 1024)).astype(np.float32), "spec": rng.standard_normal((256, 2, 64, 64)).astype(np.float32)}

    def _bench_sess(s: ort.InferenceSession) -> Dict[str, float]:
        for _ in range(20):
            _ = s.run(["logits"], f_b1)
        b1_lat = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = s.run(["logits"], f_b1)
            b1_lat.append((time.perf_counter() - t0) * 1000.0)
        for _ in range(5):
            _ = s.run(["logits"], f_b256)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = s.run(["logits"], f_b256)
        dt = time.perf_counter() - t0
        arr = np.asarray(b1_lat)
        return {
            "b1_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "b1_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "b256_sps": round((20 * 256) / max(dt, 1e-6), 1),
        }

    mc_runs = int(cfg.get("mc_runs", 100))
    harsh_mc_runs = int(cfg.get("harsh_mc_runs", 30))

    def live_onnx_clf(iq_2ch: np.ndarray, spec_2ch: np.ndarray):
        logits, emb = sess_fp32.run(["logits", "embedding"], {"iq": iq_2ch[None, ...], "spec": spec_2ch[None, ...]})
        _, ood_s_arr = ood_detector.is_ood_snr_aware(emb, logits, temperature=ood_detector.temperature)
        probs = softmax_np(logits, temperature=ood_detector.temperature)[0]
        return int(np.argmax(probs)), float(np.sum(probs[list(THREAT_CLASS_IDS)])), float(ood_s_arr[0])

    mc_results = [
        run_randomized_city_scenario(
            seed=5000 + i,
            classifier_fn=live_onnx_clf,
            ood_threshold=ood_detector.threshold,
            include_ood_jammer=(i % 2 == 1),
            harsh_esm_channel=False,
            verify_waveform_pcl=(i < 12),
        )
        for i in range(mc_runs)
    ]
    harsh_mc_results = [
        run_randomized_city_scenario(
            seed=6000 + i,
            classifier_fn=live_onnx_clf,
            ood_threshold=ood_detector.threshold,
            include_ood_jammer=(i % 2 == 1),
            harsh_esm_channel=True,
            verify_waveform_pcl=False,
        )
        for i in range(harsh_mc_runs)
    ]

    def _profile_onnx_layers(onnx_p: Path, n_runs: int = 80) -> Dict[str, Any]:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        opts.enable_profiling = True
        sess_p = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
        for _ in range(10):
            _ = sess_p.run(["logits"], f_b1)
        for _ in range(n_runs):
            _ = sess_p.run(["logits"], f_b1)
        prof_path = Path(sess_p.end_profiling())
        buckets = {
            "iq_stream": 0.0,
            "stft_branch": 0.0,
            "spec_psd": 0.0,
            "hoc_physics": 0.0,
            "fusion_conformer_head": 0.0,
            "other_runtime": 0.0,
        }
        try:
            events = json.loads(prof_path.read_text(encoding="utf-8"))
            for ev in events:
                if ev.get("cat") != "Node":
                    continue
                name = str(ev.get("name", "")).lower()
                dur_ms = float(ev.get("dur", 0.0)) / (1000.0 * float(n_runs + 10))
                if any(k in name for k in ("ms_stem", "c_stem", "iq_b", "constell")):
                    buckets["iq_stream"] += dur_ms
                elif "stft_" in name:
                    buckets["stft_branch"] += dur_ms
                elif any(k in name for k in ("sp_stem", "sp_b", "sp_freq", "psd_encoder")):
                    buckets["spec_psd"] += dur_ms
                elif "physics_branch" in name:
                    buckets["hoc_physics"] += dur_ms
                elif any(k in name for k in ("gate_net", "fuse_proj", "global_film", "conformer", "final_norm", "attn_pool", "embed_proj", "head")):
                    buckets["fusion_conformer_head"] += dur_ms
                else:
                    buckets["other_runtime"] += dur_ms
        finally:
            if prof_path.exists():
                prof_path.unlink(missing_ok=True)
        tot = max(sum(buckets.values()), 1e-6)
        return {
            k: {"ms": round(v, 3), "pct": round(100.0 * v / tot, 1)}
            for k, v in buckets.items()
        }

    wf_mc_runs = int(cfg.get("waveform_mc_runs", 20))
    wf_mc_results = [
        run_randomized_city_scenario(
            seed=7000 + i,
            classifier_fn=live_onnx_clf,
            ood_threshold=ood_detector.threshold,
            include_ood_jammer=(i % 2 == 1),
            harsh_esm_channel=False,
            use_full_waveform_pcl=True,
        )
        for i in range(wf_mc_runs)
    ]
    tdoa_ablation = run_tdoa_nlos_ablation_suite(num_trials=80, seed=7700)
    layer_profile = _profile_onnx_layers(fp32_path)

    def _agg_mc(runs: List[Dict]) -> Dict[str, Any]:
        rm = [r["overall_rmse_m"] for r in runs if np.isfinite(r["overall_rmse_m"])]
        srm = [r["stealth_rmse_m"] for r in runs if np.isfinite(r["stealth_rmse_m"])]
        ct = [r["mean_continuity"] for r in runs]
        td = [r["avg_tdoa_error_m"] for r in runs if np.isfinite(r["avg_tdoa_error_m"])]
        ds = [r["avg_dsi_suppression_db"] for r in runs]
        fa = int(sum(r["false_alarm_tracks"] for r in runs))
        oruns = [r for r in runs if r["include_ood_jammer"]]
        wf_list = [r["waveform_cfar_stats"] for r in runs if "waveform_cfar_stats" in r]
        out_d: Dict[str, Any] = {
            "num_runs": len(runs),
            "mean_rmse_m": round(float(np.mean(rm)), 2) if rm else float("nan"),
            "median_rmse_m": round(float(np.median(rm)), 2) if rm else float("nan"),
            "p95_rmse_m": round(float(np.percentile(rm, 95)), 2) if rm else float("nan"),
            "stealth_mean_rmse_m": round(float(np.mean(srm)), 2) if srm else float("nan"),
            "mean_continuity": round(float(np.mean(ct)), 4) if ct else 0.0,
            "mean_tdoa_error_m": round(float(np.mean(td)), 2) if td else float("nan"),
            "mean_dsi_suppression_db": round(float(np.mean(ds)), 2) if ds else 0.0,
            "total_false_alarm_tracks": fa,
            "ood_intrusion_runs": len(oruns),
            "ood_quarantine_track_recall": round(float(np.mean([r["ood_tracked"] for r in oruns])), 4) if oruns else 0.0,
            "per_run_rmses": [round(float(x), 2) for x in rm],
            "per_run_continuities": [round(float(x), 4) for x in ct],
        }
        if wf_list:
            wf_errs = [w["waveform_mean_err_m"] for w in wf_list if np.isfinite(w["waveform_mean_err_m"])]
            out_d["waveform_cfar_verification"] = {
                "snapshots_checked": len(wf_list),
                "mean_3station_dsi_db": round(float(np.mean([w["mean_dsi_db"] for w in wf_list])), 2),
                "mean_waveform_target_recall": round(float(np.mean([w["waveform_recall"] for w in wf_list])), 4),
                "mean_waveform_deghosted_err_m": round(float(np.mean(wf_errs)), 2) if wf_errs else float("nan"),
            }
        return out_d

    for d in (std_fp32, harsh_fp32, std_int8, harsh_int8):
        d.pop("ood_scores", None)
        d.pop("snrs", None)

    return {
        "onnxruntime_version": ort.__version__,
        "cpu_threads": min(8, os.cpu_count() or 4),
        "fp32_unseen_standard": std_fp32,
        "fp32_unseen_harsh": harsh_fp32,
        "fp32_ood_all_snr": ood_std_all,
        "fp32_ood_operational": ood_std_op,
        "fp32_ood_harsh_all_snr": ood_harsh_all,
        "fp32_ood_harsh_operational": ood_harsh_op,
        "int8_unseen_standard": std_int8,
        "int8_unseen_harsh": harsh_int8,
        "int8_ood_all_snr": int8_ood_all_m,
        "int8_ood_operational": int8_ood_op_m,
        "int8_ood_harsh_all_snr": int8_ood_harsh_all,
        "int8_ood_harsh_operational": int8_ood_harsh_op,
        "runtime_bench": {
            "onnx_fp32_cpu": _bench_sess(sess_fp32),
            "onnx_int8_cpu": _bench_sess(sess_int8),
            "layer_wise_cpu_profile": layer_profile,
        },
        "tdoa_nlos_ablation": tdoa_ablation,
        "monte_carlo_city_shield": _agg_mc(mc_results),
        "monte_carlo_harsh_esm_city_shield": _agg_mc(harsh_mc_results),
        "monte_carlo_full_waveform_cfar": _agg_mc(wf_mc_results),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    res = run_massive_onnx_and_mc(json.loads(args.config_json.read_text(encoding="utf-8")))
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
