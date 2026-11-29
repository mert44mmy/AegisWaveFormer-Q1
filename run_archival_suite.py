from __future__ import annotations

import copy
import gc
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import chi2, ttest_rel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from passive_shield.benchmark.onnx_pipeline import export_model_to_onnx
from passive_shield.benchmark.v4_training import (
    apply_physics_domain_randomization_gpu,
    fit_q1_ood_calibrator,
    gpu_iq_to_dual_tensors,
    predict_waveformer_gpu,
    train_model_v4_recipe,
)
from passive_shield.config import (
    ARTIFACTS_DIR,
    BENIGN_CLASS_IDS,
    CHECKPOINTS_DIR,
    CRITICAL_RADAR_THREAT_IDS,
    EVAL_SNR_LEVELS_DB,
    IQ_LENGTH,
    ONNX_DIR,
    SIGNAL_CLASSES,
    THREAT_CLASS_IDS,
)
from passive_shield.evaluation.real_datasets import (
    batch_complex_to_dual,
    batch_resample_unit_rms_1024,
    download_and_load_tampere_5g_probe,
    download_and_load_tampere_dronerf,
    download_and_load_ti_iwr1642,
    load_6g_hw10,
    load_heterosignal_amc2018a,
    load_heterosignal_rwc,
    load_heterosignal_wii,
    load_inria_pla,
    load_radioml2016_10a,
    load_radiopile_its_band,
    load_saab_sirs_77ghz,
)
from passive_shield.evaluation.unseen_stress import (
    HARSH_OFFGRID_SNRS_DB,
    OOD_FAMILIES,
    generate_unseen_multiframe_bursts,
    iter_out_of_support_chunks,
    iter_unseen_harsh_chunks,
    iter_unseen_ood_chunks,
    iter_unseen_standard_chunks,
)
from passive_shield.models.aegis_waveformer import AegisWaveFormer
from passive_shield.models.baselines import CNN_GRU_Baseline
from passive_shield.models.calibration import (
    ConformalCalibrator,
    CosinePrototypeOOD,
    MultiFrameCalibratorBank,
    MultiFrameEvidenceCalibrator,
    TemporalEvidenceFuser,
    compute_ece,
    evaluate_ood_detection,
    fit_temperature,
    softmax_np,
)
from passive_shield.models.modern_nets import DualStreamResNet_SE, MCLDNN, ResNet1D_SE, SpectroViT_Tiny
from passive_shield.simulation.signals import RFDatasetSplit, build_split, generate_iq_window, iq_to_dual_representation

OUT_DIR = ARTIFACTS_DIR / "q1_archival"
REPORT_PATH = OUT_DIR / "archival_benchmark_report.json"
PKG_DIR = ROOT

# Strictly unseen synthetic sample budgets (>600,000 total unique unseen test samples across suite)
STD_PER_CLASS = 18200      # 109,200
HARSH_PER_CLASS = 5600     #  33,600 (800 x 7 balanced across -15..+15 dB)
OOS_PER_CLASS = 2800       #  16,800
OOD_PER_FAMILY = 7000      #  21,000 Std + 21,000 Harsh = 42,000
MF_BURSTS_PER_CELL = 100   # IID + Block-Fading bursts
IWR_WINDOWS = 24000        #  24,000 real OTA passive radar windows


class _Ens2ExportWrapper(nn.Module):
    def __init__(self, m1: AegisWaveFormer, m2: AegisWaveFormer) -> None:
        super().__init__()
        self.m1 = m1
        self.m2 = m2

    def forward(self, iq: torch.Tensor, spec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self.m1.extract_embedding(iq, spec)
        z1 = self.m1.head(e1)
        e2 = self.m2.extract_embedding(iq, spec)
        z2 = self.m2.head(e2)
        return 0.5 * (z1 + z2), torch.cat([e1, e2], dim=-1)


def _save_report(rep: Dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(rep, indent=2), encoding="utf-8")


def _mcnemar_test(preds_ref: np.ndarray, preds_other: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    c_a = preds_ref == labels
    c_b = preds_other == labels
    n10 = int(np.sum(c_a & (~c_b)))
    n01 = int(np.sum((~c_a) & c_b))
    denom = n10 + n01
    if denom == 0:
        return {"n_a_right_b_wrong": 0, "n_a_wrong_b_right": 0, "chi2": 0.0, "p_value": 1.0}
    stat = float(((abs(n10 - n01) - 1.0) ** 2) / float(denom))
    pval = float(chi2.sf(stat, df=1))
    return {
        "n_a_right_b_wrong": n10,
        "n_a_wrong_b_right": n01,
        "chi2": round(stat, 2),
        "p_value": float(f"{pval:.3e}") if pval > 0.0 else 0.0,
    }


def _summarize_metrics(probs: np.ndarray, labels: np.ndarray, snrs: np.ndarray, snr_levels: List[float]) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    is_true_threat = np.isin(labels, THREAT_CLASS_IDS)
    is_pred_threat = np.isin(preds, THREAT_CLASS_IDS)
    is_true_benign = np.isin(labels, BENIGN_CLASS_IDS)
    is_true_radar = np.isin(labels, CRITICAL_RADAR_THREAT_IDS)
    op_mask = snrs >= 0.0
    low_mask = snrs <= -5.0
    snr_curve = {
        f"{int(s)}dB": round(float(accuracy_score(labels[np.isclose(snrs, s, atol=0.5)], preds[np.isclose(snrs, s, atol=0.5)])), 4)
        for s in snr_levels
        if np.any(np.isclose(snrs, s, atol=0.5))
    }
    return {
        "overall_accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
        "operational_snr0_accuracy": round(float(accuracy_score(labels[op_mask], preds[op_mask])), 4) if np.any(op_mask) else 0.0,
        "low_snr_accuracy": round(float(accuracy_score(labels[low_mask], preds[low_mask])), 4) if np.any(low_mask) else 0.0,
        "operational_threat_miss_rate": round(float(np.mean(~is_pred_threat[is_true_threat & op_mask])), 4) if np.any(is_true_threat & op_mask) else 0.0,
        "radar_miss_rate_all_snr": round(float(np.mean(~is_pred_threat[is_true_radar])), 4) if np.any(is_true_radar) else 0.0,
        "operational_false_alarm_rate": round(float(np.mean(is_pred_threat[is_true_benign & op_mask])), 4) if np.any(is_true_benign & op_mask) else 0.0,
        "ece": round(compute_ece(probs, labels), 4),
        "snr_curve": snr_curve,
    }


def _build_lowsnr_train_split(samples_per_class: int = 4000, seed: int = 42, civilian_single_carrier_prob: float = 0.18) -> RFDatasetSplit:
    rng = np.random.default_rng(seed)
    n_classes = len(SIGNAL_CLASSES)
    total = n_classes * samples_per_class
    iq_arr = np.empty((total, 2, IQ_LENGTH), dtype=np.float32)
    spec_arr = np.empty((total, 2, 64, 64), dtype=np.float32)
    labels = np.empty(total, dtype=np.int64)
    snrs = np.empty(total, dtype=np.float32)

    idx = 0
    for c_idx, cname in enumerate(SIGNAL_CLASSES):
        for _ in range(samples_per_class):
            snr_db = float(rng.uniform(-15.5, -2.5)) if rng.random() < 0.54 else float(rng.uniform(-2.5, 18.0))
            iq_c = generate_iq_window(cname, snr_db=snr_db, rng=rng, civilian_single_carrier_prob=civilian_single_carrier_prob)
            iq_arr[idx], spec_arr[idx] = iq_to_dual_representation(iq_c)
            labels[idx] = c_idx
            snrs[idx] = snr_db
            idx += 1

    perm = rng.permutation(total)
    return RFDatasetSplit(
        iq=iq_arr[perm], spec=spec_arr[perm], features=np.empty((0, 32), dtype=np.float32),
        labels=labels[perm], snrs=snrs[perm],
    )


def _eval_models_single_pass(
    model_specs: List[Dict[str, Any]],
    chunk_iter,
    device: torch.device,
    is_ood_stream: bool = False,
    ensemble_pair: Optional[Tuple[int, int, CosinePrototypeOOD, float]] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    store: Dict[str, Dict[str, List[np.ndarray]]] = {
        sp["name"]: {"probs": [], "ood_scores": [], "flags": []} for sp in model_specs
    }
    if ensemble_pair is not None:
        store["Ens2"] = {"probs": [], "ood_scores": [], "flags": []}

    labels_l, snrs_l, fams_l = [], [], []
    for item in chunk_iter:
        ch, fids = item if is_ood_stream else (item, None)
        if fids is not None:
            fams_l.append(fids)
        labels_l.append(ch.labels)
        snrs_l.append(ch.snrs)

        ens_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        idx_a, idx_b, ood_ens, temp_ens = ensemble_pair if ensemble_pair is not None else (-1, -1, None, 1.0)
        for idx, sp in enumerate(model_specs):
            lg, emb = predict_waveformer_gpu(sp["model"], ch.iq, ch.spec, device, batch_size=512)
            probs = softmax_np(lg, temperature=sp["temperature"])
            flags, scores = sp["ood"].is_ood_snr_aware(emb, lg, temperature=sp["ood"].temperature)
            store[sp["name"]]["probs"].append(probs)
            store[sp["name"]]["ood_scores"].append(scores)
            store[sp["name"]]["flags"].append(flags)
            if ensemble_pair is not None and idx in (idx_a, idx_b):
                ens_cache[idx] = (lg, emb)

        if ensemble_pair is not None and idx_a in ens_cache and idx_b in ens_cache and ood_ens is not None:
            lga, ea = ens_cache[idx_a]
            lgb, eb = ens_cache[idx_b]
            lge = 0.5 * (lga + lgb)
            ee = np.concatenate([ea, eb], axis=-1)
            fe, se = ood_ens.is_ood_snr_aware(ee, lge, temperature=ood_ens.temperature)
            store["Ens2"]["probs"].append(softmax_np(lge, temperature=temp_ens))
            store["Ens2"]["ood_scores"].append(se)
            store["Ens2"]["flags"].append(fe)

    out = {name: {k: np.concatenate(v, axis=0) for k, v in d.items()} for name, d in store.items()}
    return out, np.concatenate(labels_l), np.concatenate(snrs_l), (np.concatenate(fams_l) if fams_l else None)


def _aggregate_seed_dicts(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    agg: Dict[str, Any] = {}
    for k in [k for k, v in dicts[0].items() if isinstance(v, (int, float))]:
        vals = [float(d[k]) for d in dicts]
        agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    if "snr_curve" in dicts[0]:
        agg["snr_curve"] = {
            sk: {"mean": round(float(np.mean([float(d["snr_curve"][sk]) for d in dicts])), 4), "std": round(float(np.std([float(d["snr_curve"][sk]) for d in dicts])), 4)}
            for sk in dicts[0]["snr_curve"]
        }
    return agg


def _paired_multiseed_test(vals_a: List[float], vals_b: List[float]) -> Dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if len(diff) < 2 or std_d < 1e-12:
        return {"mean_diff": round(mean_d, 4), "std_diff": round(std_d, 4), "t_stat": 0.0, "p_value": 1.0}
    t_s, p_v = ttest_rel(a, b)
    return {
        "mean_diff": round(mean_d, 4),
        "std_diff": round(std_d, 4),
        "t_stat": round(float(t_s), 3),
        "p_value": float(f"{p_v:.4e}"),
    }


def _evaluate_model_group(
    model_specs: List[Dict[str, Any]],
    device: torch.device,
    ensemble_pair: Optional[Tuple[int, int, CosinePrototypeOOD, float]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    res_std, y_std, snr_std, _ = _eval_models_single_pass(
        model_specs, iter_unseen_standard_chunks(STD_PER_CLASS, 4200, 900_000, False), device, False, ensemble_pair
    )
    res_har, y_har, snr_har, _ = _eval_models_single_pass(
        model_specs, iter_unseen_harsh_chunks(HARSH_PER_CLASS, 4200, 950_000, False), device, False, ensemble_pair
    )
    res_oos, y_oos, snr_oos, _ = _eval_models_single_pass(
        model_specs, iter_out_of_support_chunks(OOS_PER_CLASS, 4200, 960_000, False), device, False, ensemble_pair
    )
    res_ood_std, _, snr_ood_std, fam_ood_std = _eval_models_single_pass(
        model_specs, iter_unseen_ood_chunks(OOD_PER_FAMILY, 5000, 980_000, False, channel_mode="standard"), device, True, ensemble_pair
    )
    res_ood_har, _, snr_ood_har, fam_ood_har = _eval_models_single_pass(
        model_specs, iter_unseen_ood_chunks(OOD_PER_FAMILY, 5000, 985_000, False, channel_mode="harsh"), device, True, ensemble_pair
    )

    op_sm, low_sm, m10_sm = snr_std >= 0.0, snr_std <= -5.0, np.isclose(snr_std, -10.0)
    op_hm, low_hm = snr_har >= 0.0, snr_har <= -5.0
    ood_std_om = snr_ood_std >= 0.0
    ood_har_om = snr_ood_har >= 0.0
    summaries: Dict[str, Any] = {}
    saved_arrays: Dict[str, Dict[str, np.ndarray]] = {}

    names = [sp["name"] for sp in model_specs] + (["Ens2"] if ensemble_pair is not None else [])
    for name in names:
        id_std_sc, ood_std_sc = res_std[name]["ood_scores"], res_ood_std[name]["ood_scores"]
        id_har_sc, ood_har_sc = res_har[name]["ood_scores"], res_ood_har[name]["ood_scores"]

        ood_std_all = evaluate_ood_detection(id_std_sc, ood_std_sc)
        ood_std_op = evaluate_ood_detection(id_std_sc[op_sm], ood_std_sc[ood_std_om])
        ood_har_all = evaluate_ood_detection(id_har_sc, ood_har_sc)
        ood_har_op = evaluate_ood_detection(id_har_sc[op_hm], ood_har_sc[ood_har_om])

        per_fam_std, per_fam_har = {}, {}
        for fid, fname in enumerate(OOD_FAMILIES):
            fms = ood_std_om & (fam_ood_std == fid)
            d_fs = evaluate_ood_detection(id_std_sc[op_sm], ood_std_sc[fms])
            d_fs["op_tpr"] = round(float(np.mean(res_ood_std[name]["flags"][fms])), 4)
            per_fam_std[fname] = d_fs

            fmh = ood_har_om & (fam_ood_har == fid)
            d_fh = evaluate_ood_detection(id_har_sc[op_hm], ood_har_sc[fmh])
            d_fh["op_tpr"] = round(float(np.mean(res_ood_har[name]["flags"][fmh])), 4)
            per_fam_har[fname] = d_fh

        ood_std_op["snr_aware_op_tpr"] = round(float(np.mean(res_ood_std[name]["flags"][ood_std_om])), 4)
        ood_std_op["id_low_snr_false_ood"] = round(float(np.mean(res_std[name]["flags"][low_sm])), 4)
        ood_std_op["id_m10db_false_ood"] = round(float(np.mean(res_std[name]["flags"][m10_sm])), 4)
        ood_std_op["id_op_false_ood"] = round(float(np.mean(res_std[name]["flags"][op_sm])), 4)

        ood_har_op["snr_aware_op_tpr"] = round(float(np.mean(res_ood_har[name]["flags"][ood_har_om])), 4)
        ood_har_op["id_low_snr_false_ood"] = round(float(np.mean(res_har[name]["flags"][low_hm])), 4)
        ood_har_op["id_op_false_ood"] = round(float(np.mean(res_har[name]["flags"][op_hm])), 4)

        summaries[name] = {
            "standard": _summarize_metrics(res_std[name]["probs"], y_std, snr_std, EVAL_SNR_LEVELS_DB),
            "harsh": _summarize_metrics(res_har[name]["probs"], y_har, snr_har, HARSH_OFFGRID_SNRS_DB),
            "out_of_support": _summarize_metrics(res_oos[name]["probs"], y_oos, snr_oos, EVAL_SNR_LEVELS_DB),
            "ood": {
                "all_snr": ood_std_all,
                "operational": ood_std_op,
                "per_family_op": per_fam_std,
                "harsh_matched_all_snr": ood_har_all,
                "harsh_matched_op": ood_har_op,
                "harsh_per_family_op": per_fam_har,
            },
        }
        saved_arrays[name] = {
            "std_preds": np.argmax(res_std[name]["probs"], axis=1),
            "std_probs": res_std[name]["probs"],
            "std_ood": res_std[name]["ood_scores"],
            "std_flags": res_std[name]["flags"],
            "harsh_preds": np.argmax(res_har[name]["probs"], axis=1),
            "harsh_probs": res_har[name]["probs"],
            "harsh_ood": res_har[name]["ood_scores"],
            "harsh_flags": res_har[name]["flags"],
            "y_std": y_std, "snr_std": snr_std, "y_har": y_har, "snr_har": snr_har,
        }
    return summaries, saved_arrays


def _group_real_multiframe(
    logits: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    k_frames: int,
    seed: int = 888,
    allow_coarsen: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + k_frames)
    classes = np.unique(labels)
    min_bursts = max(48, len(classes) * 3) if allow_coarsen else 1
    best_pack = None
    best_n = 0
    for step in ((1, 2, 4, 6, 10) if allow_coarsen else (1,)):
        lg_b, y_b, s_b = [], [], []
        snr_r = (np.round(snrs).astype(np.int64) // step) * step
        for c in classes:
            for sv in np.unique(snr_r):
                idx = np.where((labels == c) & (snr_r == sv))[0]
                if len(idx) < k_frames:
                    continue
                perm = rng.permutation(idx)
                nb = len(perm) // k_frames
                lg_b.append(logits[perm[: nb * k_frames].reshape(nb, k_frames)])
                y_b.append(np.full(nb, c, dtype=np.int64))
                s_b.append(np.full(nb, float(sv), dtype=np.float32))
        if lg_b:
            pack = (np.concatenate(lg_b, axis=0), np.concatenate(y_b, axis=0), np.concatenate(s_b, axis=0))
            if len(pack[1]) >= min_bursts:
                return pack
            if len(pack[1]) > best_n:
                best_n = len(pack[1])
                best_pack = pack
    if best_pack is not None:
        return best_pack
    raise ValueError(f"Could not form bursts of length K={k_frames}")


def _eval_external_native_dataset(
    ds_split,
    model_builders: List[Tuple[str, Callable[[int], nn.Module]]],
    device: torch.device,
    epochs: int = 24,
    lr: float = 1.5e-3,
) -> Dict[str, Any]:
    print(f"\n  [External Native: {ds_split.name}] train={len(ds_split.y_train):,}, val={len(ds_split.y_val):,}, test={len(ds_split.y_test):,}", flush=True)
    tr_chunks = [
        np.stack([arr.real, arr.imag], axis=1).astype(np.float32)
        for s in range(0, len(ds_split.iq_train_c), 10000)
        for arr in [batch_resample_unit_rms_1024(ds_split.iq_train_c[s : s + 10000])]
    ]
    tr_iq = np.concatenate(tr_chunks, axis=0)
    del tr_chunks
    va_iq, va_sp = batch_complex_to_dual(ds_split.iq_val_c)
    n_cls = len(ds_split.class_names)
    op_m = ds_split.snr_test >= 0.0

    models_out: Dict[str, Any] = {}
    for mname, builder in model_builders:
        art = train_model_v4_recipe(
            tr_iq, ds_split.y_train, ds_split.snr_train,
            va_iq, va_sp, ds_split.y_val, ds_split.snr_val,
            device=device, model_builder=builder, model_tag=f"{ds_split.name}:{mname}",
            num_classes=n_cls, epochs=epochs,
            batch_size=256 if len(ds_split.y_train) >= 20000 else 128,
            lr=lr, seed=42,
            use_domain_rand=False, use_oe=False, use_defense_risk=False,
            use_edl=True, use_supcon=True, use_all_snr_dr_ood=False, verbose=True,
        )
        mod, temp = art["model"], art["temperature"]
        va_lg, _ = predict_waveformer_gpu(mod, va_iq, va_sp, device, batch_size=512)
        te_lg = np.concatenate(
            [
                predict_waveformer_gpu(mod, *batch_complex_to_dual(ds_split.iq_test_c[s : s + 10000]), device, batch_size=512)[0]
                for s in range(0, len(ds_split.iq_test_c), 10000)
            ],
            axis=0,
        )
        te_p1 = softmax_np(te_lg, temperature=temp)
        te_preds = np.argmax(te_p1, axis=1)

        snr_grid = sorted({float(x) for x in np.round(ds_split.snr_test)})
        snr_curve = {
            f"{int(sv)}dB": round(float(accuracy_score(ds_split.y_test[np.isclose(ds_split.snr_test, sv, atol=0.5)], te_preds[np.isclose(ds_split.snr_test, sv, atol=0.5)])), 4)
            for sv in snr_grid
            if np.any(np.isclose(ds_split.snr_test, sv, atol=0.5))
        }

        m_res: Dict[str, Any] = {
            "param_count": art["param_count"],
            "single_frame": {
                "overall_accuracy": round(float(accuracy_score(ds_split.y_test, te_preds)), 4),
                "macro_f1": round(float(f1_score(ds_split.y_test, te_preds, average="macro")), 4),
                "op_accuracy": round(float(accuracy_score(ds_split.y_test[op_m], te_preds[op_m])), 4),
                "ece": round(compute_ece(te_p1, ds_split.y_test), 4),
                "snr_curve": snr_curve,
            },
        }
        val_marg = np.mean(softmax_np(va_lg, temperature=temp), axis=0)
        for kf in (4, 8):
            vl_b, vy_b, _ = _group_real_multiframe(va_lg, ds_split.y_val, ds_split.snr_val, k_frames=kf, allow_coarsen=True)
            vf = TemporalEvidenceFuser.fuse_burst_logits(vl_b, temperature=temp, use_vacuity_weighting=True, class_marginals=val_marg, out_temperature=1.0)
            t_k = float(np.clip(fit_temperature(vf["logits"], vy_b, bounds=(0.5, 16.0)), 0.5, 16.0))

            tl_b, ty_b, ts_b = _group_real_multiframe(te_lg, ds_split.y_test, ds_split.snr_test, k_frames=kf, allow_coarsen=True)
            tf = TemporalEvidenceFuser.fuse_burst_logits(tl_b, temperature=temp, use_vacuity_weighting=True, class_marginals=val_marg, out_temperature=t_k)
            op_b = ts_b >= 0.0
            m_res[f"multiframe_K{kf}"] = {
                "n_bursts": int(len(ty_b)),
                "fusion_temperature": round(t_k, 4),
                "overall_accuracy": round(float(accuracy_score(ty_b, tf["preds"])), 4),
                "macro_f1": round(float(f1_score(ty_b, tf["preds"], average="macro")), 4),
                "op_accuracy": round(float(accuracy_score(ty_b[op_b], tf["preds"][op_b])), 4),
                "ece": round(compute_ece(tf["probs"], ty_b), 4),
            }
        models_out[mname] = m_res
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del tr_iq, va_iq, va_sp
    gc.collect()
    return {
        "name": ds_split.name,
        "n_classes": n_cls,
        "n_train": int(len(ds_split.y_train)),
        "n_val": int(len(ds_split.y_val)),
        "n_test": int(len(ds_split.y_test)),
        "models": models_out,
    }


def main() -> None:
    t_wall = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    cpu_name = platform.processor() or "Unknown CPU"
    print(f"=== Archival Benchmark Suite (AegisWaveFormer Q1) | {gpu_name} | {cpu_name} ===", flush=True)

    report: Dict[str, Any] = (
        json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        if REPORT_PATH.exists()
        else {
            "project": "Passive Urban Shield (KALKAN-PASIF) — AegisWaveFormer Q1 Archival Suite",
            "architecture_version": "q1",
            "hardware": {
                "gpu": gpu_name,
                "cpu": cpu_name,
                "cpu_logical_cores": os.cpu_count(),
                "pytorch": torch.__version__,
            },
        }
    )

    print("\n[Setup] Generating 24k Train (seed=42), 3.6k Val-Select (seed=43), 4.2k Val-Cal (seed=44), & 4.2k Val-Conformal (seed=45)...", flush=True)
    train_split = _build_lowsnr_train_split(samples_per_class=4000, seed=42, civilian_single_carrier_prob=0.18)
    val_select = build_split(samples_per_class=600, seed=43, snr_grid=EVAL_SNR_LEVELS_DB, include_features=False, civilian_single_carrier_prob=0.18)
    val_cal = build_split(samples_per_class=700, seed=44, snr_grid=EVAL_SNR_LEVELS_DB, include_features=False, civilian_single_carrier_prob=0.18)
    val_conformal = build_split(samples_per_class=700, seed=45, snr_grid=EVAL_SNR_LEVELS_DB, include_features=False, civilian_single_carrier_prob=0.18)
    hann_win = torch.hann_window(64, periodic=True, device=device)
    op_cm = val_conformal.snrs >= 0.0

    seeds = [42, 137, 2024, 31415, 777]
    base_seeds = [42, 137, 2024]

    if (
        "stage1_five_seed" in report
        and (OUT_DIR / "ens_a_ckpt.pt").exists()
        and (OUT_DIR / "ens_b_ckpt.pt").exists()
        and (OUT_DIR / "ood_detector_main.json").exists()
        and (OUT_DIR / "ood_detector_ens2.json").exists()
    ):
        print("\n[Stage 1/5] Resuming from Stage 1 checkpoint...", flush=True)
        cka = torch.load(OUT_DIR / "ens_a_ckpt.pt", map_location=device, weights_only=True)
        ckb = torch.load(OUT_DIR / "ens_b_ckpt.pt", map_location=device, weights_only=True)
        ma = AegisWaveFormer(num_classes=6, dim=96, depth=3, num_heads=4, spec_augment=False).to(device)
        ma.load_state_dict(cka["state_dict"])
        ma.eval()
        mb = AegisWaveFormer(num_classes=6, dim=96, depth=3, num_heads=4, spec_augment=False).to(device)
        mb.load_state_dict(ckb["state_dict"])
        mb.eval()
        temp1_r = float(cka["temperature"])
        ood1_r = CosinePrototypeOOD.load(OUT_DIR / "ood_detector_main.json")
        ood_ens = CosinePrototypeOOD.load(OUT_DIR / "ood_detector_ens2.json")
        c_lga, _ = predict_waveformer_gpu(ma, val_conformal.iq, val_conformal.spec, device)
        cal_probs_a = softmax_np(c_lga, temperature=temp1_r)
        seed_arts: Dict[int, Dict[str, Any]] = {
            int(cka["seed"]): {
                "model": ma, "temperature": temp1_r, "param_count": int(cka["param_count"]), "ood_scorer": ood1_r,
                "conformal_all": ConformalCalibrator(alpha=0.05).fit(cal_probs_a, val_conformal.labels),
                "conformal_op": ConformalCalibrator(alpha=0.05).fit(cal_probs_a[op_cm], val_conformal.labels[op_cm]),
            },
            int(ckb["seed"]): {"model": mb, "temperature": float(ckb["temperature"]), "param_count": int(ckb["param_count"])},
        }
        primary_seed = int(cka["seed"])
        ens_pair_seeds = [int(cka["seed"]), int(ckb["seed"])]
        _, s1_ref_only = _evaluate_model_group([{"name": f"seed_{primary_seed}", "model": ma, "temperature": temp1_r, "ood": ood1_r}], device)
        ref_arr = s1_ref_only[f"seed_{primary_seed}"]
        s1_base_npz = np.load(OUT_DIR / "s1_base_preds.npz") if (OUT_DIR / "s1_base_preds.npz").exists() else None
        s1_base_preds = (
            {sd: {"std_preds": s1_base_npz[f"s{sd}_std"], "harsh_preds": s1_base_npz[f"s{sd}_har"]} for sd in base_seeds}
            if s1_base_npz is not None
            else {}
        )
    else:
        print("\n[Stage 1/5] Training 5 Independent Seeds (42, 137, 2024, 31415, 777)...", flush=True)
        seed_specs: List[Dict[str, Any]] = []
        seed_arts = {}
        cal_scores: List[Tuple[float, int]] = []
        for sd in seeds:
            art = train_model_v4_recipe(
                train_split.iq, train_split.labels, train_split.snrs,
                val_select.iq, val_select.spec, val_select.labels, val_select.snrs,
                device=device, model_tag=f"AegisQ1_s{sd}", epochs=30, seed=sd, verbose=True,
                cal_iq=val_cal.iq, cal_spec=val_cal.spec, cal_labels=val_cal.labels, cal_snrs=val_cal.snrs,
            )
            # Rank top-2 ensemble seeds strictly on val_select (zero val_cal leakage into Conformal/OOD)
            vs_lg_s, _ = predict_waveformer_gpu(art["model"], val_select.iq, val_select.spec, device)
            vs_f1 = float(f1_score(val_select.labels, np.argmax(vs_lg_s, axis=1), average="macro"))
            cal_scores.append((vs_f1, sd))
            seed_arts[sd] = art
            seed_specs.append({"name": f"seed_{sd}", "model": art["model"], "temperature": art["temperature"], "ood": art["ood_scorer"]})

        cal_scores.sort(reverse=True)
        primary_seed, second_seed = cal_scores[0][1], cal_scores[1][1]
        ens_pair_seeds = [primary_seed, second_seed]
        idx_a, idx_b = seeds.index(primary_seed), seeds.index(second_seed)
        ma, mb = seed_arts[primary_seed]["model"], seed_arts[second_seed]["model"]

        v_lga, v_ea = predict_waveformer_gpu(ma, val_cal.iq, val_cal.spec, device)
        v_lgb, v_eb = predict_waveformer_gpu(mb, val_cal.iq, val_cal.spec, device)
        with torch.no_grad():
            ch_c = apply_physics_domain_randomization_gpu(
                torch.from_numpy(val_cal.iq).to(device), torch.from_numpy(val_cal.labels).to(device),
                noise_class_idx=0, strength=2.0, include_colored_noise=True,
            )
            ch_iq_t, ch_sp_t = gpu_iq_to_dual_tensors(ch_c, hann_win)
        ch_iq_np, ch_sp_np = ch_iq_t.cpu().numpy(), ch_sp_t.cpu().numpy()
        c_lga, c_ea = predict_waveformer_gpu(ma, ch_iq_np, ch_sp_np, device)
        c_lgb, c_eb = predict_waveformer_gpu(mb, ch_iq_np, ch_sp_np, device)

        v_lge = 0.5 * (v_lga + v_lgb)
        temp_ens = fit_temperature(v_lge, val_cal.labels)
        n_vc = len(val_cal.labels)
        ood_ens = CosinePrototypeOOD.build_score_ensemble(
            seed_arts[primary_seed]["ood_scorer"],
            seed_arts[second_seed]["ood_scorer"],
            val_emb_a=np.concatenate([v_ea, c_ea], axis=0),
            val_lg_a=np.concatenate([v_lga, c_lga], axis=0),
            val_emb_b=np.concatenate([v_eb, c_eb], axis=0),
            val_lg_b=np.concatenate([v_lgb, c_lgb], axis=0),
            val_labels=np.concatenate([val_cal.labels, val_cal.labels], axis=0),
            val_snrs=np.concatenate([val_cal.snrs, val_cal.snrs], axis=0),
            group_ids=np.concatenate([np.arange(n_vc), np.arange(n_vc)]),
            temperature=temp_ens,
            target_id_percentile=95.0,
            all_snr_percentile=95.0,
        )

        print(f"\n  Evaluating all 5 seeds + Ens2 ({primary_seed}+{second_seed}) across unseen single-window suites...", flush=True)
        s1_sums, s1_arrays = _evaluate_model_group(seed_specs, device, ensemble_pair=(idx_a, idx_b, ood_ens, temp_ens))
        ref_arr = s1_arrays[f"seed_{primary_seed}"]
        s1_base_preds = {
            sd: {
                "std_preds": s1_arrays[f"seed_{sd}"]["std_preds"].copy(),
                "harsh_preds": s1_arrays[f"seed_{sd}"]["harsh_preds"].copy(),
            }
            for sd in base_seeds
        }
        np.savez_compressed(
            OUT_DIR / "s1_base_preds.npz",
            **{f"s{sd}_std": s1_base_preds[sd]["std_preds"] for sd in base_seeds},
            **{f"s{sd}_har": s1_base_preds[sd]["harsh_preds"] for sd in base_seeds},
        )
        report["stage1_five_seed"] = {
            "seeds": seeds,
            "primary_seed": primary_seed,
            "ens2_pair_seeds": ens_pair_seeds,
            "param_count": seed_arts[primary_seed]["param_count"],
            "primary_single": s1_sums[f"seed_{primary_seed}"],
            "seed_42": s1_sums["seed_42"],
            "ens2": s1_sums["Ens2"],
            "per_seed": {f"seed_{sd}": s1_sums[f"seed_{sd}"] for sd in seeds},
            "three_seed_summary": {
                "standard": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["standard"] for sd in base_seeds]),
                "harsh": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["harsh"] for sd in base_seeds]),
                "out_of_support": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["out_of_support"] for sd in base_seeds]),
                "ood_std_op": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["ood"]["operational"] for sd in base_seeds]),
                "ood_harsh_op": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["ood"]["harsh_matched_op"] for sd in base_seeds]),
            },
            "five_seed_summary": {
                "standard": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["standard"] for sd in seeds]),
                "harsh": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["harsh"] for sd in seeds]),
                "out_of_support": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["out_of_support"] for sd in seeds]),
                "ood_std_op": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["ood"]["operational"] for sd in seeds]),
                "ood_harsh_op": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["ood"]["harsh_matched_op"] for sd in seeds]),
            },
        }
        _save_report(report)
        torch.save({"seed": primary_seed, "state_dict": copy.deepcopy(ma).to("cpu").state_dict(), "temperature": seed_arts[primary_seed]["temperature"], "param_count": seed_arts[primary_seed]["param_count"]}, OUT_DIR / "ens_a_ckpt.pt")
        torch.save({"seed": second_seed, "state_dict": copy.deepcopy(mb).to("cpu").state_dict(), "temperature": seed_arts[second_seed]["temperature"], "param_count": seed_arts[second_seed]["param_count"]}, OUT_DIR / "ens_b_ckpt.pt")
        seed_arts[primary_seed]["ood_scorer"].save(OUT_DIR / "ood_detector_main.json")
        ood_ens.save(OUT_DIR / "ood_detector_ens2.json")
        for sd in seeds:
            if sd not in ens_pair_seeds:
                del seed_arts[sd]["model"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "stage2_matched_baselines" not in report:
        print("\n[Stage 2A/5] Training 5 Matched-Recipe Baselines (incl. DualStreamResNet_SE) Across 3 Seeds (42, 137, 2024)...", flush=True)
        baseline_builders: List[Tuple[str, Callable[[int], nn.Module]]] = [
            ("DualStreamResNet_SE", lambda nc: DualStreamResNet_SE(num_classes=nc)),
            ("ResNet1D_SE", lambda nc: ResNet1D_SE(num_classes=nc)),
            ("CNN_GRU_Baseline", lambda nc: CNN_GRU_Baseline(num_classes=nc)),
            ("SpectroViT_Tiny", lambda nc: SpectroViT_Tiny(num_classes=nc)),
            ("MCLDNN", lambda nc: MCLDNN(num_classes=nc, temporal_pool="mean_max")),
        ]
        b_models_out: Dict[str, Any] = {}
        mcnemar_vs_ref = {}
        mcnemar_matched = {}
        paired_t_vs_aegis = {}
        aegis_3s = report["stage1_five_seed"]["per_seed"]

        for bname, bfn in baseline_builders:
            b_specs, param_c, times_l = [], 0, []
            for sd in base_seeds:
                bart = train_model_v4_recipe(
                    train_split.iq, train_split.labels, train_split.snrs,
                    val_select.iq, val_select.spec, val_select.labels, val_select.snrs,
                    device=device, model_builder=bfn, model_tag=f"Base:{bname}_s{sd}",
                    epochs=30, seed=sd, verbose=True,
                    cal_iq=val_cal.iq, cal_spec=val_cal.spec, cal_labels=val_cal.labels, cal_snrs=val_cal.snrs,
                )
                param_c = bart["param_count"]
                times_l.append(bart["train_time_s"])
                b_specs.append({"name": f"{bname}_s{sd}", "model": bart["model"], "temperature": bart["temperature"], "ood": bart["ood_scorer"]})
            bsums, barrs = _evaluate_model_group(b_specs, device)
            s_keys = [f"{bname}_s{sd}" for sd in base_seeds]
            b_models_out[bname] = {
                "param_count": param_c,
                "train_time_s_mean": round(float(np.mean(times_l)), 2),
                "per_seed": {f"seed_{sd}": bsums[f"{bname}_s{sd}"] for sd in base_seeds},
                "seed_42": bsums[f"{bname}_s42"],
                "three_seed_summary": {
                    "standard": _aggregate_seed_dicts([bsums[k]["standard"] for k in s_keys]),
                    "harsh": _aggregate_seed_dicts([bsums[k]["harsh"] for k in s_keys]),
                    "out_of_support": _aggregate_seed_dicts([bsums[k]["out_of_support"] for k in s_keys]),
                    "ood_std_op": _aggregate_seed_dicts([bsums[k]["ood"]["operational"] for k in s_keys]),
                    "ood_harsh_op": _aggregate_seed_dicts([bsums[k]["ood"]["harsh_matched_op"] for k in s_keys]),
                },
            }
            mcnemar_vs_ref[bname] = {
                "standard_all": _mcnemar_test(ref_arr["std_preds"], barrs[f"{bname}_s42"]["std_preds"], ref_arr["y_std"]),
                "harsh_all": _mcnemar_test(ref_arr["harsh_preds"], barrs[f"{bname}_s42"]["harsh_preds"], ref_arr["y_har"]),
            }
            if s1_base_preds:
                per_sd_mc = {
                    f"seed_{sd}": {
                        "standard_all": _mcnemar_test(s1_base_preds[sd]["std_preds"], barrs[f"{bname}_s{sd}"]["std_preds"], ref_arr["y_std"]),
                        "harsh_all": _mcnemar_test(s1_base_preds[sd]["harsh_preds"], barrs[f"{bname}_s{sd}"]["harsh_preds"], ref_arr["y_har"]),
                    }
                    for sd in base_seeds
                }
                pooled_y_std = np.concatenate([ref_arr["y_std"]] * len(base_seeds))
                pooled_y_har = np.concatenate([ref_arr["y_har"]] * len(base_seeds))
                per_sd_mc["pooled_3seed"] = {
                    "standard_all": _mcnemar_test(
                        np.concatenate([s1_base_preds[sd]["std_preds"] for sd in base_seeds]),
                        np.concatenate([barrs[f"{bname}_s{sd}"]["std_preds"] for sd in base_seeds]),
                        pooled_y_std,
                    ),
                    "harsh_all": _mcnemar_test(
                        np.concatenate([s1_base_preds[sd]["harsh_preds"] for sd in base_seeds]),
                        np.concatenate([barrs[f"{bname}_s{sd}"]["harsh_preds"] for sd in base_seeds]),
                        pooled_y_har,
                    ),
                }
                mcnemar_matched[bname] = per_sd_mc
            paired_t_vs_aegis[bname] = {
                "standard_all_acc": _paired_multiseed_test(
                    [aegis_3s[f"seed_{sd}"]["standard"]["overall_accuracy"] for sd in base_seeds],
                    [bsums[f"{bname}_s{sd}"]["standard"]["overall_accuracy"] for sd in base_seeds],
                ),
                "harsh_all_acc": _paired_multiseed_test(
                    [aegis_3s[f"seed_{sd}"]["harsh"]["overall_accuracy"] for sd in base_seeds],
                    [bsums[f"{bname}_s{sd}"]["harsh"]["overall_accuracy"] for sd in base_seeds],
                ),
                "oos_op_acc": _paired_multiseed_test(
                    [aegis_3s[f"seed_{sd}"]["out_of_support"]["operational_snr0_accuracy"] for sd in base_seeds],
                    [bsums[f"{bname}_s{sd}"]["out_of_support"]["operational_snr0_accuracy"] for sd in base_seeds],
                ),
            }
            for sp in b_specs:
                del sp["model"]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        report["stage2_matched_baselines"] = {
            "seeds": base_seeds,
            "models": b_models_out,
            "mcnemar_vs_primary": mcnemar_vs_ref,
            "mcnemar_matched_3seed": mcnemar_matched,
            "paired_3seed_t_vs_aegis": paired_t_vs_aegis,
        }
        _save_report(report)

    if "stage2_external_matched_benchmarks" in report and len(report["stage2_external_matched_benchmarks"]) >= 8:
        ext_results = report["stage2_external_matched_benchmarks"]
    else:
        print("\n[Stage 2B/5] Running All-Baseline Matched-Recipe External Real Benchmarks (9 Datasets)...", flush=True)
        all_ext_builders = [
            ("AegisWaveFormer", lambda nc: AegisWaveFormer(num_classes=nc, dim=96, depth=3, num_heads=4, spec_augment=False)),
            ("ResNet1D_SE", lambda nc: ResNet1D_SE(num_classes=nc)),
            ("DualStreamResNet_SE", lambda nc: DualStreamResNet_SE(num_classes=nc)),
            ("CNN_GRU_Baseline", lambda nc: CNN_GRU_Baseline(num_classes=nc)),
            ("SpectroViT_Tiny", lambda nc: SpectroViT_Tiny(num_classes=nc)),
            ("MCLDNN", lambda nc: MCLDNN(num_classes=nc, temporal_pool="mean_max")),
        ]
        ext_results = report.get("stage2_external_matched_benchmarks", {})
        ds_loaders: List[Tuple[str, Callable[[], Any], List[Tuple[str, Callable[[int], nn.Module]]], int]] = [
            ("RadChar_Pulsed_Radar", load_heterosignal_rwc, all_ext_builders, 22),
            ("RadioML_2018_01a_BlockDisjoint", lambda: load_heterosignal_amc2018a(block_disjoint=True), all_ext_builders, 22),
            ("Tampere_DroneRF_10Drones_2G", download_and_load_tampere_dronerf, all_ext_builders, 22),
            ("HeteroSignal_WII_Interference", load_heterosignal_wii, all_ext_builders, 22),
            ("6G_HW10_Heterogeneous", lambda: load_6g_hw10(max_train=48000), all_ext_builders, 20),
            ("RadioPile_ITS_Real_OTA", load_radiopile_its_band, all_ext_builders, 20),
            ("SAAB_SIRS_77GHz_FMCW_Radar", load_saab_sirs_77ghz, all_ext_builders, 22),
            ("INRIA_BladeRF_RFFI_12Dev", load_inria_pla, all_ext_builders, 22),
            ("RadioML_2016_10a_BlockDisjoint", lambda: load_radioml2016_10a(block_disjoint=True), [all_ext_builders[0], all_ext_builders[1], all_ext_builders[2], all_ext_builders[5]], 16),
        ]
        for key_name, loader_fn, builders_l, ep in ds_loaders:
            if key_name in ext_results:
                continue
            loaded = loader_fn()
            if isinstance(loaded, tuple):
                ds_obj, meta_obj = loaded
                if "Tampere" in key_name:
                    report["tampere_dronerf_meta"] = meta_obj
                elif "SAAB" in key_name:
                    report["saab_sirs_meta"] = meta_obj
            else:
                ds_obj = loaded
            ext_results[key_name] = _eval_external_native_dataset(ds_obj, builders_l, device, epochs=ep)
            report["stage2_external_matched_benchmarks"] = ext_results
            _save_report(report)
            del ds_obj, loaded
            gc.collect()

    if "stage3_ablations" not in report:
        print("\n[Stage 3/5] Running 6 Controlled LOO Ablations Across 3 Seeds (42, 137, 2024)...", flush=True)
        ablation_configs = [
            ("no_multiscale_stem", lambda nc: AegisWaveFormer(num_classes=nc, use_multiscale_stem=False, spec_augment=True), True, True, True, True, True),
            ("no_tf_nonstat", lambda nc: AegisWaveFormer(num_classes=nc, use_tf_nonstat=False, spec_augment=True), True, True, True, True, True),
            ("no_hoc_branch", lambda nc: AegisWaveFormer(num_classes=nc, use_hoc_branch=False, spec_augment=True), True, True, True, True, True),
            ("no_psd_branch", lambda nc: AegisWaveFormer(num_classes=nc, use_psd_branch=False, spec_augment=True), True, True, True, True, True),
            ("no_physics_dr", lambda nc: AegisWaveFormer(num_classes=nc, spec_augment=True), False, True, True, True, True),
            ("no_outlier_exposure", lambda nc: AegisWaveFormer(num_classes=nc, spec_augment=True), True, False, True, True, True),
        ]
        abl_out: Dict[str, Any] = {}
        for aname, mbf, u_dr, u_oe, u_risk, u_edl, u_sc in ablation_configs:
            a_specs = []
            for sd in base_seeds:
                aart = train_model_v4_recipe(
                    train_split.iq, train_split.labels, train_split.snrs,
                    val_select.iq, val_select.spec, val_select.labels, val_select.snrs,
                    device=device, model_builder=mbf, model_tag=f"Abl:{aname}_s{sd}",
                    epochs=30, seed=sd, use_domain_rand=u_dr, use_oe=u_oe, use_defense_risk=u_risk,
                    use_edl=u_edl, use_supcon=u_sc, use_all_snr_dr_ood=True, verbose=True,
                    cal_iq=val_cal.iq, cal_spec=val_cal.spec, cal_labels=val_cal.labels, cal_snrs=val_cal.snrs,
                )
                a_specs.append({"name": f"{aname}_s{sd}", "model": aart["model"], "temperature": aart["temperature"], "ood": aart["ood_scorer"]})
            asums, _ = _evaluate_model_group(a_specs, device)
            akeys = [f"{aname}_s{sd}" for sd in base_seeds]
            abl_out[aname] = {
                "seed_42": asums[f"{aname}_s42"],
                "three_seed_summary": {
                    "standard": _aggregate_seed_dicts([asums[k]["standard"] for k in akeys]),
                    "harsh": _aggregate_seed_dicts([asums[k]["harsh"] for k in akeys]),
                    "out_of_support": _aggregate_seed_dicts([asums[k]["out_of_support"] for k in akeys]),
                    "ood_std_op": _aggregate_seed_dicts([asums[k]["ood"]["operational"] for k in akeys]),
                    "ood_harsh_op": _aggregate_seed_dicts([asums[k]["ood"]["harsh_matched_op"] for k in akeys]),
                },
            }
            for sp in a_specs:
                del sp["model"]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        report["stage3_ablations"] = abl_out
        _save_report(report)

    print("\n[Stage 4/5] Exporting ONNX Artifacts, IID + Block-Fading Multi-K, Conformal, and Real Probes...", flush=True)
    primary_seed = int(report["stage1_five_seed"]["primary_seed"])
    second_seed = [s for s in report["stage1_five_seed"]["ens2_pair_seeds"] if s != primary_seed][0]
    art1, art2 = seed_arts[primary_seed], seed_arts[second_seed]
    m1, m2 = art1["model"], art2["model"]
    temp1, ood1 = art1["temperature"], art1["ood_scorer"]
    v_lg1, _ = predict_waveformer_gpu(m1, val_cal.iq, val_cal.spec, device)
    class_marginals = np.mean(softmax_np(v_lg1, temperature=temp1), axis=0)

    # Fit Split Conformal strictly on disjoint val_conformal (never touched during training, model selection, or OOD calibration)
    v_lg_conf1, _ = predict_waveformer_gpu(m1, val_conformal.iq, val_conformal.spec, device)
    val_probs_conf1 = softmax_np(v_lg_conf1, temperature=temp1)
    conformal_all = ConformalCalibrator(alpha=0.05).fit(val_probs_conf1, val_conformal.labels)
    conformal_op = ConformalCalibrator(alpha=0.05).fit(val_probs_conf1[op_cm], val_conformal.labels[op_cm])

    # Fit MultiFrameEvidenceCalibrator & burst thresholds strictly on Standard clean validation bursts (zero Harsh channel leakage)
    vb_iq, vb_sp, vb_y, vb_snr = generate_unseen_multiframe_bursts("standard", bursts_per_cell=70, k_frames=16, seed=44_000)

    nb_vb = len(vb_y)
    vb_lg_f, vb_emb_f = predict_waveformer_gpu(m1, vb_iq.reshape(nb_vb * 16, 2, IQ_LENGTH), vb_sp.reshape(nb_vb * 16, 2, 64, 64), device)
    vb_lg, vb_emb = vb_lg_f.reshape(nb_vb, 16, -1), vb_emb_f.reshape(nb_vb, 16, -1)
    vb_lg2_f, vb_emb2_f = predict_waveformer_gpu(m2, vb_iq.reshape(nb_vb * 16, 2, IQ_LENGTH), vb_sp.reshape(nb_vb * 16, 2, 64, 64), device)
    vb_lg_e = 0.5 * (vb_lg + vb_lg2_f.reshape(nb_vb, 16, -1))
    vb_emb_e = np.concatenate([vb_emb, vb_emb2_f.reshape(nb_vb, 16, -1)], axis=-1)
    del vb_sp, vb_lg2_f, vb_emb2_f

    ood1.fit_burst_thresholds(vb_emb, vb_lg, k_list=(2, 4, 8, 16), percentile=98.5, val_snrs=vb_snr, low_snr_percentile=99.0, low_alpha=0.50)
    ood_ens.fit_burst_thresholds(vb_emb_e, vb_lg_e, k_list=(2, 4, 8, 16), percentile=98.5, val_snrs=vb_snr, low_snr_percentile=99.0, low_alpha=0.50)
    mf_cals = {
        kf: MultiFrameEvidenceCalibrator(c_reg=0.25, hidden_dim=64, use_mlp=True).fit(
            vb_lg[:, :kf], vb_emb[:, :kf], vb_y,
            base_temperature=temp1, class_marginals=class_marginals, val_iq_bursts=vb_iq[:, :kf],
        )
        for kf in (2, 4, 8, 16)
    }
    mf_bank = MultiFrameCalibratorBank(mf_cals, base_temperature=temp1, class_marginals=class_marginals)

    v_lg2, _ = predict_waveformer_gpu(m2, val_cal.iq, val_cal.spec, device)
    v_lge_c = 0.5 * (v_lg1 + v_lg2)
    temp_ens_c = float(ood_ens.temperature)
    class_marginals_ens = np.mean(softmax_np(v_lge_c, temperature=temp_ens_c), axis=0)
    v_lg_conf2, _ = predict_waveformer_gpu(m2, val_conformal.iq, val_conformal.spec, device)
    val_probs_ens = softmax_np(0.5 * (v_lg_conf1 + v_lg_conf2), temperature=temp_ens_c)
    conformal_ens_all = ConformalCalibrator(alpha=0.05).fit(val_probs_ens, val_conformal.labels)
    conformal_ens_op = ConformalCalibrator(alpha=0.05).fit(val_probs_ens[op_cm], val_conformal.labels[op_cm])
    mf_cals_ens = {
        kf: MultiFrameEvidenceCalibrator(c_reg=0.25, hidden_dim=64, use_mlp=True).fit(
            vb_lg_e[:, :kf], vb_emb_e[:, :kf], vb_y,
            base_temperature=temp_ens_c, class_marginals=class_marginals_ens, val_iq_bursts=vb_iq[:, :kf],
        )
        for kf in (2, 4, 8, 16)
    }
    mf_bank_ens = MultiFrameCalibratorBank(mf_cals_ens, base_temperature=temp_ens_c, class_marginals=class_marginals_ens)
    del vb_iq, vb_lg, vb_emb, vb_lg_e, vb_emb_e

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / "AegisWaveFormer.pt"
    torch.save({"architecture_version": "q1", "seed": primary_seed, "state_dict": copy.deepcopy(m1).to("cpu").state_dict(), "temperature": temp1, "param_count": art1["param_count"]}, ckpt_path)
    ood_path = ARTIFACTS_DIR / "ood_detector.json"
    ood1.save(ood_path)
    ood_ens_path = ARTIFACTS_DIR / "ood_detector_ens2.json"
    ood_ens.save(ood_ens_path)
    conf_path = ARTIFACTS_DIR / "conformal_calibrator.json"
    conf_path.write_text(json.dumps({"all_snr": conformal_all.to_dict(), "operational_snr": conformal_op.to_dict()}, indent=2), encoding="utf-8")
    conf_ens_path = ARTIFACTS_DIR / "conformal_calibrator_ens2.json"
    conf_ens_path.write_text(json.dumps({"all_snr": conformal_ens_all.to_dict(), "operational_snr": conformal_ens_op.to_dict()}, indent=2), encoding="utf-8")
    mf_cal_path = ARTIFACTS_DIR / "multiframe_calibrator.json"
    mf_bank.save(mf_cal_path)
    mf_cal_ens_path = ARTIFACTS_DIR / "multiframe_calibrator_ens2.json"
    mf_bank_ens.save(mf_cal_ens_path)

    fp32_onnx = ONNX_DIR / "AegisWaveFormer.onnx"
    int8_onnx = ONNX_DIR / "AegisWaveFormer_int8.onnx"
    ens2_onnx = ONNX_DIR / "AegisWaveFormer_ens2.onnx"
    m1_cpu, m2_cpu = copy.deepcopy(m1).to("cpu").eval(), copy.deepcopy(m2).to("cpu").eval()
    with tempfile.TemporaryDirectory(prefix="aegis_q1_ort_") as td:
        ref_npz = Path(td) / "ref.npz"
        onnx_info = export_model_to_onnx(m1_cpu, fp32_onnx, opset_version=17, verify_parity=False, parity_ref_npz=ref_npz)
        torch.onnx.export(
            _Ens2ExportWrapper(m1_cpu, m2_cpu).eval(),
            (torch.randn(2, 2, IQ_LENGTH), torch.randn(2, 2, 64, 64)),
            str(ens2_onnx), export_params=True, opset_version=17, do_constant_folding=True,
            input_names=["iq", "spec"], output_names=["logits", "embedding"],
            dynamic_axes={"iq": {0: "batch"}, "spec": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}}, dynamo=False,
        )
        ort_cfg, ort_out = Path(td) / "ort_cfg.json", Path(td) / "ort_out.json"
        ort_cfg.write_text(json.dumps({"models": [{"name": "AegisWaveFormer", "onnx_path": str(fp32_onnx), "input_type": "dual", "outputs": ["logits", "embedding"], "parity_ref_npz": str(ref_npz), "quantize_int8": True, "int8_onnx_path": str(int8_onnx)}], "samples_per_class_test": 420, "test_seed": 45}), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "passive_shield.benchmark.ort_worker", "--task", "bench_all", "--config-json", str(ort_cfg), "--output-path", str(ort_out)], cwd=str(ROOT), check=True)
        ort_par = json.loads(ort_out.read_text(encoding="utf-8"))
        onnx_info.update(ort_par["models"]["AegisWaveFormer"]["parity"])
        onnx_info["onnx_path"] = "models/AegisWaveFormer.onnx"
        onnx_int8_info = dict(ort_par["models"]["AegisWaveFormer"]["onnx_int8"])
        onnx_int8_info["int8_onnx_path"] = "models/AegisWaveFormer_int8.onnx"

        # Unprofiled CPU ONNX latency delta: Full (use_hoc_branch=True) vs Physics-Abalted (use_hoc_branch=False)
        nohoc_onnx = Path(td) / "nohoc.onnx"
        m_nohoc = AegisWaveFormer(num_classes=6, dim=96, depth=3, num_heads=4, spec_augment=False, use_hoc_branch=False).cpu().eval()
        export_model_to_onnx(m_nohoc, nohoc_onnx, opset_version=17, verify_parity=False)
        import onnxruntime as ort
        def _bench_unprof_onnx(p_onnx: Path) -> Dict[str, float]:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
            s = ort.InferenceSession(str(p_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
            f1 = {"iq": np.zeros((1, 2, IQ_LENGTH), dtype=np.float32), "spec": np.zeros((1, 2, 64, 64), dtype=np.float32)}
            f256 = {"iq": np.zeros((256, 2, IQ_LENGTH), dtype=np.float32), "spec": np.zeros((256, 2, 64, 64), dtype=np.float32)}
            for _ in range(20):
                s.run(["logits"], f1)
            lats = []
            for _ in range(200):
                t0 = time.perf_counter()
                s.run(["logits"], f1)
                lats.append((time.perf_counter() - t0) * 1000.0)
            for _ in range(5):
                s.run(["logits"], f256)
            t0 = time.perf_counter()
            for _ in range(20):
                s.run(["logits"], f256)
            dt = time.perf_counter() - t0
            arr = np.asarray(lats)
            return {"b1_p50_ms": round(float(np.percentile(arr, 50)), 3), "b1_p95_ms": round(float(np.percentile(arr, 95)), 3), "b256_sps": round((20 * 256) / max(dt, 1e-6), 1)}
        full_lat = _bench_unprof_onnx(fp32_onnx)
        nohoc_lat = _bench_unprof_onnx(nohoc_onnx)
        unprof_hoc_delta = {
            "full_fp32": full_lat,
            "no_hoc_fp32": nohoc_lat,
            "b1_p50_delta_ms": round(full_lat["b1_p50_ms"] - nohoc_lat["b1_p50_ms"], 3),
        }
        del m_nohoc
    del m1_cpu, m2_cpu

    std_op_mask = ref_arr["snr_std"] >= 0.0
    conf_std_all = conformal_all.evaluate(ref_arr["std_probs"], ref_arr["y_std"], ref_arr["std_ood"], ood1.threshold)
    conf_std_op = conformal_op.evaluate(ref_arr["std_probs"][std_op_mask], ref_arr["y_std"][std_op_mask], ref_arr["std_ood"][std_op_mask], ood1.threshold)
    conf_harsh_all = conformal_all.evaluate(ref_arr["harsh_probs"], ref_arr["y_har"], ref_arr["harsh_ood"], ood1.threshold)
    cm_all = confusion_matrix(
        np.concatenate([ref_arr["y_std"], ref_arr["y_har"]]),
        np.concatenate([ref_arr["std_preds"], ref_arr["harsh_preds"]]),
        labels=list(range(len(SIGNAL_CLASSES))),
    ).tolist()
    cm_op = confusion_matrix(
        np.concatenate([ref_arr["y_std"][std_op_mask], ref_arr["y_har"][ref_arr["snr_har"] >= 0.0]]),
        np.concatenate([ref_arr["std_preds"][std_op_mask], ref_arr["harsh_preds"][ref_arr["snr_har"] >= 0.0]]),
        labels=list(range(len(SIGNAL_CLASSES))),
    ).tolist()

    def _eval_bursts_gpu(iq_b: np.ndarray, sp_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nb, kf = iq_b.shape[0], iq_b.shape[1]
        lg, emb = predict_waveformer_gpu(m1, iq_b.reshape(nb * kf, 2, IQ_LENGTH), sp_b.reshape(nb * kf, 2, 64, 64), device)
        return lg.reshape(nb, kf, -1), emb.reshape(nb, kf, -1)

    def _run_multiframe_protocol(corr_mode: str, base_seed: int) -> Tuple[Dict[str, Any], int]:
        ms_iq, ms_sp, ms_y, ms_snr = generate_unseen_multiframe_bursts("standard", bursts_per_cell=MF_BURSTS_PER_CELL, k_frames=16, seed=base_seed, channel_correlation=corr_mode)
        ms_lg, ms_emb = _eval_bursts_gpu(ms_iq, ms_sp)
        del ms_sp
        mh_iq, mh_sp, mh_y, mh_snr = generate_unseen_multiframe_bursts("harsh", bursts_per_cell=MF_BURSTS_PER_CELL, k_frames=16, seed=base_seed + 1000, channel_correlation=corr_mode)
        mh_lg, mh_emb = _eval_bursts_gpu(mh_iq, mh_sp)
        del mh_sp
        mo_iq, mo_sp, _, mo_snr = generate_unseen_multiframe_bursts("ood", bursts_per_cell=MF_BURSTS_PER_CELL, k_frames=16, seed=base_seed + 2000, channel_correlation=corr_mode)
        mo_lg, mo_emb = _eval_bursts_gpu(mo_iq, mo_sp)
        del mo_sp, mo_iq

        mf_s: Dict[str, Any] = {"standard": {}, "harsh": {}, "ood": {}, "standard_bursts": int(len(ms_y)), "harsh_bursts": int(len(mh_y)), "ood_bursts": int(len(mo_snr))}
        mf_s["standard"]["K1"] = _summarize_metrics(softmax_np(ms_lg[:, 0, :], temp1), ms_y, ms_snr, EVAL_SNR_LEVELS_DB)
        mf_s["harsh"]["K1"] = _summarize_metrics(softmax_np(mh_lg[:, 0, :], temp1), mh_y, mh_snr, HARSH_OFFGRID_SNRS_DB)
        f1_id, s1_id = ood1.is_ood_snr_aware(ms_emb[:, 0, :], ms_lg[:, 0, :])
        f1_oo, s1_oo = ood1.is_ood_snr_aware(mo_emb[:, 0, :], mo_lg[:, 0, :])
        o1_all = evaluate_ood_detection(s1_id, s1_oo)
        o1_op = evaluate_ood_detection(s1_id[ms_snr >= 0.0], s1_oo[mo_snr >= 0.0])
        mf_s["ood"]["K1"] = {
            **o1_op, "all_auroc": o1_all["ood_auroc"], "all_fpr95": o1_all["ood_fpr95"],
            "op_tpr": round(float(np.mean(f1_oo[mo_snr >= 0.0])), 4),
            "id_low_false_ood": round(float(np.mean(f1_id[ms_snr <= -5.0])), 4),
            "id_op_false_ood": round(float(np.mean(f1_id[ms_snr >= 0.0])), 4),
        }
        for kf in (2, 4, 8, 16):
            fs = mf_cals[kf].predict(ms_lg[:, :kf], ms_emb[:, :kf], iq_bursts=ms_iq[:, :kf])
            fh = mf_cals[kf].predict(mh_lg[:, :kf], mh_emb[:, :kf], iq_bursts=mh_iq[:, :kf])
            fb_id, sb_id = ood1.score_burst(ms_emb[:, :kf], ms_lg[:, :kf])
            fb_oo, sb_oo = ood1.score_burst(mo_emb[:, :kf], mo_lg[:, :kf])
            mf_s["standard"][f"K{kf}"] = _summarize_metrics(fs["probs"], ms_y, ms_snr, EVAL_SNR_LEVELS_DB)
            mf_s["harsh"][f"K{kf}"] = _summarize_metrics(fh["probs"], mh_y, mh_snr, HARSH_OFFGRID_SNRS_DB)
            oa = evaluate_ood_detection(sb_id, sb_oo)
            oo = evaluate_ood_detection(sb_id[ms_snr >= 0.0], sb_oo[mo_snr >= 0.0])
            mf_s["ood"][f"K{kf}"] = {
                **oo, "all_auroc": oa["ood_auroc"], "all_fpr95": oa["ood_fpr95"],
                "op_tpr": round(float(np.mean(fb_oo[mo_snr >= 0.0])), 4),
                "id_low_false_ood": round(float(np.mean(fb_id[ms_snr <= -5.0])), 4),
                "id_op_false_ood": round(float(np.mean(fb_id[ms_snr >= 0.0])), 4),
            }
        tot_w = (len(ms_y) + len(mh_y) + len(mo_snr)) * 16
        del ms_iq, mh_iq
        return mf_s, tot_w

    mf_summary_iid, n_mf_iid_w = _run_multiframe_protocol("iid", 990_000)
    mf_summary_blk, n_mf_blk_w = _run_multiframe_protocol("block_fading", 994_000)

    def _zs_probe(iq_c_arr: np.ndarray) -> Dict[str, Any]:
        pl, ol, fl = [], [], []
        for s in range(0, len(iq_c_arr), 3000):
            i2, s2 = batch_complex_to_dual(iq_c_arr[s : s + 3000])
            lg, emb = predict_waveformer_gpu(m1, i2, s2, device, batch_size=512)
            pl.append(softmax_np(lg, temperature=temp1))
            fg, sc = ood1.is_ood_snr_aware(emb, lg, temperature=ood1.temperature)
            ol.append(sc)
            fl.append(fg)
        pr, od, f_g = np.concatenate(pl), np.concatenate(ol), np.concatenate(fl)
        preds = np.argmax(pr, axis=1)
        return {
            "n_samples": int(len(iq_c_arr)),
            "benign_rate": round(float(np.mean(np.isin(preds, BENIGN_CLASS_IDS))), 4),
            "threat_flag_rate": round(float(np.mean(np.isin(preds, THREAT_CLASS_IDS))), 4),
            "ood_flag_rate": round(float(np.mean(f_g)), 4),
            "combined_threat_or_ood_rate": round(float(np.mean(np.isin(preds, THREAT_CLASS_IDS) | f_g)), 4),
            "mean_ood_score": round(float(np.mean(od)), 4),
        }

    iwr_data = download_and_load_ti_iwr1642(max_windows=IWR_WINDOWS)
    drone5g_data = download_and_load_tampere_5g_probe(windows_per_file=1500)
    ds_drone, _ = download_and_load_tampere_dronerf()
    ds_rwc = load_heterosignal_rwc()
    ds_its = load_radiopile_its_band()
    ds_amc = load_heterosignal_amc2018a(block_disjoint=True)

    zs_iwr = _zs_probe(iwr_data["iq_c"])
    zs_drone = _zs_probe(ds_drone.iq_test_c)
    zs_drone5g = _zs_probe(drone5g_data["iq_c"])
    rwc_all_c = np.concatenate([ds_rwc.iq_train_c, ds_rwc.iq_val_c, ds_rwc.iq_test_c], axis=0)
    rwc_all_s = np.concatenate([ds_rwc.snr_train, ds_rwc.snr_val, ds_rwc.snr_test], axis=0)
    zs_rwc = _zs_probe(rwc_all_c[rwc_all_s >= 0.0])

    noise_cls_id = [i for i, cn in enumerate(ds_its.class_names) if "noise" in cn.lower()]
    its_benign_m = (~np.isin(ds_its.y_test, noise_cls_id)) & (ds_its.snr_test >= 0.0)
    zs_its_benign = _zs_probe(ds_its.iq_test_c[its_benign_m])

    benign_comm_names = {"BPSK", "QPSK", "16QAM", "64QAM", "OQPSK", "GMSK", "FM"}
    benign_comm_ids = [i for i, mn in enumerate(ds_amc.class_names) if mn in benign_comm_names]
    zs_usrp_noise = _zs_probe(ds_amc.iq_test_c[ds_amc.snr_test <= -18.0])
    zs_usrp_comm = _zs_probe(ds_amc.iq_test_c[np.isin(ds_amc.y_test, benign_comm_ids) & (ds_amc.snr_test >= 0.0) & (ds_amc.snr_test <= 14.0)])
    del ds_drone, ds_rwc, ds_its, ds_amc
    gc.collect()

    report["stage4_calibration_multik_zeroshot"] = {
        "model_specs": {
            "param_count": art1["param_count"],
            "temperature": round(float(temp1), 4),
            "ood_threshold": round(float(ood1.threshold), 4),
            "ood_burst_thresholds": {str(k): round(float(v), 4) for k, v in sorted(ood1.burst_thresholds.items())},
            "ood_burst_low_offsets": {str(k): round(float(v), 4) for k, v in sorted(ood1.burst_low_offsets.items())},
            "ood_burst_op_var_ref": round(float(ood1.burst_op_var_ref), 5) if ood1.burst_op_var_ref is not None else None,
            "onnx_fp32": onnx_info,
            "onnx_int8": onnx_int8_info,
            "unprofiled_hoc_ablation_ms": unprof_hoc_delta,
        },
        "conformal": {"std_all_snr": conf_std_all, "std_operational": conf_std_op, "harsh_all_snr": conf_harsh_all},
        "combined_confusion_matrix": cm_all,
        "combined_op_confusion_matrix": cm_op,
        "unseen_multiframe_fusion": mf_summary_iid,
        "unseen_multiframe_block_fading": mf_summary_blk,
        "zero_shot_probes": {
            "ti_iwr1642": zs_iwr,
            "tampere_dronerf_10drone_2g": zs_drone,
            "tampere_dronerf_5g_crossband": zs_drone5g,
            "radchar_op_zero_shot": zs_rwc,
            "radiopile_its_real_benign_ota": zs_its_benign,
            "usrp_ota_thermal_noise_neg_ctrl": zs_usrp_noise,
            "usrp_ota_benign_comms_neg_ctrl": zs_usrp_comm,
        },
    }
    _save_report(report)

    del m1, m2, rwc_all_c, rwc_all_s
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n[Stage 5/5] Isolated CPU ONNX Verification + Layer Profiling + 2x2 NLOS TDOA + MC + Full-Waveform CFAR...", flush=True)
    with tempfile.TemporaryDirectory(prefix="aegis_q1_mc_") as tmp_d:
        cfg_p, out_p = Path(tmp_d) / "mc_cfg.json", Path(tmp_d) / "mc_out.json"
        cfg_p.write_text(
            json.dumps({
                "fp32_onnx_path": str(fp32_onnx),
                "int8_onnx_path": str(int8_onnx),
                "ood_detector_path": str(ood_path),
                "std_per_class": STD_PER_CLASS,
                "harsh_per_class": HARSH_PER_CLASS,
                "ood_per_family": OOD_PER_FAMILY,
                "mc_runs": 100,
                "harsh_mc_runs": 30,
                "waveform_mc_runs": 20,
            }),
            encoding="utf-8",
        )
        subprocess.run([sys.executable, "-m", "passive_shield.evaluation.massive_ort_worker", "--config-json", str(cfg_p), "--output-json", str(out_p)], cwd=str(ROOT), check=True)
        onnx_worker_res = json.loads(out_p.read_text(encoding="utf-8"))

    report["stage5_onnx_and_city_shield"] = onnx_worker_res
    report["total_wall_time_s"] = round(time.perf_counter() - t_wall, 2)

    unique_unseen = (
        STD_PER_CLASS * 6 + HARSH_PER_CLASS * 6 + OOS_PER_CLASS * 6 + OOD_PER_FAMILY * 6
        + n_mf_iid_w + n_mf_blk_w
        + int(iwr_data["n_samples"])
        + int(drone5g_data["n_samples"])
        + sum(int(v["n_test"]) for v in ext_results.values())
    )
    total_evals = unique_unseen + int(zs_drone["n_samples"]) + int(zs_rwc["n_samples"]) + int(zs_its_benign["n_samples"]) + int(zs_usrp_noise["n_samples"]) + int(zs_usrp_comm["n_samples"])
    report["unique_unseen_test_samples"] = int(unique_unseen)
    report["total_evaluations_including_zeroshot_probes"] = int(total_evals)
    _save_report(report)

    (PKG_DIR / "models").mkdir(parents=True, exist_ok=True)
    (PKG_DIR / "reports").mkdir(parents=True, exist_ok=True)
    for src, dst in [
        (fp32_onnx, PKG_DIR / "models" / "AegisWaveFormer.onnx"),
        (int8_onnx, PKG_DIR / "models" / "AegisWaveFormer_int8.onnx"),
        (ens2_onnx, PKG_DIR / "models" / "AegisWaveFormer_ens2.onnx"),
        (ckpt_path, PKG_DIR / "models" / "AegisWaveFormer.pt"),
        (ood_path, PKG_DIR / "models" / "ood_detector.json"),
        (ood_ens_path, PKG_DIR / "models" / "ood_detector_ens2.json"),
        (conf_path, PKG_DIR / "models" / "conformal_calibrator.json"),
        (conf_ens_path, PKG_DIR / "models" / "conformal_calibrator_ens2.json"),
        (mf_cal_path, PKG_DIR / "models" / "multiframe_calibrator.json"),
        (mf_cal_ens_path, PKG_DIR / "models" / "multiframe_calibrator_ens2.json"),
        (REPORT_PATH, PKG_DIR / "reports" / "archival_benchmark_report.json"),
    ]:
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    print(f"\n=== ALL 5 STAGES COMPLETE in {report['total_wall_time_s']:.1f}s | Unique Unseen={unique_unseen:,} | Total Evals={total_evals:,} ===", flush=True)


if __name__ == "__main__":
    main()
