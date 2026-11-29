from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

from passive_shield.config import (
    BENIGN_CLASS_IDS,
    CRITICAL_RADAR_THREAT_IDS,
    EVAL_SNR_LEVELS_DB,
    SIGNAL_CLASSES,
    THREAT_CLASS_IDS,
)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / (np.sum(e, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def softplus_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 30.0, x64, np.log1p(np.exp(np.clip(x64, -50.0, 30.0))))


def evidential_dirichlet_from_logits(
    logits: np.ndarray,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    evidence = softplus_np(z)
    alpha = evidence + 1.0
    strength = np.sum(alpha, axis=1, keepdims=True) + 1e-12
    probs = (alpha / strength).astype(np.float32)
    vacuity = (float(z.shape[1]) / strength.squeeze(1)).astype(np.float32)
    return alpha.astype(np.float32), probs, vacuity


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray, bounds: Tuple[float, float] = (0.2, 12.0)) -> float:
    def nll(t: float) -> float:
        probs = softmax_np(val_logits, temperature=t)
        p_true = np.clip(probs[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=bounds, method="bounded")
    return float(res.x)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def free_energy_ood_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    z = np.asarray(logits, dtype=np.float64) / t
    m = np.max(z, axis=1, keepdims=True)
    lse = m.squeeze(1) + np.log(np.sum(np.exp(z - m), axis=1) + 1e-12)
    return (-t * lse).astype(np.float32)


class CosinePrototypeOOD:
    def __init__(
        self,
        shrink: float = 0.08,
        weights: Optional[Tuple[float, float, float, float]] = None,
        knn_k: int = 12,
    ) -> None:
        self.shrink = float(shrink)
        self.knn_k = int(knn_k)
        self.weights: Tuple[float, float, float, float] = weights if weights is not None else (0.18, 0.42, 0.28, 0.12)
        self.means: Optional[np.ndarray] = None
        self.unit_means: Optional[np.ndarray] = None
        self.precision: Optional[np.ndarray] = None
        self.class_precisions: Optional[np.ndarray] = None
        self.knn_bank: Optional[np.ndarray] = None

        self.e_mean: float = 0.0
        self.e_std: float = 1.0
        self.m_mean: float = 0.0
        self.m_std: float = 1.0
        self.c_mean: float = 0.0
        self.c_std: float = 1.0
        self.v_mean: float = 0.0
        self.v_std: float = 1.0

        # Dual-manifold low-SNR ID model for unified mixture-density OOD scoring
        self.low_means: Optional[np.ndarray] = None
        self.low_precision: Optional[np.ndarray] = None
        self.low_knn_bank: Optional[np.ndarray] = None
        self.low_m_mean: float = 0.0
        self.low_m_std: float = 1.0
        self.low_c_mean: float = 0.0
        self.low_c_std: float = 1.0
        self.low_e_mean: float = 0.0
        self.low_e_std: float = 1.0
        self.low_scale: float = 1.0
        self.low_offset: float = 0.0
        self.noise_prox_tau: Optional[float] = None
        self.noise_prox_scale: float = 2.0

        self.all_snr_knn_bank: Optional[np.ndarray] = None
        self.all_snr_knn_threshold: Optional[float] = None
        self.burst_thresholds: Dict[int, float] = {}
        self.burst_low_offsets: Dict[int, float] = {}
        self.burst_op_var_ref: Optional[float] = None
        self.burst_low_alpha: float = 0.50
        self.v3_enabled: bool = True
        self.v4_mixture: bool = False
        self.ens_members: Optional[List["CosinePrototypeOOD"]] = None
        self.ens_splits: Optional[Tuple[int, int]] = None
        self.temperature: float = 1.0
        self.threshold: float = 1.65

    @staticmethod
    def _fit_gaussian_params(emb: np.ndarray, labels: np.ndarray, shrink: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        classes = sorted(np.unique(labels).tolist())
        means, centered_parts, per_class_pts = [], [], []
        for c in classes:
            pts = emb[labels == c]
            mu = np.mean(pts, axis=0)
            means.append(mu)
            diff = pts - mu[None, :]
            centered_parts.append(diff)
            per_class_pts.append(diff)
        means_arr = np.stack(means, axis=0)
        centered = np.concatenate(centered_parts, axis=0)
        n_pts, d_dim = centered.shape
        cov_tied = (centered.T @ centered) / max(float(n_pts - len(means)), 1.0)
        diag_scale = float(np.trace(cov_tied) / max(d_dim, 1))
        eye = np.eye(d_dim, dtype=np.float64)
        cov_reg = (1.0 - shrink) * cov_tied + shrink * max(diag_scale, 1e-4) * eye
        precision = np.linalg.inv(cov_reg)

        cls_precs = []
        for pts_c in per_class_pts:
            if len(pts_c) >= max(16, d_dim // 2):
                cov_c = (pts_c.T @ pts_c) / max(float(len(pts_c) - 1), 1.0)
                blend_c = 0.70 * cov_c + 0.30 * cov_tied
                tr_c = float(np.trace(blend_c) / max(d_dim, 1))
                cov_c_reg = (1.0 - shrink) * blend_c + shrink * max(tr_c, 1e-4) * eye + 1e-5 * eye
                cls_precs.append(np.linalg.inv(cov_c_reg))
            else:
                cls_precs.append(precision.copy())
        return means_arr, precision, np.stack(cls_precs, axis=0)

    @staticmethod
    def _sample_unit_bank(emb: np.ndarray, labels: np.ndarray, max_total: int = 600) -> np.ndarray:
        classes = sorted(np.unique(labels).tolist())
        per_cls_cap = max(10, max_total // max(len(classes), 1))
        parts = []
        for c in classes:
            pts = emb[labels == c]
            if len(pts) > per_cls_cap:
                step = max(1, len(pts) // per_cls_cap)
                pts = pts[::step][:per_cls_cap]
            if len(pts) > 0:
                parts.append(pts)
        raw = np.concatenate(parts, axis=0)
        return (raw / (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

    @staticmethod
    def _stratified_folds(
        labels: np.ndarray,
        n_folds: int = 5,
        seed: int = 123,
        group_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        folds = np.zeros(len(labels), dtype=np.int64)
        if group_ids is None:
            for c in np.unique(labels):
                idx = np.where(labels == c)[0]
                rng.shuffle(idx)
                for pos, i in enumerate(idx):
                    folds[i] = pos % n_folds
            return folds
        gids = np.asarray(group_ids)
        for c in np.unique(labels):
            idx = np.where(labels == c)[0]
            uniq_g = np.unique(gids[idx])
            rng.shuffle(uniq_g)
            g_to_fold = {g: pos % n_folds for pos, g in enumerate(uniq_g)}
            for i in idx:
                folds[i] = g_to_fold[gids[i]]
        return folds

    def _compute_grouped_oof_scores(
        self,
        emb_op: np.ndarray,
        lbl_op: np.ndarray,
        lg_op: np.ndarray,
        emb_all: Optional[np.ndarray] = None,
        lbl_all: Optional[np.ndarray] = None,
        lg_all: Optional[np.ndarray] = None,
        snr_all: Optional[np.ndarray] = None,
        group_ids: Optional[np.ndarray] = None,
        all_snr_group_ids: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        emb = np.asarray(emb_op, dtype=np.float64)
        lbl = np.asarray(lbl_op, dtype=np.int64)
        lg = np.asarray(lg_op, dtype=np.float64)
        oof_op = np.empty(len(emb), dtype=np.float64)
        if len(emb) >= 60:
            folds_op = self._stratified_folds(lbl, n_folds=5, seed=123, group_ids=group_ids)
            for f in range(5):
                va_m = folds_op == f
                tr_m = ~va_m
                f_mu, f_pr, f_cpr = self._fit_gaussian_params(emb[tr_m], lbl[tr_m], self.shrink)
                f_bank = self._sample_unit_bank(emb[tr_m], lbl[tr_m], max_total=720)
                fe_tr = free_energy_ood_score(lg[tr_m], temperature=self.temperature)
                fm_tr = self._mahalanobis_min(emb[tr_m], f_mu, f_pr, f_cpr)
                fc_tr = self._knn_dist_against_bank(emb[tr_m], f_bank, skip_self=True)
                _, _, fv_tr = evidential_dirichlet_from_logits(lg[tr_m], temperature=self.temperature)

                fe_va = (free_energy_ood_score(lg[va_m], temperature=self.temperature) - float(np.mean(fe_tr))) / float(np.std(fe_tr) + 1e-6)
                fm_va = (self._mahalanobis_min(emb[va_m], f_mu, f_pr, f_cpr) - float(np.mean(fm_tr))) / float(np.std(fm_tr) + 1e-6)
                fc_va = (self._knn_dist_against_bank(emb[va_m], f_bank, skip_self=False) - float(np.mean(fc_tr))) / float(np.std(fc_tr) + 1e-6)
                _, _, fv_raw = evidential_dirichlet_from_logits(lg[va_m], temperature=self.temperature)
                fv_va = (fv_raw - float(np.mean(fv_tr))) / float(np.std(fv_tr) + 1e-6)
                we, wm, wc, wv = self.weights
                oof_op[va_m] = we * fe_va + wm * fm_va + wc * fc_va + wv * fv_va
        else:
            oof_op = self.score_op(emb, lg, temperature=self.temperature, skip_self=True).astype(np.float64)

        if emb_all is None or lbl_all is None or self.low_means is None:
            return oof_op, None

        emb_a = np.asarray(emb_all, dtype=np.float64)
        lbl_a = np.asarray(lbl_all, dtype=np.int64)
        lg_a = np.asarray(lg_all, dtype=np.float64) if lg_all is not None else None
        if snr_all is not None and np.any(snr_all < 0.0):
            low_m = np.asarray(snr_all) < 0.0
            emb_low, lbl_low = emb_a[low_m], lbl_a[low_m]
            lg_low = lg_a[low_m] if lg_a is not None else None
            grp_low = np.asarray(all_snr_group_ids)[low_m] if all_snr_group_ids is not None else None
        else:
            emb_low, lbl_low, lg_low = emb_a, lbl_a, lg_a
            grp_low = np.asarray(all_snr_group_ids) if all_snr_group_ids is not None else None

        oof_low = np.empty(len(emb_low), dtype=np.float64)
        folds_low = self._stratified_folds(lbl_low, n_folds=5, seed=456, group_ids=grp_low)
        for f in range(5):
            va_m = folds_low == f
            tr_m = ~va_m
            l_mu, l_pr, _ = self._fit_gaussian_params(emb_low[tr_m], lbl_low[tr_m], shrink=self.shrink)
            l_bank = self._sample_unit_bank(emb_low[tr_m], lbl_low[tr_m], max_total=720)
            lm_tr = self._mahalanobis_min(emb_low[tr_m], l_mu, l_pr, None)
            lc_tr = self._knn_dist_against_bank(emb_low[tr_m], l_bank, skip_self=True)
            lm_va = (self._mahalanobis_min(emb_low[va_m], l_mu, l_pr, None) - float(np.mean(lm_tr))) / float(np.std(lm_tr) + 1e-6)
            lc_va = (self._knn_dist_against_bank(emb_low[va_m], l_bank, skip_self=False) - float(np.mean(lc_tr))) / float(np.std(lc_tr) + 1e-6)
            oof_low[va_m] = 0.85 * lm_va + 0.15 * lc_va

        oof_low_cal = self.low_scale * oof_low + self.low_offset
        oof_op_on_low = self.score_op(emb_low, lg_low, temperature=self.temperature, skip_self=False) if lg_low is not None else oof_low_cal
        oof_low_on_op = self.low_scale * self._score_low_raw(emb, lg, temperature=self.temperature, skip_self=False) + self.low_offset
        mix_oof_op = np.minimum(oof_op, oof_low_on_op)
        mix_oof_low = np.minimum(oof_op_on_low, oof_low_cal)
        return mix_oof_op, mix_oof_low

    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        logits: np.ndarray,
        temperature: float = 1.0,
        target_id_percentile: float = 95.5,
        all_snr_embeddings: Optional[np.ndarray] = None,
        all_snr_labels: Optional[np.ndarray] = None,
        all_snr_logits: Optional[np.ndarray] = None,
        all_snr_snrs: Optional[np.ndarray] = None,
        all_snr_percentile: float = 95.5,
        group_ids: Optional[np.ndarray] = None,
        all_snr_group_ids: Optional[np.ndarray] = None,
    ) -> "CosinePrototypeOOD":
        emb = np.asarray(embeddings, dtype=np.float64)
        lbl_op = np.asarray(labels, dtype=np.int64)
        lg_op = np.asarray(logits, dtype=np.float64)
        self.temperature = float(temperature)
        self.v3_enabled = True

        self.means, self.precision, self.class_precisions = self._fit_gaussian_params(emb, lbl_op, self.shrink)
        self.unit_means = self.means / (np.linalg.norm(self.means, axis=1, keepdims=True) + 1e-12)
        self.knn_bank = self._sample_unit_bank(emb, lbl_op, max_total=720)

        e_scores = free_energy_ood_score(lg_op, temperature=self.temperature)
        m_scores = self._mahalanobis_min(emb, self.means, self.precision, self.class_precisions)
        c_scores = self._knn_dist_against_bank(emb, self.knn_bank, skip_self=True)
        _, _, v_scores = evidential_dirichlet_from_logits(lg_op, temperature=self.temperature)

        self.e_mean, self.e_std = float(np.mean(e_scores)), float(np.std(e_scores) + 1e-6)
        self.m_mean, self.m_std = float(np.mean(m_scores)), float(np.std(m_scores) + 1e-6)
        self.c_mean, self.c_std = float(np.mean(c_scores)), float(np.std(c_scores) + 1e-6)
        self.v_mean, self.v_std = float(np.mean(v_scores)), float(np.std(v_scores) + 1e-6)

        self.v4_mixture = False
        self.low_means = None
        self.low_precision = None
        self.low_knn_bank = None
        self.all_snr_knn_bank = None
        self.all_snr_knn_threshold = None

        oof_op, _ = self._compute_grouped_oof_scores(emb, lbl_op, lg_op, group_ids=group_ids)

        if all_snr_embeddings is not None and all_snr_labels is not None and len(all_snr_embeddings) >= self.knn_k * 2:
            emb_all = np.asarray(all_snr_embeddings, dtype=np.float64)
            lbl_all = np.asarray(all_snr_labels, dtype=np.int64)
            if all_snr_snrs is not None and np.any(all_snr_snrs < 0.0):
                low_m = np.asarray(all_snr_snrs) < 0.0
                emb_low = emb_all[low_m]
                lbl_low = lbl_all[low_m]
                lg_low = np.asarray(all_snr_logits, dtype=np.float64)[low_m] if all_snr_logits is not None else None
                grp_low = np.asarray(all_snr_group_ids)[low_m] if all_snr_group_ids is not None else None
            else:
                low_m = np.ones(len(emb_all), dtype=bool)
                emb_low = emb_all
                lbl_low = lbl_all
                lg_low = np.asarray(all_snr_logits, dtype=np.float64) if all_snr_logits is not None else None
                grp_low = np.asarray(all_snr_group_ids) if all_snr_group_ids is not None else None

            if len(emb_low) >= max(60, self.knn_k * 2):
                self.low_means, self.low_precision, _ = self._fit_gaussian_params(emb_low, lbl_low, shrink=self.shrink)
                self.low_knn_bank = self._sample_unit_bank(emb_low, lbl_low, max_total=720)
                lm_s = self._mahalanobis_min(emb_low, self.low_means, self.low_precision, None)
                lc_s = self._knn_dist_against_bank(emb_low, self.low_knn_bank, skip_self=True)
                self.low_m_mean, self.low_m_std = float(np.mean(lm_s)), float(np.std(lm_s) + 1e-6)
                self.low_c_mean, self.low_c_std = float(np.mean(lc_s)), float(np.std(lc_s) + 1e-6)
                if lg_low is not None:
                    le_s = free_energy_ood_score(lg_low, temperature=self.temperature)
                    self.low_e_mean, self.low_e_std = float(np.mean(le_s)), float(np.std(le_s) + 1e-6)
                else:
                    self.low_e_mean, self.low_e_std = self.e_mean, self.e_std

                oof_low = np.empty(len(emb_low), dtype=np.float64)
                folds_low = self._stratified_folds(lbl_low, n_folds=5, seed=456, group_ids=grp_low)
                for f in range(5):
                    va_m = folds_low == f
                    tr_m = ~va_m
                    l_mu, l_pr, _ = self._fit_gaussian_params(emb_low[tr_m], lbl_low[tr_m], shrink=self.shrink)
                    l_bank = self._sample_unit_bank(emb_low[tr_m], lbl_low[tr_m], max_total=720)
                    lm_tr = self._mahalanobis_min(emb_low[tr_m], l_mu, l_pr, None)
                    lc_tr = self._knn_dist_against_bank(emb_low[tr_m], l_bank, skip_self=True)
                    lm_va = (self._mahalanobis_min(emb_low[va_m], l_mu, l_pr, None) - float(np.mean(lm_tr))) / float(np.std(lm_tr) + 1e-6)
                    lc_va = (self._knn_dist_against_bank(emb_low[va_m], l_bank, skip_self=False) - float(np.mean(lc_tr))) / float(np.std(lc_tr) + 1e-6)
                    oof_low[va_m] = 0.85 * lm_va + 0.15 * lc_va

                op_p95 = float(np.percentile(oof_op, 95.0))
                low_p95 = float(np.percentile(oof_low, 95.0))
                op_med = float(np.median(oof_op))
                low_med = float(np.median(oof_low))
                self.low_scale = float(np.clip((op_p95 - op_med) / max(low_p95 - low_med, 1e-3), 0.6, 2.5))
                self.low_offset = float(op_p95 - self.low_scale * low_p95)
                self.noise_prox_tau = None
                self.noise_prox_scale = 2.0
                self.v4_mixture = True

                oof_low_cal = self.low_scale * oof_low + self.low_offset
                oof_op_on_low = self.score_op(emb_low, lg_low, temperature=self.temperature, skip_self=False) if lg_low is not None else oof_low_cal
                oof_low_on_op = self.low_scale * self._score_low_raw(emb, lg_op, temperature=self.temperature, skip_self=False) + self.low_offset
                mix_oof_op = np.minimum(oof_op, oof_low_on_op)
                mix_oof_low = np.minimum(oof_op_on_low, oof_low_cal)
                mix_all_oof = np.concatenate([mix_oof_op, mix_oof_low])
                thr_all = float(np.percentile(mix_all_oof, all_snr_percentile))
                thr_op = float(np.percentile(mix_oof_op, target_id_percentile))
                self.threshold = float(max(thr_all, thr_op))
                return self

        self.threshold = float(np.percentile(oof_op, target_id_percentile)) if len(oof_op) >= 20 else 1.65
        return self

    @staticmethod
    def _mahalanobis_min(
        emb: np.ndarray,
        means: np.ndarray,
        precision: np.ndarray,
        class_precisions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        dists = []
        for c in range(means.shape[0]):
            diff = emb - means[c][None, :]
            prec = class_precisions[c] if class_precisions is not None else precision
            d2 = np.sum((diff @ prec) * diff, axis=1)
            dists.append(np.sqrt(np.maximum(d2, 0.0)))
        return np.min(np.stack(dists, axis=1), axis=1).astype(np.float32)

    def _knn_dist_against_bank(self, emb: np.ndarray, bank: np.ndarray, skip_self: bool = False) -> np.ndarray:
        emb_u = (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        k = max(1, min(self.knn_k, len(bank) - 2))
        k_eff = k + 1 if skip_self and len(bank) > k + 1 else k
        out = np.empty(len(emb_u), dtype=np.float32)
        bank_t = bank.T
        for s in range(0, len(emb_u), 2048):
            sims = emb_u[s : s + 2048] @ bank_t
            part = np.partition(sims, sims.shape[1] - k_eff, axis=1)[:, -k_eff:]
            if skip_self and k_eff > k:
                part = np.sort(part, axis=1)[:, :-1]
            out[s : s + 2048] = 1.0 - np.mean(part, axis=1)
        return out

    def _knn_or_cosine_dist(self, emb: np.ndarray, skip_self: bool = False) -> np.ndarray:
        assert self.means is not None
        if self.knn_bank is not None and len(self.knn_bank) >= self.knn_k:
            return self._knn_dist_against_bank(emb, self.knn_bank, skip_self=skip_self)
        emb_u = (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)).astype(np.float64)
        if self.unit_means is None:
            self.unit_means = self.means / (np.linalg.norm(self.means, axis=1, keepdims=True) + 1e-12)
        return (1.0 - np.max(emb_u @ self.unit_means.T, axis=1)).astype(np.float32)

    def score_op(self, embeddings: np.ndarray, logits: np.ndarray, temperature: Optional[float] = None, skip_self: bool = False) -> np.ndarray:
        assert self.means is not None and self.precision is not None
        t = self.temperature if temperature is None else float(temperature)
        emb = np.asarray(embeddings, dtype=np.float64)
        e_z = (free_energy_ood_score(logits, t) - self.e_mean) / self.e_std
        m_z = (self._mahalanobis_min(emb, self.means, self.precision, self.class_precisions) - self.m_mean) / self.m_std
        if not self.v3_enabled:
            return (0.20 * e_z + 0.80 * m_z).astype(np.float32)
        c_z = (self._knn_or_cosine_dist(emb, skip_self=skip_self) - self.c_mean) / self.c_std
        _, _, vac = evidential_dirichlet_from_logits(logits, temperature=t)
        v_z = (vac - self.v_mean) / self.v_std
        we, wm, wc, wv = self.weights
        return (we * e_z + wm * m_z + wc * c_z + wv * v_z).astype(np.float32)

    def _score_low_raw(
        self,
        embeddings: np.ndarray,
        logits: Optional[np.ndarray],
        temperature: Optional[float] = None,
        skip_self: bool = False,
    ) -> np.ndarray:
        assert self.low_means is not None and self.low_precision is not None and self.low_knn_bank is not None
        emb = np.asarray(embeddings, dtype=np.float64)
        lm_z = (self._mahalanobis_min(emb, self.low_means, self.low_precision, None) - self.low_m_mean) / self.low_m_std
        lc_z = (self._knn_dist_against_bank(emb, self.low_knn_bank, skip_self=skip_self) - self.low_c_mean) / self.low_c_std
        return (0.85 * lm_z + 0.15 * lc_z).astype(np.float32)

    def score(self, embeddings: np.ndarray, logits: np.ndarray, temperature: Optional[float] = None, skip_self: bool = False) -> np.ndarray:
        if self.ens_members is not None and self.ens_splits is not None:
            d1 = self.ens_splits[0]
            e1, e2 = embeddings[:, :d1], embeddings[:, d1 : d1 + self.ens_splits[1]]
            s1 = self.ens_members[0].score(e1, logits, temperature=self.ens_members[0].temperature, skip_self=skip_self)
            s2 = self.ens_members[1].score(e2, logits, temperature=self.ens_members[1].temperature, skip_self=skip_self)
            return (0.5 * (s1 + s2)).astype(np.float32)
        s_op = self.score_op(embeddings, logits, temperature=temperature, skip_self=skip_self)
        if self.v4_mixture and self.low_means is not None and self.low_precision is not None and self.low_knn_bank is not None:
            s_low = self.low_scale * self._score_low_raw(embeddings, logits, temperature=temperature, skip_self=skip_self) + self.low_offset
            s_min = np.minimum(s_op, s_low)
            if self.noise_prox_tau is not None:
                emb64 = np.asarray(embeddings, dtype=np.float64)
                prec0 = self.class_precisions[0] if self.class_precisions is not None else self.precision
                diff0 = emb64 - self.means[0][None, :]
                d0 = np.sqrt(np.maximum(np.sum((diff0 @ prec0) * diff0, axis=1), 0.0))
                g_low = 1.0 / (1.0 + np.exp(np.clip((d0 - self.noise_prox_tau) / max(self.noise_prox_scale, 1e-3), -20.0, 20.0)))
                return ((1.0 - g_low) * s_op + g_low * s_min).astype(np.float32)
            return s_min.astype(np.float32)
        return s_op

    def is_ood_snr_aware(
        self,
        embeddings: np.ndarray,
        logits: np.ndarray,
        temperature: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        scores = self.score(embeddings, logits, temperature=temperature)
        flags = scores >= self.threshold
        if not self.v4_mixture and self.all_snr_knn_bank is not None and self.all_snr_knn_threshold is not None:
            d_all = self._knn_dist_against_bank(np.asarray(embeddings, dtype=np.float64), self.all_snr_knn_bank, skip_self=False)
            flags = flags & (d_all >= self.all_snr_knn_threshold)
        return flags, scores

    @staticmethod
    def _log2_interp(mapping: Dict[int, float], k_f: float, base_val: float) -> float:
        k_v = float(k_f)
        if k_v <= 1.0 or not mapping:
            return float(base_val)
        k_i = int(round(k_v))
        if abs(k_v - k_i) < 1e-9 and k_i in mapping:
            return float(mapping[k_i])
        ks = sorted(mapping.keys())
        if k_v <= ks[0]:
            t_lo, k_lo = float(base_val), 1.0
            t_hi, k_hi = float(mapping[ks[0]]), float(ks[0])
        elif k_v >= ks[-1]:
            return float(mapping[ks[-1]])
        else:
            idx = int(np.searchsorted(ks, k_v))
            k_lo, k_hi = float(ks[idx - 1]), float(ks[idx])
            t_lo, t_hi = float(mapping[ks[idx - 1]]), float(mapping[ks[idx]])
        alpha = float((np.log2(k_v) - np.log2(k_lo)) / max(np.log2(k_hi) - np.log2(k_lo), 1e-6))
        return float(t_lo + alpha * (t_hi - t_lo))

    def resolve_burst_threshold(self, k_f: float) -> float:
        return self._log2_interp(self.burst_thresholds, k_f, self.threshold)

    def resolve_burst_low_offset(self, k_f: float) -> float:
        return self._log2_interp(self.burst_low_offsets, k_f, 0.0)

    def _burst_op_intra_var(self, emb_seq: np.ndarray) -> np.ndarray:
        assert self.means is not None and self.precision is not None
        emb64 = np.asarray(emb_seq, dtype=np.float64)
        n_b, k_f, d_e = emb64.shape
        if k_f <= 1:
            return np.zeros(n_b, dtype=np.float64)
        mu_e = np.mean(emb64, axis=1)
        d_cls = []
        for c in range(self.means.shape[0]):
            df = mu_e - self.means[c][None, :]
            pr = self.class_precisions[c] if self.class_precisions is not None else self.precision
            d_cls.append(np.sum((df @ pr) * df, axis=1))
        c_hat = np.argmin(np.stack(d_cls, axis=1), axis=1)
        diff = emb64 - mu_e[:, None, :]
        v_op = np.empty(n_b, dtype=np.float64)
        denom = float(max((k_f - 1) * d_e, 1))
        for i in range(n_b):
            pr = self.class_precisions[c_hat[i]] if self.class_precisions is not None else self.precision
            v_op[i] = float(np.sum((diff[i] @ pr) * diff[i])) / denom
        return v_op

    def _burst_manifold_scores(
        self,
        emb_seq: np.ndarray,
        logits_seq: np.ndarray,
        temperature: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        t = self.temperature if temperature is None else float(temperature)
        n_b, k_f, d_e = emb_seq.shape
        n_c = logits_seq.shape[2]
        flat_e = emb_seq.reshape(n_b * k_f, d_e)
        flat_l = logits_seq.reshape(n_b * k_f, n_c)
        _, _, vac = evidential_dirichlet_from_logits(flat_l, temperature=t)
        w = np.clip(1.0 - 0.65 * vac.reshape(n_b, k_f), 0.35, 1.0)
        w = w / (np.sum(w, axis=1, keepdims=True) + 1e-8)

        emb_bar = np.sum(emb_seq.astype(np.float64) * w[:, :, None], axis=1)
        lg_bar = np.sum(logits_seq.astype(np.float64) * w[:, :, None], axis=1)
        op_bar = self.score_op(emb_bar, lg_bar, temperature=t)
        op_f = self.score_op(flat_e, flat_l, temperature=t).reshape(n_b, k_f)
        s_op_b = (0.60 * op_bar + 0.40 * np.mean(op_f, axis=1)).astype(np.float32)

        if self.v4_mixture and self.low_means is not None and self.low_precision is not None and self.low_knn_bank is not None:
            a_lo = float(np.clip(self.burst_low_alpha, 0.0, 1.0))
            lo_bar = self.low_scale * self._score_low_raw(emb_bar, lg_bar, temperature=t) + self.low_offset
            lo_f = (self.low_scale * self._score_low_raw(flat_e, flat_l, temperature=t) + self.low_offset).reshape(n_b, k_f)
            s_low_b = (a_lo * lo_bar + (1.0 - a_lo) * np.mean(lo_f, axis=1)).astype(np.float32)
            return s_op_b, s_low_b
        return s_op_b, None

    def score_burst(
        self,
        emb_seq: np.ndarray,
        logits_seq: np.ndarray,
        temperature: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        k_f = int(emb_seq.shape[1])
        thr = self.resolve_burst_threshold(k_f)
        if self.ens_members is not None and self.ens_splits is not None:
            d1 = self.ens_splits[0]
            _, sb1 = self.ens_members[0].score_burst(emb_seq[:, :, :d1], logits_seq, temperature=self.ens_members[0].temperature)
            _, sb2 = self.ens_members[1].score_burst(emb_seq[:, :, d1 : d1 + self.ens_splits[1]], logits_seq, temperature=self.ens_members[1].temperature)
            s_ens = (0.5 * (sb1 + sb2)).astype(np.float32)
            return (s_ens >= thr), s_ens
        s_op_b, s_low_b = self._burst_manifold_scores(emb_seq, logits_seq, temperature=temperature)
        if k_f > 1 and self.burst_op_var_ref is not None and self.burst_op_var_ref > 0.0 and self.burst_thresholds:
            v_op = self._burst_op_intra_var(emb_seq)
            r_op = np.clip(v_op / max(float(self.burst_op_var_ref), 1e-6), 0.0, 1.0)
            k_eff = float(k_f) / (1.0 + float(k_f - 1) * (1.0 - r_op))
            thr_eff = np.array([self.resolve_burst_threshold(float(kv)) for kv in k_eff], dtype=np.float64)
            s_op_adj = (s_op_b.astype(np.float64) + (thr - thr_eff)).astype(np.float32)
        else:
            s_op_adj = s_op_b
        if s_low_b is not None:
            delta = self.resolve_burst_low_offset(k_f)
            s_burst = np.minimum(s_op_adj, s_low_b - delta).astype(np.float32)
        else:
            s_burst = s_op_adj
        return (s_burst >= thr), s_burst

    @classmethod
    def build_score_ensemble(
        cls,
        member_a: "CosinePrototypeOOD",
        member_b: "CosinePrototypeOOD",
        val_emb_a: np.ndarray,
        val_lg_a: np.ndarray,
        val_emb_b: np.ndarray,
        val_lg_b: np.ndarray,
        val_labels: np.ndarray,
        val_snrs: np.ndarray,
        temperature: float,
        target_id_percentile: float = 96.0,
        all_snr_percentile: float = 96.0,
        group_ids: Optional[np.ndarray] = None,
    ) -> "CosinePrototypeOOD":
        obj = cls(shrink=member_a.shrink, weights=member_a.weights, knn_k=member_a.knn_k)
        obj.ens_members = [member_a, member_b]
        obj.ens_splits = (int(val_emb_a.shape[1]), int(val_emb_b.shape[1]))
        obj.temperature = float(temperature)
        obj.means = member_a.means.copy() if member_a.means is not None else None
        obj.precision = member_a.precision.copy() if member_a.precision is not None else None

        lge = 0.5 * (np.asarray(val_lg_a, dtype=np.float64) + np.asarray(val_lg_b, dtype=np.float64))
        snrs = np.asarray(val_snrs, dtype=np.float64)
        lbls = np.asarray(val_labels, dtype=np.int64)
        op_m = snrs >= 0.0
        use_m = op_m if int(np.sum(op_m)) >= 30 else np.ones(len(lbls), dtype=bool)
        grp_op = np.asarray(group_ids)[use_m] if group_ids is not None else None

        ea = np.asarray(val_emb_a, dtype=np.float64)
        eb = np.asarray(val_emb_b, dtype=np.float64)
        op_a, lo_a = member_a._compute_grouped_oof_scores(
            ea[use_m], lbls[use_m], lge[use_m],
            ea, lbls, lge, snrs, group_ids=grp_op, all_snr_group_ids=group_ids,
        )
        op_b, lo_b = member_b._compute_grouped_oof_scores(
            eb[use_m], lbls[use_m], lge[use_m],
            eb, lbls, lge, snrs, group_ids=grp_op, all_snr_group_ids=group_ids,
        )
        oof_op = 0.5 * (op_a + op_b)
        oof_all = np.concatenate([oof_op, 0.5 * (lo_a + lo_b)]) if (lo_a is not None and lo_b is not None) else oof_op
        thr_all = float(np.percentile(oof_all, all_snr_percentile))
        thr_op = float(np.percentile(oof_op, target_id_percentile))
        obj.threshold = float(max(thr_all, thr_op))
        return obj

    def fit_burst_thresholds(
        self,
        val_emb_seq: np.ndarray,
        val_logits_seq: np.ndarray,
        k_list: Tuple[int, ...] = (2, 4, 8, 16),
        percentile: float = 97.5,
        val_snrs: Optional[np.ndarray] = None,
        low_snr_percentile: float = 99.0,
        low_alpha: float = 0.50,
    ) -> None:
        if self.ens_members is not None and self.ens_splits is not None:
            d1, d2 = self.ens_splits
            m_a, m_b = self.ens_members
            m_a.fit_burst_thresholds(val_emb_seq[:, :, :d1], val_logits_seq, k_list=k_list, percentile=percentile, val_snrs=val_snrs, low_snr_percentile=low_snr_percentile, low_alpha=low_alpha)
            m_b.fit_burst_thresholds(val_emb_seq[:, :, d1 : d1 + d2], val_logits_seq, k_list=k_list, percentile=percentile, val_snrs=val_snrs, low_snr_percentile=low_snr_percentile, low_alpha=low_alpha)
            self.burst_thresholds = {}
            self.burst_low_offsets = {}
            snrs = None if val_snrs is None else np.asarray(val_snrs, dtype=np.float64)
            op_m = (snrs >= 0.0) if (snrs is not None and int(np.sum(snrs >= 0.0)) >= 15) else np.ones(len(val_emb_seq), dtype=bool)
            has_op_low = snrs is not None and int(np.sum(snrs >= 0.0)) >= 15 and int(np.sum(snrs < 0.0)) >= 15
            prev_thr = float(self.threshold)
            for kf in sorted(int(k) for k in k_list if int(k) <= val_emb_seq.shape[1]):
                _, sb_a = m_a.score_burst(val_emb_seq[:, :kf, :d1], val_logits_seq[:, :kf, :])
                _, sb_b = m_b.score_burst(val_emb_seq[:, :kf, d1 : d1 + d2], val_logits_seq[:, :kf, :])
                sb = 0.5 * (sb_a + sb_b)
                thr_op_e = float(np.percentile(sb[op_m], percentile))
                if has_op_low:
                    low_m = snrs < 0.0
                    low_bins = sorted({round(float(s), 1) for s in snrs[low_m]})
                    slice_qs = [
                        float(np.percentile(sb[np.isclose(snrs, s, atol=0.5)], low_snr_percentile))
                        for s in low_bins
                        if int(np.sum(np.isclose(snrs, s, atol=0.5))) >= 15
                    ]
                    thr_low_e = max(slice_qs) if slice_qs else float(np.percentile(sb[low_m], low_snr_percentile))
                    thr_e = max(thr_op_e, thr_low_e)
                else:
                    thr_e = thr_op_e
                thr_e = min(thr_e, prev_thr - 1e-3)
                self.burst_thresholds[kf] = round(thr_e, 5)
                prev_thr = float(self.burst_thresholds[kf])
                da = m_a.burst_low_offsets.get(kf, 0.0)
                db = m_b.burst_low_offsets.get(kf, 0.0)
                self.burst_low_offsets[kf] = round(0.5 * (da + db), 5)
            va, vb = m_a.burst_op_var_ref, m_b.burst_op_var_ref
            self.burst_op_var_ref = round(0.5 * (va + vb), 6) if (va is not None and vb is not None) else None
            self.burst_low_alpha = float(np.clip(low_alpha, 0.0, 1.0))
            return
        max_k = val_emb_seq.shape[1]
        self.burst_thresholds = {}
        self.burst_low_offsets = {}
        self.burst_op_var_ref = None
        self.burst_low_alpha = float(np.clip(low_alpha, 0.0, 1.0))
        snrs = None if val_snrs is None else np.asarray(val_snrs, dtype=np.float64)
        valid_ks = [int(kf) for kf in k_list if 2 <= int(kf) <= max_k]
        if valid_ks:
            k_ref = max(valid_ks)
            if snrs is not None and int(np.sum(snrs >= 0.0)) >= 15:
                v_ref_arr = self._burst_op_intra_var(val_emb_seq[snrs >= 0.0, :k_ref, :])
                self.burst_op_var_ref = round(float(np.median(v_ref_arr)), 6)
            elif len(val_emb_seq) >= 15:
                s_op_r, s_lo_r = self._burst_manifold_scores(val_emb_seq[:, :k_ref, :], val_logits_seq[:, :k_ref, :])
                op_r = (s_op_r <= s_lo_r) if s_lo_r is not None else np.ones(len(val_emb_seq), dtype=bool)
                if int(np.sum(op_r)) >= 15:
                    self.burst_op_var_ref = round(float(np.median(self._burst_op_intra_var(val_emb_seq[op_r, :k_ref, :]))), 6)
        prev_thr = float(self.threshold)
        for kf in sorted(int(k) for k in k_list if int(k) <= max_k):
            s_op_b, s_low_b = self._burst_manifold_scores(val_emb_seq[:, :kf, :], val_logits_seq[:, :kf, :])
            if s_low_b is not None:
                if snrs is not None:
                    op_m = snrs >= 0.0
                    low_m = snrs < 0.0
                else:
                    op_m = s_op_b <= s_low_b
                    low_m = ~op_m
                if int(np.sum(op_m)) >= 15 and int(np.sum(low_m)) >= 15:
                    thr_op = min(float(np.percentile(s_op_b[op_m], percentile)), prev_thr - 1e-3)
                    if snrs is not None:
                        low_bins = sorted({round(float(s), 1) for s in snrs[low_m]})
                        slice_qs = [
                            float(np.percentile(s_low_b[np.isclose(snrs, s, atol=0.5)], low_snr_percentile))
                            for s in low_bins
                            if int(np.sum(np.isclose(snrs, s, atol=0.5))) >= 15
                        ]
                        thr_low = max(slice_qs) if slice_qs else float(np.percentile(s_low_b[low_m], low_snr_percentile))
                    else:
                        thr_low = float(np.percentile(s_low_b[low_m], low_snr_percentile))
                    thr_r = round(thr_op, 5)
                    delta = max(0.0, thr_low - thr_r)
                    self.burst_thresholds[kf] = thr_r
                    self.burst_low_offsets[kf] = round(delta, 5)
                    prev_thr = float(thr_r)
                else:
                    sb = np.minimum(s_op_b, s_low_b)
                    thr_r = round(min(float(np.percentile(sb, percentile)), prev_thr - 1e-3), 5)
                    self.burst_thresholds[kf] = thr_r
                    self.burst_low_offsets[kf] = 0.0
                    prev_thr = float(thr_r)
            else:
                thr_r = round(min(float(np.percentile(s_op_b, percentile)), prev_thr - 1e-3), 5)
                self.burst_thresholds[kf] = thr_r
                prev_thr = float(thr_r)

    def to_dict(self) -> Dict[str, Any]:
        if self.ens_members is not None and self.ens_splits is not None:
            out: Dict[str, Any] = {
                "version": "ens2_score_avg",
                "embed_splits": [int(self.ens_splits[0]), int(self.ens_splits[1])],
                "temperature": float(self.temperature),
                "threshold": float(self.threshold),
                "members": [m.to_dict() for m in self.ens_members],
            }
            if self.burst_thresholds:
                out["burst_thresholds"] = {str(k): float(v) for k, v in sorted(self.burst_thresholds.items())}
            if self.burst_low_offsets:
                out["burst_low_offsets"] = {str(k): float(v) for k, v in sorted(self.burst_low_offsets.items())}
                out["burst_low_alpha"] = float(self.burst_low_alpha)
            if self.burst_op_var_ref is not None:
                out["burst_op_var_ref"] = float(self.burst_op_var_ref)
            return out
        assert self.means is not None and self.precision is not None
        out: Dict[str, Any] = {
            "version": "v4" if self.v4_mixture else ("v3" if self.v3_enabled else "v2"),
            "shrink": float(self.shrink),
            "knn_k": int(self.knn_k),
            "weights": [float(w) for w in self.weights],
            "means": self.means.tolist(),
            "precision": np.round(self.precision, 5).tolist(),
            "e_mean": float(self.e_mean),
            "e_std": float(self.e_std),
            "m_mean": float(self.m_mean),
            "m_std": float(self.m_std),
            "c_mean": float(self.c_mean),
            "c_std": float(self.c_std),
            "v_mean": float(self.v_mean),
            "v_std": float(self.v_std),
            "temperature": float(self.temperature),
            "threshold": float(self.threshold),
        }
        if self.class_precisions is not None:
            out["class_precisions"] = np.round(self.class_precisions, 5).tolist()
        if self.knn_bank is not None:
            out["knn_bank"] = np.round(self.knn_bank, 4).tolist()
        if self.v4_mixture and self.low_means is not None and self.low_precision is not None and self.low_knn_bank is not None:
            out["low_means"] = np.round(self.low_means, 5).tolist()
            out["low_precision"] = np.round(self.low_precision, 5).tolist()
            out["low_knn_bank"] = np.round(self.low_knn_bank, 4).tolist()
            out["low_m_mean"] = float(self.low_m_mean)
            out["low_m_std"] = float(self.low_m_std)
            out["low_c_mean"] = float(self.low_c_mean)
            out["low_c_std"] = float(self.low_c_std)
            out["low_e_mean"] = float(self.low_e_mean)
            out["low_e_std"] = float(self.low_e_std)
            out["low_scale"] = float(self.low_scale)
            out["low_offset"] = float(self.low_offset)
            if self.noise_prox_tau is not None:
                out["noise_prox_tau"] = float(self.noise_prox_tau)
                out["noise_prox_scale"] = float(self.noise_prox_scale)
        if self.burst_thresholds:
            out["burst_thresholds"] = {str(k): float(v) for k, v in sorted(self.burst_thresholds.items())}
        if self.burst_low_offsets:
            out["burst_low_offsets"] = {str(k): float(v) for k, v in sorted(self.burst_low_offsets.items())}
            out["burst_low_alpha"] = float(self.burst_low_alpha)
        if self.burst_op_var_ref is not None:
            out["burst_op_var_ref"] = float(self.burst_op_var_ref)
        if self.all_snr_knn_bank is not None and self.all_snr_knn_threshold is not None:
            out["all_snr_knn_bank"] = np.round(self.all_snr_knn_bank, 4).tolist()
            out["all_snr_knn_threshold"] = float(self.all_snr_knn_threshold)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CosinePrototypeOOD":
        if data.get("version") == "ens2_score_avg" and "members" in data:
            members = [cls.from_dict(m) for m in data["members"]]
            sp_raw = data.get("embed_splits", [96, 96])
            obj = cls(shrink=members[0].shrink, weights=members[0].weights, knn_k=members[0].knn_k)
            obj.ens_members = members
            obj.ens_splits = (int(sp_raw[0]), int(sp_raw[1]))
            obj.means = members[0].means.copy() if members[0].means is not None else None
            obj.precision = members[0].precision.copy() if members[0].precision is not None else None
            obj.temperature = float(data.get("temperature", 1.0))
            obj.threshold = float(data.get("threshold", 1.65))
            if "burst_thresholds" in data:
                obj.burst_thresholds = {int(k): float(v) for k, v in data["burst_thresholds"].items()}
            if "burst_low_offsets" in data:
                obj.burst_low_offsets = {int(k): float(v) for k, v in data["burst_low_offsets"].items()}
            obj.burst_low_alpha = float(data.get("burst_low_alpha", 0.50))
            if "burst_op_var_ref" in data and data["burst_op_var_ref"] is not None:
                obj.burst_op_var_ref = float(data["burst_op_var_ref"])
            return obj
        has_v3 = "c_mean" in data and "v_mean" in data
        w_raw = data.get("weights", [0.18, 0.42, 0.28, 0.12])
        obj = cls(
            shrink=float(data.get("shrink", 0.08)),
            weights=(float(w_raw[0]), float(w_raw[1]), float(w_raw[2]), float(w_raw[3])),
            knn_k=int(data.get("knn_k", 12)),
        )
        obj.means = np.asarray(data["means"], dtype=np.float64)
        obj.unit_means = obj.means / (np.linalg.norm(obj.means, axis=1, keepdims=True) + 1e-12)
        obj.precision = np.asarray(data["precision"], dtype=np.float64)
        if "class_precisions" in data:
            obj.class_precisions = np.asarray(data["class_precisions"], dtype=np.float64)
        if "knn_bank" in data:
            obj.knn_bank = np.asarray(data["knn_bank"], dtype=np.float32)
        if "low_means" in data and "low_precision" in data and "low_knn_bank" in data:
            obj.v4_mixture = True
            obj.low_means = np.asarray(data["low_means"], dtype=np.float64)
            obj.low_precision = np.asarray(data["low_precision"], dtype=np.float64)
            obj.low_knn_bank = np.asarray(data["low_knn_bank"], dtype=np.float32)
            obj.low_m_mean = float(data["low_m_mean"])
            obj.low_m_std = float(data["low_m_std"])
            obj.low_c_mean = float(data["low_c_mean"])
            obj.low_c_std = float(data["low_c_std"])
            obj.low_e_mean = float(data["low_e_mean"])
            obj.low_e_std = float(data["low_e_std"])
            obj.low_scale = float(data["low_scale"])
            obj.low_offset = float(data["low_offset"])
            if "noise_prox_tau" in data:
                obj.noise_prox_tau = float(data["noise_prox_tau"])
                obj.noise_prox_scale = float(data.get("noise_prox_scale", 2.0))
        if "burst_thresholds" in data:
            obj.burst_thresholds = {int(k): float(v) for k, v in data["burst_thresholds"].items()}
        if "burst_low_offsets" in data:
            obj.burst_low_offsets = {int(k): float(v) for k, v in data["burst_low_offsets"].items()}
        obj.burst_low_alpha = float(data.get("burst_low_alpha", 0.60))
        if "burst_op_var_ref" in data and data["burst_op_var_ref"] is not None:
            obj.burst_op_var_ref = float(data["burst_op_var_ref"])
        if "all_snr_knn_bank" in data and "all_snr_knn_threshold" in data:
            obj.all_snr_knn_bank = np.asarray(data["all_snr_knn_bank"], dtype=np.float32)
            obj.all_snr_knn_threshold = float(data["all_snr_knn_threshold"])
        obj.e_mean = float(data["e_mean"])
        obj.e_std = float(data["e_std"])
        obj.m_mean = float(data["m_mean"])
        obj.m_std = float(data["m_std"])
        obj.v3_enabled = has_v3
        if has_v3:
            obj.c_mean = float(data["c_mean"])
            obj.c_std = float(data["c_std"])
            obj.v_mean = float(data["v_mean"])
            obj.v_std = float(data["v_std"])
        obj.temperature = float(data.get("temperature", 1.0))
        obj.threshold = float(data.get("threshold", 1.65))
        return obj

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CosinePrototypeOOD":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


class TemporalEvidenceFuser:
    _temp_override: float = 1.0

    @staticmethod
    def fuse_burst_logits(
        logits_seq: np.ndarray,
        temperature: float = 1.0,
        ood_seq: Optional[np.ndarray] = None,
        use_vacuity_weighting: bool = True,
        class_marginals: Optional[np.ndarray] = None,
        out_temperature: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        n_bursts, k_frames, n_classes = logits_seq.shape
        flat_logits = logits_seq.reshape(n_bursts * k_frames, n_classes)
        frame_probs = softmax_np(flat_logits, temperature=temperature).reshape(n_bursts, k_frames, n_classes)
        alpha_flat, _, vac_flat = evidential_dirichlet_from_logits(flat_logits, temperature=temperature)
        vac = vac_flat.reshape(n_bursts, k_frames)
        ev = (alpha_flat - 1.0).reshape(n_bursts, k_frames, n_classes)

        log_p = np.log(np.clip(frame_probs, 1e-8, 1.0))
        if use_vacuity_weighting:
            w = np.clip(1.0 - 0.75 * vac, 0.25, 1.0)
            w = w / (np.mean(w, axis=1, keepdims=True) + 1e-8)
            fused_log = np.sum(log_p * w[:, :, None], axis=1)
        else:
            fused_log = np.sum(log_p, axis=1)

        if k_frames > 1 and class_marginals is not None:
            marg = np.clip(np.asarray(class_marginals, dtype=np.float64), 1e-4, 1.0)
            marg = marg / np.sum(marg)
            fused_log = fused_log - float(k_frames - 1) * np.log(marg)[None, :]

        fused_log = fused_log - np.max(fused_log, axis=1, keepdims=True)
        out_t = max(float(out_temperature if out_temperature is not None else TemporalEvidenceFuser._temp_override), 1e-4)
        e_f = np.exp(fused_log / out_t)
        fused_probs = (e_f / (np.sum(e_f, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

        alpha_fused = 1.0 + np.sum(ev, axis=1)
        fused_vacuity = (float(n_classes) / (np.sum(alpha_fused, axis=1) + 1e-12)).astype(np.float32)

        out: Dict[str, np.ndarray] = {
            "logits": fused_log.astype(np.float32),
            "probs": fused_probs,
            "preds": np.argmax(fused_probs, axis=1).astype(np.int64),
            "vacuity": fused_vacuity,
        }
        if ood_seq is not None:
            out["ood_score"] = (0.75 * np.mean(ood_seq, axis=1) + 0.25 * np.max(ood_seq, axis=1)).astype(np.float32)
        return out


class MultiFrameEvidenceCalibrator:
    # Canonical blend constants persisted in JSON so training/eval and standalone ONNX stay bit-consistent
    DEFAULT_BLEND: Dict[str, float] = {
        "hi_snr_bayes_max_p": 0.80,
        "hi_snr_mean_max_p": 0.65,
        "benign_sum_p": 0.80,
        "benign_mean_max_p": 0.58,
        "hi_snr_bayes_weight": 0.95,
    }

    def __init__(self, c_reg: float = 0.25, hidden_dim: int = 64, use_mlp: bool = True) -> None:
        self.c_reg = float(c_reg)
        self.hidden_dim = int(hidden_dim)
        self.use_mlp = bool(use_mlp)
        self.k_frames: int = 8
        self.uses_emb: bool = False
        self.base_temperature: float = 1.0
        self.bayes_temperature: float = 1.0
        self.out_temperature: float = 1.0
        self.final_temperature: float = 1.0
        self.blend_cfg: Dict[str, float] = dict(self.DEFAULT_BLEND)
        self.class_marginals: Optional[np.ndarray] = None
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std: Optional[np.ndarray] = None
        self.coef: Optional[np.ndarray] = None
        self.intercept: Optional[np.ndarray] = None
        self.w1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.w2: Optional[np.ndarray] = None
        self.b2: Optional[np.ndarray] = None
        self.bag_nets: Optional[List[List[Tuple[np.ndarray, np.ndarray]]]] = None
        self.model_type: str = "linear"

    @staticmethod
    def noncoherent_iq_burst_stats(iq_bursts: np.ndarray) -> np.ndarray:
        n_b, k_f, _, length = iq_bursts.shape
        sqrt_k = float(np.sqrt(max(k_f, 1)))
        x = iq_bursts[:, :, 0, :].astype(np.float64) + 1j * iq_bursts[:, :, 1, :].astype(np.float64)
        win = np.hanning(length)[None, None, :]
        psd = np.abs(np.fft.fftshift(np.fft.fft(x * win, axis=-1), axes=-1)) ** 2
        psd_avg = np.mean(psd, axis=1) + 1e-12
        psd_norm = psd_avg / np.sum(psd_avg, axis=1, keepdims=True)
        mu_p = np.mean(psd_avg, axis=1, keepdims=True)
        sd_p = np.std(psd_avg, axis=1, keepdims=True)

        sb16_sorted = np.sort(np.sum(psd_norm.reshape(n_b, 16, length // 16), axis=2), axis=1)
        spec_cv = (sd_p / mu_p) * sqrt_k
        spec_max_z = (np.max(psd_avg, axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        spec_p95_z = (np.percentile(psd_avg, 95, axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        spec_ent = -np.sum(psd_norm * np.log(psd_norm + 1e-12), axis=1, keepdims=True) / np.log(length)
        spec_flat = np.exp(np.mean(np.log(psd_avg), axis=1, keepdims=True)) / mu_p
        occ_bw = np.mean(psd_avg > (1.0 + 1.2 / sqrt_k) * mu_p, axis=1, keepdims=True)

        p_sort = np.sort(psd_avg, axis=1)
        top4_z = (np.mean(p_sort[:, -4:], axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        top16_z = (np.mean(p_sort[:, -16:], axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        top64_z = (np.mean(p_sort[:, -64:], axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        bot256_z = (np.mean(p_sort[:, :256], axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        spec_rough = np.std(np.diff(psd_avg / mu_p, axis=1), axis=1, keepdims=True) * sqrt_k
        r1 = np.mean(x[:, :, 1:] * np.conj(x[:, :, :-1]), axis=-1)
        r1_coh = np.abs(np.mean(r1, axis=1, keepdims=True)) * sqrt_k
        q4 = length // 4
        center_bw = np.mean(psd_avg[:, q4 : 3 * q4], axis=1, keepdims=True)
        outer_bw = 0.5 * (np.mean(psd_avg[:, :q4], axis=1, keepdims=True) + np.mean(psd_avg[:, 3 * q4 :], axis=1, keepdims=True))
        spec_bw_ratio = np.log((center_bw + 1e-12) / (outer_bw + 1e-12)) * sqrt_k

        ac_k = np.fft.ifft(np.abs(np.fft.fft(x, n=2 * length, axis=-1)) ** 2, axis=-1)[:, :, :240]
        ac_k = ac_k / (np.abs(ac_k[:, :, :1]) + 1e-12)
        ac_sq = np.mean(np.abs(ac_k) ** 2, axis=1)
        ac_coh = np.abs(np.mean(ac_k, axis=1)) * sqrt_k
        ac_32 = np.max(ac_sq[:, 31:34], axis=1, keepdims=True)
        ac_64 = np.max(ac_sq[:, 63:66], axis=1, keepdims=True)
        ac_32_64_ratio = np.log((ac_32 + 1e-6) / (ac_64 + 1e-6))

        pow_t = x.real**2 + x.imag**2
        env_c = pow_t - np.mean(pow_t, axis=-1, keepdims=True)
        eac_k = np.fft.ifft(np.abs(np.fft.fft(env_c, n=2 * length, axis=-1)) ** 2, axis=-1).real[:, :, :240]
        eac_k = eac_k / (np.abs(eac_k[:, :, :1]) + 1e-12)
        eac_avg = np.mean(eac_k, axis=1) * sqrt_k
        eac_sq = np.mean(eac_k**2, axis=1)

        papr_avg = np.log1p(np.mean(np.max(pow_t, axis=-1) / (np.mean(pow_t, axis=-1) + 1e-12), axis=1, keepdims=True))
        kurt_avg = np.log1p(np.mean(np.mean((pow_t / (np.mean(pow_t, axis=-1, keepdims=True) + 1e-12)) ** 2, axis=-1), axis=1, keepdims=True))
        burstiness = np.mean(np.std(np.mean(pow_t.reshape(n_b, k_f, 16, length // 16), axis=-1), axis=-1), axis=1, keepdims=True)

        feats = np.hstack([
            sb16_sorted,
            spec_cv, spec_max_z, spec_p95_z, spec_ent, spec_flat, occ_bw,
            np.max(ac_sq[:, 1:16], axis=1, keepdims=True),
            np.max(ac_coh[:, 1:16], axis=1, keepdims=True),
            np.max(ac_sq[:, 28:70], axis=1, keepdims=True),
            ac_32,
            ac_64,
            np.max(ac_sq[:, 70:140], axis=1, keepdims=True),
            np.max(ac_sq[:, 140:235], axis=1, keepdims=True),
            np.max(eac_avg[:, 28:70], axis=1, keepdims=True),
            np.max(eac_avg[:, 55:135], axis=1, keepdims=True),
            np.max(eac_avg[:, 135:235], axis=1, keepdims=True),
            np.max(eac_sq[:, 55:235], axis=1, keepdims=True),
            papr_avg, kurt_avg, burstiness,
            top4_z, top16_z, top64_z, bot256_z, spec_rough, r1_coh, spec_bw_ratio, ac_32_64_ratio,
        ])
        return np.nan_to_num(feats, nan=0.0, posinf=20.0, neginf=-20.0)

    @staticmethod
    def build_burst_features(
        logits_seq: np.ndarray,
        emb_seq: Optional[np.ndarray],
        temperature: float = 1.0,
        class_marginals: Optional[np.ndarray] = None,
        iq_bursts: Optional[np.ndarray] = None,
        include_emb: bool = True,
        bayes_temperature: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_b, k_f, n_c = logits_seq.shape
        flat_lg = logits_seq.reshape(n_b * k_f, n_c)
        probs = softmax_np(flat_lg, temperature=temperature).reshape(n_b, k_f, n_c)
        _, _, vac = evidential_dirichlet_from_logits(flat_lg, temperature=temperature)
        vac = vac.reshape(n_b, k_f)

        bayes = TemporalEvidenceFuser.fuse_burst_logits(
            logits_seq,
            temperature=temperature,
            use_vacuity_weighting=True,
            class_marginals=class_marginals,
            out_temperature=bayes_temperature,
        )
        bayes_probs = bayes["probs"]
        bayes_logits = bayes["logits"]
        bayes_logp = np.log(np.clip(bayes_probs, 1e-6, 1.0))
        mean_max_p = np.mean(np.max(probs, axis=2), axis=1)

        mean_lg = np.mean(logits_seq, axis=1)
        max_lg = np.max(logits_seq, axis=1)
        std_lg = np.std(logits_seq, axis=1)
        mean_p = np.mean(probs, axis=1)
        max_p = np.max(probs, axis=1)
        log_mean_p = np.log(np.clip(mean_p, 1e-4, 1.0))
        mean_vac = np.mean(vac, axis=1, keepdims=True)
        parts = [bayes_logp, mean_lg, max_lg, std_lg, mean_p, max_p, log_mean_p, mean_vac]
        if include_emb and emb_seq is not None:
            parts.append(np.mean(emb_seq.astype(np.float64), axis=1))
        if iq_bursts is not None:
            parts.append(MultiFrameEvidenceCalibrator.noncoherent_iq_burst_stats(iq_bursts))
        return np.concatenate(parts, axis=1).astype(np.float64), bayes_probs, bayes_logits, mean_max_p

    @staticmethod
    def blend_bayes_and_cal_probs(
        bayes_probs: np.ndarray,
        cal_probs: np.ndarray,
        mean_max_p: np.ndarray,
        blend_cfg: Dict[str, float],
        final_temperature: float = 1.0,
    ) -> np.ndarray:
        bayes_pred = np.argmax(bayes_probs, axis=1)
        bayes_benign_p = np.sum(bayes_probs[:, list(BENIGN_CLASS_IDS)], axis=1)
        hi_snr_mask = (
            (np.max(bayes_probs, axis=1) >= blend_cfg["hi_snr_bayes_max_p"])
            & (mean_max_p >= blend_cfg["hi_snr_mean_max_p"])
        ) | (
            np.isin(bayes_pred, BENIGN_CLASS_IDS)
            & (bayes_benign_p >= blend_cfg["benign_sum_p"])
            & (mean_max_p >= blend_cfg["benign_mean_max_p"])
        )
        w_b = float(blend_cfg["hi_snr_bayes_weight"])
        probs = cal_probs.astype(np.float64).copy()
        if np.any(hi_snr_mask):
            probs[hi_snr_mask] = w_b * bayes_probs[hi_snr_mask] + (1.0 - w_b) * cal_probs[hi_snr_mask]
        log_blended = np.log(np.clip(probs, 1e-8, 1.0))
        return softmax_np(log_blended, temperature=final_temperature)

    def fit(
        self,
        val_logits_seq: np.ndarray,
        val_emb_seq: Optional[np.ndarray],
        val_labels: np.ndarray,
        base_temperature: float = 1.0,
        class_marginals: Optional[np.ndarray] = None,
        val_iq_bursts: Optional[np.ndarray] = None,
    ) -> "MultiFrameEvidenceCalibrator":
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier

        self.k_frames = int(val_logits_seq.shape[1])
        self.uses_emb = val_emb_seq is not None
        self.base_temperature = float(base_temperature)
        self.class_marginals = None if class_marginals is None else np.asarray(class_marginals, dtype=np.float64)

        # Fit K-damped Bayes temperature first so K=8/16 log-evidence stays calibrated
        raw_bayes = TemporalEvidenceFuser.fuse_burst_logits(
            val_logits_seq,
            temperature=self.base_temperature,
            use_vacuity_weighting=True,
            class_marginals=self.class_marginals,
            out_temperature=1.0,
        )
        self.bayes_temperature = float(np.clip(fit_temperature(raw_bayes["logits"], val_labels, bounds=(0.5, 16.0)), 0.5, 16.0))

        X, bayes_probs, _, mean_max_p = self.build_burst_features(
            val_logits_seq,
            val_emb_seq,
            temperature=self.base_temperature,
            class_marginals=self.class_marginals,
            iq_bursts=val_iq_bursts,
            include_emb=self.uses_emb,
            bayes_temperature=self.bayes_temperature,
        )
        self.scaler_mean = np.mean(X, axis=0)
        self.scaler_std = np.std(X, axis=0) + 1e-6
        Xs = (X - self.scaler_mean[None, :]) / self.scaler_std[None, :]

        if self.use_mlp and len(val_labels) >= 500:
            h_tuple = (max(self.hidden_dim, 96), max(self.hidden_dim // 2, 48))

            def _fit_bag(X_tr: np.ndarray, y_tr: np.ndarray) -> List[List[Tuple[np.ndarray, np.ndarray]]]:
                nets: List[List[Tuple[np.ndarray, np.ndarray]]] = []
                for seed_off in (11, 29, 53):
                    mlp = MLPClassifier(
                        hidden_layer_sizes=h_tuple,
                        activation="relu",
                        alpha=0.35,
                        batch_size=min(256, max(32, len(y_tr) // 8)),
                        learning_rate_init=1.2e-3,
                        max_iter=400,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=20,
                        random_state=seed_off + self.k_frames,
                    )
                    mlp.fit(X_tr, y_tr)
                    nets.append([(w.astype(np.float64), b.astype(np.float64)) for w, b in zip(mlp.coefs_, mlp.intercepts_)])
                return nets

            # 4-fold out-of-fold calibration eliminates post-refit overconfidence
            oof_logits = np.zeros((len(val_labels), len(np.unique(val_labels))), dtype=np.float32)
            fold_ids = np.arange(len(val_labels)) % 4
            self.model_type = "mlp_bag"
            for fold in range(4):
                va_m = fold_ids == fold
                tr_m = ~va_m
                self.bag_nets = _fit_bag(Xs[tr_m], val_labels[tr_m])
                oof_logits[va_m] = self._forward_logits(Xs[va_m])

            self.out_temperature = float(np.clip(fit_temperature(oof_logits, val_labels, bounds=(0.5, 8.0)), 0.5, 8.0))
            oof_cal_probs = softmax_np(oof_logits, temperature=self.out_temperature)
            pre_blend = self.blend_bayes_and_cal_probs(
                bayes_probs, oof_cal_probs, mean_max_p, self.blend_cfg, final_temperature=1.0
            )
            self.final_temperature = float(
                np.clip(fit_temperature(np.log(np.clip(pre_blend, 1e-8, 1.0)), val_labels, bounds=(0.6, 5.0)), 0.6, 5.0)
            )

            self.bag_nets = _fit_bag(Xs, val_labels)
            self.w1 = self.b1 = self.w2 = self.b2 = None
            self.coef = self.intercept = None
        else:
            clf = LogisticRegression(C=self.c_reg, max_iter=800)
            clf.fit(Xs, val_labels)
            self.coef = clf.coef_.astype(np.float64)
            self.intercept = clf.intercept_.astype(np.float64)
            self.w1 = self.b1 = self.w2 = self.b2 = None
            self.bag_nets = None
            self.model_type = "linear"
            self.out_temperature = 1.0
            self.final_temperature = 1.0
        return self

    def _forward_logits(self, Xs: np.ndarray) -> np.ndarray:
        if self.model_type == "mlp_bag" and self.bag_nets:
            logits_acc = None
            for layers in self.bag_nets:
                h = Xs
                for idx_l, (w, b) in enumerate(layers):
                    h = h @ w + b[None, :]
                    if idx_l < len(layers) - 1:
                        h = np.maximum(0.0, h)
                logits_acc = h if logits_acc is None else (logits_acc + h)
            return (logits_acc / float(len(self.bag_nets))).astype(np.float32)
        if self.model_type == "mlp" and self.w1 is not None and self.b1 is not None and self.w2 is not None and self.b2 is not None:
            h = np.maximum(0.0, Xs @ self.w1 + self.b1[None, :])
            return (h @ self.w2 + self.b2[None, :]).astype(np.float32)
        assert self.coef is not None and self.intercept is not None
        return (Xs @ self.coef.T + self.intercept[None, :]).astype(np.float32)

    def predict(
        self,
        logits_seq: np.ndarray,
        emb_seq: Optional[np.ndarray],
        ood_seq: Optional[np.ndarray] = None,
        iq_bursts: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        assert self.scaler_mean is not None and self.scaler_std is not None
        X, bayes_probs, _, mean_max_p = self.build_burst_features(
            logits_seq,
            emb_seq if self.uses_emb else None,
            temperature=self.base_temperature,
            class_marginals=self.class_marginals,
            iq_bursts=iq_bursts,
            include_emb=self.uses_emb,
            bayes_temperature=self.bayes_temperature,
        )
        Xs = (X - self.scaler_mean[None, :]) / self.scaler_std[None, :]
        fused_logits = self._forward_logits(Xs)
        cal_probs = softmax_np(fused_logits, temperature=self.out_temperature)
        probs = self.blend_bayes_and_cal_probs(
            bayes_probs, cal_probs, mean_max_p, self.blend_cfg, final_temperature=self.final_temperature
        )

        n_b, k_f, n_c = logits_seq.shape
        alpha_flat, _, _ = evidential_dirichlet_from_logits(logits_seq.reshape(n_b * k_f, n_c), temperature=self.base_temperature)
        ev = (alpha_flat - 1.0).reshape(n_b, k_f, n_c)
        vacuity = (float(n_c) / (np.sum(1.0 + np.sum(ev, axis=1), axis=1) + 1e-12)).astype(np.float32)
        out: Dict[str, np.ndarray] = {
            "logits": fused_logits,
            "probs": probs,
            "preds": np.argmax(probs, axis=1).astype(np.int64),
            "vacuity": vacuity,
        }
        if ood_seq is not None:
            out["ood_score"] = (0.75 * np.mean(ood_seq, axis=1) + 0.25 * np.max(ood_seq, axis=1)).astype(np.float32)
        return out

    def to_dict(self) -> Dict[str, Any]:
        assert self.scaler_mean is not None and self.scaler_std is not None
        out: Dict[str, Any] = {
            "model_type": self.model_type,
            "k_frames": int(self.k_frames),
            "uses_emb": bool(self.uses_emb),
            "base_temperature": float(self.base_temperature),
            "bayes_temperature": float(self.bayes_temperature),
            "out_temperature": float(self.out_temperature),
            "final_temperature": float(self.final_temperature),
            "blend_cfg": {k: float(v) for k, v in self.blend_cfg.items()},
            "class_marginals": None if self.class_marginals is None else self.class_marginals.tolist(),
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_std": self.scaler_std.tolist(),
        }
        if self.model_type == "mlp_bag" and self.bag_nets:
            out["bag_nets"] = [
                [{"w": np.round(w, 5).tolist(), "b": np.round(b, 5).tolist()} for w, b in layers]
                for layers in self.bag_nets
            ]
        elif self.model_type == "mlp" and self.w1 is not None and self.b1 is not None and self.w2 is not None and self.b2 is not None:
            out["w1"] = np.round(self.w1, 6).tolist()
            out["b1"] = np.round(self.b1, 6).tolist()
            out["w2"] = np.round(self.w2, 6).tolist()
            out["b2"] = np.round(self.b2, 6).tolist()
        else:
            assert self.coef is not None and self.intercept is not None
            out["coef"] = self.coef.tolist()
            out["intercept"] = self.intercept.tolist()
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiFrameEvidenceCalibrator":
        obj = cls()
        obj.model_type = str(data.get("model_type", "linear"))
        obj.k_frames = int(data.get("k_frames", 8))
        obj.uses_emb = bool(data.get("uses_emb", False))
        obj.base_temperature = float(data.get("base_temperature", 1.0))
        obj.bayes_temperature = float(data.get("bayes_temperature", 1.0))
        obj.out_temperature = float(data.get("out_temperature", 1.0))
        obj.final_temperature = float(data.get("final_temperature", 1.0))
        if "blend_cfg" in data:
            obj.blend_cfg = {k: float(v) for k, v in data["blend_cfg"].items()}
        cm = data.get("class_marginals")
        obj.class_marginals = None if cm is None else np.asarray(cm, dtype=np.float64)
        obj.scaler_mean = np.asarray(data["scaler_mean"], dtype=np.float64)
        obj.scaler_std = np.asarray(data["scaler_std"], dtype=np.float64)
        if obj.model_type == "mlp_bag" and "bag_nets" in data:
            obj.bag_nets = [
                [(np.asarray(layer["w"], dtype=np.float64), np.asarray(layer["b"], dtype=np.float64)) for layer in net]
                for net in data["bag_nets"]
            ]
        elif obj.model_type == "mlp" and "w1" in data:
            obj.w1 = np.asarray(data["w1"], dtype=np.float64)
            obj.b1 = np.asarray(data["b1"], dtype=np.float64)
            obj.w2 = np.asarray(data["w2"], dtype=np.float64)
            obj.b2 = np.asarray(data["b2"], dtype=np.float64)
        else:
            obj.model_type = "linear"
            obj.coef = np.asarray(data["coef"], dtype=np.float64)
            obj.intercept = np.asarray(data["intercept"], dtype=np.float64)
        return obj

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "MultiFrameEvidenceCalibrator":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


class MultiFrameCalibratorBank:
    def __init__(
        self,
        calibrators: Dict[int, MultiFrameEvidenceCalibrator],
        base_temperature: float = 1.0,
        class_marginals: Optional[np.ndarray] = None,
    ) -> None:
        self.calibrators: Dict[int, MultiFrameEvidenceCalibrator] = {int(k): v for k, v in calibrators.items()}
        self.base_temperature = float(base_temperature)
        self.class_marginals = None if class_marginals is None else np.asarray(class_marginals, dtype=np.float64)

    def predict(
        self,
        logits_seq: np.ndarray,
        emb_seq: Optional[np.ndarray],
        ood_seq: Optional[np.ndarray] = None,
        iq_bursts: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        k_f = int(logits_seq.shape[1])
        if k_f in self.calibrators:
            return self.calibrators[k_f].predict(logits_seq, emb_seq, ood_seq=ood_seq, iq_bursts=iq_bursts)
        fallback_t = max(1.0, float(np.sqrt(max(k_f, 1))))
        return TemporalEvidenceFuser.fuse_burst_logits(
            logits_seq,
            temperature=self.base_temperature,
            ood_seq=ood_seq,
            use_vacuity_weighting=True,
            class_marginals=self.class_marginals,
            out_temperature=fallback_t,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": "multi_k_q1",
            "base_temperature": float(self.base_temperature),
            "class_marginals": None if self.class_marginals is None else np.round(self.class_marginals, 6).tolist(),
            "calibrators": {str(k): cal.to_dict() for k, cal in sorted(self.calibrators.items())},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiFrameCalibratorBank":
        if data.get("format") in ("multi_k_q1", "multi_k_v3_4", "multi_k_v3_2") and "calibrators" in data:
            cals = {int(k): MultiFrameEvidenceCalibrator.from_dict(v) for k, v in data["calibrators"].items()}
            cm = data.get("class_marginals")
            return cls(
                calibrators=cals,
                base_temperature=float(data.get("base_temperature", 1.0)),
                class_marginals=None if cm is None else np.asarray(cm, dtype=np.float64),
            )
        single = MultiFrameEvidenceCalibrator.from_dict(data)
        return cls(
            calibrators={single.k_frames: single},
            base_temperature=single.base_temperature,
            class_marginals=single.class_marginals,
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "MultiFrameCalibratorBank":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


class ConformalCalibrator:
    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = float(alpha)
        self.q_hat: float = 0.95
        self.n_cal: int = 0

    def fit(self, val_probs: np.ndarray, val_labels: np.ndarray) -> "ConformalCalibrator":
        n = len(val_labels)
        self.n_cal = int(n)
        p_true = np.clip(val_probs[np.arange(n), val_labels], 0.0, 1.0)
        nonconf = 1.0 - p_true
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha))) / max(float(n), 1.0))
        self.q_hat = float(np.quantile(nonconf, level, method="higher"))
        return self

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        return (1.0 - probs) <= (self.q_hat + 1e-12)

    def evaluate(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        ood_scores: Optional[np.ndarray] = None,
        ood_threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        csets = self.predict_sets(probs)
        set_sizes = np.sum(csets, axis=1)
        empirical_cov = float(np.mean(csets[np.arange(len(labels)), labels]))
        singleton_mask = set_sizes == 1
        if ood_scores is not None and ood_threshold is not None:
            accept_mask = singleton_mask & (ood_scores < float(ood_threshold))
        else:
            accept_mask = singleton_mask

        preds = np.argmax(probs, axis=1)
        coverage = float(np.mean(accept_mask))
        sel_acc = float(np.mean(preds[accept_mask] == labels[accept_mask])) if np.any(accept_mask) else 0.0
        is_true_benign = np.isin(labels, BENIGN_CLASS_IDS)
        is_pred_threat = np.isin(preds, THREAT_CLASS_IDS)
        sel_far = (
            float(np.mean(is_pred_threat[accept_mask & is_true_benign]))
            if np.any(accept_mask & is_true_benign)
            else 0.0
        )
        return {
            "alpha": round(self.alpha, 4),
            "q_hat": round(self.q_hat, 4),
            "empirical_set_coverage": round(empirical_cov, 4),
            "mean_set_size": round(float(np.mean(set_sizes)), 3),
            "selective_coverage": round(coverage, 4),
            "selective_accuracy": round(sel_acc, 4),
            "selective_far": round(sel_far, 4),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"alpha": self.alpha, "q_hat": self.q_hat, "n_cal": self.n_cal}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConformalCalibrator":
        obj = cls(alpha=float(data.get("alpha", 0.05)))
        obj.q_hat = float(data.get("q_hat", 0.95))
        obj.n_cal = int(data.get("n_cal", 0))
        return obj


def evaluate_ood_detection(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, float]:
    y_true = np.concatenate([np.zeros(len(id_scores), dtype=np.int64), np.ones(len(ood_scores), dtype=np.int64)])
    scores = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y_true, scores))
    fpr, tpr, thresh = roc_curve(y_true, scores)
    idx95 = int(np.searchsorted(tpr, 0.95))
    fpr95 = float(fpr[min(idx95, len(fpr) - 1)])
    thr_5pct = float(np.percentile(id_scores, 95.0))
    tpr_at_5pct = float(np.mean(ood_scores >= thr_5pct))
    thr_1pct = float(np.percentile(id_scores, 99.0))
    tpr_at_1pct = float(np.mean(ood_scores >= thr_1pct))
    return {
        "ood_auroc": round(auroc, 4),
        "ood_fpr95": round(fpr95, 4),
        "tpr_at_5pct_fpr": round(tpr_at_5pct, 4),
        "tpr_at_1pct_fpr": round(tpr_at_1pct, 4),
    }


def compute_defense_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    id_ood_scores: np.ndarray,
    ood_test_scores: np.ndarray,
    ood_snrs: Optional[np.ndarray] = None,
) -> Dict:
    preds = np.argmax(probs, axis=1)
    overall_acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    ece = compute_ece(probs, labels)

    is_true_threat = np.isin(labels, THREAT_CLASS_IDS)
    is_pred_threat = np.isin(preds, THREAT_CLASS_IDS)
    is_true_benign = np.isin(labels, BENIGN_CLASS_IDS)
    is_true_radar = np.isin(labels, CRITICAL_RADAR_THREAT_IDS)

    threat_miss_rate = float(np.mean(~is_pred_threat[is_true_threat])) if np.any(is_true_threat) else 0.0
    radar_miss_rate = float(np.mean(~is_pred_threat[is_true_radar])) if np.any(is_true_radar) else 0.0
    false_alarm_rate = float(np.mean(is_pred_threat[is_true_benign])) if np.any(is_true_benign) else 0.0
    clutter_mask = labels == 1
    clutter_far = float(np.mean(is_pred_threat[clutter_mask])) if np.any(clutter_mask) else 0.0

    op_mask = snrs >= 0.0
    op_acc = float(accuracy_score(labels[op_mask], preds[op_mask])) if np.any(op_mask) else 0.0
    op_threat_miss = (
        float(np.mean(~is_pred_threat[is_true_threat & op_mask]))
        if np.any(is_true_threat & op_mask)
        else 0.0
    )
    op_far = (
        float(np.mean(is_pred_threat[is_true_benign & op_mask]))
        if np.any(is_true_benign & op_mask)
        else 0.0
    )

    low_mask = snrs <= -5.0
    low_snr_acc = float(accuracy_score(labels[low_mask], preds[low_mask])) if np.any(low_mask) else 0.0

    snr_curve: Dict[str, float] = {}
    for s in EVAL_SNR_LEVELS_DB:
        m = np.isclose(snrs, s, atol=0.5)
        if np.any(m):
            snr_curve[f"{int(s)}dB"] = round(float(accuracy_score(labels[m], preds[m])), 4)

    ood_metrics = evaluate_ood_detection(id_ood_scores, ood_test_scores)
    if ood_snrs is not None and np.any(op_mask) and np.any(ood_snrs >= 0.0):
        ood_op = evaluate_ood_detection(id_ood_scores[op_mask], ood_test_scores[ood_snrs >= 0.0])
    else:
        ood_op = ood_metrics
    cm = confusion_matrix(labels, preds, labels=list(range(len(SIGNAL_CLASSES)))).tolist()

    return {
        "overall_accuracy": round(overall_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "operational_snr0_accuracy": round(op_acc, 4),
        "low_snr_accuracy": round(low_snr_acc, 4),
        "threat_miss_rate_all_snr": round(threat_miss_rate, 4),
        "radar_miss_rate_all_snr": round(radar_miss_rate, 4),
        "false_alarm_rate_all_snr": round(false_alarm_rate, 4),
        "clutter_5g_far_all_snr": round(clutter_far, 4),
        "operational_threat_miss_rate": round(op_threat_miss, 4),
        "operational_false_alarm_rate": round(op_far, 4),
        "ece": round(ece, 4),
        "ood_auroc": ood_metrics["ood_auroc"],
        "ood_fpr95": ood_metrics["ood_fpr95"],
        "ood_auroc_operational": ood_op["ood_auroc"],
        "ood_fpr95_operational": ood_op["ood_fpr95"],
        "snr_curve": snr_curve,
        "confusion_matrix": cm,
    }
