from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from passive_shield.benchmark.onnx_pipeline import export_model_to_onnx
from passive_shield.benchmark.trainer import build_all_torch_models
from passive_shield.config import IQ_LENGTH, SIGNAL_CLASSES, SPEC_FREQ_BINS, SPEC_TIME_FRAMES
from passive_shield.models.aegis_waveformer import AegisWaveFormer
from passive_shield.models.baselines import RFFeatureSVM
from passive_shield.models.calibration import CosinePrototypeOOD, compute_defense_metrics, compute_ece, evaluate_ood_detection, fit_temperature, softmax_np
from passive_shield.models.modern_nets import MCLDNN


def test_all_torch_models_forward_and_backward():
    iq = torch.randn(4, 2, IQ_LENGTH)
    spec = torch.randn(4, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES)
    y = torch.randint(0, len(SIGNAL_CLASSES), (4,))
    loss_fn = torch.nn.CrossEntropyLoss()

    for model in build_all_torch_models(num_classes=len(SIGNAL_CLASSES)):
        model.train()
        logits = model(iq, spec) if model.input_type == "dual" else (model(spec) if model.input_type == "spec" else model(iq))
        assert logits.shape == (4, len(SIGNAL_CLASSES))
        if hasattr(model, "extract_embedding"):
            emb = model.extract_embedding(iq, spec)
            assert emb.shape == (4, 96), f"{model.name} embedding dim must be 96, got {emb.shape}"
        loss = loss_fn(logits, y)
        loss.backward()
        assert sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None) > 0.0


def test_mcldnn_mean_max_pooling_detects_early_sparse_pulse():
    # Verify mean+max temporal pooling retains early sparse-pulse energy far better than terminal pooling
    torch.manual_seed(0)
    m_mm = MCLDNN(num_classes=5, temporal_pool="mean_max").eval()
    torch.manual_seed(0)
    m_last = MCLDNN(num_classes=5, temporal_pool="last").eval()
    iq_zero = torch.zeros(1, 2, IQ_LENGTH)
    iq_early = torch.zeros(1, 2, IQ_LENGTH)
    iq_early[0, 0, :96] = 2.0
    with torch.no_grad():
        diff_mm = float((m_mm.extract_embedding(iq_early) - m_mm.extract_embedding(iq_zero)).abs().max().item())
        diff_last = float((m_last.extract_embedding(iq_early) - m_last.extract_embedding(iq_zero)).abs().max().item())
    assert diff_mm > 100.0 * diff_last and diff_mm > 1e-3, f"Expected stronger early-pulse sensitivity: mm={diff_mm:.5f} vs last={diff_last:.5f}"


def test_onnx_export_and_exact_parity_all_models(tmp_path: Path):
    for model in build_all_torch_models(num_classes=len(SIGNAL_CLASSES)):
        onnx_file = tmp_path / f"{model.name}.onnx"
        info = export_model_to_onnx(model, onnx_file, opset_version=17)
        assert onnx_file.exists() and info["parity_passed"]
        if isinstance(model, AegisWaveFormer):
            assert info["outputs"] == ["logits", "embedding"]
            assert info["embedding_parity_max_abs_diff"] < 1e-3


def test_svm_baseline_and_temperature_calibration():
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(120, 32)).astype(np.float32)
    y = np.repeat(np.arange(6), 20)
    for c in range(6):
        X[y == c, c] += 4.0
    svm = RFFeatureSVM(C=2.0, random_state=9).fit(X, y)
    probs = svm.predict_proba(X)
    assert probs.shape == (120, 6) and svm.ood_score(X).shape == (120,)

    n = 300
    labels = np.repeat(np.arange(6), 50)
    logits = np.full((n, 6), -1.0, dtype=np.float32)
    for i in range(n):
        logits[i, labels[i]] = 6.0
    labels_noisy = labels.copy()
    flip = rng.choice(n, size=36, replace=False)
    labels_noisy[flip] = (labels_noisy[flip] + 1) % 6
    ece_before = compute_ece(softmax_np(logits, temperature=1.0), labels_noisy)
    T = fit_temperature(logits, labels_noisy)
    ece_after = compute_ece(softmax_np(logits, temperature=T), labels_noisy)
    assert T > 1.2 and ece_after < ece_before

    embs_id = np.zeros((n, 16), dtype=np.float32)
    for i in range(n):
        embs_id[i, labels[i]] = 1.0
    embs_id += rng.normal(0, 0.12, size=embs_id.shape).astype(np.float32)
    embs_ood = np.zeros((100, 16), dtype=np.float32)
    embs_ood[:, 10] = 1.0
    embs_ood += rng.normal(0, 0.12, size=embs_ood.shape).astype(np.float32)
    logits_ood = rng.normal(0.0, 0.5, size=(100, 6)).astype(np.float32)

    scorer = CosinePrototypeOOD().fit(embs_id, labels, logits, temperature=1.0)
    res = evaluate_ood_detection(scorer.score(embs_id, logits), scorer.score(embs_ood, logits_ood))
    assert res["ood_auroc"] > 0.95

    m = compute_defense_metrics(np.eye(6, dtype=np.float32), np.arange(6), np.full(6, 5.0), np.zeros(6), np.ones(6))
    assert m["overall_accuracy"] == 1.0 and m["ood_auroc"] == 1.0
