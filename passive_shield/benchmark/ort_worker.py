from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from passive_shield.config import EVAL_SNR_LEVELS_DB, IQ_LENGTH, SPEC_FREQ_BINS, SPEC_TIME_FRAMES
from passive_shield.simulation.signals import build_split


def _percentile_stats(latencies_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def _make_ort_feeds(input_type: str, batch_size: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    iq = rng.standard_normal((batch_size, 2, IQ_LENGTH)).astype(np.float32)
    spec = rng.standard_normal((batch_size, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES)).astype(np.float32)
    if input_type == "iq":
        return {"iq": iq}
    if input_type == "spec":
        return {"spec": spec}
    if input_type == "dual":
        return {"iq": iq, "spec": spec}
    raise ValueError(f"Unsupported input_type: {input_type}")


def verify_onnx_parity_from_npz(onnx_path: Path, ref_npz: Path, input_type: str, output_names: List[str]) -> Dict[str, Any]:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ref = np.load(ref_npz)
    in_names = ["iq", "spec"] if input_type == "dual" else [input_type]
    include_emb = "embedding" in output_names

    max_diff = 0.0
    max_emb_diff = 0.0
    for bs in (1, 8):
        ort_res = sess.run(output_names, {name: ref[f"b{bs}_in_{name}"] for name in in_names})
        max_diff = max(max_diff, float(np.max(np.abs(ref[f"b{bs}_out_logits"] - ort_res[0]))))
        if include_emb:
            max_emb_diff = max(max_emb_diff, float(np.max(np.abs(ref[f"b{bs}_out_embedding"] - ort_res[1]))))
    out: Dict[str, Any] = {
        "parity_max_abs_diff": float(f"{max_diff:.3e}"),
        "parity_passed": bool(max_diff < 1e-3 and max_emb_diff < 1e-3),
    }
    if include_emb:
        out["embedding_parity_max_abs_diff"] = float(f"{max_emb_diff:.3e}")
    return out


def run_ort_bench(onnx_path: Path, input_type: str, warmup: int = 15, iters_b1: int = 120, iters_b32: int = 40) -> Dict[str, Any]:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    feed_b1 = _make_ort_feeds(input_type, 1)
    feed_b32 = _make_ort_feeds(input_type, 32)
    for _ in range(warmup):
        _ = sess.run(["logits"], feed_b1)
    ort_b1 = []
    for _ in range(iters_b1):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], feed_b1)
        ort_b1.append((time.perf_counter() - t0) * 1000.0)

    for _ in range(5):
        _ = sess.run(["logits"], feed_b32)
    t0 = time.perf_counter()
    for _ in range(iters_b32):
        _ = sess.run(["logits"], feed_b32)
    dt_b32 = time.perf_counter() - t0
    return {**_percentile_stats(ort_b1), "throughput_b32_sps": round((iters_b32 * 32) / max(dt_b32, 1e-6), 1)}


def run_int8_quant(fp32_onnx_path: Path, int8_onnx_path: Path, samples_per_class_test: int, seed: int, input_type: str = "dual") -> Dict[str, Any]:
    import logging
    import shutil
    import tempfile
    from onnxruntime.quantization import QuantType, quantize_dynamic

    prev_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.ERROR)
    try:
        with tempfile.TemporaryDirectory(prefix="aegis_ort_") as tmp_dir:
            tmp_in = Path(tmp_dir) / "model_fp32.onnx"
            tmp_out = Path(tmp_dir) / "model_int8.onnx"
            shutil.copy2(fp32_onnx_path, tmp_in)
            quantize_dynamic(
                model_input=str(tmp_in),
                model_output=str(tmp_out),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_out, int8_onnx_path)
    finally:
        logging.getLogger().setLevel(prev_level)

    test_split = build_split(samples_per_class_test, seed=seed, snr_grid=EVAL_SNR_LEVELS_DB, include_features=False)
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_int8 = ort.InferenceSession(str(int8_onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    preds = []
    for i in range(0, len(test_split.labels), 128):
        feed = (
            {"iq": test_split.iq[i : i + 128], "spec": test_split.spec[i : i + 128]}
            if input_type == "dual"
            else ({"iq": test_split.iq[i : i + 128]} if input_type == "iq" else {"spec": test_split.spec[i : i + 128]})
        )
        preds.append(np.argmax(sess_int8.run(["logits"], feed)[0], axis=1))
    acc = float(np.mean(np.concatenate(preds, axis=0) == test_split.labels))

    feed_b1 = (
        {"iq": test_split.iq[:1], "spec": test_split.spec[:1]}
        if input_type == "dual"
        else ({"iq": test_split.iq[:1]} if input_type == "iq" else {"spec": test_split.spec[:1]})
    )
    for _ in range(15):
        _ = sess_int8.run(["logits"], feed_b1)
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = sess_int8.run(["logits"], feed_b1)
        times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "available": True,
        "int8_onnx_path": str(int8_onnx_path),
        "int8_size_mb": round(os.path.getsize(int8_onnx_path) / (1024.0 * 1024.0), 3),
        "int8_accuracy": round(acc, 4),
        **_percentile_stats(times),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated ONNX Runtime worker")
    parser.add_argument("--task", choices=["bench_all"], required=True)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"onnxruntime_version": ort.__version__, "models": {}}
    for entry in cfg["models"]:
        name = entry["name"]
        onnx_p = Path(entry["onnx_path"])
        in_type = entry["input_type"]
        m_res: Dict[str, Any] = {"onnx_cpu": run_ort_bench(onnx_p, in_type)}
        if entry.get("parity_ref_npz"):
            m_res["parity"] = verify_onnx_parity_from_npz(
                onnx_p, Path(entry["parity_ref_npz"]), in_type, entry.get("outputs", ["logits"])
            )
        if entry.get("quantize_int8"):
            m_res["onnx_int8"] = run_int8_quant(
                onnx_p,
                Path(entry["int8_onnx_path"]),
                samples_per_class_test=int(cfg["samples_per_class_test"]),
                seed=int(cfg["test_seed"]),
                input_type=in_type,
            )
        out["models"][name] = m_res
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
