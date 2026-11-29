from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import pickle
import tarfile
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import zipfile

import h5py
import numpy as np
import pandas as pd
from scipy import io as sp_io
from scipy import signal as sp_signal

from passive_shield.config import (
    IQ_LENGTH,
    PROJECT_ROOT,
    SPEC_TIME_FRAMES,
    STFT_HOP,
    STFT_N_FFT,
)

REAL_DATA_DIR = PROJECT_ROOT / "data" / "real_datasets"

TI_IWR1642_FILES: Dict[str, str] = {
    "One_Jammer_2m_AWR1642.mat": "https://zenodo.org/records/6514946/files/One_Jammer_2m_AWR1642.mat?download=1",
    "Two_Jammers_2m_AWR1642.mat": "https://zenodo.org/records/6514946/files/Two_Jammers_2m_AWR1642.mat?download=1",
    "Three_Jammers_2m_2AWR1642_AWR2944.mat": "https://zenodo.org/records/6514946/files/Three_Jammers_2m_2AWR1642_AWR2944.mat?download=1",
    "One_Jammer_5m_AWR1642.mat": "https://zenodo.org/records/6514946/files/One_Jammer_5m_AWR1642.mat?download=1",
}

HETEROSIGNAL_FILES: Dict[str, str] = {
    "amc2018a.zip": "https://zenodo.org/records/24098375/files/amc2018a.zip?download=1",
    "rwc.zip": "https://zenodo.org/records/24098375/files/rwc.zip?download=1",
}

RML2016_URL = "https://zenodo.org/records/18397070/files/RML2016.10a.tar.bz2?download=1"

TAMPERE_DRONE10_FILES: Dict[str, str] = {
    "DJI_matrice_100_2G.bin": "https://zenodo.org/records/4264467/files/DJI_matrice_100_2G.bin?download=1",
    "DJI_matrice_210_2G.bin": "https://zenodo.org/records/4264467/files/DJI_matrice_210_2G.bin?download=1",
    "DJI_mavic_mini_2G.bin": "https://zenodo.org/records/4264467/files/DJI_mavic_mini_2G.bin?download=1",
    "DJI_mavic_pro_2G.bin": "https://zenodo.org/records/4264467/files/DJI_mavic_pro_2G.bin?download=1",
    "DJI_phantom_4_2G.bin": "https://zenodo.org/records/4264467/files/DJI_phantom_4_2G.bin?download=1",
    "DJI_phantom_4_pro_plus_2G.bin": "https://zenodo.org/records/4264467/files/DJI_phantom_4_pro_plus_2G.bin?download=1",
    "DJI_inspire_2_2G.bin": "https://zenodo.org/records/4264467/files/DJI_inspire_2_2G.bin?download=1",
    "Parrot_disco_2G.bin": "https://zenodo.org/records/4264467/files/Parrot_disco_2G.bin?download=1",
    "Parrot_mambo_control_2G.bin": "https://zenodo.org/records/4264467/files/Parrot_mambo_control_2G.bin?download=1",
    "Yuneec_typhoon_h_2G_1of2.bin": "https://zenodo.org/records/4264467/files/Yuneec_typhoon_h_2G_1of2.bin?download=1",
}

TAMPERE_DRONE_CLASSES: List[str] = [
    "DJI_Matrice_100_2.4G",
    "DJI_Matrice_210_2.4G",
    "DJI_Mavic_Mini_2.4G",
    "DJI_Mavic_Pro_2.4G",
    "DJI_Phantom_4_2.4G",
    "DJI_Phantom_4_Pro_2.4G",
    "DJI_Inspire_2_2.4G",
    "Parrot_Disco_2.4G",
    "Parrot_Mambo_Ctrl_2.4G",
    "Yuneec_Typhoon_H_2.4G",
]

TAMPERE_DRONE5G_FILES: Dict[str, str] = {
    "DJI_inspire_2_5G_1of2.bin": "https://zenodo.org/records/4264467/files/DJI_inspire_2_5G_1of2.bin?download=1",
    "DJI_phantom_4_pro_plus_5G_1of2.bin": "https://zenodo.org/records/4264467/files/DJI_phantom_4_pro_plus_5G_1of2.bin?download=1",
    "Yuneec_typhoon_h_5G.bin": "https://zenodo.org/records/4264467/files/Yuneec_typhoon_h_5G.bin?download=1",
}

RADCHAR_CLASS_NAMES: List[str] = [
    "coherent_pulse_train",
    "barker_code",
    "polyphase_barker_code",
    "frank_code",
    "linear_frequency_modulated",
]


@dataclass
class CompactComplexSplit:
    name: str
    source_url: str
    local_files: List[str]
    total_bytes: int
    class_names: List[str]
    iq_train_c: np.ndarray
    y_train: np.ndarray
    snr_train: np.ndarray
    iq_val_c: np.ndarray
    y_val: np.ndarray
    snr_val: np.ndarray
    iq_test_c: np.ndarray
    y_test: np.ndarray
    snr_test: np.ndarray


def download_file_cached(
    url: str,
    dest: Path,
    timeout_s: int = 240,
    min_bytes: int = 1024,
    max_bytes: Optional[int] = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "AegisWaveFormer/3.4"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp, "wb") as f:
        remaining = max_bytes
        while True:
            to_read = 1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
            if to_read <= 0:
                break
            chunk = resp.read(to_read)
            if not chunk:
                break
            f.write(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    if tmp.stat().st_size < min_bytes:
        raise RuntimeError(f"Downloaded file too small ({tmp.stat().st_size} bytes) from {url}")
    tmp.replace(dest)
    return dest


def batch_resample_unit_rms_1024(iq_c: np.ndarray) -> np.ndarray:
    arr = np.asarray(iq_c, dtype=np.complex64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] != IQ_LENGTH:
        re = sp_signal.resample(arr.real.astype(np.float64), IQ_LENGTH, axis=1)
        im = sp_signal.resample(arr.imag.astype(np.float64), IQ_LENGTH, axis=1)
        arr = (re + 1j * im).astype(np.complex64)
    rms = np.sqrt(np.mean(np.abs(arr) ** 2, axis=1, keepdims=True)) + 1e-12
    return (arr / rms).astype(np.complex64)


def batch_complex_to_dual(iq_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = batch_resample_unit_rms_1024(iq_c)
    iq_2ch = np.stack([arr.real, arr.imag], axis=1).astype(np.float32)

    _, _, zxx = sp_signal.stft(
        arr,
        fs=1.0,
        window="hann",
        nperseg=STFT_N_FFT,
        noverlap=STFT_N_FFT - STFT_HOP,
        nfft=STFT_N_FFT,
        return_onesided=False,
        boundary="zeros",
        padded=True,
        axis=-1,
    )
    zxx = np.fft.fftshift(zxx, axes=1)
    if zxx.shape[2] >= SPEC_TIME_FRAMES:
        zxx = zxx[:, :, :SPEC_TIME_FRAMES]
    else:
        zxx = np.pad(zxx, ((0, 0), (0, 0), (0, SPEC_TIME_FRAMES - zxx.shape[2])), mode="edge")

    mag = np.abs(zxx)
    log_pow = np.log1p((mag**2) * 25.0)
    log_pow = (log_pow - np.mean(log_pow, axis=(1, 2), keepdims=True)) / (np.std(log_pow, axis=(1, 2), keepdims=True) + 1e-6)

    phase_diff = np.zeros_like(mag, dtype=np.float32)
    cross = zxx[:, :, 1:] * np.conj(zxx[:, :, :-1])
    weight = mag[:, :, 1:] / (np.max(mag, axis=(1, 2), keepdims=True) + 1e-6)
    phase_diff[:, :, 1:] = np.sin(np.angle(cross)) * weight
    phase_diff = (phase_diff - np.mean(phase_diff, axis=(1, 2), keepdims=True)) / (np.std(phase_diff, axis=(1, 2), keepdims=True) + 1e-6)
    return iq_2ch, np.stack([log_pow, phase_diff], axis=1).astype(np.float32)


def _load_mat_any(path: Path) -> Dict[str, Any]:
    try:
        return sp_io.loadmat(str(path))
    except NotImplementedError:
        out: Dict[str, Any] = {}
        with h5py.File(path, "r") as f:
            for k in f.keys():
                obj = f[k]
                if isinstance(obj, h5py.Dataset):
                    arr = obj[()]
                    if arr.dtype.names and "real" in arr.dtype.names and "imag" in arr.dtype.names:
                        arr = arr["real"] + 1j * arr["imag"]
                    out[k] = arr
        return out


def _block_disjoint_train_val_test_split(
    y: np.ndarray,
    snrs: np.ndarray,
    train_frac: float,
    val_frac: float,
    seed: int,
    guard: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    snr_r = np.round(snrs).astype(int)
    for cls_id in np.unique(y):
        for s in np.unique(snr_r[y == cls_id]):
            pool = np.where((y == cls_id) & (snr_r == s))[0]
            n = len(pool)
            if n < 3 + 2 * guard:
                test_idx.append(pool)
                continue
            n_tr = max(1, int(round((n - 2 * guard) * train_frac)))
            n_va = max(1, int(round((n - 2 * guard) * val_frac)))
            if n_tr + n_va + 2 * guard >= n:
                n_tr = max(1, n - n_va - 2 * guard - 1)
            train_idx.append(pool[:n_tr])
            val_idx.append(pool[n_tr + guard : n_tr + guard + n_va])
            test_idx.append(pool[n_tr + 2 * guard + n_va :])
    tr, va, te = np.concatenate(train_idx), np.concatenate(val_idx), np.concatenate(test_idx)
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)
    return tr, va, te


def _stratified_train_val_test_split(
    y: np.ndarray,
    snrs: np.ndarray,
    train_frac: float,
    val_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    snr_r = np.round(snrs).astype(int)
    for cls_id in np.unique(y):
        for s in np.unique(snr_r[y == cls_id]):
            pool = np.where((y == cls_id) & (snr_r == s))[0]
            rng.shuffle(pool)
            n = len(pool)
            if n < 3:
                test_idx.append(pool)
                continue
            n_tr = max(1, int(round(n * train_frac)))
            n_va = max(1, int(round(n * val_frac)))
            if n_tr + n_va >= n:
                n_tr = max(1, n - n_va - 1)
            train_idx.append(pool[:n_tr])
            val_idx.append(pool[n_tr : n_tr + n_va])
            test_idx.append(pool[n_tr + n_va :])
    tr, va, te = np.concatenate(train_idx), np.concatenate(val_idx), np.concatenate(test_idx)
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)
    return tr, va, te


def download_and_load_ti_iwr1642(
    data_dir: Path = REAL_DATA_DIR / "ti_iwr1642",
    max_windows: int = 20000,
) -> Dict[str, Any]:
    downloaded_paths = [download_file_cached(url, data_dir / fname, timeout_s=240) for fname, url in TI_IWR1642_FILES.items()]
    windows: List[np.ndarray] = []
    file_stats: List[Dict[str, Any]] = []
    per_file_cap = max(1, max_windows // len(downloaded_paths))

    for p in downloaded_paths:
        mat = _load_mat_any(p)
        arr = mat["retVal"] if "retVal" in mat else next(
            v for k, v in mat.items() if not k.startswith("__") and isinstance(v, np.ndarray) and np.iscomplexobj(v)
        )
        flat = arr.reshape(-1)
        n_avail = len(flat) // IQ_LENGTH
        take = min(n_avail, per_file_cap)
        step = max(1, n_avail // take)
        cnt = 0
        for idx in range(0, n_avail * IQ_LENGTH, step * IQ_LENGTH):
            if cnt >= take:
                break
            seg = flat[idx : idx + IQ_LENGTH]
            if len(seg) == IQ_LENGTH and float(np.sqrt(np.mean(np.abs(seg) ** 2))) > 1e-10:
                windows.append(seg)
                cnt += 1
        file_stats.append({"file": p.name, "bytes": int(p.stat().st_size), "raw_shape": list(arr.shape), "windows_extracted": cnt})

    iq_c_all = batch_resample_unit_rms_1024(np.stack(windows, axis=0))
    return {
        "name": "TI_IWR1642_Passive_Radar_OTA",
        "source_url": "https://zenodo.org/records/6514946",
        "local_files": [str(p) for p in downloaded_paths],
        "file_stats": file_stats,
        "total_bytes": int(sum(p.stat().st_size for p in downloaded_paths)),
        "iq_c": iq_c_all,
        "n_samples": int(len(iq_c_all)),
    }


def _extract_drone_segment_windows(seg: np.ndarray, max_windows: Optional[int] = None) -> np.ndarray:
    n_sub = 8
    blk_len = n_sub * IQ_LENGTH
    n_blks = len(seg) // blk_len
    parts: List[np.ndarray] = []
    if n_blks > 0:
        blocks = seg[: n_blks * blk_len].reshape(n_blks, IQ_LENGTH, n_sub)
        sub_spec = np.fft.fft(blocks, axis=-1)
        sub_pow = np.mean(np.abs(sub_spec) ** 2, axis=1)
        best_sub = np.argmax(sub_pow, axis=1)
        best_win = sub_spec[np.arange(n_blks), :, best_sub]
        win_pow = np.mean(np.abs(best_win) ** 2, axis=1)
        active_sub = best_win[win_pow >= np.percentile(win_pow, 15.0)]
        if len(active_sub) > 0:
            parts.append(active_sub)

    n_raw_w = len(seg) // IQ_LENGTH
    if n_raw_w > 0:
        raw_mat = seg[: n_raw_w * IQ_LENGTH].reshape(n_raw_w, IQ_LENGTH)
        raw_pow = np.mean(np.abs(raw_mat) ** 2, axis=1)
        active_raw = raw_mat[raw_pow >= np.percentile(raw_pow, 35.0)]
        if len(active_raw) > 0:
            parts.append(active_raw)

    if max_windows is not None and len(parts) == 2:
        n_sub_cap = min(len(parts[0]), max(1, int(round(max_windows * 0.14))))
        n_raw_cap = min(len(parts[1]), max_windows - n_sub_cap)
        step_s = max(1, len(parts[0]) // max(n_sub_cap, 1))
        step_r = max(1, len(parts[1]) // max(n_raw_cap, 1))
        picked = np.concatenate([parts[0][::step_s][:n_sub_cap], parts[1][::step_r][:n_raw_cap]], axis=0)
    else:
        picked = np.concatenate(parts, axis=0)
        if max_windows is not None and len(picked) > max_windows:
            step = max(1, len(picked) // max_windows)
            picked = picked[::step][:max_windows]
    return batch_resample_unit_rms_1024(picked)


def download_and_load_tampere_dronerf(
    data_dir: Path = REAL_DATA_DIR / "tampere_dronerf",
    bytes_per_file: int = 32 * 1024 * 1024,
    windows_per_drone: int = 5600,
    seed: int = 704,
) -> Tuple[CompactComplexSplit, Dict[str, Any]]:
    local_paths: List[Path] = []
    tr_iq_l, tr_y_l, va_iq_l, va_y_l, te_iq_l, te_y_l = [], [], [], [], [], []
    file_stats: List[Dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    tr_cap = int(round(windows_per_drone * 0.45))
    va_cap = int(round(windows_per_drone * 0.06))
    te_cap = windows_per_drone - tr_cap - va_cap

    for cls_idx, (fname, url) in enumerate(TAMPERE_DRONE10_FILES.items()):
        dest = data_dir / f"head32mb_{fname}"
        p = download_file_cached(url, dest, timeout_s=240, min_bytes=1024 * 1024, max_bytes=bytes_per_file)
        local_paths.append(p)
        raw_i16 = np.fromfile(p, dtype="<i2")
        n_c = len(raw_i16) // 2
        iq_raw = raw_i16[: 2 * n_c : 2].astype(np.float32) + 1j * raw_i16[1 : 2 * n_c : 2].astype(np.float32)

        # Split raw capture strictly in time with 1% guard gaps before windowing (zero temporal leakage)
        seg_tr = iq_raw[: int(0.44 * n_c)]
        seg_va = iq_raw[int(0.45 * n_c) : int(0.50 * n_c)]
        seg_te = iq_raw[int(0.51 * n_c) :]

        w_tr = _extract_drone_segment_windows(seg_tr, max_windows=tr_cap)
        w_va = _extract_drone_segment_windows(seg_va, max_windows=va_cap)
        w_te = _extract_drone_segment_windows(seg_te, max_windows=te_cap)

        tr_iq_l.append(w_tr)
        tr_y_l.append(np.full(len(w_tr), cls_idx, dtype=np.int64))
        va_iq_l.append(w_va)
        va_y_l.append(np.full(len(w_va), cls_idx, dtype=np.int64))
        te_iq_l.append(w_te)
        te_y_l.append(np.full(len(w_te), cls_idx, dtype=np.int64))

        file_stats.append({
            "file": p.name,
            "drone": TAMPERE_DRONE_CLASSES[cls_idx],
            "bytes": int(p.stat().st_size),
            "windows_extracted": int(len(w_tr) + len(w_va) + len(w_te)),
            "train_windows": int(len(w_tr)),
            "val_windows": int(len(w_va)),
            "test_windows": int(len(w_te)),
        })

    iq_tr, y_tr = np.concatenate(tr_iq_l), np.concatenate(tr_y_l)
    iq_va, y_va = np.concatenate(va_iq_l), np.concatenate(va_y_l)
    iq_te, y_te = np.concatenate(te_iq_l), np.concatenate(te_y_l)
    for arr_pair in ((iq_tr, y_tr), (iq_va, y_va), (iq_te, y_te)):
        p_idx = rng.permutation(len(arr_pair[1]))
        arr_pair[0][:] = arr_pair[0][p_idx]
        arr_pair[1][:] = arr_pair[1][p_idx]

    split = CompactComplexSplit(
        name="Tampere_DroneRF_Real_Hardware",
        source_url="https://zenodo.org/records/4264467",
        local_files=[str(p) for p in local_paths],
        total_bytes=int(sum(p.stat().st_size for p in local_paths)),
        class_names=list(TAMPERE_DRONE_CLASSES),
        iq_train_c=iq_tr,
        y_train=y_tr,
        snr_train=np.full(len(y_tr), 10.0, dtype=np.float32),
        iq_val_c=iq_va,
        y_val=y_va,
        snr_val=np.full(len(y_va), 10.0, dtype=np.float32),
        iq_test_c=iq_te,
        y_test=y_te,
        snr_test=np.full(len(y_te), 10.0, dtype=np.float32),
    )
    meta = {
        "name": split.name,
        "source_url": split.source_url,
        "doi": "10.5281/zenodo.4264467",
        "file_stats": file_stats,
        "total_bytes": split.total_bytes,
        "n_total": int(len(y_tr) + len(y_va) + len(y_te)),
        "n_test": int(len(y_te)),
    }
    return split, meta


def download_and_load_tampere_5g_probe(
    data_dir: Path = REAL_DATA_DIR / "tampere_dronerf",
    bytes_per_file: int = 32 * 1024 * 1024,
    windows_per_file: int = 1200,
) -> Dict[str, Any]:
    windows: List[np.ndarray] = []
    local_paths: List[Path] = []
    for fname, url in TAMPERE_DRONE5G_FILES.items():
        dest = data_dir / f"head32mb_{fname}"
        p = download_file_cached(url, dest, timeout_s=240, min_bytes=1024 * 1024, max_bytes=bytes_per_file)
        local_paths.append(p)
        raw_i16 = np.fromfile(p, dtype="<i2")
        n_c = len(raw_i16) // 2
        iq_raw = raw_i16[: 2 * n_c : 2].astype(np.float32) + 1j * raw_i16[1 : 2 * n_c : 2].astype(np.float32)
        windows.append(_extract_drone_segment_windows(iq_raw, max_windows=windows_per_file))
    iq_all = np.concatenate(windows, axis=0)
    return {
        "name": "Tampere_DroneRF_5G_CrossBand",
        "source_url": "https://zenodo.org/records/4264467",
        "local_files": [str(p) for p in local_paths],
        "total_bytes": int(sum(p.stat().st_size for p in local_paths)),
        "iq_c": iq_all,
        "n_samples": int(len(iq_all)),
    }


def _load_parquet_zip_official(
    zip_path: Path,
    label_col: str,
    iq_builder,
    prefix: str,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray], List[str]]:
    def _read_split(spl: str) -> Tuple[np.ndarray, Any, np.ndarray]:
        dfs: List[pd.DataFrame] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in sorted(zf.namelist()):
                if f"{prefix}/{spl}/" in name and name.endswith(".parquet"):
                    dfs.append(pd.read_parquet(io.BytesIO(zf.read(name))))
        df = pd.concat(dfs, ignore_index=True)
        iq_c = iq_builder(df["iq"].tolist())
        return iq_c, df[label_col], df["snr"].to_numpy(dtype=np.float32)

    iq_tr, y_tr_raw, s_tr = _read_split("train")
    iq_va, y_va_raw, s_va = _read_split("val")
    iq_te, y_te_raw, s_te = _read_split("test")
    classes = sorted(pd.concat([y_tr_raw, y_va_raw, y_te_raw]).unique().tolist())
    cls_map = {c: i for i, c in enumerate(classes)}
    return (
        (iq_tr, y_tr_raw.map(cls_map).to_numpy(dtype=np.int64), s_tr),
        (iq_va, y_va_raw.map(cls_map).to_numpy(dtype=np.int64), s_va),
        (iq_te, y_te_raw.map(cls_map).to_numpy(dtype=np.int64), s_te),
        [str(c) for c in classes],
    )


def load_heterosignal_wii(
    data_dir: Path = REAL_DATA_DIR / "heterosignal7",
) -> CompactComplexSplit:
    zip_path = download_file_cached("https://zenodo.org/records/24098375/files/wii.zip?download=1", data_dir / "wii.zip", timeout_s=300)

    def _to_iq(rows) -> np.ndarray:
        arr = np.empty((len(rows), IQ_LENGTH), dtype=np.complex64)
        for i, row in enumerate(rows):
            pair = np.vstack(row).astype(np.float32)
            arr[i] = pair[:, 0] + 1j * pair[:, 1]
        return batch_resample_unit_rms_1024(arr)

    (iq_tr, y_tr, s_tr), (iq_va, y_va, s_va), (iq_te, y_te, s_te), cls_names = _load_parquet_zip_official(
        zip_path, "infer_class", _to_iq, "wii"
    )
    return CompactComplexSplit(
        name="HeteroSignal_WII_Interference",
        source_url="https://zenodo.org/records/24098375/files/wii.zip?download=1",
        local_files=[str(zip_path)],
        total_bytes=int(zip_path.stat().st_size),
        class_names=[f"WII_Class_{c}" for c in cls_names],
        iq_train_c=iq_tr, y_train=y_tr, snr_train=s_tr,
        iq_val_c=iq_va, y_val=y_va, snr_val=s_va,
        iq_test_c=iq_te, y_test=y_te, snr_test=s_te,
    )


def load_6g_hw10(
    data_dir: Path = REAL_DATA_DIR / "6g_hw10",
    max_train: int = 50000,
    seed: int = 705,
) -> CompactComplexSplit:
    h5_path = download_file_cached("https://zenodo.org/records/23329120/files/6G-HW10.h5?download=1", data_dir / "6G-HW10.h5", timeout_s=400)
    with h5py.File(h5_path, "r") as hf:
        X = hf["X"][:]
        Y = hf["Y"][:].astype(np.int64)
        Z = hf["Z"][:].astype(np.float32)
        c_names = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["class_names"][:]]
        idx_tr = hf["splits/idx_tr"][:].astype(np.int64)
        idx_va = hf["splits/idx_va"][:].astype(np.int64)
        idx_te = hf["splits/idx_te"][:].astype(np.int64)

    if len(idx_tr) > max_train:
        rng = np.random.default_rng(seed)
        keep_tr = []
        per_c = max_train // len(c_names)
        y_tr_sub = Y[idx_tr]
        for c in range(len(c_names)):
            pool = idx_tr[y_tr_sub == c]
            keep_tr.append(rng.choice(pool, size=min(per_c, len(pool)), replace=False))
        idx_tr = np.sort(np.concatenate(keep_tr))

    def _to_c1024(indices: np.ndarray) -> np.ndarray:
        raw = X[indices]
        iq_c = (raw[:, 0, :] + 1j * raw[:, 1, :]).astype(np.complex64)
        return batch_resample_unit_rms_1024(iq_c)

    return CompactComplexSplit(
        name="6G_HW10_Heterogeneous",
        source_url="https://zenodo.org/records/23329120",
        local_files=[str(h5_path)],
        total_bytes=int(h5_path.stat().st_size),
        class_names=c_names,
        iq_train_c=_to_c1024(idx_tr), y_train=Y[idx_tr], snr_train=Z[idx_tr],
        iq_val_c=_to_c1024(idx_va), y_val=Y[idx_va], snr_val=Z[idx_va],
        iq_test_c=_to_c1024(idx_te), y_test=Y[idx_te], snr_test=Z[idx_te],
    )


def load_radiopile_its_band(
    data_dir: Path = REAL_DATA_DIR / "radiopile",
    max_per_class_train: int = 4500,
    seed: int = 706,
) -> CompactComplexSplit:
    h5_path = download_file_cached("https://zenodo.org/records/22877108/files/its_band.h5?download=1", data_dir / "its_band.h5", timeout_s=400)
    with h5py.File(h5_path, "r") as hf:
        data = hf["data"][:]
        y = hf["labels"][:].astype(np.int64)
        rec_ids = hf["meta/recording_id"][:]
        c_names = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in hf["label_names"][:]]

    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    # Split strictly on unique recording_id blocks so paired 500-sample halves never leak across splits
    for cls_id in range(len(c_names)):
        cls_rows = np.where(y == cls_id)[0]
        _, first_pos = np.unique(rec_ids[cls_rows], return_index=True)
        unique_recs = rec_ids[cls_rows][np.sort(first_pos)]
        n_r = len(unique_recs)
        n_tr_r = int(round(0.48 * n_r))
        n_va_r = int(round(0.08 * n_r))
        guard = 4
        tr_recs = set(unique_recs[:n_tr_r])
        va_recs = set(unique_recs[n_tr_r + guard : n_tr_r + guard + n_va_r])
        te_recs = set(unique_recs[n_tr_r + n_va_r + 2 * guard :])

        cls_rec_arr = rec_ids[cls_rows]
        tr_c = cls_rows[np.isin(cls_rec_arr, list(tr_recs))]
        va_c = cls_rows[np.isin(cls_rec_arr, list(va_recs))]
        te_c = cls_rows[np.isin(cls_rec_arr, list(te_recs))]
        if len(tr_c) > max_per_class_train:
            tr_c = rng.choice(tr_c, size=max_per_class_train, replace=False)
        tr_idx.append(tr_c)
        va_idx.append(va_c)
        te_idx.append(te_c)

    tr, va, te = np.concatenate(tr_idx), np.concatenate(va_idx), np.concatenate(te_idx)
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)

    def _to_c1024(indices: np.ndarray) -> np.ndarray:
        raw = data[indices]
        return batch_resample_unit_rms_1024((raw[:, 0, :] + 1j * raw[:, 1, :]).astype(np.complex64))

    return CompactComplexSplit(
        name="RadioPile_ITS_Real_OTA",
        source_url="https://zenodo.org/records/22877108",
        local_files=[str(h5_path)],
        total_bytes=int(h5_path.stat().st_size),
        class_names=c_names,
        iq_train_c=_to_c1024(tr), y_train=y[tr], snr_train=np.full(len(tr), 10.0, dtype=np.float32),
        iq_val_c=_to_c1024(va), y_val=y[va], snr_val=np.full(len(va), 10.0, dtype=np.float32),
        iq_test_c=_to_c1024(te), y_test=y[te], snr_test=np.full(len(te), 10.0, dtype=np.float32),
    )


def load_saab_sirs_77ghz(
    data_dir: Path = REAL_DATA_DIR / "saab_sirs",
    max_per_session_tr: int = 450,
    max_per_session_eval: int = 350,
    seed: int = 707,
) -> Tuple[CompactComplexSplit, Dict[str, Any]]:
    npy_path = download_file_cached(
        "https://zenodo.org/records/5845259/files/data_SAAB_SIRS_77GHz_FMCW.npy?download=1",
        data_dir / "data_SAAB_SIRS_77GHz_FMCW.npy",
        timeout_s=600,
    )
    raw = np.load(npy_path, allow_pickle=True)
    saab_classes = ["Drone", "Bird", "Human", "Corner_Reflector"]

    def _map_cls(lbl_obj: Any) -> int:
        s = str(lbl_obj[0] if isinstance(lbl_obj, (list, tuple, np.ndarray)) else lbl_obj).strip()
        if s in {"D1", "D2", "D3", "D4", "D5", "D6"}:
            return 0
        if "human" in s.lower():
            return 2
        if s == "CR":
            return 3
        return 1

    session_cls = np.array([_map_cls(raw[r, 0]) for r in range(len(raw))], dtype=np.int64)
    rng = np.random.default_rng(seed)

    tr_rows, va_rows, te_rows = [], [], []
    # Split strictly by recording row (130 independent radar measurement sessions -> zero session leakage)
    for c_id in range(len(saab_classes)):
        rows = np.where(session_cls == c_id)[0]
        rng.shuffle(rows)
        n_s = len(rows)
        n_tr = max(1, int(round(0.55 * n_s)))
        n_va = max(1, int(round(0.15 * n_s)))
        if n_tr + n_va >= n_s:
            n_tr = max(1, n_s - 2)
            n_va = 1
        tr_rows.extend(rows[:n_tr].tolist())
        va_rows.extend(rows[n_tr : n_tr + n_va].tolist())
        te_rows.extend(rows[n_tr + n_va :].tolist())

    def _gather(row_list: List[int], cap: int) -> Tuple[np.ndarray, np.ndarray]:
        iq_l, y_l = [], []
        for r in row_list:
            mat = np.asarray(raw[r, 1], dtype=np.complex64)
            segs = mat.T
            if len(segs) > cap:
                step = max(1, len(segs) // cap)
                segs = segs[::step][:cap]
            iq_l.append(batch_resample_unit_rms_1024(segs))
            y_l.append(np.full(len(segs), int(session_cls[r]), dtype=np.int64))
        iq_cat, y_cat = np.concatenate(iq_l, axis=0), np.concatenate(y_l, axis=0)
        p = rng.permutation(len(y_cat))
        return iq_cat[p], y_cat[p]

    iq_tr, y_tr = _gather(tr_rows, max_per_session_tr)
    iq_va, y_va = _gather(va_rows, max_per_session_eval)
    iq_te, y_te = _gather(te_rows, max_per_session_eval)
    del raw

    split = CompactComplexSplit(
        name="SAAB_SIRS_77GHz_FMCW_Radar",
        source_url="https://zenodo.org/records/5845259",
        local_files=[str(npy_path)],
        total_bytes=int(npy_path.stat().st_size),
        class_names=saab_classes,
        iq_train_c=iq_tr, y_train=y_tr, snr_train=np.full(len(y_tr), 10.0, dtype=np.float32),
        iq_val_c=iq_va, y_val=y_va, snr_val=np.full(len(y_va), 10.0, dtype=np.float32),
        iq_test_c=iq_te, y_test=y_te, snr_test=np.full(len(y_te), 10.0, dtype=np.float32),
    )
    meta = {
        "name": split.name,
        "doi": "10.5281/zenodo.5845259",
        "sessions_train": len(tr_rows),
        "sessions_val": len(va_rows),
        "sessions_test": len(te_rows),
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
    }
    return split, meta


def load_inria_pla(
    data_dir: Path = REAL_DATA_DIR / "inria_pla",
    windows_per_device: int = 1600,
    seed: int = 708,
) -> CompactComplexSplit:
    import re
    zip_path = download_file_cached("https://zenodo.org/records/18268648/files/PLA_dataset.zip?download=1", data_dir / "PLA_dataset.zip", timeout_s=600)
    rng = np.random.default_rng(seed)

    def _dev_num(name: str) -> int:
        m = re.search(r"device(\d+)", name)
        return int(m.group(1)) if m else 999

    tr_iq_l, tr_y_l, va_iq_l, va_y_l, te_iq_l, te_y_l = [], [], [], [], [], []
    cls_names: List[str] = []
    tr_cap = int(round(windows_per_device * 0.45))
    va_cap = int(round(windows_per_device * 0.08))
    te_cap = windows_per_device - tr_cap - va_cap

    with zipfile.ZipFile(zip_path, "r") as zf:
        bins = sorted([n for n in zf.namelist() if n.lower().endswith(".bin")], key=_dev_num)
        for cls_idx, bname in enumerate(bins):
            dev_id = _dev_num(bname)
            cls_names.append(f"Device_{dev_id:02d}")
            raw_c = np.frombuffer(zf.read(bname), dtype=np.complex64)
            n_c = len(raw_c)
            seg_tr = raw_c[: int(0.44 * n_c)]
            seg_va = raw_c[int(0.45 * n_c) : int(0.50 * n_c)]
            seg_te = raw_c[int(0.51 * n_c) :]

            def _pick_bursts(seg: np.ndarray, cap: int) -> np.ndarray:
                nw = len(seg) // IQ_LENGTH
                mat = seg[: nw * IQ_LENGTH].reshape(nw, IQ_LENGTH)
                pw = np.mean(np.abs(mat) ** 2, axis=1)
                thr = min(0.12, float(np.percentile(pw, 80.0)))
                active = mat[pw >= thr]
                if len(active) < min(40, cap):
                    active = mat[pw >= float(np.percentile(pw, 70.0))]
                if len(active) > cap:
                    step = max(1, len(active) // cap)
                    active = active[::step][:cap]
                return batch_resample_unit_rms_1024(active)

            w_tr = _pick_bursts(seg_tr, tr_cap)
            w_va = _pick_bursts(seg_va, va_cap)
            w_te = _pick_bursts(seg_te, te_cap)
            tr_iq_l.append(w_tr)
            tr_y_l.append(np.full(len(w_tr), cls_idx, dtype=np.int64))
            va_iq_l.append(w_va)
            va_y_l.append(np.full(len(w_va), cls_idx, dtype=np.int64))
            te_iq_l.append(w_te)
            te_y_l.append(np.full(len(w_te), cls_idx, dtype=np.int64))

    iq_tr, y_tr = np.concatenate(tr_iq_l), np.concatenate(tr_y_l)
    iq_va, y_va = np.concatenate(va_iq_l), np.concatenate(va_y_l)
    iq_te, y_te = np.concatenate(te_iq_l), np.concatenate(te_y_l)
    for iq_a, y_a in ((iq_tr, y_tr), (iq_va, y_va), (iq_te, y_te)):
        p = rng.permutation(len(y_a))
        iq_a[:] = iq_a[p]
        y_a[:] = y_a[p]

    return CompactComplexSplit(
        name="INRIA_BladeRF_RFFI_12Dev",
        source_url="https://zenodo.org/records/18268648",
        local_files=[str(zip_path)],
        total_bytes=int(zip_path.stat().st_size),
        class_names=cls_names,
        iq_train_c=iq_tr, y_train=y_tr, snr_train=np.full(len(y_tr), 15.0, dtype=np.float32),
        iq_val_c=iq_va, y_val=y_va, snr_val=np.full(len(y_va), 15.0, dtype=np.float32),
        iq_test_c=iq_te, y_test=y_te, snr_test=np.full(len(y_te), 15.0, dtype=np.float32),
    )


def load_heterosignal_amc2018a(
    data_dir: Path = REAL_DATA_DIR / "heterosignal7",
    seed: int = 701,
    block_disjoint: bool = True,
) -> CompactComplexSplit:
    zip_path = download_file_cached(HETEROSIGNAL_FILES["amc2018a.zip"], data_dir / "amc2018a.zip", timeout_s=300)

    def _to_iq(rows) -> np.ndarray:
        arr = np.empty((len(rows), IQ_LENGTH), dtype=np.complex64)
        for i, row in enumerate(rows):
            pair = np.vstack(row).astype(np.float32)
            arr[i] = pair[:, 0] + 1j * pair[:, 1]
        return batch_resample_unit_rms_1024(arr)

    if block_disjoint:
        (iq_tr, y_tr, s_tr), (iq_va, y_va, s_va), (iq_te, y_te, s_te), modes = _load_parquet_zip_official(
            zip_path, "mode", _to_iq, "amc2018a"
        )
        return CompactComplexSplit(
            name="RadioML_2018_01a_OTA_USRP",
            source_url=HETEROSIGNAL_FILES["amc2018a.zip"],
            local_files=[str(zip_path)],
            total_bytes=int(zip_path.stat().st_size),
            class_names=modes,
            iq_train_c=iq_tr, y_train=y_tr, snr_train=s_tr,
            iq_val_c=iq_va, y_val=y_va, snr_val=s_va,
            iq_test_c=iq_te, y_test=y_te, snr_test=s_te,
        )

    dfs: List[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".parquet"):
                dfs.append(pd.read_parquet(io.BytesIO(zf.read(name))))
    df = pd.concat(dfs, ignore_index=True)

    modes = sorted(df["mode"].unique().tolist())
    mode_to_id = {m: i for i, m in enumerate(modes)}
    y = df["mode"].map(mode_to_id).to_numpy(dtype=np.int64)
    snrs = df["snr"].to_numpy(dtype=np.float32)
    iq_c = _to_iq(df["iq"].tolist())
    tr, va, te = _stratified_train_val_test_split(y, snrs, train_frac=0.45, val_frac=0.05, seed=seed)
    return CompactComplexSplit(
        name="RadioML_2018_01a_OTA_USRP",
        source_url=HETEROSIGNAL_FILES["amc2018a.zip"],
        local_files=[str(zip_path)],
        total_bytes=int(zip_path.stat().st_size),
        class_names=modes,
        iq_train_c=iq_c[tr], y_train=y[tr], snr_train=snrs[tr],
        iq_val_c=iq_c[va], y_val=y[va], snr_val=snrs[va],
        iq_test_c=iq_c[te], y_test=y[te], snr_test=snrs[te],
    )


def load_heterosignal_rwc(
    data_dir: Path = REAL_DATA_DIR / "heterosignal7",
    seed: int = 702,
) -> CompactComplexSplit:
    zip_path = download_file_cached(HETEROSIGNAL_FILES["rwc.zip"], data_dir / "rwc.zip", timeout_s=300)
    iq_parts, y_parts, snr_parts = [], [], []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".h5"):
                with h5py.File(io.BytesIO(zf.read(name)), "r") as hf:
                    iq_parts.append(hf["iq"][:].astype(np.complex64))
                    lbl = hf["labels"][:]
                    y_parts.append(lbl["signal_type"].astype(np.int64))
                    snr_parts.append(lbl["signal_to_noise_ratio"].astype(np.float32))

    iq_c = batch_resample_unit_rms_1024(np.concatenate(iq_parts, axis=0))
    y = np.concatenate(y_parts, axis=0)
    snrs = np.concatenate(snr_parts, axis=0)
    tr, va, te = _stratified_train_val_test_split(y, snrs, train_frac=0.45, val_frac=0.05, seed=seed)
    return CompactComplexSplit(
        name="RadChar_Pulsed_Radar",
        source_url=HETEROSIGNAL_FILES["rwc.zip"],
        local_files=[str(zip_path)],
        total_bytes=int(zip_path.stat().st_size),
        class_names=list(RADCHAR_CLASS_NAMES),
        iq_train_c=iq_c[tr], y_train=y[tr], snr_train=snrs[tr],
        iq_val_c=iq_c[va], y_val=y[va], snr_val=snrs[va],
        iq_test_c=iq_c[te], y_test=y[te], snr_test=snrs[te],
    )


def load_radioml2016_10a(
    data_dir: Path = REAL_DATA_DIR / "rml2016_10a",
    seed: int = 703,
    block_disjoint: bool = True,
) -> CompactComplexSplit:
    tar_path = download_file_cached(RML2016_URL, data_dir / "RML2016.10a.tar.bz2", timeout_s=300)
    with tarfile.open(tar_path, "r:bz2") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith(".pkl"))
        raw_dict = pickle.load(tf.extractfile(member), encoding="latin1")

    mods = sorted({k[0] for k in raw_dict.keys()})
    mod_to_id = {m: i for i, m in enumerate(mods)}
    iq_list, y_list, snr_list = [], [], []
    for (mod, snr), arr in raw_dict.items():
        iq_list.append((arr[:, 0, :] + 1j * arr[:, 1, :]).astype(np.complex64))
        y_list.append(np.full(arr.shape[0], mod_to_id[mod], dtype=np.int64))
        snr_list.append(np.full(arr.shape[0], float(snr), dtype=np.float32))

    iq_c, y, snrs = np.concatenate(iq_list, axis=0), np.concatenate(y_list, axis=0), np.concatenate(snr_list, axis=0)
    if block_disjoint:
        tr, va, te = _block_disjoint_train_val_test_split(y, snrs, train_frac=0.50, val_frac=0.10, seed=seed, guard=4)
    else:
        tr, va, te = _stratified_train_val_test_split(y, snrs, train_frac=0.45, val_frac=0.05, seed=seed)
    return CompactComplexSplit(
        name="RadioML_2016_10a_220k",
        source_url=RML2016_URL,
        local_files=[str(tar_path)],
        total_bytes=int(tar_path.stat().st_size),
        class_names=mods,
        iq_train_c=iq_c[tr], y_train=y[tr], snr_train=snrs[tr],
        iq_val_c=iq_c[va], y_val=y[va], snr_val=snrs[va],
        iq_test_c=iq_c[te], y_test=y[te], snr_test=snrs[te],
    )
