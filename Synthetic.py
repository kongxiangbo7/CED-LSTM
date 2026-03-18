from __future__ import annotations

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from dataclasses import dataclass, asdict
from datetime import datetime

REAL_CSV_PATH = Path("./open-pit mine201903-202003.csv")
AUTO_CALIBRATE = True

OUTPUT_DIR = Path("./sim_results_hazard")
RANDOM_SEED = 42
MATCH_REAL_STATS = True

N_PER_CLASS = 5000

PATTERN_NAMES = {
    0: "Stable",
    1: "Linear uplift",
    2: "Linear subsidence",
    3: "Accelerating trend",
    4: "Transient",
    5: "Oscillatory",
}

def parse_time_cols_any(df: pd.DataFrame) -> tuple[list[str], np.ndarray, list[datetime]]:

    cols = list(df.columns)

    dcols = [c for c in cols if re.match(r"^D_\d{8}$", c)]
    if len(dcols) >= 5:
        dcols = sorted(dcols)
        dates = [datetime.strptime(c.split("_")[1], "%Y%m%d") for c in dcols]
        t0 = dates[0]
        t_year = np.array([(d - t0).days / 365.25 for d in dates], dtype=np.float32)
        return dcols, t_year, dates

    hcols = [c for c in cols if c.endswith("_H") and re.match(r"^\d{8}_H$", c)]
    if len(hcols) >= 5:
        hcols = sorted(hcols)
        dates = [datetime.strptime(c.split("_")[0], "%Y%m%d") for c in hcols]
        t0 = dates[0]
        t_year = np.array([(d - t0).days / 365.25 for d in dates], dtype=np.float32)
        return hcols, t_year, dates

    raise ValueError("未找到时序列：需要 D_YYYYMMDD 或 YYYYMMDD_H 形式的列名。")

@dataclass
class Calib:
    seq_len: int
    years_total: float

    v_uplift_q: tuple[float, float]
    v_subs_q: tuple[float, float]

    a_q: tuple[float, float]

    osc_amp_q: tuple[float, float]

    meas_sigma: float
    drift_rw: float

    unwrap_prob: float
    unwrap_range: tuple[float, float]
    unwrap_mag_samples: np.ndarray

    transient_range: tuple[float, float]
    transient_abs_max: float
    transient_p_up: float

    coh_samples: np.ndarray
    coh_q: tuple[float, float, float]

    transient_ext_prob: float = 0.02



def _estimate_noise_sigma_from_second_diff(Y: np.ndarray) -> float:
    dd = np.diff(Y, n=2, axis=1)
    sig = np.median(np.std(dd, axis=1) / np.sqrt(6.0))
    return float(np.clip(sig, 0.5, 8.0))

def expand_coherence_samples(
    coh_real: np.ndarray,
    n_total: int = 50000,
    n_bins: int = 20,
    keep_real_ratio: float = 0.85,
    seed: int = 42,
) -> np.ndarray:
    coh_real = np.asarray(coh_real, dtype=np.float32)
    coh_real = coh_real[np.isfinite(coh_real)]
    coh_real = np.clip(coh_real, 0.0, 1.0)

    if coh_real.size == 0:
        coh_real = np.array([0.6], dtype=np.float32)

    rng = np.random.default_rng(seed)

    edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
    n_per_bin = int(np.ceil(n_total / n_bins))

    out = []
    for b in range(n_bins):
        lo = float(edges[b])
        hi = float(edges[b + 1])

        if b == n_bins - 1:
            m = (coh_real >= lo) & (coh_real <= hi)
        else:
            m = (coh_real >= lo) & (coh_real < hi)

        real_bin = coh_real[m]

        if real_bin.size > 0:
            n_real = int(round(n_per_bin * keep_real_ratio))
            real_part = rng.choice(real_bin, size=n_real, replace=True).astype(np.float32)
        else:
            n_real = 0
            real_part = np.empty((0,), dtype=np.float32)

        n_uni = n_per_bin - n_real
        if n_uni > 0:
            uni_part = rng.uniform(lo, hi, size=n_uni).astype(np.float32)
        else:
            uni_part = np.empty((0,), dtype=np.float32)

        out.append(real_part)
        out.append(uni_part)

    coh_aug = np.concatenate(out).astype(np.float32)

    if coh_aug.size > n_total:
        coh_aug = rng.choice(coh_aug, size=n_total, replace=False).astype(np.float32)
    rng.shuffle(coh_aug)

    coh_aug = np.clip(coh_aug, 0.0, 1.0)
    return coh_aug

def calibrate_from_real(csv_path: Path) -> Calib:
    df = pd.read_csv(csv_path)

    coh_col = None
    if "COHER" in df.columns:
        coh_col = "COHER"
    elif "coherence" in df.columns:
        coh_col = "coherence"

    if coh_col is not None:
        coh_real = df[coh_col].to_numpy(dtype=np.float32)
        coh_real = coh_real[np.isfinite(coh_real)]
        coh_real = np.clip(coh_real, 0.0, 1.0)
        if coh_real.size == 0:
            coh_real = np.array([0.6], dtype=np.float32)
    else:
        coh_real = np.array([0.6], dtype=np.float32)
    if MATCH_REAL_STATS:
        coh_samples = coh_real.copy()
    else:
        coh_samples = expand_coherence_samples(
            coh_real,
            n_total=50000,
            n_bins=20,
            keep_real_ratio=0.85,
            seed=RANDOM_SEED,
        )

    coh_q = (
        float(np.percentile(coh_samples, 5)),
        float(np.percentile(coh_samples, 50)),
        float(np.percentile(coh_samples, 95)),
    )

    time_cols, t_year, _ = parse_time_cols_any(df)
    Y = df[time_cols].to_numpy(dtype=np.float32)
    N, T = Y.shape
    years_total = float(t_year[-1])

    v = np.zeros(N, dtype=np.float64)
    a = np.zeros(N, dtype=np.float64)
    for i in range(N):
        y = Y[i].astype(np.float64)
        v[i] = np.polyfit(t_year, y, 1)[0]
        p2, p1, p0 = np.polyfit(t_year, y, 2)
        a[i] = 2.0 * p2

    v_u = v[v > 0]
    v_s = v[v < 0]

    osc = []
    for i in range(N):
        y = Y[i].astype(np.float64)
        X = np.column_stack([np.sin(2 * np.pi * t_year), np.cos(2 * np.pi * t_year), np.ones_like(t_year)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        amp = float(np.hypot(beta[0], beta[1]))
        osc.append(amp)
    osc = np.array(osc, dtype=np.float64)

    d1 = np.diff(Y, axis=1).astype(np.float64)
    max_abs_d1 = np.max(np.abs(d1), axis=1)
    thr = np.percentile(max_abs_d1, 95)
    unwrap_prob = float((max_abs_d1 >= thr).mean())
    unwrap_hi = float(np.percentile(max_abs_d1[max_abs_d1 >= thr], 90)) if np.any(max_abs_d1 >= thr) else float(thr)
    tail = max_abs_d1[max_abs_d1 >= thr]
    tail = tail[np.isfinite(tail)]
    if tail.size < 10:
        tail = np.array([thr], dtype=np.float64)
    tail_hi = float(np.percentile(tail, 99))
    unwrap_mag_samples = np.clip(tail, thr, tail_hi).astype(np.float32)

    meas_sigma = _estimate_noise_sigma_from_second_diff(Y)

    drift_rw = float(np.clip(meas_sigma * 0.15, 0.1, 2.0))

    win = 3
    step_min = []
    step_max = []
    for i in range(N):
        best_min = 0.0
        best_max = 0.0
        y = Y[i].astype(np.float64)
        for s in range(0, T - win + 1):
            e = s + win - 1
            seg = y[s : e + 1]
            if not np.isfinite(seg).all():
                continue
            dy = float(y[e] - y[s])
            if dy < best_min:
                best_min = dy
            if dy > best_max:
                best_max = dy
        step_min.append(best_min)
        step_max.append(best_max)

    step_min = np.array(step_min, dtype=np.float64)
    step_max = np.array(step_max, dtype=np.float64)
    step_abs_all = np.concatenate([np.abs(step_min), step_max]).astype(np.float64)

    t_lo = float(np.percentile(step_abs_all, 90))
    t_hi = float(np.percentile(step_abs_all, 99))
    transient_range = (t_lo, t_hi)

    transient_abs_max = float(np.percentile(step_abs_all, 99.9))
    transient_abs_max = float(max(transient_abs_max, t_hi))

    thr_step = float(np.percentile(step_abs_all, 90))
    up_large = int(np.sum(step_max >= thr_step))
    dn_large = int(np.sum(np.abs(step_min) >= thr_step))
    denom = max(1, up_large + dn_large)
    transient_p_up = float(up_large / denom)
    transient_p_up = float(np.clip(transient_p_up, 0.2, 0.8))

    a_abs = np.abs(a)
    a_q = (float(np.percentile(a_abs, 75)), float(np.percentile(a_abs, 98)))

    v_uplift_q = (float(np.percentile(v_u, 50)) if len(v_u) else 5.0,
                  float(np.percentile(v_u, 95)) if len(v_u) else 40.0)
    v_subs_q = (float(np.percentile(v_s, 5)) if len(v_s) else -40.0,
                float(np.percentile(v_s, 50)) if len(v_s) else -5.0)

    osc_amp_q = (float(np.percentile(osc, 50)), float(np.percentile(osc, 95)))

    return Calib(
        seq_len=int(T),
        years_total=years_total,
        v_uplift_q=v_uplift_q,
        v_subs_q=v_subs_q,
        a_q=a_q,
        osc_amp_q=osc_amp_q,
        meas_sigma=meas_sigma,
        drift_rw=drift_rw,
        unwrap_prob=unwrap_prob,
        unwrap_range=(float(thr), float(unwrap_hi)),
        unwrap_mag_samples=unwrap_mag_samples,
        transient_range=transient_range,
        transient_abs_max=transient_abs_max,
        transient_p_up=transient_p_up,
        coh_samples=coh_samples.astype(np.float32),
        coh_q=coh_q,
    )

def _random_walk(seq_len: int, scale: float) -> np.ndarray:
    rw = np.cumsum(np.random.normal(0.0, scale, size=seq_len))
    rw = rw - np.linspace(rw[0], rw[-1], seq_len)
    return rw.astype(np.float32)

def _make_mask(seq_len: int, miss_rate: float) -> np.ndarray:
    m = np.ones(seq_len, dtype=np.float32)
    if miss_rate <= 0:
        return m
    miss_n = int(round(seq_len * miss_rate))
    if miss_n <= 0:
        return m
    idx = np.random.choice(seq_len, size=miss_n, replace=False)
    m[idx] = 0.0
    return m

@dataclass
class SimMeta:
    pattern_id: int
    v_true_mm_per_year: float
    a_true_mm_per_year2: float
    osc_amp_mm: float
    transient_count_true: int
    transient_mag_max_mm: float
    unwrap_jump_count: int
    unwrap_jump_mag_max_mm: float
    missing_rate: float
    coh_sim: float = 0.0

def generate_clean_series(pattern_id: int, t_year: np.ndarray, calib: Calib) -> tuple[np.ndarray, SimMeta]:
    T = len(t_year)
    v_true = 0.0
    a_true = 0.0
    osc_amp = 0.0
    transient_count = 0
    transient_mag_max = 0.0

    if pattern_id == 0:
        v_true = float(np.random.uniform(-calib.v_uplift_q[0] * 0.1, calib.v_uplift_q[0] * 0.1))
        trend = v_true * t_year

    elif pattern_id == 1:
        v_true = float(np.random.uniform(calib.v_uplift_q[0], calib.v_uplift_q[1]))
        trend = v_true * t_year

    elif pattern_id == 2:
        v_true = float(np.random.uniform(calib.v_subs_q[0], calib.v_subs_q[1]))
        trend = v_true * t_year

    elif pattern_id == 3:
        v_true = float(np.random.uniform(-8.0, 8.0))
        sign = 1.0 if np.random.rand() < 0.5 else -1.0
        a_abs = float(np.random.uniform(calib.a_q[0], calib.a_q[1]))
        a_true = sign * a_abs
        trend = v_true * t_year + 0.5 * a_true * (t_year ** 2)

    elif pattern_id == 4:
        v_true = float(np.random.uniform(-10.0, 10.0))
        trend = v_true * t_year

        transient_count = int(np.random.randint(1, 3))
        abs_mags = np.random.uniform(calib.transient_range[0], calib.transient_range[1], size=transient_count)

        if calib.transient_abs_max > calib.transient_range[1]:
            extreme_mask = (np.random.rand(transient_count) < calib.transient_ext_prob)
            if np.any(extreme_mask):
                abs_mags[extreme_mask] = np.random.uniform(
                    calib.transient_range[1], calib.transient_abs_max, size=int(np.sum(extreme_mask))
                )

        signs = np.where(np.random.rand(transient_count) < calib.transient_p_up, 1.0, -1.0)
        mags = abs_mags * signs

        times = np.random.choice(np.arange(max(2, T // 6), max(3, 5 * T // 6)), size=transient_count, replace=False)
        times.sort()

        clean = trend.copy()
        for mag, jt in zip(mags, times):
            clean[jt:] += mag

        transient_mag_max = float(mags[int(np.argmax(np.abs(mags)))])

        osc_amp = float(np.random.uniform(0.2 * calib.osc_amp_q[0], 0.8 * calib.osc_amp_q[0]))
        clean += osc_amp * np.sin(2 * np.pi * t_year + np.random.uniform(0, 2 * np.pi))
        clean = (clean - clean[0]).astype(np.float32)
        meta = SimMeta(pattern_id, v_true, 0.0, osc_amp, transient_count, transient_mag_max, 0, 0.0, 0.0)
        return clean, meta

    elif pattern_id == 5:
        v_true = float(np.random.uniform(-8.0, 8.0))
        trend = v_true * t_year
        osc_amp = float(np.random.uniform(calib.osc_amp_q[0], calib.osc_amp_q[1]))
        phase = float(np.random.uniform(0, 2 * np.pi))
        clean = trend + osc_amp * np.sin(2 * np.pi * t_year + phase)

        clean = (clean - clean[0]).astype(np.float32)
        meta = SimMeta(pattern_id, v_true, 0.0, osc_amp, 0, 0.0, 0, 0.0, 0.0)
        return clean, meta

    else:
        raise ValueError(f"unknown pattern_id={pattern_id}")

    clean = trend.copy()
    if pattern_id in (0, 1, 2, 3):
        if np.random.rand() < 0.5:
            osc_amp = float(np.random.uniform(0.2 * calib.osc_amp_q[0], 0.6 * calib.osc_amp_q[0]))
            clean += osc_amp * np.sin(2 * np.pi * t_year + np.random.uniform(0, 2 * np.pi))

    clean = (clean - clean[0]).astype(np.float32)

    meta = SimMeta(
        pattern_id=int(pattern_id),
        v_true_mm_per_year=float(v_true),
        a_true_mm_per_year2=float(a_true),
        osc_amp_mm=float(osc_amp),
        transient_count_true=int(transient_count),
        transient_mag_max_mm=float(transient_mag_max),
        unwrap_jump_count=0,
        unwrap_jump_mag_max_mm=0.0,
        missing_rate=0.0,
    )
    return clean, meta


def sample_coherence(calib: Calib) -> float:
    coh = calib.coh_samples
    if coh is None or len(coh) == 0:
        return 0.6
    return float(np.random.choice(coh))


def coh_to_noise_params(
    coh: float,
    calib: Calib,
    c_min: float = 0.20,
    c_max: float = 0.90,
    sigma_lo: float = 0.60,
    sigma_hi: float = 2.20,
    drift_lo: float = 0.70,
    drift_hi: float = 2.00,
    p_lo: float = 0.40,
    p_hi: float = 2.50,
    mag_lo: float = 0.80,
    mag_hi: float = 2.00,
    match_real: bool = False,
) -> tuple[float, float, float, float]:
    coh = float(np.clip(coh, 0.0, 1.0))

    if match_real:
        return float(calib.meas_sigma), float(calib.drift_rw), float(np.clip(calib.unwrap_prob, 0.0, 0.95)), 1.0

    denom = max(c_max - c_min, 1e-6)
    w = float(np.clip((coh - c_min) / denom, 0.0, 1.0))

    sigma_scale = sigma_hi - (sigma_hi - sigma_lo) * w
    drift_scale = drift_hi - (drift_hi - drift_lo) * w
    p_scale     = p_hi   - (p_hi   - p_lo)   * w
    mag_scale   = mag_hi - (mag_hi - mag_lo) * w

    meas_sigma = float(calib.meas_sigma * sigma_scale)
    drift_rw   = float(calib.drift_rw   * drift_scale)
    unwrap_prob = float(np.clip(calib.unwrap_prob * p_scale, 0.0, 0.95))

    return meas_sigma, drift_rw, unwrap_prob, float(mag_scale)


def add_insar_like_noise(
    clean: np.ndarray,
    calib: Calib,
    coh: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    T = clean.shape[0]

    if coh is None:
        coh = sample_coherence(calib)

    meas_sigma, drift_rw, unwrap_prob, unwrap_mag_scale = coh_to_noise_params(
        coh, calib, match_real=MATCH_REAL_STATS
    )

    meas = np.random.normal(0.0, meas_sigma, size=T).astype(np.float32)
    drift = _random_walk(T, drift_rw)

    unwrap = np.zeros(T, dtype=np.float32)
    unwrap_jump_count = 0
    unwrap_mag_max = 0.0

    if np.random.rand() < unwrap_prob:
        unwrap_jump_count = int(np.random.randint(1, 3))

        mags = np.random.choice(calib.unwrap_mag_samples, size=unwrap_jump_count, replace=True).astype(np.float32)

        if not MATCH_REAL_STATS:
            mags = mags * float(unwrap_mag_scale)

        mags = mags * np.random.choice([-1, 1], size=unwrap_jump_count).astype(np.float32)

        times = np.random.choice(
            np.arange(max(2, T // 6), max(3, 5 * T // 6)),
            size=unwrap_jump_count,
            replace=False,
        )
        times.sort()
        for mag, jt in zip(mags, times):
            unwrap[jt:] += float(mag)

        unwrap_mag_max = float(np.max(np.abs(mags)))

    missing_rate = 0.0
    mask = _make_mask(T, missing_rate)

    noisy = (clean + meas + drift + unwrap).astype(np.float32)
    noisy[mask < 0.5] = np.nan

    info = {
        "coh_sim": float(coh),
        "meas_sigma_sim": float(meas_sigma),
        "drift_rw_sim": float(drift_rw),
        "unwrap_prob_sim": float(unwrap_prob),
        "unwrap_mag_scale_sim": float(unwrap_mag_scale),
        "unwrap_jump_count": unwrap_jump_count,
        "unwrap_jump_mag_max_mm": unwrap_mag_max,
        "missing_rate": missing_rate,
    }
    return noisy, mask, info


def generate_series_pair(pattern_id: int, t_year: np.ndarray, calib: Calib):
    clean, meta = generate_clean_series(pattern_id, t_year, calib)

    coh = sample_coherence(calib)
    noisy, mask, info = add_insar_like_noise(clean, calib, coh=coh)

    meta.unwrap_jump_count = int(info["unwrap_jump_count"])
    meta.unwrap_jump_mag_max_mm = float(info["unwrap_jump_mag_max_mm"])
    meta.missing_rate = float(info["missing_rate"])
    meta.coh_sim = float(info["coh_sim"])

    return noisy, clean, mask, meta


def simulate_dataset(calib: Calib, n_per_class: int = N_PER_CLASS, random_seed: int = RANDOM_SEED):
    np.random.seed(random_seed)

    noisy_list, clean_list, mask_list, labels_list, meta_list = [], [], [], [], []
    for pid in PATTERN_NAMES.keys():
        for _ in range(n_per_class):
            noisy, clean, mask, meta = generate_series_pair(pid, t_year=calib_t_year, calib=calib)
            noisy_list.append(noisy)
            clean_list.append(clean)
            mask_list.append(mask)
            labels_list.append(pid)
            meta_list.append(asdict(meta))

    noisy_all = np.stack(noisy_list, axis=0).astype(np.float32)
    clean_all = np.stack(clean_list, axis=0).astype(np.float32)
    mask_all = np.stack(mask_list, axis=0).astype(np.float32)
    labels = np.array(labels_list, dtype=np.int64)
    meta_df = pd.DataFrame(meta_list)
    return noisy_all, clean_all, mask_all, labels, meta_df

def visualize_examples(noisy_all: np.ndarray, clean_all: np.ndarray, labels: np.ndarray, n=6):
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 20,
        "axes.titlesize": 20,
        "axes.labelsize": 18,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 15,
    })
    t = np.arange(noisy_all.shape[1])
    for pid, name in PATTERN_NAMES.items():
        idx = np.where(labels == pid)[0]
        pick = np.random.choice(idx, size=min(n, len(idx)), replace=False)
        plt.figure(figsize=(9, 3))
        for i in pick[:min(6, len(pick))]:
            plt.plot(t, clean_all[i], linewidth=2, alpha=0.85)
            plt.plot(t, noisy_all[i], linewidth=1, alpha=0.85, linestyle="--")
        handles = [
            Line2D([0], [0], linewidth=2.2, linestyle='-', label='Clean'),
            Line2D([0], [0], linewidth=1.6, linestyle='--', label='Noisy'),
        ]
        plt.legend(handles=handles, loc="best", frameon=True)
        plt.title(f"{name}")
        plt.xlabel("Time index")
        plt.ylabel("Displacement (mm)")
        plt.grid(True, alpha=0.85)
        plt.tight_layout()
        plt.show()


def check_statistical_consistency(real_csv_path: Path,
                                  sim_noisy: np.ndarray,
                                  sim_t: np.ndarray,
                                  output_dir: Path):
    print("Checking statistical consistency (Sim-to-Real) ...")

    if not real_csv_path.exists():
        print("[WARN] Real CSV not found, skipping consistency check.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(real_csv_path)
    time_cols, t_real, _ = parse_time_cols_any(df)
    Y_real = df[time_cols].to_numpy(dtype=np.float32)

    v_real, sig_real = [], []

    rng = np.random.default_rng(RANDOM_SEED if "RANDOM_SEED" in globals() else 42)
    idx_real = np.arange(Y_real.shape[0])
    if idx_real.size > 5000:
        idx_real = rng.choice(idx_real, 5000, replace=False)

    for i in idx_real:
        y = Y_real[i]
        m = np.isfinite(y)
        if m.sum() < 5:
            continue

        try:
            poly = np.polyfit(t_real[m].astype(np.float64), y[m].astype(np.float64), 1)
            v_real.append(float(poly[0]))
        except Exception:
            pass

        if m.sum() >= 6:
            yy = y[m].astype(np.float64)
            dd = np.diff(yy, n=2)
            if dd.size >= 2:
                s = float(np.std(dd) / np.sqrt(6.0))
                if np.isfinite(s) and 0.0 < s < 50.0:
                    sig_real.append(s)

    v_real = np.asarray(v_real, dtype=np.float64)
    sig_real = np.asarray(sig_real, dtype=np.float64)

    v_sim, sig_sim = [], []

    sim_noisy = np.asarray(sim_noisy, dtype=np.float32)
    sim_t = np.asarray(sim_t, dtype=np.float32)

    idx_sim = np.arange(sim_noisy.shape[0])
    if idx_sim.size > 5000:
        idx_sim = rng.choice(idx_sim, 5000, replace=False)

    for i in idx_sim:
        y = sim_noisy[i]
        m = np.isfinite(y)
        if m.sum() < 5:
            continue

        try:
            poly = np.polyfit(sim_t[m].astype(np.float64), y[m].astype(np.float64), 1)
            v_sim.append(float(poly[0]))
        except Exception:
            pass

        if m.sum() >= 6:
            yy = y[m].astype(np.float64)
            dd = np.diff(yy, n=2)
            if dd.size >= 2:
                s = float(np.std(dd) / np.sqrt(6.0))
                if np.isfinite(s) and 0.0 < s < 50.0:
                    sig_sim.append(s)

    v_sim = np.asarray(v_sim, dtype=np.float64)
    sig_sim = np.asarray(sig_sim, dtype=np.float64)

    if v_real.size == 0 or v_sim.size == 0 or sig_real.size == 0 or sig_sim.size == 0:
        print("[WARN] Not enough samples to compute distributions (empty arrays).")
        return

    qs = [5, 50, 95, 99]

    def _qstats(arr: np.ndarray, q_list: list[int]) -> dict:
        arr = np.asarray(arr, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {f"Q{q:02d}": np.nan for q in q_list}
        vals = np.percentile(arr, q_list)
        return {f"Q{q:02d}": float(v) for q, v in zip(q_list, vals)}

    def _row(metric: str, real_arr: np.ndarray, sim_arr: np.ndarray) -> dict:
        q_real = _qstats(real_arr, qs)
        q_sim  = _qstats(sim_arr, qs)

        row = {"Metric": metric}
        for q in qs:
            k = f"Q{q:02d}"
            row[f"{k}_Real"] = q_real[k]
            row[f"{k}_Sim"]  = q_sim[k]
            row[f"{k}_Δ(Real-Sim)"] = q_real[k] - q_sim[k]
            denom = abs(q_sim[k]) if abs(q_sim[k]) > 1e-9 else np.nan
            row[f"{k}_RelΔ"] = (q_real[k] - q_sim[k]) / denom if np.isfinite(denom) else np.nan
        return row

    df_q = pd.DataFrame([
        _row("|Velocity| (mm/yr)", np.abs(v_real), np.abs(v_sim)),
        _row("Noise σ from 2nd diff (mm)", sig_real, sig_sim),
    ])

    out_csv = output_dir / "TableS1_quantile_alignment.csv"
    df_q.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("\n[Table S1] Quantile alignment (Real vs Synthetic) saved to:", out_csv)
    print(df_q.to_string(index=False))

    v_gap = float(df_q.loc[df_q["Metric"] == "|Velocity| (mm/yr)", "Q99_Δ(Real-Sim)"].values[0])
    s_gap = float(df_q.loc[df_q["Metric"] == "Noise σ from 2nd diff (mm)", "Q99_Δ(Real-Sim)"].values[0])
    if v_gap > 0 or s_gap > 0:
        print("[NOTE] Real-domain upper tail exceeds synthetic at Q99 for at least one metric. "
              "Consider heavier-tail sampling or robust calibration if this persists.")

    plt.rcParams['font.family'] = 'Times New Roman'
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    vR = np.abs(v_real)
    vS = np.abs(v_sim)
    v_range = np.percentile(vR, [1, 99])
    bins_v = np.linspace(v_range[0], v_range[1], 40)

    axes[0].hist(vR, bins=bins_v, density=True, alpha=0.6, label='Real Data')
    axes[0].hist(vS, bins=bins_v, density=True, alpha=0.6, label='Synthetic (Ours)')
    axes[0].set_xlabel('|Deformation Velocity| (mm/yr)')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Kinematic Consistency')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    s_range = np.percentile(sig_real, [0, 98])
    bins_s = np.linspace(0, s_range[1], 40)

    axes[1].hist(sig_real, bins=bins_s, density=True, alpha=0.6, label='Real Data')
    axes[1].hist(sig_sim, bins=bins_s, density=True, alpha=0.6, label='Synthetic (Ours)')
    axes[1].set_xlabel('Estimated Noise σ (mm)')
    axes[1].set_ylabel('Density')
    axes[1].set_title('Noise Level Consistency')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = output_dir / "sim_vs_real_distribution.png"
    plt.savefig(fig_path, dpi=300)
    plt.show()
    print("Consistency check plot saved to:", fig_path)

def plot_unwrap_jump_magnitude_consistency(
    real_csv_path: Path,
    sim_meta: pd.DataFrame,
    output_dir: Path,
    n_real: int = 5000,
    tail_percentile: float = 95.0,
    fig_name: str = "sim_vs_real_unwrap_jump_magnitude.png",
):
    print("Plotting unwrap jump magnitude consistency (Real vs Synthetic)...")

    if (not real_csv_path.exists()) or (sim_meta is None) or (len(sim_meta) == 0):
        print("[WARN] Missing real CSV or sim_meta, skipping jump magnitude plot.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(real_csv_path)
    time_cols, _, _ = parse_time_cols_any(df)
    Y_real = df[time_cols].to_numpy(dtype=np.float32)

    real_indices = np.arange(len(Y_real))
    if len(real_indices) > n_real:
        real_indices = np.random.choice(real_indices, n_real, replace=False)

    max_abs_d1_list = []
    for i in real_indices:
        y = Y_real[i]
        mask = np.isfinite(y)
        if mask.sum() < 3:
            continue
        d1 = np.diff(y[mask], n=1)
        if d1.size == 0:
            continue
        m = float(np.max(np.abs(d1)))
        if np.isfinite(m):
            max_abs_d1_list.append(m)

    max_abs_d1 = np.array(max_abs_d1_list, dtype=np.float64)
    if max_abs_d1.size < 50:
        print("[WARN] Too few real samples for jump extraction, skipping.")
        return

    thr = float(np.percentile(max_abs_d1, tail_percentile))
    real_jump_mag = max_abs_d1[max_abs_d1 >= thr]

    if "unwrap_jump_mag_max_mm" not in sim_meta.columns:
        raise KeyError("sim_meta does not contain column 'unwrap_jump_mag_max_mm'. "
                       "Please ensure meta_df is returned by simulate_dataset().")

    sim_jump_mag = sim_meta["unwrap_jump_mag_max_mm"].to_numpy(dtype=np.float64)
    sim_jump_mag = sim_jump_mag[np.isfinite(sim_jump_mag)]
    sim_jump_mag = sim_jump_mag[sim_jump_mag > 0.0]  # 过滤无跳变

    if sim_jump_mag.size < 50:
        print("[WARN] Too few simulated unwrap jumps (>0) for plotting, skipping.")
        return

    plt.rcParams["font.family"] = "Times New Roman"
    plt.figure(figsize=(6.5, 4.0))

    all_mag = np.concatenate([real_jump_mag, sim_jump_mag], axis=0)
    x_max = float(np.percentile(all_mag, 98))
    x_max = max(x_max, 1e-6)
    bins = np.linspace(0.0, x_max, 40)

    plt.hist(real_jump_mag, bins=bins, density=True, alpha=0.6, color="gray", label="Real jump candidates")
    plt.hist(sim_jump_mag, bins=bins, density=True, alpha=0.6, color="#ff7f0e", label="Simulated unwrap jumps")

    plt.axvline(thr, linestyle="--", linewidth=2.6, label=f"Real tail threshold (P{int(tail_percentile)})")

    plt.xlabel("Jump magnitude (mm)")
    plt.ylabel("Density")
    plt.title("Unwrapping Jump Magnitude Consistency")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    save_path = output_dir / fig_name
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"Unwrap jump magnitude plot saved to: {save_path}")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if AUTO_CALIBRATE and REAL_CSV_PATH.exists():
        calib = calibrate_from_real(REAL_CSV_PATH)
    else:
        calib = Calib(
            seq_len=34,
            years_total=1.0,
            v_uplift_q=(15.0, 50.0),
            v_subs_q=(-80.0, -10.0),
            a_q=(40.0, 120.0),
            osc_amp_q=(7.0, 17.0),
            meas_sigma=2.5,
            drift_rw=0.4,
            unwrap_prob=0.10,
            unwrap_range=(20.0, 35.0),

            transient_range=(15.0, 35.0),
            transient_abs_max=60.0,
            transient_p_up=0.5,

            coh_samples=np.full((1000,), 0.6, dtype=np.float32),
            coh_q=(0.4, 0.6, 0.9),
        )

    print("[Calib]", calib)

    if REAL_CSV_PATH.exists():
        df = pd.read_csv(REAL_CSV_PATH)
        time_cols, t_year, dates = parse_time_cols_any(df)
    else:
        t_year = np.linspace(0.0, calib.years_total, calib.seq_len).astype(np.float32)
        dates = [t0 for t0 in range(calib.seq_len)]  # dummy

    global calib_t_year
    calib_t_year = t_year.astype(np.float32)

    noisy_all, clean_all, mask_all, labels, meta_df = simulate_dataset(calib=calib)

    np.save(OUTPUT_DIR / "sim_noisy.npy", noisy_all)
    np.save(OUTPUT_DIR / "sim_clean.npy", clean_all)
    np.save(OUTPUT_DIR / "sim_mask.npy", mask_all)
    np.save(OUTPUT_DIR / "sim_labels.npy", labels)
    meta_df.to_csv(OUTPUT_DIR / "sim_meta.csv", index=False, encoding="utf-8-sig")

    visualize_examples(noisy_all, clean_all, labels, n=6)

    if REAL_CSV_PATH.exists():
        check_statistical_consistency(
            real_csv_path=REAL_CSV_PATH,
            sim_noisy=noisy_all,
            sim_t=calib_t_year,
            output_dir=OUTPUT_DIR
        )

        plot_unwrap_jump_magnitude_consistency(
            real_csv_path=REAL_CSV_PATH,
            sim_meta=meta_df,
            output_dir=OUTPUT_DIR
        )

    print("Saved to:", OUTPUT_DIR.resolve())

if __name__ == "__main__":
    main()
