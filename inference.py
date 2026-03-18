from __future__ import annotations
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm, Normalize
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from datetime import datetime

MODEL_DIR = Path("./sim_model_hazard")
MODEL_PATH = MODEL_DIR / "best_denoiser.pth"
SCALER_PATH = MODEL_DIR / "sim_scaler.npz"

REAL_CSV_PATH = Path("./open-pit mine201903-202003.csv")

BATCH_SIZE = 512

INPUT_SIZE = 3
OUTPUT_SIZE = 1
HIDDEN_SIZE = 96
NUM_LAYERS = 1

K_NEIGHBORS = 8
TRANSIENT_WINDOW = 3

USE_DATA_DRIVEN_THRESHOLDS = True

LEVEL_THRESHOLDS_FIXED = {
    "I":   {"transient_mag_abs": 3.0,  "v_abs": 14.0},
    "II":  {"transient_mag_abs": 16.0, "v_abs": 45.0},
    "III": {"transient_mag_abs": 20.4, "v_abs": 54.0},
    "IV":  {"transient_mag_abs": np.inf, "v_abs": np.inf},
}

ALPHA_TRANSIENT = 0.50
W_TM, W_TR = 0.70, 0.30
W_V, W_A, W_C, W_G = 0.30, 0.30, 0.20, 0.20

def coher_weight(
    c: np.ndarray,
    c_min: float = 0.20,
    c_max: float = 0.90,
    floor: float = 0.20,
    power: float = 0.50,
) -> np.ndarray:
    c = np.asarray(c, dtype=np.float32)
    c = np.where(np.isfinite(c), c, 0.0)
    c = np.clip(c, 0.0, 1.0)

    denom = max(c_max - c_min, 1e-6)
    w = np.clip((c - c_min) / denom, 0.0, 1.0)

    if abs(power - 1.0) > 1e-9:
        w = np.power(w, power)

    w = floor + (1.0 - floor) * w
    return w.astype(np.float32)



class LSTMDenoiser(nn.Module):
    def __init__(self, input_size=3, hidden_size=96, num_layers=1, output_size=1):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.decoder = nn.LSTM(
            input_size=3,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, x, y=None, teacher_forcing_ratio: float = 0.0):
        B, T, C = x.shape
        assert C >= 3

        base = x[:, :, 0:1] 
        coh  = x[:, :, 2:3]  

        _, (h, c) = self.encoder(x)

        prev_y = torch.zeros(B, 1, 1, device=x.device, dtype=x.dtype)
        h_dec, c_dec = h, c

        res_list = []
        for t in range(T):
            cur_noisy = base[:, t:t+1, :]
            cur_coh   = coh[:,  t:t+1, :]

            if (y is not None) and (teacher_forcing_ratio > 0.0) and (t > 0):
                if torch.rand((), device=x.device) < teacher_forcing_ratio:
                    prev_y = y[:, t-1:t, :]

            dec_in = torch.cat([cur_noisy, cur_coh, prev_y], dim=-1)  # (B,1,3)
            o, (h_dec, c_dec) = self.decoder(dec_in, (h_dec, c_dec))

            res = self.out(o)
            res_list.append(res)

            pred_t = cur_noisy + res
            prev_y = pred_t

        res_seq = torch.cat(res_list, dim=1)
        pred = base + res_seq
        return pred


def parse_time_cols(df: pd.DataFrame):
    cols = list(df.columns)

    dcols = [c for c in cols if re.match(r"^D_\d{8}$", c)]
    if len(dcols) >= 5:
        dcols = sorted(dcols)
        dates = [datetime.strptime(c.split("_")[1], "%Y%m%d") for c in dcols]
        t0 = dates[0]
        t_year = np.array([(d - t0).days / 365.25 for d in dates], dtype=np.float32)
        return dcols, t_year

    hcols = [c for c in cols if c.endswith("_H") and re.match(r"^\d{8}_H$", c)]
    if len(hcols) >= 5:
        hcols = sorted(hcols)
        dates = [datetime.strptime(c.split("_")[0], "%Y%m%d") for c in hcols]
        t0 = dates[0]
        t_year = np.array([(d - t0).days / 365.25 for d in dates], dtype=np.float32)
        return hcols, t_year

    raise ValueError("未找到时序列：需要 D_YYYYMMDD 或 YYYYMMDD_H")

def fill_missing_linear_1d(y: np.ndarray):
    T = y.shape[0]
    mask = np.isfinite(y).astype(np.float32)
    if mask.sum() == T:
        return y.astype(np.float32), mask
    x = np.arange(T)
    if mask.sum() < 2:
        return np.zeros(T, dtype=np.float32), mask
    y_f = y.copy()
    y_f[~np.isfinite(y_f)] = np.interp(x[~np.isfinite(y_f)], x[np.isfinite(y_f)], y_f[np.isfinite(y_f)])
    return y_f.astype(np.float32), mask

def _pick_col(df: pd.DataFrame, candidates: list[str]):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def load_real(csv_path: Path):
    df = pd.read_csv(csv_path)
    time_cols, t_year = parse_time_cols(df)
    series = df[time_cols].values.astype(np.float32)

    id_col = _pick_col(df, ["ID", "FID", "id", "point_id"])
    lat_col = _pick_col(df, ["LAT", "lat", "Latitude", "latitude", "ypos", "Y", "y"])
    lon_col = _pick_col(df, ["LON", "lon", "Longitude", "longitude", "xpos", "X", "x"])
    coh_col = _pick_col(df, ["COHER", "coherence", "coher"])
    vel_col = _pick_col(df, ["VEL", "velocity", "vel"])

    meta_cols = [c for c in [id_col, lat_col, lon_col, coh_col, vel_col] if c is not None]
    meta = df[meta_cols].copy() if len(meta_cols) else pd.DataFrame({"idx": np.arange(len(df))})

    rename = {}
    if id_col: rename[id_col] = "ID"
    if lat_col: rename[lat_col] = "LAT"
    if lon_col: rename[lon_col] = "LON"
    if coh_col: rename[coh_col] = "COHER"
    if vel_col: rename[vel_col] = "VEL"
    meta = meta.rename(columns=rename)

    if "ID" not in meta.columns:
        meta["ID"] = np.arange(len(df))
    if "LAT" not in meta.columns:
        meta["LAT"] = np.nan
    if "LON" not in meta.columns:
        meta["LON"] = np.nan
    if "COHER" not in meta.columns:
        meta["COHER"] = 1.0

    return series, meta, time_cols, t_year

class RealDataset(Dataset):
    def __init__(self, series_mm: np.ndarray, coher: np.ndarray, mean: float, std: float):
        N, T = series_mm.shape
        filled = np.zeros_like(series_mm, dtype=np.float32)
        mask = np.zeros_like(series_mm, dtype=np.float32)

        for i in range(N):
            y_f, m = fill_missing_linear_1d(series_mm[i])
            filled[i] = y_f
            mask[i] = m

        if coher is None:
            coh_vec = np.full((N,), 0.6, dtype=np.float32)
        else:
            coher = np.asarray(coher)
            if coher.ndim == 2:
                coh_vec = np.nanmean(coher, axis=1).astype(np.float32)
            else:
                coh_vec = coher.astype(np.float32)

            if coh_vec.shape[0] != N:
                coh_vec = np.full((N,), float(np.nanmedian(coh_vec)), dtype=np.float32)

        coh_vec = np.clip(coh_vec, 0.0, 1.0)
        coh_vec[~np.isfinite(coh_vec)] = 0.6

        coh_mat = np.repeat(coh_vec[:, None], T, axis=1).astype(np.float32)
        x_val = ((filled - mean) / (std + 1e-8)).astype(np.float32)

        self.x = np.stack([x_val, mask.astype(np.float32), coh_mat], axis=-1).astype(np.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.x[idx])


def fit_velocity_and_accel(y_mm: np.ndarray, t_year: np.ndarray):
    t = t_year.astype(np.float64)
    y = y_mm.astype(np.float64)
    p2, p1, p0 = np.polyfit(t, y, 2)
    a = 2.0 * p2
    v = np.polyfit(t, y, 1)[0]
    return float(v), float(a)

def transient_metrics(y_mm: np.ndarray, t_year: np.ndarray, window: int = 3):
    T = len(y_mm)
    if T < window:
        return 0.0, 0.0

    best_down_mag = 0.0
    best_down_rate = 0.0

    best_up_mag = 0.0
    best_up_rate = 0.0

    for i in range(0, T - window + 1):
        j = i + window - 1
        dy = float(y_mm[j] - y_mm[i])
        dt = float(t_year[j] - t_year[i] + 1e-6)
        rate = dy / dt

        if dy < best_down_mag:
            best_down_mag = dy
            best_down_rate = rate

        if dy > best_up_mag:
            best_up_mag = dy
            best_up_rate = rate

    if abs(best_down_mag) >= abs(best_up_mag):
        return best_down_mag, best_down_rate
    else:
        return best_up_mag, best_up_rate


def approx_gradient_knn(
    lat: np.ndarray,
    lon: np.ndarray,
    value: np.ndarray,
    k: int = 8,
    fill_invalid: float = 0.0,
    smooth: bool = True,
    clip_quantile: float = 0.99,
) -> np.ndarray:
    lat = np.asarray(lat, dtype=np.float32)
    lon = np.asarray(lon, dtype=np.float32)
    value = np.asarray(value, dtype=np.float32)

    N = len(value)
    grads = np.full(N, fill_invalid, dtype=np.float32)

    valid = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(value)
    idx_valid = np.where(valid)[0]
    n_valid = idx_valid.size
    if n_valid < 2:
        return grads

    lat_v = lat[valid]
    lon_v = lon[valid]
    val_v = value[valid]

    lat0 = np.deg2rad(np.mean(lat_v))
    x = lon_v * 111000.0 * np.cos(lat0)
    y = lat_v * 111000.0
    XY = np.column_stack([x, y]).astype(np.float32)

    k_eff = int(min(max(k, 1), n_valid - 1))

    dist = None
    ind = None
    try:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k_eff + 1, algorithm="auto").fit(XY)
        dist, ind = nn.kneighbors(XY, return_distance=True)
    except Exception:
        dist = None
        ind = None

    if dist is None or ind is None:
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(XY)
            dist, ind = tree.query(XY, k=k_eff + 1)
        except Exception as e:
            raise RuntimeError("无法计算 kNN 梯度：需要 sklearn 或 scipy。") from e

    if smooth:
        val_s = np.empty_like(val_v)
        for i in range(n_valid):
            val_s[i] = np.median(val_v[ind[i, :]])
    else:
        val_s = val_v

    grads_v = np.zeros(n_valid, dtype=np.float32)
    for i in range(n_valid):
        js = ind[i, 1:]
        ds = dist[i, 1:]
        ds_km = np.maximum(ds / 1000.0, 1e-6)

        dv = np.abs(val_s[i] - val_s[js])
        grads_v[i] = np.median(dv / ds_km)

    if 0.0 < clip_quantile < 1.0:
        finite_g = grads_v[np.isfinite(grads_v)]
        if finite_g.size > 10:
            g_hi = float(np.quantile(finite_g, clip_quantile))
            grads_v = np.minimum(grads_v, g_hi).astype(np.float32)

    grads[idx_valid] = grads_v
    return grads


def robust_norm(x: np.ndarray, p_low=5, p_high=95):
    lo, hi = np.percentile(x[np.isfinite(x)], [p_low, p_high])
    if hi <= lo + 1e-9:
        return np.zeros_like(x, dtype=np.float32)
    y = (x - lo) / (hi - lo)
    return np.clip(y, 0.0, 1.0).astype(np.float32)

def compute_hazard_scores_bidirectional(
    tmag: np.ndarray,
    trate: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    cum_end: np.ndarray,
    grad_cum: np.ndarray,
    coher: np.ndarray,
    apply_confidence: bool = False,
    confidence_blend: float = 0.30,
) -> dict:
    tm_abs = np.abs(tmag).astype(np.float32)
    tr_abs = np.abs(trate).astype(np.float32)

    v = v.astype(np.float32)
    a = a.astype(np.float32)
    cum_end = cum_end.astype(np.float32)

    v_sub = np.maximum(-v, 0.0)
    v_up  = np.maximum( v, 0.0)
    a_sub = np.maximum(-a, 0.0)
    a_up  = np.maximum( a, 0.0)
    cum_sub = np.maximum(-cum_end, 0.0)
    cum_up  = np.maximum( cum_end, 0.0)

    grad_abs = np.abs(grad_cum).astype(np.float32)

    tm_n = robust_norm(tm_abs)
    tr_n = robust_norm(tr_abs)

    v_n   = np.maximum(robust_norm(v_sub),   robust_norm(v_up))
    a_n   = np.maximum(robust_norm(a_sub),   robust_norm(a_up))
    cum_n = np.maximum(robust_norm(cum_sub), robust_norm(cum_up))
    g_n   = robust_norm(grad_abs)

    H_trans_raw = np.clip(W_TM * tm_n + W_TR * tr_n, 0.0, 1.0).astype(np.float32)
    H_trend_raw = np.clip(W_V * v_n + W_A * a_n + W_C * cum_n + W_G * g_n, 0.0, 1.0).astype(np.float32)
    H_raw = np.clip(ALPHA_TRANSIENT * H_trans_raw + (1.0 - ALPHA_TRANSIENT) * H_trend_raw, 0.0, 1.0).astype(np.float32)

    confidence = coher_weight(coher).astype(np.float32)

    hazard_score = H_raw.copy()

    if apply_confidence:
        blend = float(np.clip(confidence_blend, 0.0, 1.0))
        hazard_score = hazard_score * ((1.0 - blend) + blend * confidence)

    hazard_score_weighted = (H_raw * confidence).astype(np.float32)

    return {
        "hazard_score_0to1": hazard_score.astype(np.float32),

        "hazard_raw_0to1": H_raw.astype(np.float32),
        "confidence_0to1": confidence,

        "hazard_score_weighted_0to1": hazard_score_weighted,


        "hazard_transient_0to1": H_trans_raw.astype(np.float32),
        "hazard_trend_0to1": H_trend_raw.astype(np.float32),

        "H_raw": H_raw, "H_trans_raw": H_trans_raw, "H_trend_raw": H_trend_raw,
    }

SCORE_THRESHOLDS_FIXED = {
    "I":   {"score": 0.20},
    "II":  {"score": 0.40},
    "III": {"score": 0.60},
    "IV":  {"score": np.inf},
}

def build_score_thresholds_from_data(score: np.ndarray):
    s = np.asarray(score, dtype=np.float32)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return SCORE_THRESHOLDS_FIXED

    return {
        "I":   {"score": float(np.percentile(s, 70))},
        "II":  {"score": float(np.percentile(s, 93))},
        "III": {"score": float(np.percentile(s, 99))},
        "IV":  {"score": np.inf},
    }

def make_hazard_cmap_norm(score_thresholds: dict, mode: str = "anchored",
                          colors=("green", "yellow", "orange", "red")):
    t1 = float(score_thresholds["I"]["score"])
    t2 = float(score_thresholds["II"]["score"])
    t3 = float(score_thresholds["III"]["score"])

    t1, t2, t3 = np.clip([t1, t2, t3], 0.0, 1.0).tolist()
    eps = 1e-6
    if t2 <= t1 + eps:
        t2 = min(t1 + 0.05, 1.0 - eps)
    if t3 <= t2 + eps:
        t3 = min(t2 + 0.05, 1.0 - eps)

    if mode == "discrete":
        cmap = ListedColormap(list(colors), name="hazard_levels")
        boundaries = [0.0, t1, t2, t3, 1.0]
        norm = BoundaryNorm(boundaries, cmap.N, clip=True)

        ticks = [(boundaries[i] + boundaries[i + 1]) / 2 for i in range(4)]

        ticklabels = ["I", "II", "III", "IV"]

        return cmap, norm, boundaries, ticks, ticklabels

    elif mode == "anchored":
        positions = [0.0, t1, t2, t3, 1.0]
        cmap = LinearSegmentedColormap.from_list("hazard_anchored", list(zip(positions, colors)))
        norm = Normalize(vmin=0.0, vmax=1.0)
        boundaries = None
        ticks = [0.0, t1, t2, t3, 1.0]
        ticklabels = ["0", f"P70={t1:.3f}", f"P93={t2:.3f}", f"P99={t3:.3f}", "1"]
        return cmap, norm, boundaries, ticks, ticklabels

    else:
        raise ValueError("mode must be 'discrete' or 'anchored'")



def assign_levels_from_score(score: np.ndarray, SCORE_THRESHOLDS):
    s = np.asarray(score, dtype=np.float32)
    levels = np.empty(len(s), dtype=object)

    th1 = float(SCORE_THRESHOLDS["I"]["score"])
    th2 = float(SCORE_THRESHOLDS["II"]["score"])
    th3 = float(SCORE_THRESHOLDS["III"]["score"])

    for i in range(len(s)):
        x = s[i]
        if not np.isfinite(x):
            levels[i] = "I"
        elif x < th1:
            levels[i] = "I"
        elif x < th2:
            levels[i] = "II"
        elif x < th3:
            levels[i] = "III"
        else:
            levels[i] = "IV"
    return levels

def plot_scatter_map(lat, lon, val, title, cbar_label, cmap,
                     norm=None, cbar_ticks=None, cbar_ticklabels=None,
                     cbar_boundaries=None, point_size=14,
                     vmin=None, vmax=None,
                     show_title=True,
                     show_axis_labels=True,
                     geo_tick_labels=True,
                     tick_fontweight="bold",
                     # ===== 新增：字体控制 =====
                     base_font=24,
                     title_font=24,
                     axis_label_font=22,
                     tick_font=20,
                     cbar_tick_font=20,
                     cbar_label_font=20,
                     legend_font=20,
                     font_family="Times New Roman"):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter, FuncFormatter, NullFormatter, MultipleLocator

    with plt.rc_context({
        "font.family": font_family,
        "font.size": base_font,
        "axes.titlesize": title_font,
        "axes.labelsize": axis_label_font,
        "xtick.labelsize": tick_font,
        "ytick.labelsize": tick_font,
        "legend.fontsize": legend_font,
    }):
        fig, ax = plt.subplots(figsize=(9, 7))

        # 绘制散点
        if norm is None:
            sc = ax.scatter(lon, lat, c=val, cmap=cmap, vmin=vmin, vmax=vmax,
                            s=point_size, edgecolors='none')
        else:
            sc = ax.scatter(lon, lat, c=val, cmap=cmap, norm=norm,
                            s=point_size, edgecolors='none')

        if show_title and (title is not None) and (str(title).strip() != ""):
            ax.set_title(title, fontsize=title_font)
        else:
            ax.set_title("")

        if show_axis_labels:
            ax.set_xlabel("Longitude", fontsize=axis_label_font)
            ax.set_ylabel("Latitude", fontsize=axis_label_font)
        else:
            ax.set_xlabel("")
            ax.set_ylabel("")

        if geo_tick_labels:
            def fmt_lon(x, pos): return f"{x:.2f}°E"
            def fmt_lat(y, pos): return f"{y:.2f}°N"
            ax.xaxis.set_major_formatter(FuncFormatter(fmt_lon))
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_lat))
            ax.xaxis.get_offset_text().set_visible(False)
            ax.yaxis.get_offset_text().set_visible(False)
            ax.set_yticks([50.21, 50.23, 50.25])
            ax.set_xticks([125.75, 125.77, 125.79])

            ax.xaxis.set_minor_locator(MultipleLocator(0.01))
            ax.yaxis.set_minor_locator(MultipleLocator(0.01))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.ticklabel_format(style='plain', axis='both', useOffset=False)
            ax.xaxis.get_major_formatter().set_scientific(False)
            ax.yaxis.get_major_formatter().set_scientific(False)
            ax.xaxis.get_offset_text().set_visible(False)
            ax.yaxis.get_offset_text().set_visible(False)

        ax.tick_params(axis='both', labelsize=tick_font)

        cb = fig.colorbar(sc, ax=ax, ticks=cbar_ticks, boundaries=cbar_boundaries)
        cb.set_label(cbar_label, fontsize=cbar_label_font)

        cb.ax.tick_params(labelsize=cbar_tick_font)

        if cbar_ticklabels is not None:
            cb.ax.set_yticklabels(cbar_ticklabels, fontsize=cbar_tick_font)
        else:
            cb_formatter = ScalarFormatter(useOffset=False)
            cb_formatter.set_scientific(False)
            cb.ax.yaxis.set_major_formatter(cb_formatter)
            cb.update_ticks()

        for lab in ax.get_xticklabels():
            lab.set_fontweight(tick_fontweight)
            lab.set_fontsize(tick_font)
        for lab in ax.get_yticklabels():
            lab.set_fontweight(tick_fontweight)
            lab.set_rotation(90)
            lab.set_rotation_mode("anchor")
            lab.set_va("center")
            lab.set_ha("center")
        lab.set_fontsize(tick_font)

        ax.tick_params(axis="y", pad=8)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        plt.show()

def plot_typical_timeseries(
        series_raw: np.ndarray,
        denoised_mm: np.ndarray,
        df_res: pd.DataFrame,
        t_year: np.ndarray,
        output_dir: Path,
        time_cols=None
):
    print("Plotting typical time series examples.")
    plt.rcParams['font.family'] = 'Times New Roman'

    candidates = {}

    mask_p1 = (df_res["hazard_level"] == "I") & (df_res["hazard_score_0to1"] < 0.15)
    valid_p1 = np.where(mask_p1)[0]
    if len(valid_p1) > 0:
        candidates["Stable (Level I)"] = int(np.random.choice(valid_p1))

    mask_p2 = (
            (df_res["hazard_level"] == "III") &
            (np.abs(df_res["v_mm_per_year_denoised"]) > 20) &
            (df_res["hazard_trend_0to1"] > df_res["hazard_transient_0to1"])
    )
    valid_p2 = np.where(mask_p2)[0]
    if len(valid_p2) > 0:
        candidates["Linear Trend (Level III)"] = int(np.random.choice(valid_p2))
    else:
        print("[Warn] No typical Level III found, looking for Level II.")
        mask_p2_alt = (df_res["hazard_level"] == "II") & (np.abs(df_res["v_mm_per_year_denoised"]) > 10)
        valid_p2_alt = np.where(mask_p2_alt)[0]
        if len(valid_p2_alt) > 0:
            candidates["Linear Trend (Level II)"] = int(
                valid_p2_alt[np.argmax(np.abs(df_res.loc[valid_p2_alt, "v_mm_per_year_denoised"]))])

    mask_p3 = (
            (df_res["hazard_level"] == "IV") &
            (np.abs(df_res["transient_mag_mm"]) > 15)
    )
    valid_p3 = np.where(mask_p3)[0]
    if len(valid_p3) > 0:
        best_p3_idx = np.argmax(np.abs(df_res.loc[valid_p3, "transient_mag_mm"]))
        candidates["Transient Anomaly (Level IV)"] = int(valid_p3[best_p3_idx])

    if not candidates:
        print("No suitable candidates found for plotting.")
        return

    fig, axes = plt.subplots(len(candidates), 1, figsize=(10, 3 * len(candidates)), sharex=True)
    if len(candidates) == 1:
        axes = [axes]

    T = series_raw.shape[1]
    use_real_time = (time_cols is not None) and (len(time_cols) == T)

    if use_real_time:
        labels = []
        for c in time_cols:
            c = str(c)
            if c.startswith("D_") and len(c) >= 10:
                ds = c.split("_")[1]          # YYYYMMDD
            elif c.endswith("_H") and len(c) >= 10:
                ds = c.split("_")[0]          # YYYYMMDD
            else:
                m = re.search(r"\d{8}", c)
                ds = m.group(0) if m else c
            labels.append(ds[:6])             # YYYYMM

        x = np.arange(T, dtype=np.int32)

        if T <= 12:
            tick_idx = np.arange(T, dtype=np.int32)
        else:
            K = 7
            tick_idx = np.unique(np.round(np.linspace(0, T - 1, K)).astype(np.int32))

        tick_labels = [labels[i] for i in tick_idx]
        xlabel = "Time (YYYYMM)"
    else:
        x = t_year
        tick_idx = None
        tick_labels = None
        xlabel = "Time (Year)"

    for ax, (label, idx) in zip(axes, candidates.items()):
        raw = series_raw[idx]
        denoised = denoised_mm[idx]

        ax.plot(x, raw, color='orange', linestyle='--', linewidth=1.5, alpha=0.6, label='Noisy Obs')
        ax.plot(x, denoised, color='#1f77b4', linestyle='-', linewidth=2.5, alpha=0.9, label='Denoised (Ours)')

        h_score = df_res.iloc[idx]["hazard_score_0to1"]
        mag = df_res.iloc[idx]["transient_mag_mm"]
        vel = df_res.iloc[idx]["v_mm_per_year_denoised"]

        info_str = f"ID: {df_res.iloc[idx]['ID']} | Score: {h_score:.2f}\n"
        if "Transient" in label:
            info_str += f"Transient Mag: {mag:.1f} mm"
        elif "Linear" in label:
            info_str += f"Velocity: {vel:.1f} mm/yr"

        ax.text(0.02, 0.95, label, transform=ax.transAxes, fontsize=20, fontweight='bold', va='top')
        ax.text(0.02, 0.05, info_str, transform=ax.transAxes, fontsize=20, va='bottom',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

        ax.set_ylabel("Displacement (mm)", fontsize=18)
        ax.tick_params(axis='both', labelsize=18)
        ax.grid(True, alpha=0.3)
        if ax == axes[0]:
            ax.legend(loc='upper right', frameon=True, fontsize=18)
    if use_real_time and tick_idx is not None:
        axes[-1].set_xticks(tick_idx)
        axes[-1].set_xticklabels(tick_labels, rotation=0)
        axes[-1].set_xlim(0, T - 1)

    axes[-1].set_xlabel("")
    plt.tight_layout(h_pad=1.2)
    plt.tight_layout()

    save_path = output_dir / "typical_series_analysis.png"
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"Typical series plot saved to: {save_path}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到模型：{MODEL_PATH}，请先运行 Autodecoder.py 训练。")

    scaler = np.load(SCALER_PATH)
    mean = float(scaler["mean"])
    std = float(scaler["std"])
    print("Scaler mean/std:", mean, std)

    series_raw, meta, time_cols, t_year = load_real(REAL_CSV_PATH)
    print("Real series:", series_raw.shape)

    N0, T0 = series_raw.shape
    noisy_filled = np.zeros((N0, T0), dtype=np.float32)
    noisy_mask = np.zeros((N0, T0), dtype=np.float32)

    for i in range(N0):
        y_f, m = fill_missing_linear_1d(series_raw[i])
        noisy_filled[i] = y_f
        noisy_mask[i] = m

    noisy_cum_mm = (noisy_filled - noisy_filled[:, [0]]).astype(np.float32)
    noisy_cum_end = noisy_cum_mm[:, -1].astype(np.float32)

    ds = RealDataset(series_raw, meta["COHER"].values.astype(np.float32), mean, std)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = LSTMDenoiser(
        input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    denoised_norm = []
    with torch.no_grad():
        for x in dl:
            x = x.to(device)
            pred = model(x)
            denoised_norm.append(pred.cpu().numpy())

    denoised_norm = np.concatenate(denoised_norm, axis=0)
    denoised_mm = denoised_norm.squeeze(-1) * (std + 1e-8) + mean

    denoised_mm = (denoised_mm - denoised_mm[:, [0]]).astype(np.float32)
    den_cum_end = denoised_mm[:, -1].astype(np.float32)

    N, T = denoised_mm.shape
    v = np.zeros(N, dtype=np.float32)
    a = np.zeros(N, dtype=np.float32)
    tmag = np.zeros(N, dtype=np.float32)
    trate = np.zeros(N, dtype=np.float32)

    for i in range(N):
        yi = denoised_mm[i]
        v_i, a_i = fit_velocity_and_accel(yi, t_year)
        tm_i, tr_i = transient_metrics(yi, t_year, window=TRANSIENT_WINDOW)
        v[i] = v_i
        a[i] = a_i
        tmag[i] = tm_i
        trate[i] = tr_i

    lat = meta["LAT"].values.astype(np.float32)
    lon = meta["LON"].values.astype(np.float32)

    cum_end = den_cum_end

    cum_sub = np.maximum(-cum_end, 0.0)
    cum_up  = np.maximum( cum_end, 0.0)

    grad_sub = approx_gradient_knn(
        lat, lon, cum_sub, k=K_NEIGHBORS, fill_invalid=0.0, smooth=True, clip_quantile=0.99
    )
    grad_up = approx_gradient_knn(
        lat, lon, cum_up, k=K_NEIGHBORS, fill_invalid=0.0, smooth=True, clip_quantile=0.99
    )
    grad_cum = np.maximum(grad_sub, grad_up).astype(np.float32)

    coher = meta["COHER"].values.astype(np.float32)

    tm_abs = np.abs(tmag)
    tr_abs = np.abs(trate)

    haz = compute_hazard_scores_bidirectional(
        tmag=tmag,
        trate=trate,
        v=v,
        a=a,
        cum_end=denoised_mm[:, -1],
        grad_cum=grad_cum,
        coher=coher,
    )

    Hc = haz["hazard_score_0to1"]

    if USE_DATA_DRIVEN_THRESHOLDS:
        SCORE_THRESHOLDS = build_score_thresholds_from_data(Hc)
    else:
        SCORE_THRESHOLDS = SCORE_THRESHOLDS_FIXED

    cmap_risk, norm_risk, bounds_risk, ticks_risk, ticklabels_risk = make_hazard_cmap_norm(
        SCORE_THRESHOLDS, mode="discrete"
    )

    level = assign_levels_from_score(Hc, SCORE_THRESHOLDS)

    label_map = {
        "I":  "Level I: Stable",
        "II": "Level II: Slight anomaly",
        "III": "Level III: Moderate hazard",
        "IV": "Level IV: High hazard (transient focus)",
    }
    level_label = np.array([label_map[l] for l in level], dtype=object)

    out = meta.copy()
    out["v_mm_per_year_denoised"] = v
    out["a_mm_per_year2_denoised"] = a
    out["transient_mag_mm"] = tmag
    out["transient_rate_mm_per_year"] = trate
    out["grad_cum_mm_per_km"] = grad_cum

    out["hazard_score_0to1"] = haz["hazard_score_0to1"]
    out["hazard_transient_0to1"] = haz["hazard_transient_0to1"]
    out["hazard_trend_0to1"] = haz["hazard_trend_0to1"]

    out["hazard_level"] = level
    out["hazard_label"] = level_label

    out["cum_end_noisy_mm"] = noisy_cum_end
    out["cum_end_denoised_mm"] = den_cum_end

    tag = REAL_CSV_PATH.stem.replace(" ", "_")
    out_path = MODEL_DIR / f"{tag}_hazard_results.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("Saved:", out_path)

    plot_typical_timeseries(
        series_raw=series_raw,
        denoised_mm=denoised_mm,
        df_res=out,
        t_year=t_year,
        output_dir=MODEL_DIR,
        time_cols=time_cols
    )

    valid_xy = np.isfinite(lat) & np.isfinite(lon)
    if valid_xy.any():
        plot_scatter_map(
            lat[valid_xy], lon[valid_xy], Hc[valid_xy],
            "", "Hazard level", cmap_risk,
            norm=norm_risk,
            cbar_ticks=ticks_risk,
            cbar_ticklabels=ticklabels_risk,
            cbar_boundaries=bounds_risk,
            show_title=False,
            show_axis_labels=False,
            geo_tick_labels=True,
            tick_fontweight="bold",
            base_font=26,
            tick_font=22,
            cbar_tick_font=22,
            cbar_label_font=24
        )

        plot_scatter_map(
            lat[valid_xy], lon[valid_xy], tm_abs[valid_xy],
            "Transient magnitude |Δ|max (mm)",
            "mm",
            "viridis",
            show_title=False,
            show_axis_labels=False,
            geo_tick_labels=True,
            tick_fontweight="bold"
        )

        noisy_vals = noisy_cum_end[valid_xy].astype(np.float32)
        den_vals   = den_cum_end[valid_xy].astype(np.float32)

        disp_vmin = float(np.nanmin(np.concatenate([noisy_vals, den_vals])))
        disp_vmax = float(np.nanmax(np.concatenate([noisy_vals, den_vals])))

        plot_scatter_map(
            lat[valid_xy], lon[valid_xy], noisy_vals,
            "Noisy cumulative displacement (mm)",
            "mm",
            "coolwarm",
            vmin=disp_vmin, vmax=disp_vmax,
            show_title=False,
            show_axis_labels=False,
            geo_tick_labels=True,
            tick_fontweight="bold"
        )

        plot_scatter_map(
            lat[valid_xy], lon[valid_xy], den_vals,
            "Denoised cumulative displacement (mm)",
            "mm",
            "coolwarm",
            vmin=disp_vmin, vmax=disp_vmax,
            show_title=False,
            show_axis_labels=False,
            geo_tick_labels=True,
            tick_fontweight="bold"
        )


if __name__ == "__main__":
    main()
