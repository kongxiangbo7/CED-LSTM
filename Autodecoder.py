from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

RANDOM_SEED = 42

BATCH_SIZE = 256
NUM_EPOCHS = 100
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-5

HIDDEN_SIZE = 96
NUM_LAYERS = 1

INPUT_SIZE = 3
OUTPUT_SIZE = 1

OUTPUT_DIR = Path("./sim_model_hazard")
SIM_DIR = Path("./sim_results_hazard")

def seed_all(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_or_generate_sim_data():
    noisy_path = SIM_DIR / "sim_noisy.npy"
    clean_path = SIM_DIR / "sim_clean.npy"
    mask_path  = SIM_DIR / "sim_mask.npy"
    label_path = SIM_DIR / "sim_labels.npy"
    coh_path   = SIM_DIR / "sim_coh.npy"
    meta_path  = SIM_DIR / "sim_meta.csv"

    def _load_all():
        noisy  = np.load(noisy_path).astype(np.float32)
        clean  = np.load(clean_path).astype(np.float32)
        mask   = np.load(mask_path).astype(np.float32)
        labels = np.load(label_path).astype(np.int64) if label_path.exists() else None

        coh = None
        if coh_path.exists():
            coh = np.load(coh_path).astype(np.float32)
        elif meta_path.exists():
            try:
                dfm = pd.read_csv(meta_path)
                for c in ["coh_sim", "COHER", "coherence", "coher", "coh"]:
                    if c in dfm.columns:
                        coh = dfm[c].to_numpy(dtype=np.float32)
                        break
            except Exception:
                coh = None

        if coh is None:
            coh = np.full((noisy.shape[0],), 0.6, dtype=np.float32)

        coh = np.asarray(coh, dtype=np.float32)
        if coh.ndim == 2:
            coh = np.nanmean(coh, axis=1).astype(np.float32)
        if coh.shape[0] != noisy.shape[0]:
            coh = np.full((noisy.shape[0],), float(np.nanmedian(coh)), dtype=np.float32)

        coh = np.clip(coh, 0.0, 1.0)
        coh[~np.isfinite(coh)] = 0.6

        return noisy, clean, mask, labels, coh

    if noisy_path.exists() and clean_path.exists() and mask_path.exists():
        return _load_all()

    try:
        import Synthetic as sim
        sim.main()
        return _load_all()
    except Exception as e:
        raise RuntimeError(f"Failed to generate sim data: {e}")


def fill_missing_linear(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = arr.copy()
    N, T = out.shape
    x = np.arange(T)
    for i in range(N):
        m = mask[i] > 0.5
        if m.all():
            continue
        if m.sum() < 2:
            out[i, ~m] = 0.0
            continue
        y = out[i]
        m = m & np.isfinite(y)
        if m.sum() < 2:
            out[i, :] = 0.0
            continue
        out[i, ~m] = np.interp(x[~m], x[m], y[m])
    return out

class DenoiseDataset(Dataset):
    def __init__(self, noisy: np.ndarray, clean: np.ndarray, mask: np.ndarray, coh: np.ndarray,
                 mean: float, std: float):
        noisy_filled = fill_missing_linear(noisy, mask)
        self.noisy = ((noisy_filled - mean) / (std + 1e-8)).astype(np.float32)
        self.clean = ((clean - mean) / (std + 1e-8)).astype(np.float32)
        self.mask = mask.astype(np.float32)

        if coh is None:
            coh_vec = np.full((noisy.shape[0],), 0.6, dtype=np.float32)
        else:
            coh = np.asarray(coh)
            if coh.ndim == 2:
                coh_vec = np.nanmean(coh, axis=1).astype(np.float32)
            else:
                coh_vec = coh.astype(np.float32)

            if coh_vec.shape[0] != noisy.shape[0]:
                coh_vec = np.full((noisy.shape[0],), float(np.nanmedian(coh_vec)), dtype=np.float32)

        coh_vec = np.clip(coh_vec, 0.0, 1.0)
        coh_vec[~np.isfinite(coh_vec)] = 0.6
        self.coh = coh_vec.astype(np.float32)

    def __len__(self):
        return self.noisy.shape[0]

    def __getitem__(self, idx):
        x_val = self.noisy[idx]
        x_msk = self.mask[idx]
        T = x_val.shape[0]
        x_coh = np.full((T,), self.coh[idx], dtype=np.float32)

        x = np.stack([x_val, x_msk, x_coh], axis=-1).astype(np.float32)
        y = self.clean[idx][:, None].astype(np.float32)
        m = x_msk[:, None].astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)

class LSTMDenoiser(nn.Module):
    def __init__(self, input_size=3, hidden_size=128, num_layers=1, output_size=1):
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

        base = x[:, :, 0:1]  # (B,T,1)
        coh  = x[:, :, 2:3]  # (B,T,1)

        _, (h, c) = self.encoder(x)

        prev_y = torch.zeros(B, 1, 1, device=x.device, dtype=x.dtype)

        h_dec, c_dec = h, c
        res_list = []

        for t in range(T):
            cur_noisy = base[:, t:t+1, :]   # (B,1,1)
            cur_coh   = coh[:,  t:t+1, :]   # (B,1,1)

            if (y is not None) and (teacher_forcing_ratio > 0.0) and (t > 0):
                use_tf = (torch.rand((), device=x.device) < teacher_forcing_ratio)
                if use_tf:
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

def compute_rmse_per_seq_all(model: nn.Module,
                            dataset: Dataset,
                            device: torch.device,
                            mean: float,
                            std: float,
                            batch_size: int = 256) -> np.ndarray:
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    def infer_no_tf(x_batch: torch.Tensor) -> torch.Tensor:
        try:
            return model(x_batch, y=None, teacher_forcing_ratio=0.0)
        except TypeError:
            return model(x_batch)

    rmses = []
    with torch.no_grad():
        for x, y, m in loader:
            x = x.to(device)
            y = y.to(device)
            m = m.to(device)

            pred = infer_no_tf(x)

            pred_mm = pred * (std + 1e-8) + mean
            y_mm    = y    * (std + 1e-8) + mean

            diff = (pred_mm - y_mm) * m
            mse = (diff ** 2).sum(dim=(1, 2)) / (m.sum(dim=(1, 2)) + 1e-6)
            rmse = torch.sqrt(mse).detach().cpu().numpy()
            rmses.append(rmse)

    return np.concatenate(rmses, axis=0)

def estimate_change_point_threshold_mm_from_dataset(
        dataset: Dataset,
        mean: float,
        std: float,
        quantile: float = 95.0,
        max_seq: int = 8000,
) -> float:
    if not (hasattr(dataset, "clean") and hasattr(dataset, "mask")):
        raise AttributeError("dataset 必须包含 .clean 和 .mask 才能估计 change-point 阈值")

    clean_norm = np.asarray(dataset.clean, dtype=np.float32)
    mask = np.asarray(dataset.mask, dtype=np.float32)

    N, T = clean_norm.shape
    use_n = min(int(max_seq), N)
    idxs = np.random.choice(N, size=use_n, replace=False)

    clean_mm = clean_norm[idxs] * (std + 1e-8) + mean
    m = mask[idxs]

    d = np.abs(clean_mm[:, 1:] - clean_mm[:, :-1])
    valid_pair = (m[:, 1:] > 0.5) & (m[:, :-1] > 0.5)
    d = d[valid_pair]

    d = d[np.isfinite(d)]
    if d.size < 50:
        return 0.0

    thr = float(np.percentile(d, quantile))
    return thr


def change_point_f1_per_sequence(
        gt_cp_idx: np.ndarray,
        pred_cp_idx: np.ndarray,
        tolerance: int = 1,
) -> float:
    gt_cp_idx = np.asarray(gt_cp_idx, dtype=int)
    pred_cp_idx = np.asarray(pred_cp_idx, dtype=int)

    if gt_cp_idx.size == 0 and pred_cp_idx.size == 0:
        return 1.0
    if gt_cp_idx.size == 0 and pred_cp_idx.size > 0:
        return 0.0
    if gt_cp_idx.size > 0 and pred_cp_idx.size == 0:
        return 0.0

    used_pred = np.zeros(pred_cp_idx.shape[0], dtype=bool)
    TP = 0

    for g in gt_cp_idx:
        best_j = -1
        best_dist = 10**9
        for j, p in enumerate(pred_cp_idx):
            if used_pred[j]:
                continue
            dist = abs(int(p) - int(g))
            if dist <= tolerance and dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j >= 0:
            used_pred[best_j] = True
            TP += 1

    FP = int((~used_pred).sum())
    FN = int(gt_cp_idx.size - TP)

    prec = TP / (TP + FP + 1e-12)
    rec  = TP / (TP + FN + 1e-12)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(f1)


def eval_val_metrics_with_changepoint(
        model: nn.Module,
        dataset: Dataset,
        device: torch.device,
        mean: float,
        std: float,
        max_samples: int = 2048,
        batch_size: int = 256,
        cp_quantile: float = 95.0,
        cp_tolerance: int = 1,
        cp_thr_mm: float | None = None,
):
    model.eval()
    n_total = len(dataset)
    n_use = min(int(max_samples), n_total)
    idxs = np.random.choice(n_total, size=n_use, replace=False)

    if cp_thr_mm is None:
        cp_thr_mm = estimate_change_point_threshold_mm_from_dataset(
            dataset=dataset, mean=mean, std=std, quantile=cp_quantile, max_seq=min(8000, len(dataset))
        )

    rmse_list, mae_list, cp_f1_list = [], [], []

    def infer_no_tf(x_batch: torch.Tensor) -> torch.Tensor:
        try:
            return model(x_batch, y=None, teacher_forcing_ratio=0.0)
        except TypeError:
            return model(x_batch)

    with torch.no_grad():
        for s in range(0, n_use, batch_size):
            batch_ids = idxs[s:s + batch_size]

            xs, ys, ms = [], [], []
            for i in batch_ids:
                x, y, m = dataset[i]
                xs.append(x.numpy())
                ys.append(y.numpy())
                ms.append(m.numpy())

            x = torch.from_numpy(np.stack(xs, axis=0)).to(device) 
            y = torch.from_numpy(np.stack(ys, axis=0)).to(device)
            m = torch.from_numpy(np.stack(ms, axis=0)).to(device)  

            pred = infer_no_tf(x)

            pred_mm = (pred * (std + 1e-8) + mean).detach().cpu().numpy().squeeze(-1)  
            y_mm    = (y    * (std + 1e-8) + mean).detach().cpu().numpy().squeeze(-1) 
            m_np    = m.detach().cpu().numpy().squeeze(-1)                             

            diff = (pred_mm - y_mm) * m_np
            den = np.sum(m_np, axis=1) + 1e-6
            mse = np.sum(diff**2, axis=1) / den
            mae = np.sum(np.abs(diff), axis=1) / den
            rmse = np.sqrt(mse)

            rmse_list.append(rmse)
            mae_list.append(mae)

            d_gt = np.abs(y_mm[:, 1:] - y_mm[:, :-1])     # (B,T-1)
            d_pr = np.abs(pred_mm[:, 1:] - pred_mm[:, :-1])
            valid_pair = (m_np[:, 1:] > 0.5) & (m_np[:, :-1] > 0.5)

            gt_cp = (d_gt > cp_thr_mm) & valid_pair
            pr_cp = (d_pr > cp_thr_mm) & valid_pair

            for b in range(gt_cp.shape[0]):
                gt_idx = np.where(gt_cp[b])[0]
                pr_idx = np.where(pr_cp[b])[0]
                f1 = change_point_f1_per_sequence(gt_idx, pr_idx, tolerance=int(cp_tolerance))
                cp_f1_list.append(f1)

    rmse_per_seq = np.concatenate(rmse_list, axis=0)
    mae_per_seq  = np.concatenate(mae_list, axis=0)
    cp_f1_per_seq = np.asarray(cp_f1_list, dtype=np.float32)

    return (float(rmse_per_seq.mean()),
            float(mae_per_seq.mean()),
            float(cp_f1_per_seq.mean()),
            rmse_per_seq,
            cp_f1_per_seq,
            float(cp_thr_mm))

def plot_error_vs_T_autoregressive(
        model: nn.Module,
        dataset: Dataset,
        device: torch.device,
        mean: float,
        std: float,
        out_path: Path | None = None,
        out_csv: Path | None = None,
        max_samples: int = 2048,
        batch_size: int = 256,
        seed: int = 42,
):
    model.eval()

    def infer_no_tf(x_batch: torch.Tensor) -> torch.Tensor:
        try:
            return model(x_batch, y=None, teacher_forcing_ratio=0.0)
        except TypeError:
            return model(x_batch)

    n_total = len(dataset)
    n_use = min(int(max_samples), n_total)
    rng = np.random.RandomState(int(seed))
    idxs = rng.choice(n_total, size=n_use, replace=False)

    pred_all = []
    gt_all = []
    mask_all = []

    with torch.no_grad():
        for s in range(0, n_use, batch_size):
            batch_ids = idxs[s:s + batch_size]

            xs, ys, ms = [], [], []
            for i in batch_ids:
                x, y, m = dataset[int(i)]
                xs.append(x.numpy())
                ys.append(y.numpy())
                ms.append(m.numpy())

            x = torch.from_numpy(np.stack(xs, axis=0)).to(device)  
            y = torch.from_numpy(np.stack(ys, axis=0)).to(device)  
            m = torch.from_numpy(np.stack(ms, axis=0)).to(device)

            pred = infer_no_tf(x)  # (B,T,1)

            pred_mm = (pred * (std + 1e-8) + mean).detach().cpu().numpy().squeeze(-1) 
            y_mm    = (y    * (std + 1e-8) + mean).detach().cpu().numpy().squeeze(-1)  
            m_np    = m.detach().cpu().numpy().squeeze(-1)                            

            pred_all.append(pred_mm.astype(np.float32))
            gt_all.append(y_mm.astype(np.float32))
            mask_all.append(m_np.astype(np.float32))

    pred_mm = np.concatenate(pred_all, axis=0)     # (N,T)
    gt_mm   = np.concatenate(gt_all, axis=0)       # (N,T)
    m_np    = np.concatenate(mask_all, axis=0)     # (N,T)

    N, T = pred_mm.shape
    t_idx = np.arange(T, dtype=int)

    abs_err = np.abs(pred_mm - gt_mm)  # (N,T)

    step_med = np.full((T,), np.nan, dtype=np.float32)
    step_q25 = np.full((T,), np.nan, dtype=np.float32)
    step_q75 = np.full((T,), np.nan, dtype=np.float32)

    for t in range(T):
        v = abs_err[:, t]
        sel = (m_np[:, t] > 0.5) & np.isfinite(v)
        vv = v[sel]
        if vv.size >= 10:
            step_med[t] = float(np.nanmedian(vv))
            step_q25[t] = float(np.nanpercentile(vv, 25))
            step_q75[t] = float(np.nanpercentile(vv, 75))

    diff = (pred_mm - gt_mm) * m_np
    se = (diff ** 2).astype(np.float32)          
    cnt = (m_np > 0.5).astype(np.float32)        

    cum_se = np.cumsum(se, axis=1)               
    cum_cnt = np.cumsum(cnt, axis=1)             

    prefix_rmse = np.sqrt(cum_se / (cum_cnt + 1e-6)).astype(np.float32) 
    prefix_rmse[cum_cnt < 1.0] = np.nan

    pre_med = np.full((T,), np.nan, dtype=np.float32)
    pre_q25 = np.full((T,), np.nan, dtype=np.float32)
    pre_q75 = np.full((T,), np.nan, dtype=np.float32)

    for t in range(T):
        v = prefix_rmse[:, t]
        sel = np.isfinite(v)
        vv = v[sel]
        if vv.size >= 10:
            pre_med[t] = float(np.nanmedian(vv))
            pre_q25[t] = float(np.nanpercentile(vv, 25))
            pre_q75[t] = float(np.nanpercentile(vv, 75))

    if out_csv is not None:
        df = pd.DataFrame({
            "t": t_idx,
            "step_abs_err_med": step_med,
            "step_abs_err_q25": step_q25,
            "step_abs_err_q75": step_q75,
            "prefix_rmse_med": pre_med,
            "prefix_rmse_q25": pre_q25,
            "prefix_rmse_q75": pre_q75,
        })
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    plt.figure(figsize=(7.5, 4.2))

    plt.plot(t_idx, step_med, label="Step-wise |ŷ(t)−y(t)| (median)")
    plt.fill_between(t_idx, step_q25, step_q75, alpha=0.25)

    plt.plot(t_idx, pre_med, label="Prefix RMSE(1..t) (median)")
    plt.fill_between(t_idx, pre_q25, pre_q75, alpha=0.25)

    plt.xlabel("Time index t")
    plt.ylabel("Error (mm)")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300)

    plt.show()

def plot_denoise_performance_vs_coherence(
        model: nn.Module,
        dataset: Dataset,
        device: torch.device,
        mean: float,
        std: float,
        out_path=None,
        coh_bins: int = 20,
        y_bins: int = 60,
        metric: str = "rmse_reduction",

        example_mode: str = "good_rmse",
        example_quantiles=(0.10, 0.50, 0.90),
        example_max: int = 3,

        add_extreme_low_coh_example: bool = True,
        extreme_coh_thr: float = 0.10,

        force_creep_example: bool = True,
        creep_label: int = 3,
        creep_coh_range: tuple = (0.15, 0.80),
        creep_pos: int = 2,

        label_arr=None,
        prefer_label: int = 4,
        low_coh_quantile: float = 0.35,
        good_rmse_quantile: float = 0.30,
        good_rmse_max=None,
        verbose: bool = True,

        batch_size: int = 256,
        title=None,
        top_box_aspect: float = 0.50,
):

    if hasattr(dataset, "coh"):
        coh = np.asarray(dataset.coh, dtype=np.float32).copy()
    else:
        coh = []
        for i in range(len(dataset)):
            x, _, _ = dataset[i]
            coh.append(float(x[:, 2].mean().item()))
        coh = np.asarray(coh, dtype=np.float32)

    coh = np.clip(coh, 0.0, 1.0)
    coh[~np.isfinite(coh)] = 0.0

    if not (hasattr(dataset, "noisy") and hasattr(dataset, "clean") and hasattr(dataset, "mask")):
        raise AttributeError("dataset 需要包含 .noisy/.clean/.mask")

    noisy_norm = np.asarray(dataset.noisy, dtype=np.float32)   
    clean_norm = np.asarray(dataset.clean, dtype=np.float32)   
    m = np.asarray(dataset.mask, dtype=np.float32)             

    diff_noisy_mm = (noisy_norm - clean_norm) * (std + 1e-8)
    den = m.sum(axis=1) + 1e-6
    rmse_noisy = np.sqrt(((diff_noisy_mm ** 2) * m).sum(axis=1) / den)  # (N,)

    rmse_denoised = compute_rmse_per_seq_all(
        model=model,
        dataset=dataset,
        device=device,
        mean=mean,
        std=std,
        batch_size=batch_size
    )

    metric = (metric or "rmse_reduction").lower()
    if metric == "rmse_reduction":
        y = 1.0 - (rmse_denoised / (rmse_noisy + 1e-6))
        y_label = "RMSE reduction rate"
        y_min = max(-0.5, float(np.nanpercentile(y, 1)) - 0.05)
        y_max = min( 1.0, float(np.nanpercentile(y, 99)) + 0.05)
    elif metric == "rmse":
        y = rmse_denoised
        y_label = "RMSE of denoised result (mm)"
        y_min = float(np.nanpercentile(y, 1))
        y_max = float(np.nanpercentile(y, 99))
        pad = 0.10 * (y_max - y_min + 1e-6)
        y_min = max(0.0, y_min - pad)
        y_max = y_max + pad
    else:
        raise ValueError('metric 只能是 "rmse_reduction" 或 "rmse"')

    edges = np.linspace(0.0, 1.0, coh_bins + 1, dtype=np.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])

    med = np.full((coh_bins,), np.nan, dtype=np.float32)
    q25 = np.full((coh_bins,), np.nan, dtype=np.float32)
    q75 = np.full((coh_bins,), np.nan, dtype=np.float32)

    for i in range(coh_bins):
        sel = (coh >= edges[i]) & (coh < edges[i + 1])
        if sel.sum() >= 10:
            yy = y[sel]
            med[i] = float(np.nanmedian(yy))
            q25[i] = float(np.nanpercentile(yy, 25))
            q75[i] = float(np.nanpercentile(yy, 75))

    N = len(coh)
    all_idx = np.arange(N, dtype=int)

    def _best_in(cands, exclude_set):
        cands = np.asarray(cands, dtype=int)
        if cands.size == 0:
            return None
        order = np.argsort(rmse_denoised[cands])  # rmse 小的优先
        for j in order:
            idx = int(cands[j])
            if idx not in exclude_set:
                return idx
        return None

    def _pick_label_anchor(xn: np.ndarray, yn: np.ndarray):
        regions = {
            "tl": (0.00, 0.45, 0.70, 1.00),
            "tr": (0.55, 1.00, 0.70, 1.00),
            "bl": (0.00, 0.45, 0.00, 0.30),
            "br": (0.55, 1.00, 0.00, 0.30),
        }
        counts = {}
        for key, (x0, x1, y0, y1) in regions.items():
            hit = (xn >= x0) & (xn <= x1) & (yn >= y0) & (yn <= y1)
            counts[key] = int(np.sum(hit))

        order = ["tl", "tr", "bl", "br"]
        best = min(order, key=lambda k: (counts[k], order.index(k)))

        if best == "tl":
            return 0.02, 0.96, "left", "top"
        if best == "tr":
            return 0.98, 0.96, "right", "top"
        if best == "bl":
            return 0.02, 0.04, "left", "bottom"
        return 0.98, 0.04, "right", "bottom"

    example_mode = (example_mode or "quantile").lower()
    ex_idxs = []

    if example_mode == "good_rmse":
        used = set()

        if add_extreme_low_coh_example:
            extreme_cands = all_idx[coh < float(extreme_coh_thr)]
            idx0 = None
            if extreme_cands.size > 0:
                if label_arr is not None:
                    lab = np.asarray(label_arr).astype(np.int64)
                    cand = extreme_cands[lab[extreme_cands] == int(prefer_label)]
                    idx0 = _best_in(cand, used)
                if idx0 is None:
                    idx0 = _best_in(extreme_cands, used)
            else:
                idx0 = int(np.nanargmin(coh))

            if idx0 is not None and int(idx0) not in used:
                ex_idxs.append(int(idx0))
                used.add(int(idx0))

        low_thr = float(np.nanquantile(coh, low_coh_quantile))
        low_cands = all_idx[coh <= low_thr]

        if good_rmse_max is not None:
            good_cands = all_idx[rmse_denoised <= float(good_rmse_max)]
        else:
            rmse_thr = float(np.nanquantile(rmse_denoised, good_rmse_quantile))
            good_cands = all_idx[rmse_denoised <= rmse_thr]

        low_good = np.intersect1d(low_cands, good_cands, assume_unique=False)

        idx1 = None
        if label_arr is not None:
            lab = np.asarray(label_arr).astype(np.int64)
            cand = low_good[lab[low_good] == int(prefer_label)]
            idx1 = _best_in(cand, used)
            if idx1 is None:
                cand = low_cands[lab[low_cands] == int(prefer_label)]
                idx1 = _best_in(cand, used)

        if idx1 is None:
            idx1 = _best_in(low_good, used)
        if idx1 is None:
            idx1 = int(np.nanargmin(rmse_denoised))

        if int(idx1) not in used:
            ex_idxs.append(int(idx1)); used.add(int(idx1))

        idx2 = _best_in(low_good, used)
        if idx2 is None:
            idx2 = _best_in(low_cands, used)
        if idx2 is None:
            idx2 = _best_in(good_cands, used)
        if idx2 is None:
            idx2 = _best_in(all_idx, used)
        if idx2 is not None and int(idx2) not in used:
            ex_idxs.append(int(idx2)); used.add(int(idx2))

        idx3 = _best_in(good_cands, used)
        if idx3 is None:
            idx3 = _best_in(all_idx, used)
        if idx3 is not None and int(idx3) not in used:
            ex_idxs.append(int(idx3)); used.add(int(idx3))

        ex_idxs = ex_idxs[:max(1, int(example_max))]
        while len(ex_idxs) < int(example_max) and len(ex_idxs) < N:
            nxt = _best_in(all_idx, set(ex_idxs))
            if nxt is None:
                break
            ex_idxs.append(int(nxt))

    else:
        ex_q = list(example_quantiles)[:example_max]
        for qq in ex_q:
            target = float(np.nanquantile(coh, qq))
            idx = int(np.nanargmin(np.abs(coh - target)))
            if idx not in ex_idxs:
                ex_idxs.append(idx)

        if add_extreme_low_coh_example:
            extreme_cands = all_idx[coh < float(extreme_coh_thr)]
            if extreme_cands.size > 0:
                idx0 = int(extreme_cands[np.argmin(rmse_denoised[extreme_cands])])
            else:
                idx0 = int(np.nanargmin(coh))
            if idx0 not in ex_idxs:
                ex_idxs = [idx0] + ex_idxs

        ex_idxs = ex_idxs[:max(1, int(example_max))]

    if force_creep_example and (label_arr is not None) and (len(ex_idxs) >= 1):
        lab = np.asarray(label_arr).astype(np.int64)
        cmin, cmax = float(creep_coh_range[0]), float(creep_coh_range[1])

        creep_cands = all_idx[(lab == int(creep_label)) &
                              (coh >= cmin) & (coh <= cmax)]

        idx_creep = _best_in(creep_cands, set(ex_idxs))

        if idx_creep is None:
            for ii in ex_idxs:
                if (lab[int(ii)] == int(creep_label)) and (cmin <= float(coh[int(ii)]) <= cmax):
                    idx_creep = int(ii)
                    break

        if idx_creep is not None:
            while len(ex_idxs) <= int(creep_pos) and len(ex_idxs) < N:
                nxt = _best_in(all_idx, set(ex_idxs))
                if nxt is None:
                    break
                ex_idxs.append(int(nxt))

            if len(ex_idxs) > int(creep_pos):
                if int(idx_creep) in ex_idxs and ex_idxs.index(int(idx_creep)) != int(creep_pos):
                    j = ex_idxs.index(int(idx_creep))
                    ex_idxs[j], ex_idxs[int(creep_pos)] = ex_idxs[int(creep_pos)], ex_idxs[j]
                else:
                    ex_idxs[int(creep_pos)] = int(idx_creep)

            seen = set()
            dedup = []
            for ii in ex_idxs:
                if int(ii) not in seen:
                    dedup.append(int(ii))
                    seen.add(int(ii))
            ex_idxs = dedup[:max(1, int(example_max))]

    if verbose:
        msg = []
        for ii in ex_idxs:
            if label_arr is not None:
                msg.append(f"idx={ii} coh={coh[ii]:.2f} label={int(label_arr[ii])} rmse={rmse_denoised[ii]:.3f}")
            else:
                msg.append(f"idx={ii} coh={coh[ii]:.2f} rmse={rmse_denoised[ii]:.3f}")
        print("[Example selection]\n  " + "\n  ".join(msg))

    def infer_no_tf(x_batch: torch.Tensor) -> torch.Tensor:
        try:
            return model(x_batch, y=None, teacher_forcing_ratio=0.0)
        except TypeError:
            return model(x_batch)

    from pathlib import Path
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 14,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
    })

    fig = plt.figure(figsize=(9.2, 8.2), constrained_layout=False)

    outer = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.0, 0.035],
        height_ratios=[1.20, 1.05],
        wspace=0.06,
        hspace=0.55
    )

    ax0 = fig.add_subplot(outer[0, 0])
    cax = fig.add_subplot(outer[0, 1])

    h = ax0.hist2d(
        coh, y,
        bins=[coh_bins, y_bins],
        range=[[0.0, 1.0], [y_min, y_max]],
        cmap="Blues"
    )
    cbar = fig.colorbar(h[3], cax=cax)
    cbar.set_label("Counts")

    ax0.plot(centers, med, color="black", linewidth=2.0)
    ax0.plot(centers, q25, color="gray", linewidth=1.2)
    ax0.plot(centers, q75, color="gray", linewidth=1.2)

    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(y_min, y_max)
    ax0.set_xlabel("Coherence")
    ax0.set_ylabel(y_label)
    ax0.grid(True, alpha=0.25)

    try:
        ax0.set_box_aspect(float(top_box_aspect))
    except Exception:
        pass

    ax_dummy = fig.add_subplot(outer[1, 1])
    ax_dummy.axis("off")

    sub = outer[1, 0].subgridspec(len(ex_idxs), 1, hspace=0.50)

    legend_handles, legend_labels = None, None
    example_axes = []

    for k, idx in enumerate(ex_idxs):
        ax = fig.add_subplot(sub[k, 0])
        example_axes.append(ax)

        x, y_true, m_true = dataset[idx]
        x_in = x.unsqueeze(0).to(device)

        with torch.no_grad():
            pred_norm = infer_no_tf(x_in).detach().cpu().numpy().squeeze(0).squeeze(-1)

        noisy_mm = x.numpy()[:, 0] * (std + 1e-8) + mean
        clean_mm = y_true.numpy().squeeze(-1) * (std + 1e-8) + mean
        pred_mm  = pred_norm * (std + 1e-8) + mean
        mask_1d = m_true.numpy().squeeze(-1)

        rmse_p = float(np.sqrt((((pred_mm - clean_mm) ** 2) * mask_1d).sum() / (mask_1d.sum() + 1e-6)))

        t = np.arange(len(clean_mm))
        l1, = ax.plot(t, clean_mm, linewidth=2.0, label="Clean (truth)")
        l2, = ax.plot(t, noisy_mm, linewidth=1.2, linestyle="--", alpha=0.7, label="Noisy (obs)")
        l3, = ax.plot(t, pred_mm,  linewidth=1.6, label="Pred (denoised)")

        ax.grid(True, alpha=0.25)
        ax.set_ylabel("mm")

        if k == len(ex_idxs) - 1:
            ax.set_xlabel("Time index")
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])

        valid = (mask_1d > 0.5) & np.isfinite(clean_mm) & np.isfinite(pred_mm) & np.isfinite(noisy_mm)
        if np.any(valid):
            y_all = np.concatenate([clean_mm[valid], pred_mm[valid], noisy_mm[valid]])

            y_lo = float(np.percentile(y_all, 1))
            y_hi = float(np.percentile(y_all, 99))
            r = max(y_hi - y_lo, 1e-6)

            ax.set_ylim(y_lo - 0.10 * r, y_hi + 0.35 * r)

        T = len(clean_mm)
        t = np.arange(T)

        xn = t[mask_1d > 0.5] / max(T - 1, 1)
        ymin, ymax = ax.get_ylim()
        yn_clean = (clean_mm[mask_1d > 0.5] - ymin) / (ymax - ymin + 1e-12)
        yn_pred = (pred_mm[mask_1d > 0.5] - ymin) / (ymax - ymin + 1e-12)

        noisy_valid = noisy_mm[mask_1d > 0.5]
        if noisy_valid.size > 0:
            step = max(1, noisy_valid.size // 200)
            yn_noisy = (noisy_valid[::step] - ymin) / (ymax - ymin + 1e-12)
            xn_noisy = xn[::step]
        else:
            yn_noisy = np.array([], dtype=np.float32)
            xn_noisy = np.array([], dtype=np.float32)

        xn_all = np.concatenate([xn, xn, xn_noisy])
        yn_all = np.concatenate([yn_clean, yn_pred, yn_noisy])
        xn_all = np.clip(xn_all, 0.0, 1.0)
        yn_all = np.clip(yn_all, 0.0, 1.0)

        x_txt, y_txt, ha_txt, va_txt = _pick_label_anchor(xn_all, yn_all)

        tag = f"coh={float(coh[idx]):.2f} | RMSE={rmse_p:.1f} mm"
        ax.text(
            x_txt, y_txt, tag,
            transform=ax.transAxes,
            ha=ha_txt, va=va_txt,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85)
        )

        if legend_handles is None:
            legend_handles = [l1, l2, l3]
            legend_labels = ["Clean (truth)", "Noisy (obs)", "Pred (denoised)"]

    if legend_handles is not None and len(example_axes) > 0:
        p_top = ax0.get_position()
        p_first = example_axes[0].get_position()
        x_center = 0.5 * (p_first.x0 + p_first.x1)

        gap = p_first.y1 - p_top.y0

        y_legend = p_first.y1 - 0.30 * gap

        fig.legend(
            legend_handles, legend_labels,
            loc="center",
            bbox_to_anchor=(x_center, y_legend),
            bbox_transform=fig.transFigure,
            ncol=3,
            framealpha=0.95
        )

    fig.subplots_adjust(left=0.08, right=0.92, top=0.97, bottom=0.07)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300, bbox_inches="tight")

    plt.show()


def pick_best_idx_per_label(labels: np.ndarray, rmse_per_seq: np.ndarray) -> list[int]:
    labels = np.asarray(labels).astype(np.int64)
    uniq = sorted(np.unique(labels).tolist())

    idxs = []
    for lab in uniq:
        cand = np.where(labels == lab)[0]
        if cand.size == 0:
            continue
        best = cand[np.argmin(rmse_per_seq[cand])]
        idxs.append(int(best))
    return idxs

def visualize_examples(model: nn.Module,
                       dataset: Dataset,
                       device: torch.device,
                       mean: float,
                       std: float,
                       n: int = 8,
                       out_path=None,
                       idxs=None,
                       label_arr=None,
                       title=None,
                       rmse_arr=None):

    model.eval()
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 20,
        "axes.titlesize": 20,
        "axes.labelsize": 18,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 15,
        "figure.titlesize": 20,
    })

    def infer_no_tf(x_batch: torch.Tensor) -> torch.Tensor:
        try:
            return model(x_batch, y=None, teacher_forcing_ratio=0.0)
        except TypeError:
            return model(x_batch)

    if idxs is None:
        idxs = np.random.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    else:
        idxs = np.array(list(idxs), dtype=int)
        if len(idxs) > n:
            idxs = idxs[:n]

    plt.figure(figsize=(10, 2.4 * len(idxs)))
    if title is not None:
        plt.suptitle(str(title), y=0.995)

    for k, idx in enumerate(idxs, 1):
        x, y, m = dataset[idx]
        x_in = x.unsqueeze(0).to(device)

        with torch.no_grad():
            pred = infer_no_tf(x_in).cpu().numpy().squeeze(0).squeeze(-1)

        noisy = x.numpy()[:, 0] * (std + 1e-8) + mean
        clean = y.numpy().squeeze(-1) * (std + 1e-8) + mean
        pred_mm = pred * (std + 1e-8) + mean

        T = len(pred_mm)
        t = np.arange(T)

        plt.subplot(len(idxs), 1, k)
        txt = []
        if label_arr is not None:
            txt.append(f"label={int(label_arr[idx])}")
        if rmse_arr is not None:
            txt.append(f"RMSE={float(rmse_arr[idx]):.1f} mm")
        if len(txt) > 0:
            plt.gca().text(0.01, 0.60, " | ".join(txt),
                           transform=plt.gca().transAxes, fontsize=16)

        plt.plot(t, clean, linewidth=2.2, alpha=0.9, label="Clean (truth)")
        plt.plot(t, noisy, linewidth=1.4, alpha=0.6, linestyle="--", label="Noisy (obs)")
        plt.plot(t, pred_mm, linewidth=1.8, alpha=0.9, label="Pred (denoised)")

        plt.xlim(0, T - 1)
        plt.xticks(range(0, T, 2))
        plt.ylabel("mm")
        plt.grid(True, alpha=0.25)
        if k == 1:
            plt.legend(ncol=3)

    plt.xlabel("Time index")
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=200)
    plt.show()



def train():
    seed_all(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    noisy, clean, mask, labels, coh = load_or_generate_sim_data()
    print("Loaded sim:", noisy.shape, clean.shape, mask.shape, "coh:", np.asarray(coh).shape)

    coh = np.asarray(coh, dtype=np.float32)
    if coh.ndim == 2:
        coh = np.nanmean(coh, axis=1).astype(np.float32)
    if coh.shape[0] != noisy.shape[0]:
        raise ValueError(f"coh length {coh.shape[0]} != N {noisy.shape[0]}")
    coh = np.clip(coh, 0.0, 1.0)
    coh[~np.isfinite(coh)] = 0.6
    print(
        "Coherence q05/q50/q95:",
        float(np.percentile(coh, 5)),
        float(np.percentile(coh, 50)),
        float(np.percentile(coh, 95)),
    )

    if labels is not None:
        uniq, cnt = np.unique(labels, return_counts=True)
        dist = {int(u): int(c) for u, c in zip(uniq, cnt)}
        print("Label distribution:", dist)  

    valid = np.isfinite(noisy) & (mask > 0.5)
    mean = float(np.nanmean(noisy[valid]))
    std = float(np.nanstd(noisy[valid])) + 1e-8
    np.savez(OUTPUT_DIR / "sim_scaler.npz", mean=mean, std=std)
    print("Scaler mean/std:", mean, std)

    import re
    from datetime import datetime
    REAL_CSV_PATH = Path("./open-pit mine201903-202003.csv")

    T = noisy.shape[1]

    def _get_t_year_from_real_or_uniform(T_local: int) -> np.ndarray:
        if REAL_CSV_PATH.exists():
            df_real = pd.read_csv(REAL_CSV_PATH)
            cols = list(df_real.columns)

            dcols = [c for c in cols if re.match(r"^D_\d{8}$", c)]
            if len(dcols) >= 5:
                dcols = sorted(dcols)
                dates = [datetime.strptime(c.split("_")[1], "%Y%m%d") for c in dcols]
                t0 = dates[0]
                t_year = np.array([(d - t0).days / 365.25 for d in dates], dtype=np.float32)
                if len(t_year) == T_local:
                    return t_year

            hcols = [c for c in cols if c.endswith("_H") and re.match(r"^\d{8}_H$", c)]
            if len(hcols) >= 5:
                hcols = sorted(hcols)
                dates = [datetime.strptime(c.split("_")[0], "%Y%m%d") for c in hcols]
                t0 = dates[0]
                t_year = np.array([(d - t0).days / 365.25 for d in dates], dtype=np.float32)
                if len(t_year) == T_local:
                    return t_year

            print(f"[WARN] open-pit mine.csv 的时序列长度与仿真 T={T_local} 不一致，改用等间隔 dt。")

        return np.linspace(0.0, 1.0, T_local).astype(np.float32)

    t_year = _get_t_year_from_real_or_uniform(T)
    dt_np = np.diff(t_year).astype(np.float32)
    dt_np = np.maximum(dt_np, 1e-6)  # 防止 0
    print("dt(year) min/median/max:", float(dt_np.min()), float(np.median(dt_np)), float(dt_np.max()))

    N = noisy.shape[0]
    idx = np.arange(N)
    np.random.shuffle(idx)
    split = int(0.85 * N)
    tr, va = idx[:split], idx[split:]

    labels_tr = labels[tr] if labels is not None else None
    labels_va = labels[va] if labels is not None else None

    train_ds = DenoiseDataset(noisy[tr], clean[tr], mask[tr], coh[tr], mean, std)
    val_ds   = DenoiseDataset(noisy[va], clean[va], mask[va], coh[va], mean, std)

    coh_val = np.asarray(val_ds.coh, dtype=np.float32)
    valid_val = np.isfinite(coh_val)
    y_cnt = int(np.sum(coh_val[valid_val] < 0.10))
    y_tot = int(np.sum(valid_val))
    y_ratio = (y_cnt / max(y_tot, 1)) * 100.0
    print(f"[Quant-Y] Val coh<0.1 ratio: {y_ratio:.2f}% ({y_cnt}/{y_tot})")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print("Device:", device)


    if labels_tr is not None:
        labels_tr = labels_tr.astype(np.int64)
        max_lab = int(labels_tr.max())
        counts = np.bincount(labels_tr, minlength=max_lab + 1).astype(np.float64)

        counts[counts == 0] = 1.0
        class_w = 1.0 / counts
        sample_w = class_w[labels_tr]

        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_w, dtype=torch.double),
            num_samples=len(sample_w),
            replacement=True
        )

        tr_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            shuffle=False,
            num_workers=0,
            pin_memory=use_cuda
        )
    else:
        tr_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=use_cuda
        )

    va_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=use_cuda)

    dt_torch = torch.from_numpy(dt_np).to(device)

    model = LSTMDenoiser(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=OUTPUT_SIZE
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    LAM_VEL = 0.1
    LAM_SMOOTH = 0.0001
    MAIN_BETA = 16.0

    GATE_Q = 0.55
    GATE_K = 50.0

    def loss_fn_schemeA(pred, target, obs_mask, dt_vec, coh_seq):
        eps = 1e-6

        dp = pred[:, 1:, :] - pred[:, :-1, :]  # (B,T-1,1)
        dtar = target[:, 1:, :] - target[:, :-1, :]  # (B,T-1,1)
        dm = obs_mask[:, 1:, :] * obs_mask[:, :-1, :]

        abs_d = dtar.abs()

        with torch.no_grad():
            if (dm > 0).any():
                tau = torch.quantile(abs_d[dm > 0], GATE_Q)
            else:
                tau = abs_d.mean()

        gate = torch.sigmoid(GATE_K * (tau - abs_d))  # (B,T-1,1)
        cp = 1.0 - gate

        main_elem = F.smooth_l1_loss(pred, target, reduction="none")  # (B,T,1)

        w_main = torch.ones_like(main_elem)
        w_main[:, 1:, :] += MAIN_BETA * cp
        w_main[:, :-1, :] += MAIN_BETA * cp

        num_main = (main_elem * obs_mask * w_main).sum()
        den_main = (obs_mask * w_main).sum() + eps
        l_main = num_main / den_main

        dt_ = dt_vec.view(1, -1, 1)  # (1,T-1,1)
        v_pred = dp / (dt_ + eps)
        v_tar = dtar / (dt_ + eps)

        coh_seq = coh_seq.clamp(0.0, 1.0)
        w = (1.0 + (1.0 - coh_seq)).view(-1, 1, 1)  # [1,2]

        vel_elem = F.smooth_l1_loss(v_pred, v_tar, reduction="none")
        num_vel = (vel_elem * dm * gate * w).sum()
        den_vel = (dm * gate * w).sum() + eps
        l_vel = num_vel / den_vel

        d2p = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]  # (B,T-2,1)
        d2m = obs_mask[:, 2:, :] * obs_mask[:, 1:-1, :] * obs_mask[:, :-2, :]
        gate2 = torch.minimum(gate[:, 1:, :], gate[:, :-1, :])  # (B,T-2,1)

        num2 = (d2p.abs() * d2m * gate2 * w).sum()
        den2 = (d2m * gate2 * w).sum() + eps
        l_smooth = num2 / den2

        return l_main + LAM_VEL * l_vel + LAM_SMOOTH * l_smooth

    best = float("inf")
    tr_hist, va_hist = [], []

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        tr_sum = 0.0

        for x, y, m in tr_loader:
            x, y, m = x.to(device), y.to(device), m.to(device)

            coh_seq = x[:, :, 2].mean(dim=1)

            opt.zero_grad(set_to_none=True)
            pred = model(x)

            loss = loss_fn_schemeA(pred, y, m, dt_torch, coh_seq)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_sum += loss.item() * x.size(0)

        tr_loss = tr_sum / len(tr_loader.dataset)

        model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for x, y, m in va_loader:
                x, y, m = x.to(device), y.to(device), m.to(device)
                coh_seq = x[:, :, 2].mean(dim=1)

                pred = model(x)
                loss = loss_fn_schemeA(pred, y, m, dt_torch, coh_seq)
                va_sum += loss.item() * x.size(0)

        va_loss = va_sum / len(va_loader.dataset)

        tr_hist.append(tr_loss)
        va_hist.append(va_loss)
        print(f"Epoch {epoch:03d}/{NUM_EPOCHS}  Train {tr_loss:.5f}  Val {va_loss:.5f}")

        if va_loss < best:
            best = va_loss
            torch.save(model.state_dict(), OUTPUT_DIR / "best_denoiser.pth")
            print("  -> Saved best model")

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    })
    plt.figure(figsize=(7, 4))
    plt.plot(tr_hist, label="Train")
    plt.plot(va_hist, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.85)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "train_curve.png", dpi=300)
    plt.show()

    best_path = OUTPUT_DIR / "best_denoiser.pth"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        model.eval()

    rmse_all = None
    idxs_plot = None

    if labels_va is not None:
        rmse_all = compute_rmse_per_seq_all(
            model=model,
            dataset=val_ds,
            device=device,
            mean=mean,
            std=std,
            batch_size=BATCH_SIZE,
        )
        idxs_plot = pick_best_idx_per_label(labels_va, rmse_all)
        n_vis = len(idxs_plot)
    else:
        n_vis = 8
        idxs_plot = None

    visualize_examples(
        model=model,
        dataset=val_ds,
        device=device,
        mean=mean,
        std=std,
        n=n_vis,
        idxs=idxs_plot,
        label_arr=labels_va,
        rmse_arr=rmse_all,
        out_path=OUTPUT_DIR / "val_examples.png",
        title="Example of each label in the validation"
    )

    rmse_mean, mae_mean, cp_f1_mean, rmse_per_seq, cp_f1_per_seq, cp_thr_mm = eval_val_metrics_with_changepoint(
        model=model,
        dataset=val_ds,
        device=device,
        mean=mean,
        std=std,
        max_samples=2048,
        batch_size=BATCH_SIZE,
        cp_quantile=95.0,
        cp_tolerance=1,
    )

    print(f"[Val metrics] RMSE={rmse_mean:.3f} mm, MAE={mae_mean:.3f} mm, "
          f"CP-F1={cp_f1_mean:.3f} (thr={cp_thr_mm:.2f} mm, tol=±1)")

    # RMSE histogram
    plt.figure(figsize=(7, 4))
    plt.hist(rmse_per_seq, bins=40)
    plt.xlabel("RMSE per sequence (mm)")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "val_rmse_hist.png", dpi=300)
    plt.show()

    plot_error_vs_T_autoregressive(
        model=model,
        dataset=val_ds,
        device=device,
        mean=mean,
        std=std,
        out_path=OUTPUT_DIR / "val_error_vs_T.png",
        out_csv=OUTPUT_DIR / "val_error_vs_T.csv",
        max_samples=2048,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
    )

    plot_denoise_performance_vs_coherence(
        model=model,
        dataset=val_ds,
        device=device,
        mean=mean,
        std=std,
        out_path=OUTPUT_DIR / "coh_performance.png",
        coh_bins=20,
        y_bins=60,
        metric="rmse_reduction",

        example_mode="good_rmse",
        label_arr=labels_va,
        prefer_label=4,
        low_coh_quantile=0.35,
        good_rmse_quantile=0.30,

        example_max=4,
        add_extreme_low_coh_example=True,
        extreme_coh_thr=0.10,

        force_creep_example=True,
        creep_label=3,
        creep_pos=2,

        batch_size=BATCH_SIZE,
    )

if __name__ == "__main__":
    train()
