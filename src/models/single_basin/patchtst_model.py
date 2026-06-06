from __future__ import annotations

import itertools
import random
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.single_basin.config import (
    BASIN_ID,
    RESULTS_DIR,
    FIGURES_DIR,
    TRAIN_START,
    TRAIN_END,
    TEST_START,
    TEST_END,
    HPO_TRAIN_START,
    HPO_TRAIN_END,
    VAL_START,
    VAL_END,
    SEED,
    MIN_FINAL_EPOCHS,
    MAX_FINAL_EPOCHS,
    GRAD_CLIP_NORM,
    PLOT_START,
    PLOT_END,
)
from src.models.single_basin.data import (
    fit_dynamic_scaler,
    load_single_basin_frame,
    make_pack,
)
from src.models.single_basin.metrics import metric_dict


# ---------------------------------------------------------------------
# Device / reproducibility
# ---------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# PatchTST hyperparameter search space
# ---------------------------------------------------------------------

SEQ_LEN_CANDIDATES = [365]

PATCH_LEN_CANDIDATES = [7, 14, 30, 60]
STRIDE_MODE_CANDIDATES = ["half", "full"]

D_MODEL_CANDIDATES = [64, 128, 256]
N_HEAD_CANDIDATES = [4, 8]
N_LAYERS_CANDIDATES = [2, 3, 4]
FF_MULT_CANDIDATES = [2, 4]
DROPOUT_CANDIDATES = [0.1, 0.2, 0.3]

LR_CANDIDATES = [1e-3, 5e-4, 1e-4]
WEIGHT_DECAY_CANDIDATES = [0.0, 1e-5, 1e-4]
BATCH_SIZE_CANDIDATES = [64, 128]

MAX_HPARAM_TRIALS = 36

HPO_EPOCHS = 40
HPO_PATIENCE = 10


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

class SequenceDataset(Dataset):
    """
    One-basin sequence dataset.

    Each item:
        x_seq    : [seq_len, dynamic_dim]
        x_static : [static_dim]
        y        : scalar target
        date     : prediction date
    """

    def __init__(self, pack: Dict[str, np.ndarray], static_vec: np.ndarray):
        self.x = pack["x"]
        self.y = pack["y"]
        self.dates = pack["dates"]
        self.seq_len = int(pack["seq_len"])
        self.static_vec = static_vec.astype(np.float32)

        eval_start = pd.to_datetime(pack["eval_start"])
        date_index = pd.to_datetime(self.dates)

        self.indices = [
            i for i in range(self.seq_len - 1, len(self.y))
            if date_index[i] >= eval_start
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]

        x_seq = self.x[t - self.seq_len + 1: t + 1]
        y = self.y[t]
        date = self.dates[t]

        return (
            torch.from_numpy(x_seq),
            torch.from_numpy(self.static_vec),
            torch.tensor(y, dtype=torch.float32),
            date,
        )


# ---------------------------------------------------------------------
# PatchTST model
# ---------------------------------------------------------------------

class PatchTSTSingleBasin(nn.Module):
    """
    PatchTST-style model for one-basin rainfall-runoff prediction.

    Input:
        x_seq:    [B, T, C]
        x_static: [B, S]

    PatchTST idea:
        - split each variable/channel into temporal patches
        - embed each patch
        - process patches with a Transformer encoder
        - aggregate patch representations
        - fuse with static features
        - predict scalar streamflow
    """

    def __init__(
        self,
        seq_len: int,
        dynamic_input_size: int,
        static_input_size: int,
        patch_len: int,
        stride: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dim_feedforward: int,
        dropout: float,
        static_proj_size: int = 32,
        pool_mode: str = "mean",
    ):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        if seq_len < patch_len:
            raise ValueError(f"seq_len={seq_len} must be >= patch_len={patch_len}")

        self.seq_len = seq_len
        self.dynamic_input_size = dynamic_input_size
        self.static_input_size = static_input_size
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        self.num_patches = 1 + (seq_len - patch_len) // stride

        self.patch_embed = nn.Linear(patch_len, d_model)

        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=n_layers,
        )

        self.dropout = nn.Dropout(dropout)

        self.static_proj = nn.Sequential(
            nn.Linear(static_input_size, static_proj_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # We flatten channel representations after transformer pooling.
        self.pool_mode = pool_mode

        self.head = nn.Sequential(
            nn.Linear(dynamic_input_size * d_model + static_proj_size, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

    def forward(self, x_seq, x_static):
        """
        x_seq: [B, T, C]
        """
        bsz, seq_len, channels = x_seq.shape

        # [B, T, C] -> [B, C, T]
        x = x_seq.permute(0, 2, 1)

        # [B, C, N, patch_len]
        patches = x.unfold(dimension=2, size=self.patch_len, step=self.stride)

        # [B*C, N, patch_len]
        b, c, n, p = patches.shape
        patches = patches.contiguous().view(b * c, n, p)

        tokens = self.patch_embed(patches)  # [B*C, N, d_model]
        tokens = tokens + self.pos_embed[:, :n, :]

        encoded = self.encoder(tokens)      # [B*C, N, d_model]

        # Pool over patches.
        # "mean": treats all patches equally (good for B — no recency bias needed).
        # "last": uses the most-recent patch only (good for A — preserves the
        #         lag-1 qobs signal which mean-pooling dilutes across 365 days).
        if self.pool_mode == "last":
            pooled = encoded[:, -1, :]      # [B*C, d_model]
        else:
            pooled = encoded.mean(dim=1)    # [B*C, d_model]

        # [B, C*d_model]
        pooled = pooled.view(b, c, self.d_model).reshape(b, c * self.d_model)
        pooled = self.dropout(pooled)

        s = self.static_proj(x_static)

        fused = torch.cat([pooled, s], dim=1)
        yhat = self.head(fused).squeeze(-1)

        return yhat


# ---------------------------------------------------------------------
# Hyperparameter generation
# ---------------------------------------------------------------------

def _stride_from_mode(patch_len: int, mode: str) -> int:
    if mode == "half":
        return max(1, patch_len // 2)
    if mode == "full":
        return patch_len
    raise ValueError(f"Unknown stride mode: {mode}")


def generate_hparam_configs() -> List[Dict]:
    configs = []

    combos = itertools.product(
        SEQ_LEN_CANDIDATES,
        PATCH_LEN_CANDIDATES,
        STRIDE_MODE_CANDIDATES,
        D_MODEL_CANDIDATES,
        N_HEAD_CANDIDATES,
        N_LAYERS_CANDIDATES,
        FF_MULT_CANDIDATES,
        DROPOUT_CANDIDATES,
        LR_CANDIDATES,
        WEIGHT_DECAY_CANDIDATES,
        BATCH_SIZE_CANDIDATES,
    )

    for (
        seq_len,
        patch_len,
        stride_mode,
        d_model,
        n_heads,
        n_layers,
        ff_mult,
        dropout,
        lr,
        weight_decay,
        batch_size,
    ) in combos:
        if d_model % n_heads != 0:
            continue

        stride = _stride_from_mode(patch_len, stride_mode)

        if seq_len < patch_len:
            continue

        num_patches = 1 + (seq_len - patch_len) // stride
        if num_patches < 2:
            continue

        configs.append({
            "seq_len": seq_len,
            "patch_len": patch_len,
            "stride": stride,
            "stride_mode": stride_mode,
            "num_patches": num_patches,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "dim_feedforward": ff_mult * d_model,
            "ff_mult": ff_mult,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
        })

    rng = random.Random(SEED)
    rng.shuffle(configs)

    if MAX_HPARAM_TRIALS is not None:
        configs = configs[:MAX_HPARAM_TRIALS]

    return configs


# ---------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------

def make_loader(pack: Dict, static_vec: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = SequenceDataset(pack, static_vec)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def train_one_epoch(model, loader, optimizer, loss_fn) -> float:
    model.train()

    running = 0.0
    n_batches = 0

    for x_seq, x_static, y, _dates in loader:
        x_seq = x_seq.to(DEVICE)
        x_static = x_static.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        pred = model(x_seq, x_static)
        loss = loss_fn(pred, y)
        loss.backward()

        if GRAD_CLIP_NORM is not None:
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)

        optimizer.step()

        running += loss.item()
        n_batches += 1

    return running / max(n_batches, 1)


def predict(model, loader) -> pd.DataFrame:
    model.eval()

    rows = []

    with torch.no_grad():
        for x_seq, x_static, y, dates in loader:
            x_seq = x_seq.to(DEVICE)
            x_static = x_static.to(DEVICE)

            pred = model(x_seq, x_static).cpu().numpy()
            y_np = y.numpy()

            for dt, yt, yp in zip(dates, y_np, pred):
                rows.append({
                    "date": dt,
                    "y_true": float(yt),
                    "y_pred": float(yp),
                })

    return pd.DataFrame(rows)


def evaluate_model(model, loader) -> Tuple[pd.DataFrame, Dict]:
    pred_df = predict(model, loader)
    scores = metric_dict(pred_df["y_true"], pred_df["y_pred"])
    return pred_df, scores


def make_model(cfg: Dict, dynamic_dim: int, static_dim: int, mode: str = "B") -> PatchTSTSingleBasin:
    return PatchTSTSingleBasin(
        seq_len=cfg["seq_len"],
        dynamic_input_size=dynamic_dim,
        static_input_size=static_dim,
        patch_len=cfg["patch_len"],
        stride=cfg["stride"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
        pool_mode="last" if mode == "A" else "mean",
    ).to(DEVICE)


def train_candidate(
    mode: str,
    cfg: Dict,
    train_pack: Dict,
    val_pack: Dict,
    static_vec: np.ndarray,
    dynamic_dim: int,
    static_dim: int,
    trial_id: int,
) -> Dict:
    set_seed(SEED + trial_id)

    train_loader = make_loader(train_pack, static_vec, cfg["batch_size"], shuffle=True)
    val_loader = make_loader(val_pack, static_vec, cfg["batch_size"], shuffle=False)

    model = make_model(cfg, dynamic_dim=dynamic_dim, static_dim=static_dim, mode=mode)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    loss_fn = nn.MSELoss()

    best_val_nse = -np.inf
    best_val_smape = np.inf
    best_epoch = 0
    patience_count = 0

    for epoch in range(1, HPO_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        _pred_df, val_scores = evaluate_model(model, val_loader)

        val_nse = val_scores["nse"]
        val_smape = val_scores["smape"]

        improved = (
            np.isfinite(val_nse)
            and (
                val_nse > best_val_nse
                or (np.isclose(val_nse, best_val_nse) and val_smape < best_val_smape)
            )
        )

        if improved:
            best_val_nse = val_nse
            best_val_smape = val_smape
            best_epoch = epoch
            patience_count = 0
        else:
            patience_count += 1

        if patience_count >= HPO_PATIENCE:
            break

    result = {
        "mode": mode,
        "trial_id": trial_id,
        "best_epoch": best_epoch,
        "val_nse": best_val_nse,
        "val_smape": best_val_smape,
        **cfg,
    }

    return result


def train_final_model(
    mode: str,
    cfg: Dict,
    final_epochs: int,
    train_pack: Dict,
    test_pack: Dict,
    static_vec: np.ndarray,
    dynamic_dim: int,
    static_dim: int,
):
    set_seed(SEED)

    train_loader = make_loader(train_pack, static_vec, cfg["batch_size"], shuffle=True)
    test_loader = make_loader(test_pack, static_vec, cfg["batch_size"], shuffle=False)

    model = make_model(cfg, dynamic_dim=dynamic_dim, static_dim=static_dim, mode=mode)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    loss_fn = nn.MSELoss()

    loss_rows = []

    for epoch in range(1, final_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        loss_rows.append({
            "mode": mode,
            "epoch": epoch,
            "train_loss": train_loss,
        })
        print(f"[PatchTST-{mode}] Final epoch {epoch}/{final_epochs} | train_loss={train_loss:.6f}")

    pred_df, test_scores = evaluate_model(model, test_loader)

    return model, pred_df, pd.DataFrame(loss_rows), test_scores


# ---------------------------------------------------------------------
# Variant runner
# ---------------------------------------------------------------------

def run_patchtst_variant(mode: str):
    print("\n" + "=" * 100)
    print(f"Running PatchTST-{mode}")
    print("=" * 100)

    df, feature_cols, static_vec = load_single_basin_frame(mode=mode, gauge_id=BASIN_ID)

    configs = generate_hparam_configs()

    print(f"[PatchTST-{mode}] HPO trials: {len(configs)}")
    print(f"[PatchTST-{mode}] Dynamic features: {feature_cols}")
    print(f"[PatchTST-{mode}] Static dim: {len(static_vec)}")
    print(f"[PatchTST-{mode}] Device: {DEVICE}")

    hpo_rows = []

    for trial_id, cfg in enumerate(tqdm(configs, desc=f"PatchTST-{mode} HPO"), start=1):
        try:
            scaler = fit_dynamic_scaler(
                df=df,
                feature_cols=feature_cols,
                start=HPO_TRAIN_START,
                end=HPO_TRAIN_END,
            )

            train_pack = make_pack(
                df=df,
                feature_cols=feature_cols,
                scaler=scaler,
                start=HPO_TRAIN_START,
                end=HPO_TRAIN_END,
                seq_len=cfg["seq_len"],
            )
            val_pack = make_pack(
                df=df,
                feature_cols=feature_cols,
                scaler=scaler,
                start=VAL_START,
                end=VAL_END,
                seq_len=cfg["seq_len"],
            )

            result = train_candidate(
                mode=mode,
                cfg=cfg,
                train_pack=train_pack,
                val_pack=val_pack,
                static_vec=static_vec,
                dynamic_dim=len(feature_cols),
                static_dim=len(static_vec),
                trial_id=trial_id,
            )

            result["status"] = "ok"

        except Exception as e:
            result = {
                "mode": mode,
                "trial_id": trial_id,
                "status": f"failed: {type(e).__name__}: {e}",
                "val_nse": np.nan,
                "val_smape": np.nan,
                **cfg,
            }

        hpo_rows.append(result)

    hpo_df = pd.DataFrame(hpo_rows)

    valid = hpo_df[hpo_df["status"] == "ok"].dropna(subset=["val_nse"]).copy()
    if len(valid) == 0:
        raise RuntimeError(f"No valid PatchTST-{mode} HPO trials.")

    valid = valid.sort_values(["val_nse", "val_smape"], ascending=[False, True])
    best = valid.iloc[0].to_dict()

    hpo_df = hpo_df.sort_values(["status", "val_nse"], ascending=[True, False])

    hpo_path = RESULTS_DIR / f"patchtst_{mode}_hpo_trials.csv"
    hpo_df.to_csv(hpo_path, index=False)

    best_cfg = {
        "seq_len": int(best["seq_len"]),
        "patch_len": int(best["patch_len"]),
        "stride": int(best["stride"]),
        "stride_mode": str(best["stride_mode"]),
        "num_patches": int(best["num_patches"]),
        "d_model": int(best["d_model"]),
        "n_heads": int(best["n_heads"]),
        "n_layers": int(best["n_layers"]),
        "dim_feedforward": int(best["dim_feedforward"]),
        "ff_mult": int(best["ff_mult"]),
        "dropout": float(best["dropout"]),
        "lr": float(best["lr"]),
        "weight_decay": float(best["weight_decay"]),
        "batch_size": int(best["batch_size"]),
    }

    best_epoch = int(best["best_epoch"])
    final_epochs = min(MAX_FINAL_EPOCHS, max(MIN_FINAL_EPOCHS, best_epoch))

    print(f"[PatchTST-{mode}] Best config:")
    print(pd.DataFrame([best_cfg]).to_string(index=False))
    print(f"[PatchTST-{mode}] Best validation NSE: {best['val_nse']:.4f}")
    print(f"[PatchTST-{mode}] Best validation sMAPE: {best['val_smape']:.4f}")
    print(f"[PatchTST-{mode}] Final epochs: {final_epochs}")

    final_scaler = fit_dynamic_scaler(
        df=df,
        feature_cols=feature_cols,
        start=TRAIN_START,
        end=TRAIN_END,
    )

    final_train_pack = make_pack(
        df=df,
        feature_cols=feature_cols,
        scaler=final_scaler,
        start=TRAIN_START,
        end=TRAIN_END,
        seq_len=best_cfg["seq_len"],
    )
    test_pack = make_pack(
        df=df,
        feature_cols=feature_cols,
        scaler=final_scaler,
        start=TEST_START,
        end=TEST_END,
        seq_len=best_cfg["seq_len"],
    )

    model, pred_df, loss_df, test_scores = train_final_model(
        mode=mode,
        cfg=best_cfg,
        final_epochs=final_epochs,
        train_pack=final_train_pack,
        test_pack=test_pack,
        static_vec=static_vec,
        dynamic_dim=len(feature_cols),
        static_dim=len(static_vec),
    )

    pred_df = pred_df.rename(columns={"y_pred": f"patchtst_{mode}"})
    pred_df["model"] = f"patchtst_{mode}"

    pred_path = RESULTS_DIR / f"patchtst_{mode}_predictions.csv"
    loss_path = RESULTS_DIR / f"patchtst_{mode}_training_loss.csv"
    model_path = RESULTS_DIR / f"patchtst_{mode}.pt"

    pred_df.to_csv(pred_path, index=False)
    loss_df.to_csv(loss_path, index=False)
    torch.save(model.state_dict(), model_path)

    metric_row = {
        "model": f"patchtst_{mode}",
        **test_scores,
        "best_val_nse": float(best["val_nse"]),
        "best_val_smape": float(best["val_smape"]),
        "final_epochs": final_epochs,
        "best_config": str(best_cfg),
    }

    print(f"[INFO] Saved PatchTST-{mode} HPO trials: {hpo_path}")
    print(f"[INFO] Saved PatchTST-{mode} predictions: {pred_path}")
    print(f"[INFO] Saved PatchTST-{mode} training loss: {loss_path}")
    print(f"[INFO] Saved PatchTST-{mode} weights: {model_path}")

    return pred_df, metric_row, hpo_df


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def plot_patchtst_ab(pred_a: pd.DataFrame, pred_b: pd.DataFrame):
    a = pred_a[["date", "y_true", "patchtst_A"]].copy()
    b = pred_b[["date", "patchtst_B"]].copy()

    merged = a.merge(b, on="date", how="inner")
    merged["date"] = pd.to_datetime(merged["date"])

    merged_path = RESULTS_DIR / "patchtst_ab_predictions.csv"
    merged.to_csv(merged_path, index=False)

    # Full plot
    plt.figure(figsize=(16, 7))
    plt.plot(merged["date"], merged["y_true"], label="Actual", linewidth=2.0)
    plt.plot(merged["date"], merged["patchtst_A"], label="PatchTST-A", linewidth=1.2)
    plt.plot(merged["date"], merged["patchtst_B"], label="PatchTST-B", linewidth=1.2)
    plt.title(f"PatchTST A/B | Basin {BASIN_ID}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()
    full_path = FIGURES_DIR / f"patchtst_ab_full_{BASIN_ID}.png"
    plt.savefig(full_path, dpi=200, bbox_inches="tight")
    plt.close()

    # Zoom plot
    zoom = merged[
        (merged["date"] >= pd.to_datetime(PLOT_START)) &
        (merged["date"] <= pd.to_datetime(PLOT_END))
    ]

    plt.figure(figsize=(16, 7))
    plt.plot(zoom["date"], zoom["y_true"], label="Actual", linewidth=2.0)
    plt.plot(zoom["date"], zoom["patchtst_A"], label="PatchTST-A", linewidth=1.2)
    plt.plot(zoom["date"], zoom["patchtst_B"], label="PatchTST-B", linewidth=1.2)
    plt.title(f"PatchTST A/B Zoom | Basin {BASIN_ID} | {PLOT_START} to {PLOT_END}")
    plt.xlabel("Date")
    plt.ylabel("qobs_mm")
    plt.legend()
    plt.tight_layout()
    zoom_path = FIGURES_DIR / f"patchtst_ab_zoom_{BASIN_ID}.png"
    plt.savefig(zoom_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved PatchTST predictions: {merged_path}")
    print(f"[INFO] Saved PatchTST full plot: {full_path}")
    print(f"[INFO] Saved PatchTST zoom plot: {zoom_path}")

    return merged


# ---------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------

def run_patchtst_ab():
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print(f"Single-basin PatchTST benchmark for basin {BASIN_ID}")
    print("=" * 100)

    pred_b, metrics_b, _hpo_b = run_patchtst_variant("B")
    pred_a, metrics_a, _hpo_a = run_patchtst_variant("A")

    metrics_df = pd.DataFrame([metrics_b, metrics_a])
    metrics_path = RESULTS_DIR / "patchtst_ab_summary_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    merged = plot_patchtst_ab(pred_a, pred_b)

    display_cols = [
        "model",
        "nse",
        "smape",
        "rmse",
        "mae",
        "best_val_nse",
        "best_val_smape",
        "final_epochs",
    ]

    print("\n" + "=" * 100)
    print("PatchTST A/B SUMMARY")
    print("=" * 100)
    print(metrics_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 100)

    print("\n" + "=" * 100)
    print("PatchTST sMAPE SUMMARY")
    print("=" * 100)
    print(
        metrics_df[["model", "smape"]]
        .sort_values("smape")
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print("=" * 100)

    print(f"[INFO] Saved PatchTST summary metrics: {metrics_path}")

    return metrics_df, merged