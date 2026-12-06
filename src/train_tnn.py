"""PyTorch Tandem Neural Network (TNN) training pipeline and constrained commercial material optimizer."""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

FEATURE_COLS = ["W_mm", "L_mm", "H_mm", "er", "slot_ratio"]
TARGET_COLS = [f"s11_{i}" for i in range(101)]
S11_SCALE = 30.0


class ForwardNet(nn.Module):
    """Forward electromagnetic surrogate mapping normalized geometry (5) -> scaled S11 (101)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 101),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InverseNet(nn.Module):
    """Inverse synthesizer mapping scaled S11 (101) -> normalized geometry (5) in (0, 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(101, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 5),
            nn.Sigmoid(),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.net(y)


def load_and_preprocess(
    csv_path: str = "data/dra_dataset.csv",
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """Load dataset, split train/val, and apply Min-Max scaling to features and S11/30 to targets."""
    df = pd.read_csv(csv_path)
    x_raw = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_raw = (df[TARGET_COLS].to_numpy(dtype=np.float32)) / S11_SCALE

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(df))
    val_size = int(len(df) * val_ratio)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    x_train_raw, x_val_raw = x_raw[train_idx], x_raw[val_idx]
    y_train, y_val = y_raw[train_idx], y_raw[val_idx]

    x_min = x_train_raw.min(axis=0)
    x_max = x_train_raw.max(axis=0)
    denom = np.where((x_max - x_min) > 1e-8, x_max - x_min, 1.0)

    x_train = (x_train_raw - x_min) / denom
    x_val = np.clip((x_val_raw - x_min) / denom, 0.0, 1.0)

    scaler_info: Dict[str, object] = {
        "feature_cols": FEATURE_COLS,
        "x_min": x_min.tolist(),
        "x_max": x_max.tolist(),
        "s11_scale": S11_SCALE,
        "n_freq": len(TARGET_COLS),
    }
    return x_train, y_train, x_val, y_val, scaler_info


def synthesize_constrained_geometry(
    fwd_model: ForwardNet,
    inv_model: InverseNet,
    target_s11_norm: np.ndarray | torch.Tensor,
    x_min: np.ndarray | list,
    x_max: np.ndarray | list,
    locked_er: Optional[float] = None,
    steps: int = 120,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize RDRA geometry with optional commercial permittivity constraint.

    When locked_er is None, performs single-pass InverseNet inference.
    When locked_er is set, locks er and runs Adam optimization on [W, L, H, slot_ratio]
    through the frozen ForwardNet to minimize MSE against target_s11_norm.

    Returns:
        Tuple of (physical_params [W_mm, L_mm, H_mm, er, slot_ratio], surrogate_s11_norm).
    """
    device = next(fwd_model.parameters()).device
    x_min_arr = np.asarray(x_min, dtype=np.float64)
    x_max_arr = np.asarray(x_max, dtype=np.float64)

    if isinstance(target_s11_norm, torch.Tensor):
        y_t = target_s11_norm.detach().to(device=device, dtype=torch.float32)
    else:
        y_t = torch.tensor(target_s11_norm, device=device, dtype=torch.float32)
    if y_t.ndim == 1:
        y_t = y_t.unsqueeze(0)

    fwd_model.eval()
    inv_model.eval()

    with torch.no_grad():
        x_init = inv_model(y_t)
        if locked_er is None:
            surr_norm = fwd_model(x_init).squeeze(0).cpu().numpy().astype(np.float64)
            x_norm_np = x_init.squeeze(0).cpu().numpy().astype(np.float64)
            x_phys = x_norm_np * (x_max_arr - x_min_arr) + x_min_arr
            return x_phys, surr_norm

    # Constrained optimization: lock er (index 3) and optimize [W, L, H, slot_ratio]
    er_span = max(x_max_arr[3] - x_min_arr[3], 1e-8)
    er_norm_val = float(np.clip((float(locked_er) - x_min_arr[3]) / er_span, 0.0, 1.0))
    er_norm_t = torch.tensor([[er_norm_val]], device=device, dtype=torch.float32)

    free_init = torch.cat([x_init[:, :3], x_init[:, 4:5]], dim=1).clamp(1e-4, 1.0 - 1e-4)
    u_free = torch.logit(free_init).detach().clone().requires_grad_(True)

    optimizer = torch.optim.Adam([u_free], lr=0.05)
    criterion = nn.MSELoss()

    # Temporarily ensure frozen ForwardNet doesn't accumulate parameter grads
    prev_grad_flags = [p.requires_grad for p in fwd_model.parameters()]
    for p in fwd_model.parameters():
        p.requires_grad_(False)

    try:
        for _ in range(steps):
            optimizer.zero_grad()
            free_sig = torch.sigmoid(u_free)
            x_full = torch.cat([free_sig[:, :3], er_norm_t, free_sig[:, 3:4]], dim=1)
            pred_s11 = fwd_model(x_full)
            loss = criterion(pred_s11, y_t)
            loss.backward()
            optimizer.step()
    finally:
        for p, flag in zip(fwd_model.parameters(), prev_grad_flags):
            p.requires_grad_(flag)

    with torch.no_grad():
        free_sig = torch.sigmoid(u_free)
        x_full = torch.cat([free_sig[:, :3], er_norm_t, free_sig[:, 3:4]], dim=1)
        surr_norm = fwd_model(x_full).squeeze(0).cpu().numpy().astype(np.float64)
        x_norm_np = x_full.squeeze(0).cpu().numpy().astype(np.float64)
        x_phys = x_norm_np * (x_max_arr - x_min_arr) + x_min_arr
        x_phys[3] = float(locked_er)

    return x_phys, surr_norm


def train_tandem_nn(
    csv_path: str = "data/dra_dataset.csv",
    models_dir: str = "models",
    forward_epochs: int = 200,
    inverse_epochs: int = 250,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, float]:
    """Train ForwardNet, freeze weights, then train InverseNet in tandem."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    x_train, y_train, x_val, y_val, scaler_info = load_and_preprocess(csv_path, seed=seed)

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    criterion = nn.MSELoss()

    # 1. Train ForwardNet
    forward_net = ForwardNet().to(device)
    fwd_opt = torch.optim.Adam(forward_net.parameters(), lr=lr)

    print(f"Training ForwardNet for {forward_epochs} epochs...")
    for epoch in range(1, forward_epochs + 1):
        forward_net.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            fwd_opt.zero_grad()
            pred = forward_net(bx)
            loss = criterion(pred, by)
            loss.backward()
            fwd_opt.step()

        if epoch % 40 == 0 or epoch == forward_epochs:
            forward_net.eval()
            with torch.no_grad():
                val_mse = criterion(forward_net(x_val_t), y_val_t).item()
            print(f"  [ForwardNet] Epoch {epoch:3d}/{forward_epochs} | Val MSE: {val_mse:.6f}")

    forward_net.eval()
    with torch.no_grad():
        fwd_val_mse = criterion(forward_net(x_val_t), y_val_t).item()

    for param in forward_net.parameters():
        param.requires_grad = False

    # 2. Train InverseNet in tandem with frozen ForwardNet
    inverse_net = InverseNet().to(device)
    inv_opt = torch.optim.Adam(inverse_net.parameters(), lr=lr)

    print(f"Training InverseNet (tandem) for {inverse_epochs} epochs...")
    for epoch in range(1, inverse_epochs + 1):
        inverse_net.train()
        for _, by in train_loader:
            by = by.to(device)
            inv_opt.zero_grad()
            pred_geom = inverse_net(by)
            reconstructed_s11 = forward_net(pred_geom)
            loss = criterion(reconstructed_s11, by)
            loss.backward()
            inv_opt.step()

        if epoch % 50 == 0 or epoch == inverse_epochs:
            inverse_net.eval()
            with torch.no_grad():
                val_recon = forward_net(inverse_net(y_val_t))
                val_mse = criterion(val_recon, y_val_t).item()
            print(f"  [InverseNet] Epoch {epoch:3d}/{inverse_epochs} | Val Tandem MSE: {val_mse:.6f}")

    inverse_net.eval()
    with torch.no_grad():
        inv_val_mse = criterion(forward_net(inverse_net(y_val_t)), y_val_t).item()

    os.makedirs(models_dir, exist_ok=True)
    torch.save(forward_net.cpu().state_dict(), os.path.join(models_dir, "forward_net.pth"))
    torch.save(inverse_net.cpu().state_dict(), os.path.join(models_dir, "inverse_net.pth"))
    with open(os.path.join(models_dir, "scaler.json"), "w", encoding="utf-8") as f:
        json.dump(scaler_info, f, indent=2)

    print("\nTraining Complete:")
    print(f"  Final ForwardNet Validation MSE : {fwd_val_mse:.6f}")
    print(f"  Final InverseNet Tandem Val MSE : {inv_val_mse:.6f}")
    print(f"  Saved artifacts to '{models_dir}/'")

    return {"forward_val_mse": fwd_val_mse, "inverse_val_mse": inv_val_mse}


if __name__ == "__main__":
    train_tandem_nn()
