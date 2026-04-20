"""
train_nn_model.py
-----------------
Train a 2-hidden-layer MLP world model on transition data collected by
collect_training_data.py, then save weights + normalisation stats to a
single checkpoint that lane_change_env.py can load at runtime.

Data format (training_data/transitions.npz):
    z      : (N, 5)  relative state  [ΔX, ΔY, ψ_e, v_e, v_s]
    u      : (N, 2)  control input   [a_e, δ_e]
    z_next : (N, 5)  next relative state

Architecture:
    concat(z, u) → Linear(7→128) → LayerNorm → ReLU → Linear(128→128) → LayerNorm → ReLU → Linear(128→5)

Checkpoint (training_data/nn_world_model.pt) contains:
    {
        "model_state_dict": ...,
        "z_mean":    (5,),  "z_std":    (5,),
        "u_mean":    (2,),  "u_std":    (2,),
        "znext_mean":(5,),  "znext_std":(5,),
    }

Usage:
    python train_nn_model.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH  = "training_data/transitions.npz"
SAVE_PATH  = "training_data/nn_world_model.pt"
LOSS_PLOT  = "training_data/nn_loss_curve.png"

# ── Hyper-parameters ─────────────────────────────────────────────────────────
HIDDEN      = 128
BATCH_SIZE  = 512
LR          = 1e-3
MAX_EPOCHS  = 500
ES_PATIENCE = 40    # early-stopping patience (epochs)
LR_PATIENCE = 20    # ReduceLROnPlateau patience
LR_FACTOR   = 0.5
VAL_SPLIT   = 0.10
SEED        = 42


# ── Model definition (must match load_nn_world_model in lane_change_env.py) ──────────────
class NNWorldModel(nn.Module):
    """Two-hidden-layer MLP with LayerNorm — safe for batch_size=1 at inference."""
    def __init__(self, input_dim: int = 7, hidden: int = 128, output_dim: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _norm_stats(arr: np.ndarray):
    """Compute mean and std (std clipped to 1e-8 to avoid division by zero)."""
    mean = arr.mean(axis=0).astype(np.float32)
    std  = arr.std(axis=0).astype(np.float32)
    std  = np.where(std < 1e-8, np.ones_like(std), std)
    return mean, std


def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load data ────────────────────────────────────────────────────────────
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(
            f"Training data not found at '{DATA_PATH}'. "
            "Run collect_training_data.py first.")

    data   = np.load(DATA_PATH)
    z      = data["z"].astype(np.float32)       # (N, 5)
    u      = data["u"].astype(np.float32)       # (N, 2)
    z_next = data["z_next"].astype(np.float32)  # (N, 5)
    N = z.shape[0]
    print(f"Loaded {N} transitions from '{DATA_PATH}'")
    print(f"  z shape:      {z.shape}")
    print(f"  u shape:      {u.shape}")
    print(f"  z_next shape: {z_next.shape}")

    # ── Normalisation stats (computed from full dataset) ─────────────────────
    z_mean,    z_std    = _norm_stats(z)
    u_mean,    u_std    = _norm_stats(u)
    znext_mean, znext_std = _norm_stats(z_next)

    # Normalise
    z_n      = (z      - z_mean)    / z_std
    u_n      = (u      - u_mean)    / u_std
    znext_n  = (z_next - znext_mean) / znext_std

    # ── Input tensor = concat(z_norm, u_norm);  target = znext_norm ──────────
    X = np.concatenate([z_n, u_n], axis=1)   # (N, 7)
    Y = znext_n                                # (N, 5)

    X_t = torch.from_numpy(X)
    Y_t = torch.from_numpy(Y)

    dataset  = TensorDataset(X_t, Y_t)
    n_val    = max(1, int(N * VAL_SPLIT))
    n_train  = N - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    print(f"Train / val split: {n_train} / {n_val}")

    # ── Build model ──────────────────────────────────────────────────────────
    model     = NNWorldModel(input_dim=7, hidden=HIDDEN, output_dim=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE)
    criterion = nn.MSELoss()

    print(f"\nModel: {model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"\nTraining for up to {MAX_EPOCHS} epochs  "
          f"(batch={BATCH_SIZE}, lr={LR}, ES patience={ES_PATIENCE})")
    print("-" * 60)

    # ── Training loop with early stopping ────────────────────────────────────
    best_val_loss  = float("inf")
    best_state     = None
    best_epoch     = 0
    es_counter     = 0
    train_losses   = []
    val_losses     = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= n_train

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item() * len(xb)
        val_loss /= n_val

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{MAX_EPOCHS}  "
                  f"train MSE = {train_loss:.6f}  |  val MSE = {val_loss:.6f}  "
                  f"lr = {optimizer.param_groups[0]['lr']:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            es_counter    = 0
        else:
            es_counter += 1
            if es_counter >= ES_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}  "
                      f"(best val MSE = {best_val_loss:.6f} at epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    model.eval()
    print("-" * 60)
    print(f"Best val MSE (normalised): {best_val_loss:.6f}  at epoch {best_epoch}")

    # ── Loss curve plot ──────────────────────────────────────────────────────
    import matplotlib.pyplot as plt
    epochs_arr = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(epochs_arr, train_losses, label="Train MSE")
    ax.semilogy(epochs_arr, val_losses,   label="Val MSE")
    ax.axvline(best_epoch, color="red", ls="--", lw=1.0, label=f"Best epoch {best_epoch}")
    ax.set_xlabel("Epoch");  ax.set_ylabel("MSE (normalised)")
    ax.set_title("NN world-model training loss")
    ax.legend();  ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(LOSS_PLOT, dpi=150)
    plt.close(fig)
    print(f"Saved {LOSS_PLOT}")

    # ── Save checkpoint ──────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "z_mean":     torch.from_numpy(z_mean),
        "z_std":      torch.from_numpy(z_std),
        "u_mean":     torch.from_numpy(u_mean),
        "u_std":      torch.from_numpy(u_std),
        "znext_mean": torch.from_numpy(znext_mean),
        "znext_std":  torch.from_numpy(znext_std),
    }
    torch.save(checkpoint, SAVE_PATH)
    print(f"\nCheckpoint saved to '{SAVE_PATH}'")
    print("Keys: model_state_dict, z_mean, z_std, u_mean, u_std, znext_mean, znext_std")


if __name__ == "__main__":
    train()
