"""
=====================================================================
  Tredence AI Engineering Internship — Case Study
  "The Self-Pruning Neural Network"
  Author : Chandra Kiran Reddy
  Dataset: CIFAR-10
  Framework: PyTorch
=====================================================================

High-level strategy
-------------------
Each weight in every linear layer is guarded by a *learnable scalar gate*
(gate_score).  During the forward pass the gate score is squashed through a
Sigmoid so it lies in [0, 1] and multiplied element-wise with the weight:

    pruned_weight = weight  ×  σ(gate_score)

The total loss is:

    L_total = CrossEntropy(logits, labels)
            + λ × Σ  σ(gate_scores_i)   ← L1 on gate values

The L1 penalty on sigmoid outputs drives many gates toward 0 (explained in
the companion report).  After training we "hard-prune" any gate < 1e-2 and
measure the surviving sparsity and test accuracy.

Network architecture
--------------------
Input (32×32×3) → Conv stem → Flatten → PrunableLinear(2048→512)
→ BN → ReLU → Dropout → PrunableLinear(512→256) → BN → ReLU
→ Dropout → PrunableLinear(256→10)

The conv stem extracts spatial features; the prunable linear layers are where
sparsity is applied (conv weights are kept dense — a common practical choice
that avoids accuracy collapse while still compressing the bulk of parameters).
"""

# ─── Standard imports ────────────────────────────────────────────────────────
import os
import math
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import torchvision
import torchvision.transforms as transforms

import numpy as np
import matplotlib
matplotlib.use("Agg")           # headless — safe on servers
import matplotlib.pyplot as plt

# ─── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")


# ══════════════════════════════════════════════════════════════════════════════
# Part 1 — PrunableLinear layer
# ══════════════════════════════════════════════════════════════════════════════

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that attaches a learnable gate to
    every weight entry.

    Parameters
    ----------
    in_features  : int   – number of input features
    out_features : int   – number of output features
    bias         : bool  – whether to use a bias term (default True)

    Internals
    ---------
    weight       : (out_features, in_features)  — standard weight matrix
    gate_scores  : (out_features, in_features)  — same shape; trained jointly
    bias         : (out_features,)              — standard bias

    Forward computation
    -------------------
    gates         = sigmoid(gate_scores)          element ∈ (0, 1)
    pruned_weight = weight * gates                element-wise multiply
    output        = pruned_weight @ x.T + bias    standard affine transform

    Gradient flow
    -------------
    Because we use only differentiable PyTorch ops (sigmoid, multiply, F.linear),
    autograd traces through both `weight` and `gate_scores` automatically — no
    custom backward needed.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # ── Primary weight — initialised with Kaiming uniform (PyTorch default) ──
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # ── Gate scores — initialised near +2 so sigmoid ≈ 0.88 at the start.
        #    Starting with open gates lets the network learn task representations
        #    first; the sparsity penalty gradually closes unimportant ones.
        self.gate_scores = nn.Parameter(
            torch.full((out_features, in_features), 2.0)
        )

        # ── Bias ──────────────────────────────────────────────────────────────
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
            fan_in = in_features
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gates ∈ (0, 1)  — differentiable w.r.t. gate_scores
        gates = torch.sigmoid(self.gate_scores)

        # element-wise mask applied to weights — differentiable w.r.t. weight
        pruned_weight = self.weight * gates

        # standard affine transform — differentiable w.r.t. pruned_weight & bias
        return F.linear(x, pruned_weight, self.bias)

    # ── Utility helpers ───────────────────────────────────────────────────────
    def get_gates(self) -> torch.Tensor:
        """Return gate values (no grad) for analysis."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of gate values for this layer (sum of all sigmoid outputs)."""
        return torch.sigmoid(self.gate_scores).sum()

    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Fraction of gates below `threshold` — i.e. effectively pruned weights.
        """
        gates = self.get_gates()
        pruned = (gates < threshold).float().sum().item()
        total  = gates.numel()
        return pruned / total

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")


# ══════════════════════════════════════════════════════════════════════════════
# Network definition
# ══════════════════════════════════════════════════════════════════════════════

class SelfPruningNet(nn.Module):
    """
    CIFAR-10 classifier with:
      • A small convolutional stem (kept dense — standard practice)
      • Three PrunableLinear layers that learn to self-prune
      • BatchNorm + Dropout for regularisation (helps accuracy under sparsity)

    Architecture summary
    ─────────────────────
    Conv(3→32, 3×3) → BN → ReLU → MaxPool(2)   [32 → 16]
    Conv(32→64, 3×3) → BN → ReLU → MaxPool(2)  [16 → 8]
    Conv(64→128, 3×3) → BN → ReLU → AdaptPool  [8 → 4]
    Flatten → 128*4*4 = 2048
    PrunableLinear(2048 → 512) → BN → ReLU → Dropout(0.4)
    PrunableLinear(512  → 256) → BN → ReLU → Dropout(0.3)
    PrunableLinear(256  → 10)  → logits
    """

    def __init__(self, dropout: float = 0.4):
        super().__init__()

        # ── Convolutional stem ─────────────────────────────────────────────
        self.conv_stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                 # 16×16

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                 # 8×8

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),        # 4×4  → 2048 flat
        )

        # ── Prunable classifier head ───────────────────────────────────────
        self.fc1 = PrunableLinear(128 * 4 * 4, 512)
        self.bn1  = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(dropout)

        self.fc2 = PrunableLinear(512, 256)
        self.bn2  = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(dropout * 0.75)

        self.fc3 = PrunableLinear(256, 10)

        # ── Weight initialisation for BN layers ───────────────────────────
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_stem(x)
        x = x.view(x.size(0), -1)          # flatten

        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.drop1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=True)
        x = self.drop2(x)

        x = self.fc3(x)
        return x

    # ── Collect sparsity helpers across all prunable layers ───────────────
    def total_sparsity_loss(self) -> torch.Tensor:
        """Sum of L1 gate values over all PrunableLinear layers."""
        loss = torch.tensor(0.0, device=next(self.parameters()).device)
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                loss = loss + m.sparsity_loss()
        return loss

    def global_sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of all prunable weights that are effectively zero."""
        pruned = total = 0
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                gates = m.get_gates()
                pruned += (gates < threshold).sum().item()
                total  += gates.numel()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Concatenate all gate values into one numpy array."""
        vals = []
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                vals.append(m.get_gates().cpu().numpy().ravel())
        return np.concatenate(vals) if vals else np.array([])


# ══════════════════════════════════════════════════════════════════════════════
# Part 2 — Sparsity regularisation loss (documented here for clarity)
# ══════════════════════════════════════════════════════════════════════════════
#
# Already implemented inside PrunableLinear.sparsity_loss() and
# SelfPruningNet.total_sparsity_loss().  The training loop combines them:
#
#   total_loss = cross_entropy_loss + λ * model.total_sparsity_loss()
#
# Why L1 encourages sparsity (key insight)
# -----------------------------------------
# The L1 norm's gradient w.r.t. any gate value g_i is simply ±1 regardless of
# magnitude.  This constant "push toward zero" does not diminish as g_i → 0,
# unlike L2 whose gradient → 0 near zero.  Consequently L1 can drive gate
# values to *exactly* zero (or close enough to be thresholded), while L2 would
# leave them small but non-zero.  The Sigmoid further concentrates the
# distribution: once a gate_score becomes very negative, σ(score) saturates
# near 0 and the gradient of the classification loss w.r.t. that weight also
# vanishes — the network "forgets" the pruned connection.


# ══════════════════════════════════════════════════════════════════════════════
# Part 3 — Data loading
# ══════════════════════════════════════════════════════════════════════════════

def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
    """
    Returns train and test DataLoaders for CIFAR-10.

    Training augmentation:
      • RandomCrop(32, padding=4)  — simulates viewpoint changes
      • RandomHorizontalFlip       — cheap symmetry augmentation
      • Normalise with CIFAR-10 channel statistics
    """
    cifar_mean = (0.4914, 0.4822, 0.4465)
    cifar_std  = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=train_transform
    )
    test_set  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader  = torch.utils.data.DataLoader(
        test_set,  batch_size=256,        shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return train_loader, test_loader


# ══════════════════════════════════════════════════════════════════════════════
# Part 3 — Training & evaluation loop
# ══════════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: SelfPruningNet,
    loader,
    optimizer: optim.Optimizer,
    lam: float,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float, float]:
    """Train for one epoch.  Returns (avg_total_loss, avg_ce_loss, avg_sp_loss)."""
    model.train()
    total_loss_sum = ce_loss_sum = sp_loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

        optimizer.zero_grad()

        logits = model(inputs)

        ce_loss = criterion(logits, targets)
        sp_loss = model.total_sparsity_loss()

        # Scale sparsity loss by number of gates so λ is dataset-independent
        n_gates = sum(
            m.gate_scores.numel()
            for m in model.modules()
            if isinstance(m, PrunableLinear)
        )
        loss = ce_loss + lam * sp_loss / n_gates

        loss.backward()

        # Gradient clipping — stabilises training under aggressive pruning
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        total_loss_sum += loss.item()
        ce_loss_sum    += ce_loss.item()
        sp_loss_sum    += (sp_loss / n_gates).item()

    n = len(loader)
    return total_loss_sum / n, ce_loss_sum / n, sp_loss_sum / n


@torch.no_grad()
def evaluate(model: SelfPruningNet, loader) -> float:
    """Return test accuracy (%)."""
    model.eval()
    correct = total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        preds = model(inputs).argmax(dim=1)
        correct += preds.eq(targets).sum().item()
        total   += targets.size(0)
    return 100.0 * correct / total


def train_and_evaluate(
    lam: float,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    sparsity_threshold: float = 1e-2,
) -> dict:
    """
    Full training run for a given λ.

    Returns a result dict with keys:
      lambda, test_acc, sparsity, gate_values, history
    """
    print(f"\n{'='*60}")
    print(f"  Training with λ = {lam}")
    print(f"{'='*60}")

    train_loader, test_loader = get_cifar10_loaders(batch_size)

    model = SelfPruningNet(dropout=0.4).to(DEVICE)

    # Separate param groups: higher LR for gate scores to encourage faster pruning
    gate_params   = [p for n, p in model.named_parameters() if "gate_scores" in n]
    weight_params  = [p for n, p in model.named_parameters() if "gate_scores" not in n]

    optimizer = optim.AdamW([
        {"params": weight_params,  "lr": lr,        "weight_decay": weight_decay},
        {"params": gate_params,    "lr": lr * 2.0,  "weight_decay": 0.0},
    ])

    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {
        "train_loss": [], "ce_loss": [], "sp_loss": [],
        "test_acc": [], "sparsity": []
    }

    best_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        avg_total, avg_ce, avg_sp = train_one_epoch(
            model, train_loader, optimizer, lam, epoch, epochs
        )
        test_acc  = evaluate(model, test_loader)
        sparsity  = model.global_sparsity(sparsity_threshold)
        scheduler.step()

        history["train_loss"].append(avg_total)
        history["ce_loss"].append(avg_ce)
        history["sp_loss"].append(avg_sp)
        history["test_acc"].append(test_acc)
        history["sparsity"].append(sparsity * 100)

        if test_acc > best_acc:
            best_acc   = test_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        elapsed = time.time() - t0
        print(
            f"  Epoch [{epoch:3d}/{epochs}]  "
            f"loss={avg_total:.4f} (CE={avg_ce:.4f}, SP={avg_sp:.6f})  "
            f"acc={test_acc:.2f}%  sparsity={sparsity*100:.1f}%  "
            f"({elapsed:.1f}s)"
        )

    # Reload best checkpoint and get final gate distribution
    model.load_state_dict(best_state)
    model.to(DEVICE)
    final_acc      = evaluate(model, test_loader)
    final_sparsity = model.global_sparsity(sparsity_threshold)
    gate_values    = model.all_gate_values()

    print(f"\n  → Best Test Accuracy : {final_acc:.2f}%")
    print(f"  → Final Sparsity     : {final_sparsity*100:.2f}%")

    return {
        "lambda":      lam,
        "test_acc":    final_acc,
        "sparsity":    final_sparsity * 100,
        "gate_values": gate_values,
        "history":     history,
        "model":       model,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Visualisation helpers
# ══════════════════════════════════════════════════════════════════════════════

def plot_gate_distribution(result: dict, save_path: str = "gate_distribution.png"):
    """
    Plot histogram of gate values for the best model.
    A successful run shows a tall spike near 0 and a smaller cluster near 1.
    """
    gates = result["gate_values"]
    lam   = result["lambda"]
    sp    = result["sparsity"]
    acc   = result["test_acc"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(gates, bins=100, color="#2563EB", edgecolor="white",
            linewidth=0.3, alpha=0.85)

    ax.axvline(x=0.01, color="#DC2626", linestyle="--", linewidth=1.5,
               label="Pruning threshold (0.01)")

    ax.set_xlabel("Gate Value  σ(gate_score)", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title(
        f"Gate Value Distribution  |  λ={lam}  |  "
        f"Sparsity={sp:.1f}%  |  Acc={acc:.2f}%",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Gate distribution saved → {save_path}")


def plot_training_curves(results: list[dict], save_path: str = "training_curves.png"):
    """Plot test accuracy and sparsity over training epochs for all λ values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colours = ["#2563EB", "#16A34A", "#DC2626"]

    for i, res in enumerate(results):
        lam = res["lambda"]
        h   = res["history"]
        c   = colours[i % len(colours)]
        axes[0].plot(h["test_acc"],  label=f"λ={lam}", color=c, linewidth=2)
        axes[1].plot(h["sparsity"],  label=f"λ={lam}", color=c, linewidth=2)

    axes[0].set_title("Test Accuracy vs Epoch",  fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set_title("Sparsity Level vs Epoch", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Sparsity (%)")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Training curves saved → {save_path}")


def plot_tradeoff(results: list[dict], save_path: str = "lambda_tradeoff.png"):
    """Scatter plot: sparsity vs accuracy for different λ values."""
    fig, ax = plt.subplots(figsize=(7, 5))

    lambdas   = [r["lambda"]   for r in results]
    accs      = [r["test_acc"] for r in results]
    sparsities= [r["sparsity"] for r in results]

    colours = ["#2563EB", "#16A34A", "#DC2626"]
    for i, (lam, acc, sp) in enumerate(zip(lambdas, accs, sparsities)):
        ax.scatter(sp, acc, s=200, color=colours[i],
                   zorder=5, label=f"λ={lam}")
        ax.annotate(f"λ={lam}", (sp, acc),
                    textcoords="offset points", xytext=(8, 4), fontsize=10)

    ax.set_xlabel("Sparsity Level (%)", fontsize=13)
    ax.set_ylabel("Test Accuracy (%)",  fontsize=13)
    ax.set_title("Accuracy–Sparsity Trade-off vs λ",
                 fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Trade-off plot saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Self-Pruning Neural Network on CIFAR-10")
    parser.add_argument("--epochs",     type=int,   default=50,
                        help="Training epochs per λ value (default 50)")
    parser.add_argument("--batch-size", type=int,   default=128)
    parser.add_argument("--lr",         type=float, default=3e-3)
    parser.add_argument("--lambdas",    type=float, nargs="+",
                        default=[0.01, 0.1, 1.0],
                        help="Three λ values (low, medium, high)")
    parser.add_argument("--threshold",  type=float, default=1e-2,
                        help="Gate threshold for sparsity counting")
    args = parser.parse_args()

    assert len(args.lambdas) >= 3, "Please supply at least 3 λ values."

    print("\n" + "="*60)
    print("  Self-Pruning Neural Network  |  CIFAR-10")
    print(f"  Epochs={args.epochs}  Batch={args.batch_size}  LR={args.lr}")
    print(f"  λ values: {args.lambdas}")
    print("="*60)

    results = []
    for lam in args.lambdas:
        res = train_and_evaluate(
            lam           = lam,
            epochs        = args.epochs,
            batch_size    = args.batch_size,
            lr            = args.lr,
            sparsity_threshold = args.threshold,
        )
        results.append(res)

    # ── Find best model by accuracy ────────────────────────────────────────
    best_result = max(results, key=lambda r: r["test_acc"])

    # ── Plots ──────────────────────────────────────────────────────────────
    plot_gate_distribution(best_result, "gate_distribution.png")
    plot_training_curves(results,       "training_curves.png")
    plot_tradeoff(results,              "lambda_tradeoff.png")

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Lambda':>10}  {'Test Accuracy':>15}  {'Sparsity Level':>16}")
    print("  " + "-"*46)
    for r in results:
        marker = "  ← best" if r is best_result else ""
        print(f"  {r['lambda']:>10}  {r['test_acc']:>14.2f}%  {r['sparsity']:>15.2f}%{marker}")
    print("="*60)
    print("\n[INFO] All plots saved.  Training complete.")


if __name__ == "__main__":
    main()
