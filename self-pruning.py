"""
Self-Pruning Neural Network on CIFAR-10
Tredence AI Engineering Case Study
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# ─── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ─── Part 1: PrunableLinear Layer ──────────────────────────────────────────────
class PrunableLinear(nn.Module):
    """
    Custom linear layer with learnable gates.
    Each weight has a corresponding gate_score; sigmoid(gate_score) ∈ (0,1).
    pruned_weight = weight * sigmoid(gate_score)
    When gate → 0, that weight is effectively pruned.
    """
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Learnable gate scores — same shape as weight
        # Init to small positive → sigmoid ≈ 0.5 (half-open gates initially)
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        # Init weights with kaiming, gate_scores small random
        nn.init.kaiming_uniform_(self.weight, a=0.01)
        nn.init.uniform_(self.gate_scores, -1.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gates ∈ (0, 1) via sigmoid — gradients flow through sigmoid to gate_scores
        gates = torch.sigmoid(self.gate_scores)

        # Element-wise multiply: prune weak weights
        pruned_weights = self.weight * gates

        # Standard linear transform — F.linear handles batched matmul
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached)."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity(self, threshold: float = 0.1) -> float:
        """Fraction of weights whose gate < threshold."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()


# ─── Neural Network ────────────────────────────────────────────────────────────
class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (32x32x3 = 3072 input).
    All linear layers are PrunableLinear.
    """
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            PrunableLinear(3072, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            PrunableLinear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            PrunableLinear(256, 128),
            nn.ReLU(),
            PrunableLinear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(self.flatten(x))

    def prunable_layers(self):
        """Yield all PrunableLinear layers."""
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of all gate values across all prunable layers."""
        total = torch.tensor(0.0, device=device)
        for layer in self.prunable_layers():
            total = total + torch.sigmoid(layer.gate_scores).sum()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of all weights pruned across the whole network."""
        below, total = 0, 0
        for layer in self.prunable_layers():
            gates = layer.get_gates()
            below += (gates < threshold).sum().item()
            total += gates.numel()
        return below / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Collect all gate values as a flat numpy array."""
        vals = []
        for layer in self.prunable_layers():
            vals.append(layer.get_gates().cpu().numpy().ravel())
        return np.concatenate(vals)


# ─── Data Loading ──────────────────────────────────────────────────────────────
def get_dataloaders(batch_size: int = 128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    train_ds = torchvision.datasets.CIFAR10(root="./data", train=True,
                                            download=True, transform=transform)
    test_ds  = torchvision.datasets.CIFAR10(root="./data", train=False,
                                            download=True, transform=transform)
    train_dl = DataLoader(train_ds, batch_size=batch_size,
                          shuffle=True, num_workers=2, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=256,
                          shuffle=False, num_workers=2, pin_memory=True)
    return train_dl, test_dl


# ─── Training ──────────────────────────────────────────────────────────────────
def train(lam: float, epochs: int = 15, lr: float = 1e-3) -> dict:
    """Train a self-pruning network with sparsity weight λ."""
    print(f"\n{'='*50}")
    print(f"  Training with λ = {lam}")
    print(f"{'='*50}")

    train_dl, test_dl = get_dataloaders()
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        running_ce = running_sp = 0.0

        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()

            logits = model(xb)
            ce_loss = F.cross_entropy(logits, yb)
            sp_loss = model.sparsity_loss()

            # ── Total Loss ──
            loss = ce_loss + lam * sp_loss
            loss.backward()
            optimizer.step()

            running_ce += ce_loss.item()
            running_sp += sp_loss.item()

        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            acc = evaluate(model, test_dl)
            sparsity = model.overall_sparsity()
            print(f"  Epoch {epoch:>2} | CE: {running_ce/len(train_dl):.3f} "
                  f"| Sparsity Loss: {running_sp/len(train_dl):.1f} "
                  f"| Test Acc: {acc:.2%} | Pruned: {sparsity:.2%}")

    # Final evaluation
    final_acc = evaluate(model, test_dl)
    final_sparsity = model.overall_sparsity()
    gate_values = model.all_gate_values()

    print(f"\n  ✓ Final Test Accuracy : {final_acc:.2%}")
    print(f"  ✓ Final Sparsity Level: {final_sparsity:.2%}")

    return {
        "lambda": lam,
        "accuracy": final_acc,
        "sparsity": final_sparsity,
        "gate_values": gate_values,
        "model": model,
    }


def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total   += yb.size(0)
    return correct / total


# ─── Plotting ──────────────────────────────────────────────────────────────────
def plot_gate_distribution(results: list[dict]):
    """
    Plot gate value distributions for all λ experiments.
    A successful run shows a large spike near 0 (pruned) + a cluster away from 0 (active).
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        gates = res["gate_values"]
        ax.hist(gates, bins=60, color="steelblue", edgecolor="white", alpha=0.85)
        ax.axvline(0.01, color="red", linestyle="--", linewidth=1.2, label="Prune threshold")
        ax.set_title(
            f"λ = {res['lambda']}\n"
            f"Acc: {res['accuracy']:.2%} | Sparsity: {res['sparsity']:.2%}",
            fontsize=11
        )
        ax.set_xlabel("Gate Value")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)

    plt.suptitle("Gate Value Distributions — Self-Pruning Network", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig("gate_distributions.png", dpi=150, bbox_inches="tight")
    print("\nPlot saved → gate_distributions.png")
    plt.show()


def print_results_table(results: list[dict]):
    print("\n" + "="*52)
    print(f"{'Lambda':<12} {'Test Accuracy':<18} {'Sparsity Level (%)'}")
    print("="*52)
    for r in results:
        print(f"{r['lambda']:<12} {r['accuracy']:<18.2%} {r['sparsity']:.2%}")
    print("="*52)


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Three λ values: low / medium / high
    lambdas = [1e-4, 1e-3, 1e-2]
    results = [train(lam=lam, epochs=15) for lam in lambdas ]

    print_results_table(results)
    plot_gate_distribution(results)