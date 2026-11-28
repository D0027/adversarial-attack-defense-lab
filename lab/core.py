"""Model, attacks and loaders for the Adversarial Attack & Defense Lab (CPU-friendly)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps

ART = Path(__file__).resolve().parent.parent / "artifacts"
REQUIRED = ["config.json", "results.json", "standard_resnet18_fp16.pt", "robust_resnet18_fp16.pt",
            "samples.npz", "robustness_curves.csv", "tradeoff.csv", "transfer.csv", "flip_eps.csv",
            "history_standard.csv", "history_robust.csv"]
FLIP_GRID = (0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16)

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


class Net(nn.Module):
    """ResNet-18 with input normalisation inside, so attacks work on raw [0, 1] pixels."""

    def __init__(self, n: int = 6):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.m = torchvision.models.resnet18(weights=None, num_classes=n)

    def forward(self, x):
        return self.m((x - self.mean) / self.std)


def artifacts_missing() -> list[str]:
    return [f for f in REQUIRED if not (ART / f).exists()]


def load_model(name: str) -> Net:
    net = Net()
    sd = torch.load(ART / f"{name}_resnet18_fp16.pt", map_location="cpu")
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    net.load_state_dict(sd)
    return net.eval()


def pil_to_array(img: Image.Image, size: int = 96) -> np.ndarray:
    """Any PIL image -> uint8 array (3, size, size), centre-cropped and resized."""
    img = ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), (size, size), method=Image.Resampling.BICUBIC)
    return np.asarray(img).transpose(2, 0, 1).copy()


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return F.softmax(model(x), 1).cpu().numpy()


def _grad(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x.clone().requires_grad_(True)
    g, = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return g


def attack(model: nn.Module, x: torch.Tensor, y: int, kind: str, eps: float, steps: int = 10) -> torch.Tensor:
    """FGSM or PGD (random start, step 2.5*eps/steps). x in [0,1], eps in pixel units (e.g. 4/255)."""
    model.eval()
    if eps <= 0:
        return x.clone()
    yt = torch.as_tensor([int(y)])
    if kind == "FGSM":
        return (x + eps * _grad(model, x, yt).sign()).clamp(0, 1).detach()
    torch.manual_seed(0)  # deterministic demo: same settings -> same picture
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    alpha = 2.5 * eps / steps
    for _ in range(steps):
        xa = xa.detach() + alpha * _grad(model, xa, yt).sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()


def min_flip(model: nn.Module, x: torch.Tensor, y: int, grid=FLIP_GRID, steps: int = 10) -> float | None:
    """Smallest eps (in /255 units) on the grid at which PGD flips the prediction; None if never."""
    if int(predict(model, x).argmax()) != int(y):
        return 0.0
    for g in grid:
        xa = attack(model, x, y, "PGD", g / 255, steps)
        if int(predict(model, xa).argmax()) != int(y):
            return float(g)
    return None


# ── numpy-in / numpy-out helpers used by the Streamlit app ────────────────────
def _t(arr: np.ndarray) -> torch.Tensor:
    """(3,H,W) float array in [0,1] -> (1,3,H,W) tensor."""
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)


def predict_np(model: nn.Module, img01: np.ndarray) -> np.ndarray:
    return predict(model, _t(img01))[0]


def attack_np(model: nn.Module, img01: np.ndarray, y: int, kind: str, eps255: float, steps: int = 10) -> np.ndarray:
    """eps in /255 units. Returns the adversarial image as (3,H,W) float32 in [0,1]."""
    return attack(model, _t(img01), y, kind, eps255 / 255, steps)[0].numpy()


def saliency_np(model: nn.Module, img01: np.ndarray, y: int) -> np.ndarray:
    """Input-gradient saliency, (H,W) in [0,1]."""
    model.eval()
    x = _t(img01).requires_grad_(True)
    g, = torch.autograd.grad(F.cross_entropy(model(x), torch.as_tensor([int(y)])), x)
    s = g.abs().amax(1)[0]
    return (s / (s.max() + 1e-8)).detach().numpy()


def min_flip_np(model: nn.Module, img01: np.ndarray, y: int, grid=FLIP_GRID, steps: int = 10) -> float | None:
    return min_flip(model, _t(img01), y, grid, steps)