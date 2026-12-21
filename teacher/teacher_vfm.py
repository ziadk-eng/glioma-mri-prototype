from _future_ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherVFM(nn.Module):
    def _init_(
        self,
        num_classes: int = 2,
        feat_dim: int = 256,
        backbone: nn.Module | None = None,
        dropout: float = 0.2,
    ) -> None:
        super()._init_()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.use_custom_backbone = backbone is not None

        if self.use_custom_backbone:
            self.backbone = backbone
        else:
            self.encoder = nn.Sequential(
                nn.Conv3d(4, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(32),
                nn.SiLU(inplace=True),
                nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(64),
                nn.SiLU(inplace=True),
                nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(128),
                nn.SiLU(inplace=True),
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(),
            )

        self.proj = nn.Sequential(
            nn.LazyLinear(feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x_full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x_full.ndim != 5 or x_full.shape[1] != 4:
            raise ValueError(f"Expected shape (B, 4, D, H, W), got {tuple(x_full.shape)}")

        if self.use_custom_backbone:
            raw = self.backbone(x_full)
            if isinstance(raw, (tuple, list)):
                raw = raw[-1]
            if raw.ndim > 2:
                raw = F.adaptive_avg_pool3d(raw, 1).flatten(1)
            feats = self.proj(raw)
        else:
            feats = self.proj(self.encoder(x_full))

        logits = self.head(feats)
        return logits, feats


def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        x_full = batch["x_full"]
        y = batch["y"]
        return x_full, y
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]
    raise ValueError("Expected batch as (x_full, y) or dict with 'x_full' and 'y'.")


def train_teacher_epoch(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str = "cpu",
    criterion: nn.Module | None = None,
    grad_clip: float | None = 1.0,
) -> dict[str, float]:
    device = torch.device(device)
    model.to(device)
    model.train()
    criterion = criterion or nn.CrossEntropyLoss()

    total_loss, correct, total = 0.0, 0, 0

    for batch in loader:
        x_full, y = _unpack_batch(batch)
        x_full = x_full.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x_full)
        loss = criterion(logits, y)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss encountered during teacher training.")

        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += batch_size

    denom = max(total, 1)
    return {"loss": total_loss / denom, "acc": correct / denom}


@torch.no_grad()
def evaluate_teacher(
    model: nn.Module,
    loader: Any,
    device: torch.device | str = "cpu",
    criterion: nn.Module | None = None,
) -> dict[str, float]:
    device = torch.device(device)
    model.to(device)
    model.eval()
    criterion = criterion or nn.CrossEntropyLoss()

    total_loss, correct, total = 0.0, 0, 0

    for batch in loader:
        x_full, y = _unpack_batch(batch)
        x_full = x_full.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long()

        logits, _ = model(x_full)
        loss = criterion(logits, y)

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += batch_size

    denom = max(total, 1)
    return {"loss": total_loss / denom, "acc": correct / denom}


def save_teacher_checkpoint(
    model: TeacherVFM,
    path: str | Path,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "feat_dim": model.feat_dim,
        "epoch": epoch,
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, target)
    return target


def load_teacher_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    backbone: nn.Module | None = None,
) -> TeacherVFM:
    checkpoint = torch.load(Path(path), map_location=device)
    model = TeacherVFM(
        num_classes=checkpoint.get("num_classes", 2),
        feat_dim=checkpoint.get("feat_dim", 256),
        backbone=backbone,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model


if _name_ == "_main_":
    model = TeacherVFM(num_classes=2, feat_dim=256)
    x = torch.randn(2, 4, 64, 64, 64)
    logits, feats = model(x)
  print("OK -> logits:", tuple(logits.shape), "feats:", tuple(feats.shape))
    print("OK -> logits:", tuple(logits.shape), "feats:", tuple(feats.shape))
