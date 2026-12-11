"""Generate small, synthetic four-modality MRI volumes for prototype work.

These volumes are deliberately simplified and are not clinical MRI data.
The label-linked signal is a toy pattern for checking a model pipeline, not a
biological or diagnostic claim about IDH status.
"""

from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset


DEFAULT_SHAPE = (64, 64, 64)
MODALITIES = ("T1", "T1CE", "T2", "FLAIR")


class SyntheticGliomaDataset(Dataset):
    """Create deterministic toy MRI volumes with binary IDH labels.

    Each item is ``(volume, label)`` where ``volume`` has shape
    ``(4, depth, height, width)`` and channels follow ``MODALITIES``.
    Samples are generated on demand, so the full dataset is not held in RAM.

    Args:
        num_samples: Number of volumes in the dataset.
        shape: Three spatial dimensions. Defaults to a 64-cube.
        seed: Base seed; a sample is reproducible for a given seed and index.
    """

    def __init__(
        self,
        num_samples: int,
        shape: Sequence[int] = DEFAULT_SHAPE,
        seed: int = 42,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be greater than zero")

        normalized_shape = tuple(int(size) for size in shape)
        if len(normalized_shape) != 3 or any(size < 8 for size in normalized_shape):
            raise ValueError("shape must contain three dimensions, each at least 8")

        self.num_samples = int(num_samples)
        self.shape = normalized_shape
        self.seed = int(seed)

        axes = [torch.linspace(-1.0, 1.0, steps=size) for size in self.shape]
        self._grid = torch.meshgrid(*axes, indexing="ij")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.num_samples
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"sample index out of range: {idx}")

        generator = torch.Generator().manual_seed(self.seed + idx)
        label = idx % 2  # Balanced classes without storing labels in memory.

        center = torch.rand(3, generator=generator) * 0.4 - 0.2
        radii = torch.rand(3, generator=generator) * 0.12 + 0.20
        distance = sum(
            ((axis - offset) / radius).square()
            for axis, offset, radius in zip(self._grid, center, radii)
        )
        tumor = distance <= 1.0
        tumor_float = tumor.to(torch.float32)

        # Smooth background variation makes the volumes less like flat masks.
        x_axis, y_axis, z_axis = self._grid
        background = 0.22 + 0.045 * x_axis + 0.03 * y_axis + 0.02 * z_axis
        modality_offsets = (0.00, 0.035, 0.065, 0.085)

        # A deliberately artificial contrast pattern gives a tiny prototype
        # model something learnable. It does not encode real MRI biology.
        contrast_profiles = (
            (0.20, 0.27, 0.31, 0.35),  # toy label 0
            (0.15, 0.20, 0.39, 0.44),  # toy label 1
        )
        profile = contrast_profiles[label]
        texture_scale = 0.075 if label == 0 else 0.035

        channels = []
        for channel, offset in enumerate(modality_offsets):
            noise = torch.randn(self.shape, generator=generator) * 0.025
            tumor_texture = (
                torch.randn(self.shape, generator=generator)
                * texture_scale
                * tumor_float
            )
            image = (
                background
                + offset
                + tumor_float * profile[channel]
                + tumor_texture
                + noise
            )
            channels.append(image.clamp_(0.0, 1.0))

        volume = torch.stack(channels, dim=0).to(torch.float32)
        target = torch.tensor(label, dtype=torch.long)
        return volume, target


def get_dataloaders(
    batch_size: int,
    num_train_samples: int = 800,
    num_val_samples: int = 200,
    shape: Sequence[int] = DEFAULT_SHAPE,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Build reproducible train and validation loaders for the prototype."""

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    train_dataset = SyntheticGliomaDataset(
        num_samples=num_train_samples,
        shape=shape,
        seed=seed,
    )
    val_dataset = SyntheticGliomaDataset(
        num_samples=num_val_samples,
        shape=shape,
        seed=seed + num_train_samples + 1,
    )
    shuffle_generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=shuffle_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader

