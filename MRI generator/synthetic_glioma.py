from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


DEFAULT_SHAPE = (64, 64, 64)
MODALITIES = ("T1", "T1CE", "T2", "FLAIR")


class SyntheticGliomaDataset(Dataset):
    """Generates realistic 3D multi-modal MRI volumes with irregular, multi-region gliomas."""

    def __init__(
        self,
        num_samples: int,
        shape: Sequence[int] = DEFAULT_SHAPE,
        seed: int = 42,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be greater than zero")

        normalized_shape = tuple(int(size) for size in shape)
        if len(normalized_shape) != 3 or any(size < 16 for size in normalized_shape):
            raise ValueError("shape must contain three dimensions, each at least 16")

        self.num_samples = int(num_samples)
        self.shape = normalized_shape
        self.seed = int(seed)

        axes = [torch.linspace(-1.0, 1.0, steps=size) for size in self.shape]
        self._grid = torch.meshgrid(*axes, indexing="ij")

        x_axis, y_axis, z_axis = self._grid
        brain_dist = (x_axis / 0.88).square() + (y_axis / 0.78).square() + (z_axis / 0.85).square()
        self._brain_mask = (brain_dist <= 1.0).to(torch.float32)

    def __len__(self) -> int:
        return self.num_samples

    def _generate_smooth_noise(
        self,
        generator: torch.Generator,
        coarse_size: int = 6,
    ) -> torch.Tensor:
        """ينشئ حقل تشويه ثلاثي الأبعاد ناعم لمنح الورم حواف عضوية غير منتظمة."""
        coarse = torch.randn(
            (1, 1, coarse_size, coarse_size, coarse_size),
            generator=generator,
            dtype=torch.float32,
        )
        smooth = F.interpolate(
            coarse,
            size=self.shape,
            mode="trilinear",
            align_corners=True,
        )
        return smooth.squeeze(0).squeeze(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.num_samples
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"sample index out of range: {idx}")

        generator = torch.Generator().manual_seed(self.seed + idx)
        label = idx % 2

        center = torch.rand(3, generator=generator) * 0.44 - 0.22
        base_radii = torch.rand(3, generator=generator) * 0.10 + 0.18

        base_distance = sum(
            ((axis - offset) / radius).square()
            for axis, offset, radius in zip(self._grid, center, base_radii)
        )

        warp_coarse = self._generate_smooth_noise(generator, coarse_size=5) * 0.22
        warp_fine = self._generate_smooth_noise(generator, coarse_size=10) * 0.10
        irregular_distance = torch.sqrt(base_distance + 1e-6) + warp_coarse + warp_fine

        edema_threshold = 1.18 if label == 1 else 1.05
        core_threshold = 0.78 if label == 1 else 0.72
        necrotic_threshold = 0.46 if label == 1 else 0.18

        edema_region = (irregular_distance <= edema_threshold).to(torch.float32) * self._brain_mask
        core_region = (irregular_distance <= core_threshold).to(torch.float32) * self._brain_mask
        necrotic_core = (irregular_distance <= necrotic_threshold).to(torch.float32) * self._brain_mask

        enhancing_rim = (core_region - necrotic_core).clamp(0.0, 1.0)
        peritumoral_edema = (edema_region - core_region).clamp(0.0, 1.0)

        x_axis, y_axis, z_axis = self._grid
        bias_field = 1.0 + 0.08 * torch.sin(1.5 * x_axis) * torch.cos(1.5 * y_axis) + 0.04 * z_axis
        base_tissue = (0.24 + 0.03 * x_axis + 0.02 * y_axis) * bias_field * self._brain_mask

        modality_offsets = (0.00, 0.03, 0.07, 0.09)

        if label == 0:
            edema_contrast = (-0.03, -0.02, 0.24, 0.28)
            rim_contrast = (0.06, 0.14, 0.28, 0.30)
            necrotic_contrast = (0.04, 0.10, 0.26, 0.28)
            texture_scale = 0.035
        else:
            edema_contrast = (-0.05, -0.04, 0.34, 0.40)
            rim_contrast = (0.05, 0.46, 0.24, 0.26)
            necrotic_contrast = (-0.12, -0.10, 0.36, 0.14)
            texture_scale = 0.065

        internal_texture = self._generate_smooth_noise(generator, coarse_size=14) * texture_scale

        channels = []
        for ch in range(4):
            bg_noise = torch.randn(self.shape, generator=generator) * 0.008 * (1.0 - self._brain_mask)
            tissue_noise = torch.randn(self.shape, generator=generator) * 0.022 * self._brain_mask

            tumor_signal = (
                peritumoral_edema * edema_contrast[ch]
                + enhancing_rim * rim_contrast[ch]
                + necrotic_core * necrotic_contrast[ch]
                + edema_region * internal_texture
            )

            image = (
                base_tissue
                + (modality_offsets[ch] * self._brain_mask)
                + tumor_signal
                + tissue_noise
                + bg_noise
            )
            channels.append(image.clamp(0.0, 1.0))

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

