from pathlib import Path
import random

import matplotlib.pyplot as plt
from synthetic_glioma import MODALITIES, get_dataloaders


def generate_preview_batch(num_images: int = 10) -> None:
    output_dir = Path(__file__).resolve().parent / "saved_images"
    output_dir.mkdir(exist_ok=True)

    base_seed = random.randint(0, 100_000)

    train_loader, _ = get_dataloaders(
        batch_size=num_images * 2,
        num_train_samples=num_images * 2,
        num_val_samples=4,
        seed=base_seed,
    )
    volumes, labels = next(iter(train_loader))

    indices_0 = (labels == 0).nonzero(as_tuple=True)[0].tolist()
    indices_1 = (labels == 1).nonzero(as_tuple=True)[0].tolist()

    for i in range(num_images):
        idx_0 = indices_0[i]
        idx_1 = indices_1[i]

        fig, axes = plt.subplots(2, 4, figsize=(15, 7))
        fig.suptitle(
            f"Synthetic Glioma Comparison #{i + 1} (Base Seed: {base_seed})",
            fontsize=14,
            fontweight="bold",
        )

        for row, (sample_idx, cls) in enumerate([(idx_0, 0), (idx_1, 1)]):
            vol = volumes[sample_idx]
            best_slice = vol[3].var(dim=(0, 1)).argmax().item()

            for col, modality in enumerate(MODALITIES):
                ax = axes[row, col]
                ax.imshow(vol[col, :, :, best_slice].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
                if row == 0:
                    ax.set_title(modality, fontsize=12)
                if col == 0:
                    ax.set_ylabel(f"Class {cls} (Slice {best_slice})", fontsize=11, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])

        save_path = output_dir / f"glioma_seed_{base_seed}_img_{i + 1:02d}.png"
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[{i + 1}/{num_images}] Saved: {save_path.name}")

    print(f"\nDone! All {num_images} images saved in: {output_dir}")


if __name__ == "__main__":
    generate_preview_batch(num_images=10)