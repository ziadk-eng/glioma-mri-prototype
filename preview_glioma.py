import matplotlib.pyplot as plt
from data import MODALITIES, get_dataloaders


def main() -> None:
    # سحب دفعة واحدة تحتوي على عينات من الفئتين
    train_loader, _ = get_dataloaders(batch_size=4, num_train_samples=10, num_val_samples=4)
    volumes, labels = next(iter(train_loader))

    # اختيار أول عينة من Class 0 وأول عينة من Class 1
    idx_0 = (labels == 0).nonzero(as_tuple=True)[0][0].item()
    idx_1 = (labels == 1).nonzero(as_tuple=True)[0][0].item()

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    fig.suptitle("Synthetic Glioma Comparison: Class 0 vs Class 1", fontsize=14, fontweight="bold")

    for row, (sample_idx, cls) in enumerate([(idx_0, 0), (idx_1, 1)]):
        vol = volumes[sample_idx]
        # اختيار الشريحة الأفقية الأكثر وضوحاً للورم (أعلى تباين في قناة FLAIR)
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

    plt.tight_layout()
    plt.savefig("glioma_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved: glioma_comparison.png")
    plt.show()


if __name__ == "__main__":
    main()