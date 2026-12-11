# Glioma MRI Prototype: Synthetic Data Module

This repository implements the first module in the seven-member prototype
plan: **Synthetic Data Engineer**. It creates small, deterministic 3D volumes
so the team can exercise the model pipeline before real MRI data is available.

## What it provides

- `SyntheticGliomaDataset`, a PyTorch dataset that generates one volume at a
  time with shape `(4, 64, 64, 64)` by default.
- Channel order: `T1`, `T1CE`, `T2`, `FLAIR`.
- Binary toy labels (`0` or `1`) with balanced classes.
- `get_dataloaders(batch_size)`, which returns train and validation loaders.

All volumes and label-linked contrast patterns are synthetic and simplified.
They are not patient data, do not model validated IDH biology, and must not be
used for clinical decisions or clinical performance claims.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Example

```python
from data import get_dataloaders

train_loader, val_loader = get_dataloaders(
    batch_size=2,
    num_train_samples=8,
    num_val_samples=4,
)

volumes, labels = next(iter(train_loader))
print(volumes.shape)  # (2, 4, 64, 64, 64)
print(labels.shape)   # (2,)
```

The loader accepts optional `num_train_samples`, `num_val_samples`, `shape`,
`seed`, and `num_workers` arguments. Samples are generated on demand rather
than stored as one large tensor.

## Integration contract

Each batch has shape `(batch, 4, depth, height, width)`, with channels ordered
as `[T1, T1CE, T2, FLAIR]`. Once the team has an approved real dataset, the
data module can be replaced while keeping this tensor contract for downstream
modules.

## Scope

This repo contains only the first assigned module. The simulator, teacher,
LoRA student, training, evaluation, and interactive demo modules are not part
of this first deliverable.

