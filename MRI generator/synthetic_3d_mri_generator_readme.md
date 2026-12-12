# Synthetic 3D Multi-Modal Glioma MRI Generator

A lightweight, reproducible PyTorch dataset and visualization toolkit for generating synthetic 3D multi-modal brain MRI volumes (`T1`, `T1CE`, `T2`, `FLAIR`) with irregular, multi-region gliomas. Designed for rapid prototyping, sanity-checking 3D deep learning pipelines, and benchmarking classification models without requiring large external datasets.

---

## Key Features

- **4 MRI Modalities:** Generates 3D volumes across `T1`, `T1CE`, `T2`, and `FLAIR` channels (`(4, D, H, W)`).
- **Organic, Irregular Morphology:** Uses multi-scale 3D trilinear-interpolated noise fields to warp tumor boundaries into realistic, non-ellipsoidal shapes.
- **BraTS-Inspired Sub-Regions:** Simulates nested tumor compartments:
  - **Peritumoral Edema:** Hyperintense outer halo visible on `T2` and `FLAIR`.
  - **Enhancing Tumor Rim:** Bright contrast-enhancing ring on `T1CE` (prominent in high-grade tumors).
  - **Necrotic Core:** Hypointense central cavity on `T1`/`T1CE`.
- **Two Distinct Tumor Classes:**
  - **Class `0` (Low-Grade / Less Aggressive):** Homogeneous tumor mass, mild `T1CE` enhancement, minimal edema, and no central necrosis.
  - **Class `1` (High-Grade / Malignant):** Strong `T1CE` ring enhancement, dark necrotic core, and extensive `T2`/`FLAIR` edema.
- **Deterministic & Reproducible:** Uses per-sample seeded `torch.Generator` instances so outputs remain identical across runs and worker counts.

---

## Project Structure

```text
├── synthetic_glioma.py   # Core Dataset & DataLoader implementation
├── preview_glioma.py     # Script to generate and save 2D slice comparison grids
├── saved_images/         # Auto-generated directory containing preview PNGs
└── README.md
```

---

## Installation

1. **Create and activate a virtual environment (optional but recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. **Install required dependencies:**
   ```bash
   python -m pip install torch matplotlib
   ```

---

## Usage

### 1. Using the DataLoaders in Your Training Pipeline

Import `get_dataloaders` from `synthetic_glioma.py` to feed 3D tensors directly into any PyTorch 3D model (e.g., 3D CNN, 3D ResNet, MONAI networks):

```python
from synthetic_glioma import get_dataloaders

train_loader, val_loader = get_dataloaders(
    batch_size=8,
    num_train_samples=800,
    num_val_samples=200,
    shape=(64, 64, 64),
    seed=42,
    num_workers=0,
)

for volumes, labels in train_loader:
    # volumes shape: (batch_size, 4, 64, 64, 64) -> [T1, T1CE, T2, FLAIR]
    # labels shape:  (batch_size,) -> 0 (Low-Grade) or 1 (High-Grade)
    pass
```

### 2. Generating Visual Previews

Run `preview_glioma.py` to automatically select the highest-contrast axial slice per volume and save **10 side-by-side comparison images** (Class `0` vs. Class `1` across all 4 modalities) into `saved_images/`:

```bash
python preview_glioma.py
```

---

## Data Specifications

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Input Tensor Shape** | `(4, 64, 64, 64)` | `(Channels, Depth, Height, Width)` configurable via `shape` |
| **Channel Order** | `("T1", "T1CE", "T2", "FLAIR")` | Standard multi-parametric brain MRI sequence order |
| **Voxel Value Range** | `[0.0, 1.0]` | Normalized `torch.float32` intensities |
| **Target Labels** | `0` or `1` (`torch.long`) | Balanced binary classification (`idx % 2`) |

---

## How It Works Under the Hood

1. **Anatomical Brain Mask & Bias Field:** A 3D ellipsoidal mask isolates brain tissue from background noise, modulated by a smooth sinusoidal MRI bias field.
2. **Multi-Scale Warping:** Coarse (`5³`) and fine (`10³`) Gaussian noise grids are upsampled via trilinear interpolation to perturb radial distances, creating organic tumor borders.
3. **Modality-Specific Contrast Profiles:** Each tumor sub-region (edema, enhancing rim, necrotic core) applies distinct intensity offsets per MRI sequence alongside internal tissue heterogeneity and scanner noise.