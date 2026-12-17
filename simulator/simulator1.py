import torch

SCENARIOS = {
    "all":              [],
    "no_t1ce":          [1],
    "no_flair":         [3],
    "no_t1ce_no_flair": [1, 3],
}


def simulate_missing_scans(x, scenario):
    x_masked = x.clone()
    mask = torch.ones(x.shape[0], 4)
    for ch in SCENARIOS[scenario]:
        x_masked[:, ch] = 0
        mask[:, ch] = 0
    return x_masked, mask
