from __future__ import annotations

import importlib
import inspect
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

# ---------------------------------------------------------------------------
# Path setup & "MRI generator" integration
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
MRI_GENERATOR_DIR = REPO_ROOT / "MRI generator"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(MRI_GENERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(MRI_GENERATOR_DIR))

from synthetic_glioma import MODALITIES, SyntheticGliomaDataset  # noqa: E402

CHANNEL_NAMES: tuple[str, ...] = tuple(MODALITIES)  # ("T1", "T1CE", "T2", "FLAIR")
IDH_LABELS: dict[int, str] = {
    0: "IDH-Mutant (Low-Grade)",
    1: "IDH-Wildtype (High-Grade)",
}

BG_PRESETS: dict[str, tuple[str, str]] = {
    "Obsidian Cyber (Default)": ("#0f1f3d", "#060b14"),
    "Deep Teal MedTech": ("#083344", "#041418"),
    "Midnight Violet": ("#1e1b4b", "#0b0719"),
    "Carbon Slate": ("#18181b", "#09090b"),
}


# ---------------------------------------------------------------------------
# Teammate module imports with automatic mock fallbacks & signature adapters
# ---------------------------------------------------------------------------
TEAMMATE_MODULES: tuple[str, ...] = (
    "simulator.simulator",
    "evaluation.eval",
    "student.student_lora",
    "teacher.teacher",
)


def reload_team_modules() -> None:
    """Reload teammate modules so newly added implementations are picked up immediately."""
    for mod_name in TEAMMATE_MODULES:
        if mod_name in sys.modules:
            try:
                importlib.reload(sys.modules[mod_name])
            except Exception:
                sys.modules.pop(mod_name, None)
    try:
        st.cache_resource.clear()
        st.cache_data.clear()
    except Exception:
        pass


def _find_checkpoint_file(preferred_keywords: tuple[str, ...]) -> Path | None:
    """Search common project folders for saved model weights."""
    search_dirs = (
        REPO_ROOT / "checkpoints",
        REPO_ROOT / "weights",
        REPO_ROOT / "models",
        REPO_ROOT / "training",
        REPO_ROOT / "student",
        REPO_ROOT / "teacher",
    )
    exts = ("*.pt", "*.pth", "*.ckpt", "*.safetensors")
    candidates: list[Path] = []
    for folder in search_dirs:
        if folder.is_dir():
            for ext in exts:
                candidates.extend(folder.rglob(ext))
    if not candidates:
        return None
    for kw in preferred_keywords:
        for path in candidates:
            if kw in path.name.lower():
                return path
    return candidates[0]


def _load_simulator() -> tuple[Any, bool, str, str | None]:
    try:
        module = importlib.import_module("simulator.simulator")
        fn = getattr(module, "simulate_missing_scans", None)
        if callable(fn):
            return fn, False, "simulator.simulator.simulate_missing_scans", None
    except Exception as exc:
        return _mock_simulate_missing_scans, True, "mock_fallback", f"simulator.simulator: {exc}"
    return _mock_simulate_missing_scans, True, "mock_fallback", None


def _load_predictor(preferred_backend: str = "auto") -> tuple[Any, bool, str, str | None]:
    if preferred_backend == "teacher":
        order = ("teacher.teacher", "evaluation.eval", "student.student_lora")
    elif preferred_backend == "student":
        order = ("student.student_lora", "evaluation.eval", "teacher.teacher")
    else:
        order = ("evaluation.eval", "student.student_lora", "teacher.teacher")

    errors: list[str] = []
    for mod_path in order:
        try:
            module = importlib.import_module(mod_path)
            fn = getattr(module, "predict_with_uncertainty", None)
            if callable(fn):
                return fn, False, f"{mod_path}.predict_with_uncertainty", None
        except Exception as exc:
            errors.append(f"{mod_path}: {exc}")
            continue
    return _mock_predict_with_uncertainty, True, "mock_fallback", "; ".join(errors) if errors else None


def _instantiate_model_obj(obj: Any, keywords: tuple[str, ...]) -> Any:
    """Instantiate a teammate model/loader, passing a discovered checkpoint if required."""
    try:
        sig = inspect.signature(obj)
        required_params = [
            p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        if required_params:
            ckpt = _find_checkpoint_file(keywords)
            if ckpt is not None:
                model = obj(str(ckpt))
            else:
                model = obj()
        else:
            model = obj()
    except TypeError:
        model = obj()

    if hasattr(model, "eval") and callable(model.eval):
        model.eval()
    return model


def _load_model(preferred_backend: str = "auto") -> tuple[Any, str, str | None]:
    student_candidates = (
        ("student.student_lora", "load_student_model", ("student", "lora")),
        ("student.student_lora", "StudentLoRA", ("student", "lora")),
    )
    teacher_candidates = (
        ("teacher.teacher", "load_teacher_model", ("teacher",)),
        ("teacher.teacher", "TeacherModel", ("teacher",)),
    )
    if preferred_backend == "teacher":
        candidates = teacher_candidates + student_candidates
    else:
        candidates = student_candidates + teacher_candidates

    errors: list[str] = []
    for mod_path, attr, keywords in candidates:
        try:
            module = importlib.import_module(mod_path)
            obj = getattr(module, attr, None)
            if callable(obj):
                model = _instantiate_model_obj(obj, keywords)
                return model, f"{mod_path}.{attr}", None
        except Exception as exc:
            errors.append(f"{mod_path}.{attr}: {exc}")
            continue
    return None, "none", "; ".join(errors) if errors else None


def _call_simulator(simulate_fn: Any, x_full: torch.Tensor, scenario: str) -> torch.Tensor:
    """Call teammate or mock simulate_missing_scans with signature adaptation."""
    missing_list: list[str] = []
    if "t1ce" in scenario:
        missing_list.append("T1CE")
    if "flair" in scenario:
        missing_list.append("FLAIR")

    try:
        sig = inspect.signature(simulate_fn)
        params = list(sig.parameters.keys())
        if "missing_modalities" in params:
            out = simulate_fn(x_full, missing_modalities=missing_list)
        elif "drop_channels" in params:
            out = simulate_fn(x_full, drop_channels=missing_list)
        elif "scenario" in params or len(params) >= 2:
            out = simulate_fn(x_full, scenario)
        else:
            out = simulate_fn(x_full)
    except Exception:
        out = simulate_fn(x_full, scenario)

    if isinstance(out, tuple):
        out = out[0]
    return out


def _call_predictor(predict_fn: Any, model: Any, x_masked: torch.Tensor, n_passes: int) -> Any:
    """Call teammate or mock predict_with_uncertainty with signature adaptation."""
    try:
        sig = inspect.signature(predict_fn)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        for pass_key in ("n_passes", "num_passes", "mc_passes", "n_samples", "num_samples"):
            if pass_key in params:
                kwargs[pass_key] = n_passes
                break
        if "model" in params and ("x_masked" in params or "x" in params or len(params) >= 2):
            return predict_fn(model, x_masked, **kwargs)
        if len(params) == 1:
            return predict_fn(x_masked, **kwargs)
        return predict_fn(model, x_masked, **kwargs)
    except TypeError:
        try:
            return predict_fn(model, x_masked)
        except TypeError:
            return predict_fn(x_masked)


def _mock_simulate_missing_scans(x: torch.Tensor, scenario: str) -> torch.Tensor:
    """Zero out dropped MRI channels according to scenario."""
    x_masked = x.clone()
    sc = (scenario or "all").lower()
    if "t1ce" in sc:
        x_masked[:, 1] = 0.0
    if "flair" in sc:
        x_masked[:, 3] = 0.0
    return x_masked


def _mock_predict_with_uncertainty(
    model: Any,
    x_masked: torch.Tensor,
    n_passes: int = 5,
) -> dict[str, Any]:
    """Deterministic-yet-stochastic mock MC-dropout inference based on volume intensities."""
    del model
    vol = x_masked[0]  # (4, 64, 64, 64)

    t1 = vol[0]
    t1ce = vol[1]
    t2 = vol[2]
    flair = vol[3]

    t1ce_present = float(t1ce.abs().sum()) > 1e-3
    flair_present = float(flair.abs().sum()) > 1e-3

    t1ce_peak = float(torch.quantile(t1ce.flatten(), 0.995)) if t1ce_present else 0.0
    flair_peak = float(torch.quantile(flair.flatten(), 0.99)) if flair_present else 0.0
    t2_peak = float(torch.quantile(t2.flatten(), 0.99))
    t1_mean = float(t1.mean())

    t1ce_term = 14.0 * (t1ce_peak - 0.41) if t1ce_present else -0.45
    flair_term = 4.0 * (flair_peak - 0.48) if flair_present else 0.0
    t2_term = 2.0 * (t2_peak - 0.48)
    base_logit = t1ce_term + flair_term + t2_term - 0.4 * t1_mean

    missing_count = int(not t1ce_present) + int(not flair_present)
    noise_std = 0.08 + 0.22 * missing_count
    if missing_count > 0:
        base_logit *= 0.55 if missing_count == 1 else 0.25

    seed_val = int((float(vol.sum()) * 1000.0) % 100000) + missing_count * 97
    rng = np.random.default_rng(seed_val)
    pass_logits = base_logit + rng.normal(0.0, noise_std, size=max(1, int(n_passes)))
    pass_probs = 1.0 / (1.0 + np.exp(-pass_logits))

    prob_wildtype = float(np.mean(pass_probs))
    prob_mutant = float(1.0 - prob_wildtype)
    uncertainty = float(np.std(pass_probs))
    pred_class = 1 if prob_wildtype >= 0.5 else 0
    confidence = max(prob_wildtype, prob_mutant)

    return {
        "pred_class": pred_class,
        "pred_label": IDH_LABELS[pred_class],
        "confidence": confidence,
        "prob_idh_mutant": prob_mutant,
        "prob_idh_wildtype": prob_wildtype,
        "uncertainty": uncertainty,
    }


def _normalize_prediction(raw: Any) -> dict[str, Any]:
    """Normalize teammate predict_with_uncertainty outputs into a standard dict."""
    if isinstance(raw, dict):
        probs_seq = raw.get("probs", raw.get("probabilities"))
        if probs_seq is not None and "prob_idh_wildtype" not in raw:
            arr = (
                probs_seq.detach().cpu().flatten().numpy()
                if isinstance(probs_seq, torch.Tensor)
                else np.asarray(probs_seq).flatten()
            )
            prob_w = float(arr[1]) if len(arr) > 1 else float(arr[0])
            prob_m = float(arr[0]) if len(arr) > 1 else float(1.0 - prob_w)
            pred_class = int(raw.get("pred_class", raw.get("prediction", 1 if prob_w >= 0.5 else 0)))
        else:
            pred_class = int(
                raw.get(
                    "pred_class",
                    raw.get("prediction", 1 if raw.get("prob_idh_wildtype", 0.5) >= 0.5 else 0),
                )
            )
            prob_w = float(
                raw.get(
                    "prob_idh_wildtype",
                    raw.get("confidence", 0.5) if pred_class == 1 else 1.0 - raw.get("confidence", 0.5),
                )
            )
            prob_m = float(raw.get("prob_idh_mutant", 1.0 - prob_w))
        conf = float(raw.get("confidence", max(prob_w, prob_m)))
        unc = float(raw.get("uncertainty", raw.get("std", 0.0)))
        return {
            "pred_class": pred_class,
            "pred_label": str(raw.get("pred_label", IDH_LABELS[pred_class])),
            "confidence": conf,
            "prob_idh_mutant": prob_m,
            "prob_idh_wildtype": prob_w,
            "uncertainty": unc,
        }
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        first = raw[0]
        unc = float(raw[1])
        if isinstance(first, torch.Tensor):
            probs = first.detach().cpu().flatten().numpy()
            prob_w = float(probs[1]) if len(probs) > 1 else float(probs[0])
        elif isinstance(first, np.ndarray):
            probs = first.flatten()
            prob_w = float(probs[1]) if len(probs) > 1 else float(probs[0])
        else:
            prob_w = float(first)
        pred_class = 1 if prob_w >= 0.5 else 0
        prob_m = 1.0 - prob_w
        return {
            "pred_class": pred_class,
            "pred_label": IDH_LABELS[pred_class],
            "confidence": max(prob_w, prob_m),
            "prob_idh_mutant": prob_m,
            "prob_idh_wildtype": prob_w,
            "uncertainty": unc,
        }
    raise ValueError(f"Unsupported prediction output format: {type(raw)}")


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _get_sample_volume(
    sample_idx: int = 1,
    shape: tuple[int, int, int] = (64, 64, 64),
) -> tuple[torch.Tensor, int]:
    """Load a reproducible (1, 4, 64, 64, 64) volume from SyntheticGliomaDataset."""
    dataset = SyntheticGliomaDataset(num_samples=max(8, sample_idx + 2), shape=shape, seed=42)
    vol, target = dataset[sample_idx]
    if vol.shape != (4, 64, 64, 64):
        vol = torch.nn.functional.interpolate(
            vol.unsqueeze(0), size=(64, 64, 64), mode="trilinear", align_corners=False
        ).squeeze(0)
    return vol.unsqueeze(0), int(target.item())


@st.cache_resource(show_spinner=False)
def _get_cached_model(preferred_backend: str = "auto") -> tuple[Any, str, str | None]:
    return _load_model(preferred_backend=preferred_backend)


def _scenario_key(drop_t1ce: bool, drop_flair: bool) -> str:
    if drop_t1ce and drop_flair:
        return "no_t1ce_no_flair"
    if drop_t1ce:
        return "no_t1ce"
    if drop_flair:
        return "no_flair"
    return "all"


def _extract_slices(
    x_full: torch.Tensor,
    x_masked: torch.Tensor,
    slice_idx: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    slices_full = {
        name: x_full[0, idx, :, :, slice_idx].detach().cpu().numpy()
        for idx, name in enumerate(CHANNEL_NAMES)
    }
    slices_masked = {
        name: x_masked[0, idx, :, :, slice_idx].detach().cpu().numpy()
        for idx, name in enumerate(CHANNEL_NAMES)
    }
    return slices_full, slices_masked


# ---------------------------------------------------------------------------
# Required public API
# ---------------------------------------------------------------------------
def run_inference_ui(
    drop_t1ce: bool = False,
    drop_flair: bool = False,
    slice_idx: int = 32,
    sample_idx: int = 1,
    n_passes: int = 5,
    preferred_backend: str = "auto",
) -> dict[str, Any]:
    """Run full vs. masked inference and return all tensors, slices, and metrics for the UI."""
    slice_idx = int(max(0, min(63, slice_idx)))
    n_passes = int(max(1, n_passes))
    simulate_fn, sim_mocked, sim_source, sim_error = _load_simulator()
    predict_fn, pred_mocked, pred_source, pred_error = _load_predictor(preferred_backend=preferred_backend)
    model, model_source, model_error = _get_cached_model(preferred_backend=preferred_backend)
    demo_mode = sim_mocked or pred_mocked

    x_full, sample_label = _get_sample_volume(sample_idx=sample_idx)
    scenario = _scenario_key(drop_t1ce, drop_flair)

    x_all4 = _call_simulator(simulate_fn, x_full, "all")
    x_masked = _call_simulator(simulate_fn, x_full, scenario)

    all4_result = _normalize_prediction(_call_predictor(predict_fn, model, x_all4, n_passes=n_passes))
    masked_result = _normalize_prediction(_call_predictor(predict_fn, model, x_masked, n_passes=n_passes))

    x_no_t1ce = _call_simulator(simulate_fn, x_full, "no_t1ce")
    x_no_flair = _call_simulator(simulate_fn, x_full, "no_flair")
    no_t1ce_result = _normalize_prediction(_call_predictor(predict_fn, model, x_no_t1ce, n_passes=n_passes))
    no_flair_result = _normalize_prediction(_call_predictor(predict_fn, model, x_no_flair, n_passes=n_passes))

    dropped_channels: list[str] = []
    if drop_t1ce:
        dropped_channels.append("T1CE")
    if drop_flair:
        dropped_channels.append("FLAIR")

    slices_full, slices_masked = _extract_slices(x_full, x_masked, slice_idx)

    return {
        "x_full": x_full,
        "x_masked": x_masked,
        "scenario": scenario,
        "dropped_channels": dropped_channels,
        "slice_idx": slice_idx,
        "sample_idx": sample_idx,
        "sample_label": sample_label,
        "slices_full": slices_full,
        "slices_masked": slices_masked,
        "all4_result": all4_result,
        "masked_result": masked_result,
        "confidence_delta": masked_result["confidence"] - all4_result["confidence"],
        "prediction_flipped": masked_result["pred_class"] != all4_result["pred_class"],
        "scenario_comparison": [
            {"label": "All 4 Scans", **all4_result},
            {"label": "No T1CE", **no_t1ce_result},
            {"label": "No FLAIR", **no_flair_result},
        ],
        "demo_mode": demo_mode,
        "integration_status": {
            "simulator_mocked": sim_mocked,
            "simulator_source": sim_source,
            "simulator_error": sim_error,
            "predictor_mocked": pred_mocked,
            "predictor_source": pred_source,
            "predictor_error": pred_error,
            "model_source": model_source,
            "model_error": model_error,
        },
    }


# ---------------------------------------------------------------------------
# Plotly visualizations
# ---------------------------------------------------------------------------
def _build_slice_figure(
    slice_2d: np.ndarray,
    title: str,
    is_missing: bool,
    colormap: str = "Gray",
) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=np.rot90(slice_2d),
            colorscale=colormap if not is_missing else [[0, "#0b1120"], [1, "#1e293b"]],
            zmin=0.0,
            zmax=1.0,
            showscale=False,
            hovertemplate="x: %{x}, y: %{y}<br>Intensity: %{z:.3f}<extra></extra>",
        )
    )
    if is_missing:
        fig.add_annotation(
            text="MISSING<br>SCAN DROPPED",
            x=31.5,
            y=31.5,
            showarrow=False,
            font=dict(size=14, color="#f87171", family="Inter, sans-serif"),
            bgcolor="rgba(15, 23, 42, 0.78)",
            bordercolor="rgba(248, 113, 113, 0.55)",
            borderwidth=1,
            borderpad=8,
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#e2e8f0"), x=0.5, y=0.96),
        margin=dict(l=6, r=6, t=30, b=6),
        height=230,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6,11,20,0.9)",
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
    )
    return fig


def _build_confidence_gauge(confidence: float, pred_class: int, flipped: bool) -> go.Figure:
    accent = "#ef4444" if flipped else ("#38bdf8" if pred_class == 0 else "#f59e0b")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(confidence * 100.0, 1),
            number={"suffix": "%", "font": {"size": 34, "color": "#f8fafc"}},
            title={"text": "Model Confidence", "font": {"size": 14, "color": "#94a3b8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569", "tickfont": {"color": "#94a3b8"}},
                "bar": {"color": accent, "thickness": 0.72},
                "bgcolor": "rgba(15, 23, 42, 0.7)",
                "borderwidth": 1,
                "bordercolor": "rgba(56, 189, 248, 0.25)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.14)"},
                    {"range": [50, 75], "color": "rgba(245, 158, 11, 0.14)"},
                    {"range": [75, 100], "color": "rgba(16, 185, 129, 0.16)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=28, r=34, t=42, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
    )
    return fig


def _build_3d_brain_figure(x_masked: torch.Tensor) -> go.Figure:
    """Create an interactive, rotating 3D brain & tumor point-cloud visualization."""
    vol = x_masked[0].detach().cpu().numpy()
    t1 = vol[0, ::2, ::2, ::2]
    t1ce = vol[1, ::2, ::2, ::2]
    t2 = vol[2, ::2, ::2, ::2]
    flair = vol[3, ::2, ::2, ::2]

    brain_pts = np.argwhere(t1 > 0.16)
    if len(brain_pts) > 2200:
        idx = np.linspace(0, len(brain_pts) - 1, 2200, dtype=int)
        brain_pts = brain_pts[idx]

    tumor_field = 0.55 * t1ce + 0.45 * flair
    if float(tumor_field.max()) < 0.2:
        tumor_field = t2
    tumor_pts = np.argwhere(tumor_field > np.quantile(tumor_field, 0.975))
    tumor_vals = tumor_field[tumor_pts[:, 0], tumor_pts[:, 1], tumor_pts[:, 2]] if len(tumor_pts) else np.array([])

    traces = [
        go.Scatter3d(
            x=brain_pts[:, 0],
            y=brain_pts[:, 1],
            z=brain_pts[:, 2],
            mode="markers",
            name="Brain Parenchyma",
            marker=dict(size=2.2, color="rgba(56, 189, 248, 0.14)"),
            hoverinfo="skip",
        )
    ]
    if len(tumor_pts):
        traces.append(
            go.Scatter3d(
                x=tumor_pts[:, 0],
                y=tumor_pts[:, 1],
                z=tumor_pts[:, 2],
                mode="markers",
                name="Glioma Region",
                marker=dict(
                    size=4.2,
                    color=tumor_vals,
                    colorscale="Plasma",
                    opacity=0.88,
                ),
                hovertemplate="Tumor voxel (%{x}, %{y}, %{z})<extra></extra>",
            )
        )

    frames = []
    radius = 1.9
    for k in range(36):
        angle = 2.0 * np.pi * k / 36.0
        frames.append(
            go.Frame(
                name=f"rot_{k}",
                layout=dict(
                    scene_camera=dict(
                        eye=dict(x=radius * np.cos(angle), y=radius * np.sin(angle), z=0.85)
                    )
                ),
            )
        )

    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        height=340,
        margin=dict(l=0, r=0, t=34, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        title=dict(text="3D Brain & Glioma Morphology", font=dict(size=14, color="#e2e8f0"), x=0.04),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="right",
            x=0.98,
            font=dict(color="#cbd5e1", size=11),
            bgcolor="rgba(15,23,42,0.6)",
        ),
        scene=dict(
            bgcolor="rgba(6, 11, 20, 0.0)",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=radius, y=0.0, z=0.85)),
        ),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.04,
                y=0.04,
                bgcolor="rgba(15, 23, 42, 0.85)",
                bordercolor="rgba(56, 189, 248, 0.4)",
                font=dict(color="#38bdf8", size=11),
                buttons=[
                    dict(
                        label="Rotate 3D",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": 70, "redraw": False},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                                "mode": "immediate",
                            },
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    ),
                ],
            )
        ],
    )
    return fig


def _build_comparison_bar_chart(comparison_rows: list[dict[str, Any]]) -> go.Figure:
    labels = [row["label"] for row in comparison_rows]
    confidences = [round(row["confidence"] * 100.0, 1) for row in comparison_rows]
    colors = ["#38bdf8", "#f59e0b", "#a855f7"]

    fig = go.Figure(
        data=go.Bar(
            x=labels,
            y=confidences,
            text=[f"{c:.1f}%" for c in confidences],
            textposition="outside",
            textfont=dict(color="#f8fafc", size=12),
            marker=dict(
                color=colors[: len(labels)],
                line=dict(color="rgba(255,255,255,0.2)", width=1),
            ),
            hovertemplate="%{x}: %{y:.1f}% confidence<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Confidence Across Scan Configurations", font=dict(size=14, color="#e2e8f0"), x=0.02),
        height=270,
        margin=dict(l=24, r=16, t=44, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        yaxis=dict(
            range=[0, 112],
            title="Confidence (%)",
            color="#94a3b8",
            gridcolor="rgba(148, 163, 184, 0.14)",
        ),
        xaxis=dict(color="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# Styling & Cover Page
# ---------------------------------------------------------------------------
def _inject_custom_css(bg_accent: str = "#0f1f3d", bg_base: str = "#060b14") -> None:
    st.markdown(
        f"""
        <style>
        @keyframes fadeSlideUp {{
            from {{ opacity: 0; transform: translateY(14px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes pulseGlow {{
            0%, 100% {{ box-shadow: 0 0 14px rgba(56, 189, 248, 0.24); }}
            50% {{ box-shadow: 0 0 28px rgba(56, 189, 248, 0.52); }}
        }}
        @keyframes orbitSpin {{
            from {{ transform: rotate(0deg); }}
            to {{ transform: rotate(360deg); }}
        }}
        @keyframes flipAlert {{
            0%, 100% {{ box-shadow: 0 0 14px rgba(239, 68, 68, 0.35); }}
            50% {{ box-shadow: 0 0 28px rgba(239, 68, 68, 0.75); }}
        }}
        .stApp {{
            background: radial-gradient(circle at 18% 12%, {bg_accent} 0%, {bg_base} 60%, #03060c 100%);
            color: #e2e8f0;
            transition: background 0.4s ease;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: rgba(15, 23, 42, 0.62);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(56, 189, 248, 0.22) !important;
            border-radius: 16px !important;
            padding: 12px 14px !important;
            animation: fadeSlideUp 0.45s ease-out;
        }}
        .glass-card {{
            background: rgba(15, 23, 42, 0.62);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 16px;
            padding: 18px 20px;
            animation: fadeSlideUp 0.45s ease-out;
            margin-bottom: 12px;
        }}
        .glass-card-missing {{
            background: rgba(15, 23, 42, 0.35);
            border: 1px dashed rgba(248, 113, 113, 0.45);
            opacity: 0.65;
        }}
        .glass-card-flip {{
            border: 1.5px solid #ef4444;
            background: rgba(69, 10, 10, 0.35);
            animation: flipAlert 1.8s infinite ease-in-out;
        }}
        .hero-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 18px 24px;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(14, 116, 144, 0.28), rgba(15, 23, 42, 0.75));
            border: 1px solid rgba(56, 189, 248, 0.32);
            margin-bottom: 18px;
            animation: pulseGlow 4s infinite ease-in-out;
        }}
        .cover-shell {{
            position: relative;
            overflow: hidden;
            padding: 42px 32px;
            border-radius: 24px;
            background: linear-gradient(145deg, rgba(14, 116, 144, 0.24), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(56, 189, 248, 0.35);
            text-align: center;
            margin: 12px 0 24px 0;
            animation: fadeSlideUp 0.6s ease-out, pulseGlow 4.5s infinite ease-in-out;
        }}
        .orbit-ring {{
            width: 84px;
            height: 84px;
            margin: 0 auto 18px auto;
            border-radius: 50%;
            border: 2px dashed rgba(56, 189, 248, 0.65);
            border-top-color: #22d3ee;
            display: flex;
            align-items: center;
            justify-content: center;
            animation: orbitSpin 8s linear infinite;
        }}
        .orbit-core {{
            width: 46px;
            height: 46px;
            border-radius: 50%;
            background: radial-gradient(circle, #38bdf8 0%, #0284c7 65%, transparent 100%);
            box-shadow: 0 0 22px rgba(56, 189, 248, 0.8);
        }}
        .step-card {{
            background: rgba(15, 23, 42, 0.68);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 14px;
            padding: 16px;
            height: 100%;
            animation: fadeSlideUp 0.6s ease-out;
        }}
        .step-num {{
            display: inline-block;
            width: 26px;
            height: 26px;
            line-height: 26px;
            text-align: center;
            border-radius: 50%;
            background: rgba(56, 189, 248, 0.2);
            color: #38bdf8;
            font-weight: 700;
            font-size: 13px;
            margin-bottom: 8px;
        }}
        .demo-badge {{
            display: inline-block;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #fbbf24;
            background: rgba(245, 158, 11, 0.16);
            border: 1px solid rgba(245, 158, 11, 0.5);
        }}
        .live-badge {{
            display: inline-block;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #34d399;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(16, 185, 129, 0.5);
        }}
        .idh-title {{
            font-size: 26px;
            font-weight: 700;
            color: #f8fafc;
            margin: 4px 0;
        }}
        .subtle-label {{
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
        }}
        .proto-footer {{
            text-align: center;
            color: #64748b;
            font-size: 12px;
            padding: 20px 0 8px 0;
            border-top: 1px solid rgba(148, 163, 184, 0.15);
            margin-top: 24px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_cover_page() -> None:
    """Render an animated covering welcome screen with usage instructions."""
    st.markdown(
        """
        <div class="cover-shell">
            <div class="orbit-ring"><div class="orbit-core"></div></div>
            <div class="subtle-label">3D Multi-Modal Neuro-Oncology Prototype</div>
            <h1 style="font-size:40px; font-weight:800; color:#f8fafc; margin:10px 0 12px 0;">
                Glioma IDH MRI Predictor
            </h1>
            <p style="max-width:680px; margin:0 auto; color:#cbd5e1; font-size:16px; line-height:1.6;">
                Interactive 3D brain MRI dashboard for predicting <b>IDH mutation status</b> across
                <code>[T1, T1CE, T2, FLAIR]</code> volumes — engineered to evaluate model confidence and
                prediction stability when critical MRI sequences are missing.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### How to Use This Website")
    g1, g2, g3, g4 = st.columns(4)
    steps = [
        ("1", "Pick Volume & Slice", "Choose a synthetic patient volume in the sidebar, then scrub or animate through all 64 axial slices."),
        ("2", "Simulate Missing Scans", "Toggle Drop T1CE or Drop FLAIR to mask modalities and watch dropped cards switch to MISSING."),
        ("3", "Inspect 3D & Gauge", "Rotate the 3D brain/tumor view and monitor the animated IDH prediction and uncertainty gauge."),
        ("4", "Compare & Customize", "Review All 4 vs. Remaining scan deltas, red flip alerts, MC passes, colormaps, and background theme."),
    ]
    for col, (num, title, desc) in zip((g1, g2, g3, g4), steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-num">{num}</div>
                    <div style="font-weight:700; color:#f8fafc; margin-bottom:6px;">{title}</div>
                    <div style="font-size:13px; color:#94a3b8; line-height:1.45;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([1.2, 1.0, 1.2])
    if btn_col.button("Enter Predictor Dashboard", type="primary", use_container_width=True):
        st.session_state.show_cover = False
        st.rerun()

    st.markdown(
        '<div class="proto-footer">Research prototype, not for diagnosis.</div>',
        unsafe_allow_html=True,
    )


def _sync_slice_from_slider() -> None:
    st.session_state.slice_idx = int(st.session_state.slice_idx_slider)
    st.session_state.playing_slices = False


# ---------------------------------------------------------------------------
# Streamlit App Entrypoint
# ---------------------------------------------------------------------------
def launch_demo() -> None:
    """Launch the interactive Streamlit + Plotly IDH prediction dashboard."""
    st.set_page_config(
        page_title="Glioma IDH MRI Predictor",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "show_cover" not in st.session_state:
        st.session_state.show_cover = True
    if "slice_idx" not in st.session_state:
        st.session_state.slice_idx = 32
    if "playing_slices" not in st.session_state:
        st.session_state.playing_slices = False
    if "module_reload_nonce" not in st.session_state:
        st.session_state.module_reload_nonce = 0

    with st.sidebar:
        st.markdown("### Scan Controls")
        sample_idx = st.selectbox("Synthetic Patient Volume", options=[0, 1, 2, 3, 4, 5], index=1)
        drop_t1ce = st.toggle("Drop T1CE Scan", value=False)
        drop_flair = st.toggle("Drop FLAIR Scan", value=False)

        st.markdown("---")
        st.markdown("### Axial Slice Navigation")
        st.session_state.slice_idx_slider = int(st.session_state.slice_idx)
        st.slider(
            "Slice Index",
            min_value=0,
            max_value=63,
            key="slice_idx_slider",
            on_change=_sync_slice_from_slider,
        )
        col_prev, col_next = st.columns(2)
        if col_prev.button("◀ Prev", use_container_width=True):
            st.session_state.playing_slices = False
            st.session_state.show_cover = False
            st.session_state.slice_idx = (int(st.session_state.slice_idx) - 1) % 64
            st.rerun()
        if col_next.button("Next ▶", use_container_width=True):
            st.session_state.playing_slices = False
            st.session_state.show_cover = False
            st.session_state.slice_idx = (int(st.session_state.slice_idx) + 1) % 64
            st.rerun()

        col_play, col_pause = st.columns(2)
        if col_play.button(
            "Play Slices",
            use_container_width=True,
            disabled=bool(st.session_state.playing_slices),
        ):
            st.session_state.playing_slices = True
            st.session_state.show_cover = False
            st.rerun()
        if col_pause.button(
            "Pause",
            use_container_width=True,
            disabled=not bool(st.session_state.playing_slices),
        ):
            st.session_state.playing_slices = False
            st.rerun()

        st.markdown("---")
        with st.expander("Settings & Theme", expanded=False):
            backend_label = st.selectbox(
                "Model Backend",
                options=["Auto (Student Preferred)", "Student (LoRA)", "Teacher"],
                index=0,
            )
            backend_map = {
                "Auto (Student Preferred)": "auto",
                "Student (LoRA)": "student",
                "Teacher": "teacher",
            }
            preferred_backend = backend_map[backend_label]

            bg_choice = st.selectbox(
                "Background Theme",
                options=list(BG_PRESETS.keys()) + ["Custom Color"],
                index=0,
            )
            if bg_choice == "Custom Color":
                custom_bg = st.color_picker("Pick Background Color", value="#060b14")
                bg_accent, bg_base = custom_bg, "#03060c"
            else:
                bg_accent, bg_base = BG_PRESETS[bg_choice]

            colormap = st.selectbox("Slice Colormap", options=["Gray", "Cividis", "Viridis", "Inferno"], index=0)
            n_passes = st.slider("MC Uncertainty Passes", min_value=1, max_value=20, value=5)
            anim_ms = st.slider("Slice Play Delay (ms)", min_value=50, max_value=400, value=120, step=10)

        if st.button("Show Welcome / Cover", use_container_width=True):
            st.session_state.show_cover = True
            st.session_state.playing_slices = False
            st.rerun()

    _inject_custom_css(bg_accent=bg_accent, bg_base=bg_base)

    if st.session_state.show_cover:
        _render_cover_page()
        return

    cache_key = (
        int(sample_idx),
        bool(drop_t1ce),
        bool(drop_flair),
        int(n_passes),
        preferred_backend,
        int(st.session_state.module_reload_nonce),
    )
    if st.session_state.get("last_inference_key") != cache_key:
        result = run_inference_ui(
            drop_t1ce=drop_t1ce,
            drop_flair=drop_flair,
            slice_idx=int(st.session_state.slice_idx),
            sample_idx=int(sample_idx),
            n_passes=int(n_passes),
            preferred_backend=preferred_backend,
        )
        st.session_state.last_inference_key = cache_key
        st.session_state.last_inference_result = result
    else:
        result = dict(st.session_state.last_inference_result)
        cur_slice = int(max(0, min(63, st.session_state.slice_idx)))
        slices_full, slices_masked = _extract_slices(result["x_full"], result["x_masked"], cur_slice)
        result["slice_idx"] = cur_slice
        result["slices_full"] = slices_full
        result["slices_masked"] = slices_masked

    status = result["integration_status"]
    with st.sidebar:
        with st.expander("System Status (Live vs Demo)", expanded=False):
            st.caption(f"Simulator: `{status['simulator_source']}`")
            st.caption(f"Predictor: `{status['predictor_source']}`")
            st.caption(f"Model: `{status['model_source']}`")
            for err_key in ("simulator_error", "predictor_error", "model_error"):
                if status.get(err_key):
                    st.warning(status[err_key])
            if st.button("Reload Team Modules", use_container_width=True):
                reload_team_modules()
                st.session_state.module_reload_nonce += 1
                st.session_state.pop("last_inference_key", None)
                st.rerun()

    badge_html = (
        '<span class="demo-badge">DEMO MODE (MOCK FALLBACK)</span>'
        if result["demo_mode"]
        else '<span class="live-badge">LIVE TEAM MODELS</span>'
    )

    st.markdown(
        f"""
        <div class="hero-header">
            <div>
                <div class="subtle-label">3D Multi-Modal Brain MRI · (1, 4, 64, 64, 64)</div>
                <div style="font-size:24px; font-weight:700; color:#f8fafc;">
                    IDH Mutation Prediction &amp; Missing-Scan Robustness
                </div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("How to Use This Dashboard", expanded=False):
        st.markdown(
            "- **Drop Scans**: Toggle **Drop T1CE Scan** or **Drop FLAIR Scan** in the sidebar to simulate missing MRI sequences.\n"
            "- **Slice Explorer**: Scrub the **Slice Index** slider or click **Play Slices** to animate axial slices.\n"
            "- **3D Morphology**: Click **Rotate 3D** inside the 3D viewer to orbit the brain and tumor region.\n"
            "- **Theme & Settings**: Open **Settings & Theme** in the sidebar to change the background color, slice colormap, or MC uncertainty passes."
        )

    # Top Row: 4 Axial Slice Cards
    st.markdown("#### Multi-Modal Axial Slices")
    slice_cols = st.columns(4)
    for col, mod_name in zip(slice_cols, CHANNEL_NAMES):
        is_missing = mod_name in result["dropped_channels"]
        status_txt = "MISSING" if is_missing else f"Slice {result['slice_idx']}/63"
        with col:
            with st.container(border=True):
                st.markdown(
                    f'<div class="subtle-label">{mod_name} · {status_txt}</div>',
                    unsafe_allow_html=True,
                )
                fig_slice = _build_slice_figure(
                    result["slices_masked"][mod_name],
                    mod_name,
                    is_missing,
                    colormap=colormap,
                )
                st.plotly_chart(fig_slice, use_container_width=True, key=f"slice_{mod_name}")

    # Middle Row: 3D Rotating Brain View + Animated IDH Result & Confidence Gauge
    col_3d, col_pred = st.columns([1.25, 1.0])
    active_pred = result["masked_result"]
    flipped = result["prediction_flipped"]

    with col_3d:
        with st.container(border=True):
            st.plotly_chart(_build_3d_brain_figure(result["x_masked"]), use_container_width=True, key="brain_3d")

    with col_pred:
        pred_card_cls = "glass-card glass-card-flip" if flipped else "glass-card"
        flip_banner = (
            '<div style="color:#fca5a5; font-weight:700; margin-top:4px;">PREDICTION FLIPPED DUE TO MISSING SCAN</div>'
            if flipped
            else ""
        )
        st.markdown(
            f"""
            <div class="{pred_card_cls}">
                <div class="subtle-label">Active Prediction ({result['scenario'].upper()})</div>
                <div class="idh-title">{active_pred['pred_label']}</div>
                <div style="color:#94a3b8; font-size:13px;">
                    Uncertainty (±σ): <b>{active_pred['uncertainty']:.3f}</b> ·
                    Ground Truth (Synthetic): <b>{IDH_LABELS[result['sample_label']]}</b>
                </div>
                {flip_banner}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _build_confidence_gauge(active_pred["confidence"], active_pred["pred_class"], flipped),
            use_container_width=True,
            key="conf_gauge",
        )

    # Comparison Section (shown whenever any scan is dropped)
    if result["dropped_channels"]:
        st.markdown("#### Missing-Scan Comparison: All 4 vs. Remaining Scans")
        all4 = result["all4_result"]
        rem = result["masked_result"]
        delta_pct = result["confidence_delta"] * 100.0
        delta_sign = "+" if delta_pct >= 0 else ""

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="subtle-label">All 4 Scans (Baseline)</div>
                    <div style="font-size:18px; font-weight:700; color:#38bdf8; margin:6px 0;">{all4['pred_label']}</div>
                    <div style="font-size:14px;">Confidence: <b>{all4['confidence']*100:.1f}%</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            rem_cls = "glass-card glass-card-flip" if flipped else "glass-card"
            rem_color = "#f87171" if flipped else "#f59e0b"
            st.markdown(
                f"""
                <div class="{rem_cls}">
                    <div class="subtle-label">Remaining Scans (-{', '.join(result['dropped_channels'])})</div>
                    <div style="font-size:18px; font-weight:700; color:{rem_color}; margin:6px 0;">{rem['pred_label']}</div>
                    <div style="font-size:14px;">Confidence: <b>{rem['confidence']*100:.1f}%</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            delta_cls = "glass-card glass-card-flip" if flipped else "glass-card"
            flip_txt = "YES — FLIPPED" if flipped else "NO — STABLE"
            flip_color = "#ef4444" if flipped else "#10b981"
            st.markdown(
                f"""
                <div class="{delta_cls}">
                    <div class="subtle-label">Change (Remaining − All 4)</div>
                    <div style="font-size:22px; font-weight:700; color:#f8fafc; margin:6px 0;">{delta_sign}{delta_pct:.1f}%</div>
                    <div style="font-size:13px; font-weight:700; color:{flip_color};">Prediction Flip: {flip_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.plotly_chart(
                _build_comparison_bar_chart(result["scenario_comparison"]),
                use_container_width=True,
                key="comparison_bar",
            )

    st.markdown(
        '<div class="proto-footer">Research prototype, not for diagnosis.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.playing_slices:
        time.sleep(anim_ms / 1000.0)
        st.session_state.slice_idx = (int(st.session_state.slice_idx) + 1) % 64
        st.rerun()


if __name__ == "__main__":
    launch_demo()
