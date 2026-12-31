"""Export Google DeepMind `mujoco_playground` Brax/Flax PPO checkpoints into portable `.npz` bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

from .config import HOME_JOINT_POS
from .policies import save_mlp_checkpoint


def _to_numpy(val: Any) -> np.ndarray:
    """Convert JAX/NumPy array-like without requiring JAX to be installed locally."""
    return np.asarray(val, dtype=np.float32)


def _extract_normalizer_stats(normalizer_params: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Handle Brax RunningStatisticsState (object or dict) and optional dict-obs `state` key."""
    mean = getattr(normalizer_params, "mean", None)
    std = getattr(normalizer_params, "std", None)
    if mean is None and isinstance(normalizer_params, dict):
        mean = normalizer_params.get("mean")
        std = normalizer_params.get("std")
    if mean is None or std is None:
        return None, None
    if isinstance(mean, dict):
        # Asymmetric actor-critic in mujoco_playground stores actor obs under "state"
        if "state" in mean:
            mean = mean["state"]
            std = std["state"]
        else:
            first_key = next(iter(mean))
            mean = mean[first_key]
            std = std[first_key]
    return _to_numpy(mean), _to_numpy(std)


def _extract_dense_layers(policy_params: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract sorted `(kernel, bias)` pairs from Flax/Brax policy parameter dicts."""
    params_root = policy_params.get("params", policy_params)
    # Brax MLP modules commonly nest under {"params": {"hidden_0": {"kernel": ..., "bias": ...}}}
    dense_items: list[tuple[int, str, dict[str, Any]]] = []
    for key, val in params_root.items():
        if not isinstance(val, dict):
            continue
        if "kernel" in val and "bias" in val:
            digits = "".join(ch for ch in str(key) if ch.isdigit())
            order = int(digits) if digits else len(dense_items)
            dense_items.append((order, str(key), val))

    if not dense_items:
        # Handle one extra nesting level (e.g. {"MLP_0": {"hidden_0": ...}})
        for sub_val in params_root.values():
            if isinstance(sub_val, dict):
                for key, val in sub_val.items():
                    if isinstance(val, dict) and "kernel" in val and "bias" in val:
                        digits = "".join(ch for ch in str(key) if ch.isdigit())
                        order = int(digits) if digits else len(dense_items)
                        dense_items.append((order, str(key), val))

    if not dense_items:
        raise ValueError(f"Could not locate Flax/Brax dense layers in keys: {list(params_root.keys())}")

    dense_items.sort(key=lambda item: (item[0], item[1]))
    weights: list[tuple[np.ndarray, np.ndarray]] = []
    for _, _, layer in dense_items:
        kernel = _to_numpy(layer["kernel"])
        bias = _to_numpy(layer["bias"])
        weights.append((kernel, bias))
    return weights


def export_brax_ppo_params_to_npz(
    params: tuple[Any, dict[str, Any]],
    output_path: str | Path,
    action_scale: float | np.ndarray = 0.5,
    default_qpos: np.ndarray | None = None,
    activation: str = "silu",
    lpf_alpha: float = 1.0,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Convert a Brax PPO `(normalizer_params, policy_params)` tuple into a runnable 48-dim `.npz` file.

    Brax's Gaussian actor outputs `2 * action_dim` (mean + log_std). Because
    `MujocoPlaygroundMLPPolicy` slices `x[:12]` before applying `tanh`, exported
    mean+log_std heads work identically without altering the output layer shape.
    """
    normalizer_params, policy_params = params
    obs_mean, obs_std = _extract_normalizer_stats(normalizer_params)
    weights = _extract_dense_layers(policy_params)

    # Slice final layer to 12 action mean units if it emits [mean(12), log_std(12)]
    w_last, b_last = weights[-1]
    if w_last.shape[1] == 24 and b_last.shape[0] == 24:
        weights[-1] = (w_last[:, :12], b_last[:12])

    meta = {"source": "brax_ppo_mujoco_playground"}
    if metadata:
        meta.update(metadata)

    return save_mlp_checkpoint(
        path=output_path,
        weights=weights,
        obs_mean=obs_mean,
        obs_std=obs_std,
        action_scale=action_scale,
        default_qpos=HOME_JOINT_POS if default_qpos is None else default_qpos,
        activation=activation,
        phase_freq_hz=0.0,
        lpf_alpha=lpf_alpha,
        metadata=meta,
    )
