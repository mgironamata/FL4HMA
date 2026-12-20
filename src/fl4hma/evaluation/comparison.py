from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from fl4hma.data.torch_dataset import StationPatchDataset


def centre_weights(height: int, width: int) -> np.ndarray:
    """Build a positive, separable centre-weighted Hann taper.

    Args:
        height: Patch height in pixels.
        width: Patch width in pixels.

    Returns:
        Float64 weights with peak one. Omitting the zero Hann endpoints keeps
        singly covered domain borders valid after weight normalisation.

    Raises:
        ValueError: If either patch dimension is nonpositive.
    """
    if height < 1 or width < 1:
        raise ValueError("Patch dimensions must be positive")
    weights = np.outer(np.hanning(height + 2)[1:-1], np.hanning(width + 2)[1:-1])
    return weights / weights.max()


def accumulate_patches(
    total: np.ndarray,
    count: np.ndarray,
    predictions: torch.Tensor,
    locations: Sequence[Tuple[int, int]],
    weights: Optional[np.ndarray] = None,
) -> None:
    """Accumulate overlapping single-channel predictions in place.

    Args:
        total: Two-dimensional (optionally weighted) prediction sum.
        count: Two-dimensional count, or floating weight sum when weighted.
        predictions: Batch with shape (batch, 1, height, width).
        locations: Top-left row and column for each prediction.
        weights: Positive finite patch weights; None preserves uniform averaging.
    """
    values = predictions.detach().cpu().numpy()
    if values.ndim != 4 or values.shape[1] != 1:
        raise ValueError("Predictions must have shape (batch, 1, height, width)")
    if len(values) != len(locations) or total.shape != count.shape:
        raise ValueError("Prediction locations or accumulator shapes do not match")
    if not np.isfinite(values).all():
        raise ValueError("Predictions must be finite")
    height, width = values.shape[-2:]
    if weights is not None:
        if (
            weights.shape != (height, width)
            or not np.isfinite(weights).all()
            or np.any(weights <= 0)
            or not np.issubdtype(count.dtype, np.floating)
        ):
            raise ValueError(
                "Patch weights must be positive, finite and match the patch; weight sums must be floating point"
            )
    for value, (row, col) in zip(values[:, 0], locations):
        if (
            row < 0
            or col < 0
            or row + height > total.shape[0]
            or col + width > total.shape[1]
        ):
            raise ValueError("Prediction lies outside the accumulator grid")
        total[row : row + height, col : col + width] += (
            value if weights is None else value * weights
        )
        count[row : row + height, col : col + width] += (
            1 if weights is None else weights
        )


def finish_comparison(
    error_sum: np.ndarray,
    squared_error_sum: np.ndarray,
    count: np.ndarray,
    names: List[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Optional[float]]]]:
    """Compute bias, RMSE and centralised-reference RMSE skill.

    Args:
        error_sum: Summed daily errors with shape (model, lat, lon).
        squared_error_sum: Summed daily squared errors, same shape.
        count: Valid test-day count for each cell, shared by all models.
        names: Model names; must include ``centralised``.

    Returns:
        Spatial fields and pooled metrics. Undefined skill is NaN in fields
        and None in pooled metrics when the reference RMSE is zero.
    """
    if (
        error_sum.shape != squared_error_sum.shape
        or error_sum.shape != (len(names), *count.shape)
        or "centralised" not in names
        or len(set(names)) != len(names)
    ):
        raise ValueError("Accumulator shapes or model names are invalid")
    if not np.isfinite(error_sum).all() or not np.isfinite(squared_error_sum).all():
        raise ValueError("Error accumulators must be finite")
    if np.any(count < 0) or np.any(squared_error_sum < 0):
        raise ValueError("Counts and squared errors cannot be negative")
    valid = count > 0
    if not valid.any():
        raise ValueError("No valid observations on the common evaluation grid")
    bias = np.full_like(error_sum, np.nan, dtype=np.float64)
    mse = np.full_like(error_sum, np.nan, dtype=np.float64)
    np.divide(error_sum, count, out=bias, where=valid)
    np.divide(squared_error_sum, count, out=mse, where=valid)
    rmse = np.sqrt(mse)
    reference = names.index("centralised")
    skill = np.full_like(rmse, np.nan)
    np.divide(rmse, rmse[reference], out=skill, where=valid & (rmse[reference] > 0))
    skill = 1 - skill
    pooled_rmse = np.sqrt(squared_error_sum[:, valid].sum(axis=1) / count[valid].sum())
    pooled_bias = error_sum[:, valid].sum(axis=1) / count[valid].sum()
    reference_rmse = float(pooled_rmse[reference])
    metrics = {
        name: {
            "bias": float(pooled_bias[index]),
            "rmse": float(pooled_rmse[index]),
            "rmse_skill": (
                float(1 - pooled_rmse[index] / reference_rmse)
                if reference_rmse > 0
                else None
            ),
        }
        for index, name in enumerate(names)
    }
    return {"bias": bias, "rmse": rmse, "rmse_skill": skill, "count": count}, metrics


def compare_models(
    models: Mapping[str, nn.Module],
    dataset: StationPatchDataset,
    batch_size: int = 16,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Optional[float]]]]:
    """Score models on the full domain by stitching overlapping patch predictions.

    Patch predictions are blended with :func:`centre_weights`, denormalised
    to physical units and compared with the observations day by day. Works
    for any single-channel variable (e.g. ``tave`` or ``precip``).

    Args:
        models: Models including the ``centralised`` RMSE reference.
        dataset: Dataset with fixed input and output masks, built with the
            training-period ``norm_stats`` the models were trained with;
            predictions and observations are denormalised with them.
        batch_size: Inference batch size.
        device: Inference device; defaults to CPU.

    Returns:
        Spatial fields in physical units and pooled daily-cell metrics.
        Uncovered and output-masked cells are excluded.
    """
    if "centralised" not in models or batch_size < 1:
        raise ValueError("A centralised model and positive batch size are required")
    if not hasattr(dataset, "station_mask") or not hasattr(dataset, "output_mask"):
        raise ValueError("Comparison requires fixed input and output masks")
    if dataset.log_transform_channel is not None:
        raise ValueError("Model comparison does not support log transforms")
    if not dataset.indices:
        raise ValueError("No patches available for evaluation")
    device = device or torch.device("cpu")
    names = list(models)
    shape = (dataset.lat_len, dataset.lon_len)
    errors = np.zeros((len(names), *shape), dtype=np.float64)
    squares = np.zeros_like(errors)
    days = np.zeros(shape, dtype=np.int64)
    patches_per_day = sum(t == 0 for t, _, _ in dataset.indices)
    mean = float(dataset.mean[0].flat[0])
    std = float(dataset.std[0].flat[0])
    weights = centre_weights(dataset.patch_size, dataset.patch_size)
    for model in models.values():
        model.to(device).eval()
    with torch.inference_mode():
        for day in range(dataset.time_len):
            start = day * patches_per_day
            stop = start + patches_per_day
            sums = np.zeros_like(errors)
            weight_sums = np.zeros_like(errors)
            loader = DataLoader(
                Subset(dataset, range(start, stop)), batch_size=batch_size
            )
            offset = start
            for inputs, _, _, _ in loader:
                locations = [
                    (i, j) for _, i, j in dataset.indices[offset : offset + len(inputs)]
                ]
                inputs = inputs.to(device)
                for index, model in enumerate(models.values()):
                    prediction = dataset.denormalise(model(inputs))
                    if prediction.shape != (
                        len(inputs),
                        1,
                        dataset.patch_size,
                        dataset.patch_size,
                    ):
                        raise ValueError(
                            "Model output must match the evaluation patch shape"
                        )
                    accumulate_patches(
                        sums[index],
                        weight_sums[index],
                        prediction,
                        locations,
                        weights=weights,
                    )
                offset += len(inputs)
            valid = (weight_sums[0] > 0) & dataset.output_mask.astype(bool)
            truth = dataset.data[0, day].astype(np.float64) * std + mean
            if not np.isfinite(truth[valid]).all():
                raise ValueError("Observed values must be finite")
            days[valid] += 1
            for index in range(len(names)):
                error = sums[index, valid] / weight_sums[index, valid] - truth[valid]
                errors[index, valid] += error
                squares[index, valid] += error**2
            if (day + 1) % 100 == 0 or day + 1 == dataset.time_len:
                print(f"Evaluated {day + 1}/{dataset.time_len} test days", flush=True)
    return finish_comparison(errors, squares, days, names)
