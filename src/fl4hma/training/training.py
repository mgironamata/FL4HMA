"""Training and evaluation loops for sparse pixel models."""

from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import xarray as xr
from torch.utils.data import DataLoader

from fl4hma.data.torch_dataset import (
    NormStats,
    StationPatchDataset,
    training_patch_origins,
)
from fl4hma.models.unet import UNetCNN, sparse_pixel_loss


def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """Extract model parameters as a list of NumPy arrays."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Set model parameters from a list of NumPy arrays."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def train_sparse_pixel(
    model: nn.Module,
    loader: DataLoader,
    epochs: int = 1,
    lr: float = 0.001,
    proximal_mu: float = 0.0,
    optimizer: Optional[optim.Optimizer] = None,
) -> float:
    """Train U-Net on sparse pixel data with fresh crop origins each epoch.

    Station datasets retain their per-day sample budget, but draw uniformly
    sampled valid spatial origins each epoch. Their fixed evaluation indices
    are restored afterwards. Other dataset types keep their existing sampling.

    Args:
        model: Model to train in place.
        loader: Loader yielding ``(sparse_in, sparse_tgt, input_mask,
            output_mask)``.
        epochs: Number of passes over ``loader``.
        lr: Adam learning rate. Ignored when ``optimizer`` is given.
        proximal_mu: FedProx weight. If > 0, adds
            ``proximal_mu / 2 * ||w - w_0||^2`` to the loss, where ``w_0`` are
            the trainable parameters at the start of this call.
        optimizer: Optimizer over ``model``'s parameters to continue with.
            Pass the same one to every call of an epoch loop so its state
            (e.g. Adam moments) carries over between epochs. If None, a fresh
            Adam optimizer is created, as federated clients do each round.

    Returns:
        Mean data loss over batches, excluding the proximal term.

    Raises:
        ValueError: If ``proximal_mu`` is negative.
    """
    if proximal_mu < 0.0:
        raise ValueError(f"proximal_mu must be >= 0, got {proximal_mu}")
    device = _get_device()
    model.to(device)
    model.train()
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    trainable = [p for p in model.parameters() if p.requires_grad]
    global_params = [p.detach().clone() for p in trainable]

    total_loss = 0.0
    n_batches = 0

    for _ in range(epochs):
        with training_patch_origins(loader):
            for sparse_in, sparse_tgt, _, output_mask in loader:
                sparse_in = sparse_in.to(device)
                sparse_tgt = sparse_tgt.to(device)
                output_mask = output_mask.to(device)

                optimizer.zero_grad()
                pred = model(sparse_in)
                loss = sparse_pixel_loss(pred, sparse_tgt, output_mask)
                if loss is not None and not torch.isnan(loss):
                    objective = loss
                    if proximal_mu > 0.0:
                        objective = loss + (proximal_mu / 2) * sum(
                            (p - g).pow(2).sum()
                            for p, g in zip(trainable, global_params)
                        )
                    objective.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    n_batches += 1

    return total_loss / max(1, n_batches)


def evaluate_sparse_pixel(
    model: nn.Module,
    loader: DataLoader,
) -> Dict[str, float]:
    """Evaluate on sparse pixel data.

    ``mse`` is pooled over every labelled pixel the loader yields, so it is
    independent of ``loader.batch_size`` and directly comparable across
    experiments that batch differently.  ``rmse`` is its square root.

    ``loss`` is the mean over batches of
    :func:`~fl4hma.models.unet.sparse_pixel_loss`, i.e. the quantity minimised
    during training.  It equals ``mse`` only when every batch contains the same
    number of labelled pixels.

    Args:
        model: Model to evaluate.
        loader: Loader yielding
            ``(sparse_input, sparse_target, input_mask, output_mask)``.

    Returns:
        Dict with ``loss``, ``mse`` and ``rmse``.  ``mse`` and ``rmse`` are
        ``nan`` when the loader yields no labelled pixels.
    """
    device = _get_device()
    model.to(device)
    model.eval()

    total_loss = 0.0
    total_sq_error = 0.0
    total_pixels = 0
    n_batches = 0

    with torch.no_grad():
        for sparse_in, sparse_tgt, _, output_mask in loader:
            sparse_in = sparse_in.to(device)
            sparse_tgt = sparse_tgt.to(device)
            output_mask = output_mask.to(device)

            pred = model(sparse_in)
            loss = sparse_pixel_loss(pred, sparse_tgt, output_mask)
            if loss is not None and not torch.isnan(loss):
                total_loss += loss.item()
                n_batches += 1

                # Squared error pooled over labelled pixels only
                labelled = output_mask.bool().unsqueeze(1).expand_as(pred)
                total_sq_error += ((pred - sparse_tgt) ** 2)[labelled].sum().item()
                total_pixels += int(labelled.sum().item())

    if n_batches == 0:
        return {"loss": float("nan"), "mse": float("nan"), "rmse": float("nan")}
    avg_loss = total_loss / n_batches
    if total_pixels == 0:
        return {"loss": avg_loss, "mse": float("nan"), "rmse": float("nan")}
    avg_mse = total_sq_error / total_pixels
    return {"loss": avg_loss, "mse": avg_mse, "rmse": float(np.sqrt(avg_mse))}


def evaluate_model_with_mask(
    model: nn.Module,
    da_test: xr.DataArray,
    input_mask_path: str,
    output_mask_path: str,
    batch_size: int = 16,
    patch_size: int = 32,
    stride: int = 32,
    norm_stats: Optional[NormStats] = None,
) -> Dict[str, float]:
    """Evaluate a model using a specific input mask on the test set.

    Standardised evaluation entry point used by all experiments.

    ``norm_stats`` should be the statistics of the data the model was trained
    on (:meth:`NormStats.from_dataarray` of the training period). If None, the
    test data is normalised with its own statistics.
    """
    ds = StationPatchDataset(
        da_test,
        input_mask_path=input_mask_path,
        output_mask_path=output_mask_path,
        patch_size=patch_size,
        stride=stride,
        norm_stats=norm_stats,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return evaluate_sparse_pixel(model, loader)
