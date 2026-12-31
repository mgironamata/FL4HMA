"""Federated learning client, strategy, and simulation orchestration."""

from functools import partial
from typing import Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import torch
import xarray as xr
from flwr.client import NumPyClient
from torch.utils.data import DataLoader

from fl4hma.data.torch_dataset import (
    NormStats,
    StationPatchDataset,
    build_country_datasets,
)
from fl4hma.federation.simulation import run_ray_simulation
from fl4hma.federation.strategies import AggregationConfig, build_strategy
from fl4hma.models.unet import UNetCNN
from fl4hma.training.training import (
    _get_device,
    evaluate_sparse_pixel,
    get_parameters,
    set_parameters,
    train_sparse_pixel,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AphroFlowerClient(NumPyClient):
    """Flower client for sparse pixel regression on APHRODITE data."""

    def __init__(
        self,
        train_ds: StationPatchDataset,
        local_epochs: int = 1,
        batch_size: int = 16,
        lr: float = 0.001,
        in_channels: int = 3,
        base_filters: int = 32,
    ):
        self.train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
        )
        self.local_epochs = local_epochs
        self.lr = lr
        self.device = _get_device()
        self.model = UNetCNN(
            in_channels=in_channels,
            out_channels=1,
            base_filters=base_filters,
        ).to(self.device)
        self.num_examples = len(train_ds)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        self.model.to(self.device)
        loss = train_sparse_pixel(
            self.model,
            self.train_loader,
            epochs=self.local_epochs,
            lr=self.lr,
            proximal_mu=float(config.get("proximal_mu", 0.0)),
        )
        return get_parameters(self.model), self.num_examples, {"train_loss": loss}

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        self.model.to(self.device)
        metrics = evaluate_sparse_pixel(self.model, self.train_loader)
        return metrics["loss"], self.num_examples, {"mse": metrics["mse"]}


def _load_initial_parameters(
    model: UNetCNN, initial_parameters: List[np.ndarray]
) -> None:
    try:
        set_parameters(model, initial_parameters)
    except (RuntimeError, ValueError) as err:
        raise ValueError(
            f"initial_parameters do not match the UNet architecture: {err}"
        ) from err


def get_evaluate_fn(
    test_loader: DataLoader,
    in_channels: int = 3,
    base_filters: int = 32,
):
    """Return a server-side evaluation function for centralised test set."""

    def evaluate_fn(
        server_round: int,
        parameters: fl.common.NDArrays,
        config: Dict[str, fl.common.Scalar],
    ) -> Optional[Tuple[float, Dict[str, fl.common.Scalar]]]:
        device = _get_device()
        model = UNetCNN(
            in_channels=in_channels,
            out_channels=1,
            base_filters=base_filters,
        ).to(device)
        set_parameters(model, parameters)
        metrics = evaluate_sparse_pixel(model, test_loader)
        print(
            f"  [Server] Round {server_round}: "
            f"loss={metrics['loss']:.4f}, mse={metrics['mse']:.6f}, "
            f"rmse={metrics['rmse']:.6f}"
        )
        return metrics["loss"], {"mse": metrics["mse"], "rmse": metrics["rmse"]}

    return evaluate_fn


def run_centralised(
    da_train: xr.DataArray,
    da_test: xr.DataArray,
    input_mask_path: str,
    output_mask_path: str,
    num_epochs: int = 5,
    batch_size: int = 16,
    lr: float = 0.001,
    in_channels: int = 3,
    base_filters: int = 32,
    patch_size: int = 32,
    stride: int = 32,
    use_attention: bool = True,
    output_activation: Optional[str] = None,
    initial_parameters: Optional[List[np.ndarray]] = None,
    output_region_path: Optional[str] = None,
) -> Dict:
    """Train a single model on all data (centralised baseline).

    ``initial_parameters`` (e.g. ERA5-pretrained weights, in
    :func:`~fl4hma.training.training.get_parameters` order) replace the
    random initialisation; they must match the UNet built from the other
    arguments.

    ``output_region_path`` (a 2D ``(lat, lon)`` ``.npy`` mask, e.g. a country
    boundary mask) restricts training and test to one region, as for a
    federated client with ``client_output_masks``: the loss is on
    ``region & output_mask`` and training crops overlap the region (see
    :meth:`~fl4hma.data.torch_dataset.StationPatchDataset.with_output_region`).
    Normalisation still uses the statistics of the whole training domain.

    Returns dict with ``model``, ``train_losses``, ``test_metrics``.
    """
    device = _get_device()

    train_ds = StationPatchDataset(
        da_train,
        input_mask_path=input_mask_path,
        output_mask_path=output_mask_path,
        patch_size=patch_size,
        stride=stride,
    )
    test_ds = StationPatchDataset(
        da_test,
        input_mask_path=input_mask_path,
        output_mask_path=output_mask_path,
        patch_size=patch_size,
        stride=stride,
        norm_stats=train_ds.norm_stats,
    )
    if output_region_path is not None:
        train_ds = train_ds.with_output_region(output_region_path)
        test_ds = test_ds.with_output_region(output_region_path)
        if len(train_ds) == 0:
            raise ValueError(f"No labelled pixel in region {output_region_path}")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = UNetCNN(
        in_channels=in_channels,
        out_channels=1,
        base_filters=base_filters,
        use_attention=use_attention,
        output_activation=output_activation,
    )
    if initial_parameters is not None:
        _load_initial_parameters(model, initial_parameters)
    model = model.to(device)

    print("=" * 60)
    print("Centralised Training")
    print("=" * 60)
    print(f"  Train samples : {len(train_ds)}")
    print(f"  Test samples  : {len(test_ds)}")
    print(f"  Epochs        : {num_epochs}")
    print(f"  Device        : {device}")
    print()

    train_losses = []
    test_metrics_history = []

    # One optimizer for the whole run, so Adam's state carries across epochs
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(num_epochs):
        loss = train_sparse_pixel(model, train_loader, optimizer=optimizer)
        test_met = evaluate_sparse_pixel(model, test_loader)
        train_losses.append(loss)
        test_metrics_history.append(test_met)
        print(
            f"  Epoch {epoch + 1}/{num_epochs}: "
            f"train_loss={loss:.4f}, test_mse={test_met['mse']:.6f}, "
            f"test_rmse={test_met['rmse']:.6f}"
        )

    final_test = evaluate_sparse_pixel(model, test_loader)
    print(f"\nFinal centralised test MSE : {final_test['mse']:.6f}")
    print(f"Final centralised test RMSE: {final_test['rmse']:.6f}")

    return {
        "model": model,
        "train_losses": train_losses,
        "test_metrics_history": test_metrics_history,
        "final_test_metrics": final_test,
    }


def run_federated(
    da_train: xr.DataArray,
    da_test: xr.DataArray,
    country_masks: Dict[str, str],
    output_mask_path: str,
    centralised_mask_path: str,
    test_input_mask_path: Optional[str] = None,
    num_rounds: int = 5,
    local_epochs: int = 1,
    batch_size: int = 16,
    lr: float = 0.001,
    in_channels: int = 3,
    base_filters: int = 32,
    patch_size: int = 32,
    stride: int = 32,
    aggregation: Optional[AggregationConfig] = None,
    initial_parameters: Optional[List[np.ndarray]] = None,
    client_output_masks: Optional[Dict[str, str]] = None,
    exclude_years: Optional[List[int]] = None,
) -> Dict:
    """Run Flower simulation with per-country clients.

    Parameters
    ----------
    da_train, da_test : xr.DataArray
        APHRODITE data arrays with dims (variable, time, lat, lon).
    country_masks : dict
        ``{country_name: path_to_mask.npy}``
    output_mask_path : str
        Path to the output (land) mask.
    centralised_mask_path : str
        Path to combined mask used for server-side test evaluation.
    test_input_mask_path : str or None
        If given, use this mask for server-side test evaluation instead of
        *centralised_mask_path*.  Useful when the test-time input mask
        should differ from the training union mask.
    num_rounds : int
        Number of FL communication rounds.
    local_epochs : int
        Client-local training epochs per round.
    aggregation : AggregationConfig or None
        Server aggregation method (FedAvg, FedProx, FedAdam, FedYogi,
        FedAdagrad). Defaults to FedAvg.
    initial_parameters : list of np.ndarray or None
        Global model weights for round 1, e.g. from ERA5 pretraining (as
        returned by :func:`~fl4hma.training.training.get_parameters`). Must
        match the UNet built from ``in_channels``/``base_filters``. Defaults
        to a random initialisation.
    client_output_masks : dict or None
        ``{country_name: region_mask.npy}``. If given, each client's loss and
        training patches are restricted to its region (intersected with the
        output mask), as a client only holds data for its own territory.
        Clients whose region has no labelled pixel are dropped. Server
        evaluation still uses the full output mask.
    exclude_years : list of int or None
        Training years left out of every client's data, e.g. as non-member
        days for privacy attacks.

    Returns
    -------
    dict with ``model``, ``history``, ``rounds``, ``losses``, ``mse_values``, ``config``.
    """
    aggregation = aggregation or AggregationConfig()
    np.random.seed(42)
    torch.manual_seed(42)

    # --- Per-country training datasets ---
    # Every dataset (clients and test) is scaled with the training-period stats.
    norm_stats = NormStats.from_dataarray(da_train)
    client_datasets = build_country_datasets(
        da_train,
        country_masks,
        output_mask_path,
        patch_size=patch_size,
        stride=stride,
        client_output_masks=client_output_masks,
        norm_stats=norm_stats,
    )
    if exclude_years:
        client_datasets = {
            name: ds.without_years(exclude_years)
            for name, ds in client_datasets.items()
        }
    dropped_clients = [name for name, ds in client_datasets.items() if len(ds) == 0]
    for name in dropped_clients:
        print(f"  Dropping client '{name}': no labelled pixel in its region")
        del client_datasets[name]
    if not client_datasets:
        raise ValueError("No client has training data")
    client_list = list(client_datasets.values())

    num_clients = len(client_datasets)
    country_names = list(client_datasets.keys())

    print("=" * 64)
    print("Federated Learning – Sparse Pixel APHRODITE (Flower)")
    print("=" * 64)
    print(f"  Clients       : {num_clients} ({', '.join(country_names)})")
    print(f"  Rounds        : {num_rounds}")
    print(f"  Local epochs  : {local_epochs}")
    print(f"  Aggregation   : {aggregation}")
    print(f"  Device        : {DEVICE}")
    print()

    for name, ds in client_datasets.items():
        print(f"  Client '{name}': {len(ds)} patches")
    print()

    # --- Test dataset (use explicit test mask or fall back to centralised) ---
    _test_mask = test_input_mask_path or centralised_mask_path
    test_ds = StationPatchDataset(
        da_test,
        input_mask_path=_test_mask,
        output_mask_path=output_mask_path,
        patch_size=patch_size,
        stride=stride,
        norm_stats=norm_stats,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # --- Client factory ---
    build_client = partial(
        AphroFlowerClient,
        local_epochs=local_epochs,
        batch_size=batch_size,
        lr=lr,
        in_channels=in_channels,
        base_filters=base_filters,
    )

    # --- Strategy ---
    initial_model = UNetCNN(
        in_channels=in_channels,
        out_channels=1,
        base_filters=base_filters,
    )
    if initial_parameters is not None:
        _load_initial_parameters(initial_model, initial_parameters)
    initial_params = fl.common.ndarrays_to_parameters(
        get_parameters(initial_model),
    )

    # Container to capture the final global parameters
    _final_params: List[np.ndarray] = []

    _inner_eval = get_evaluate_fn(
        test_loader,
        in_channels=in_channels,
        base_filters=base_filters,
    )

    def _capturing_eval(server_round, parameters, config):
        _final_params.clear()
        _final_params.extend(parameters)
        return _inner_eval(server_round, parameters, config)

    strategy = build_strategy(
        aggregation,
        initial_params,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        evaluate_fn=_capturing_eval,
    )

    # --- Simulation ---
    history = run_ray_simulation(
        client_list,
        build_client,
        num_rounds=num_rounds,
        strategy=strategy,
    )

    # --- Collect results ---
    rounds = [r for r, _ in history.losses_centralized]
    losses = [l for _, l in history.losses_centralized]
    mse_values = [m for _, m in history.metrics_centralized.get("mse", [])]
    rmse_values = [m for _, m in history.metrics_centralized.get("rmse", [])]

    final_mse = mse_values[-1] if mse_values else 0.0
    final_rmse = rmse_values[-1] if rmse_values else 0.0
    print()
    print(f"Final federated test MSE  after {num_rounds} rounds: {final_mse:.6f}")
    print(f"Final federated test RMSE after {num_rounds} rounds: {final_rmse:.6f}")

    # Reconstruct final global model from captured parameters
    final_model = UNetCNN(
        in_channels=in_channels,
        out_channels=1,
        base_filters=base_filters,
    ).to(_get_device())
    if _final_params:
        set_parameters(final_model, _final_params)
    final_model.eval()

    return {
        "model": final_model,
        "history": history,
        "rounds": rounds,
        "losses": losses,
        "mse_values": mse_values,
        "rmse_values": rmse_values,
        "final_mse": final_mse,
        "final_rmse": final_rmse,
        "config": {
            "num_clients": num_clients,
            "country_names": country_names,
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "aggregation": aggregation.model_dump(),
            "pretrained_init": initial_parameters is not None,
            "client_output_masks": client_output_masks is not None,
            "dropped_clients": dropped_clients,
            "exclude_years": list(exclude_years or []),
        },
    }
