from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch.utils.data import DataLoader

from fl4hma.data.torch_dataset import NormStats, StationPatchDataset
from fl4hma.training.training import evaluate_sparse_pixel, train_sparse_pixel

VALIDATION_START_YEAR = 2008


class PretrainConfig(BaseModel):
    """Server-side ERA5 pretraining settings, for any APHRODITE variable.

    The model and patch settings must match the later fine-tuning run so the
    pretrained weights can seed it. So must the normalisation: ERA5 and the
    validation data are scaled with the statistics of the APHRODITE training
    period (``train_path``), which the fine-tuning runs use too.

    Attributes:
        era5_path: Daily ERA5 NetCDF on the APHRODITE grid, holding
            ``variable`` (see :mod:`fl4hma.data.era5`).
        train_path: APHRODITE training NetCDF of the fine-tuning runs; only
            its normalisation statistics are used.
        val_path: APHRODITE validation NetCDF (2008-2011), used only to
            report skill on the downstream task after each epoch.
        land_mask_path: 2D land-sea mask for ``variable``; the loss is
            computed on land only.
        val_input_mask_path: Station mask for ``variable`` used as input for
            validation.
        results_dir: Where ``model.pt`` and ``history.json`` are written.
        elevation_path: Optional elevation channel (as in the FL configs).
        variable: APHRODITE/ERA5 variable name, e.g. ``"tave"`` or
            ``"precip"``.
        station_density: Fraction of land pixels shown as input. Pretraining
            uses no real station mask: visible "stations" are drawn at random
            on land, independently for every sample (so they differ within a
            batch and between epochs). The default is close to both real
            centralised networks (tave ~1.4%, precip ~1.7% of land).
        end_year: Last pretraining year; must precede validation (2008).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    era5_path: str
    train_path: str
    val_path: str
    land_mask_path: str
    val_input_mask_path: str
    results_dir: str
    elevation_path: Optional[str] = None
    variable: str = "tave"
    lon_slice: List[float] = [60.0, 105.0]
    lat_slice: List[float] = [20.0, 40.0]
    start_year: int = 1979
    end_year: int = 2007
    in_channels: int = Field(default=4, ge=1)
    base_filters: int = Field(default=32, ge=1)
    epochs: int = Field(default=5, ge=1)
    batch_size: int = Field(default=16, ge=1)
    lr: float = Field(default=1e-3, gt=0.0)
    patch_size: int = Field(default=32, ge=1)
    stride: int = Field(default=16, ge=1)
    station_density: float = Field(default=0.015, gt=0.0, le=1.0)
    seed: int = 42

    @model_validator(mode="after")
    def _check(self) -> "PretrainConfig":
        if self.stride > self.patch_size:
            raise ValueError("stride must be <= patch_size")
        if self.start_year > self.end_year:
            raise ValueError("start_year must be <= end_year")
        if self.end_year >= VALIDATION_START_YEAR:
            raise ValueError(
                f"Pretraining must end before {VALIDATION_START_YEAR} "
                f"(validation/test), got end_year={self.end_year}"
            )
        return self


class RandomStationPatchDataset(StationPatchDataset):
    """Patch dataset whose input stations are random land pixels per sample.

    The base dataset is built with the land mask as both input and output
    mask; each ``__getitem__`` then keeps a fresh Bernoulli(``density``)
    subset of the land pixels as visible inputs. Locations are drawn from
    torch's global RNG, so they are reproducible under ``torch.manual_seed``
    but differ for every sample, batch and epoch.

    Args:
        dataarray: Data with dims ``(variable, time, lat, lon)``.
        land_mask_path: 2D land-sea mask (``.npy``).
        density: Probability that a land pixel is a visible station.
        **kwargs: Passed to :class:`StationPatchDataset` (patch size etc.).
    """

    def __init__(
        self,
        dataarray: xr.DataArray,
        land_mask_path: str,
        density: float,
        **kwargs,
    ) -> None:
        super().__init__(
            dataarray,
            input_mask_path=land_mask_path,
            output_mask_path=land_mask_path,
            **kwargs,
        )
        if self.station_mask.ndim != 2:
            raise ValueError("land_mask_path must be a 2D (lat, lon) mask")
        self.density = density

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sparse_in, target, land, output_mask = super().__getitem__(idx)
        visible = land.bool() & (torch.rand(land.shape) < self.density)
        sparse_in[0, ~visible] = 0.0
        return sparse_in, target, visible.float(), output_mask


def build_pretrain_dataset(
    da: xr.DataArray, cfg: PretrainConfig, norm_stats: NormStats
) -> RandomStationPatchDataset:
    """Build the ERA5 pretraining dataset with random station locations.

    Args:
        da: ERA5 data with dims ``(variable, time, lat, lon)``.
        cfg: Pretraining settings.
        norm_stats: APHRODITE training-period statistics to scale ERA5 with.

    Returns:
        Dataset with fresh random land stations per sample and the loss on
        land.

    Raises:
        ValueError: If ``da`` contains days after ``cfg.end_year``.
    """
    last_year = int(da.time.dt.year.max())
    if last_year > cfg.end_year:
        raise ValueError(
            f"Pretraining data has days after end_year={cfg.end_year} "
            f"(last year {last_year})"
        )
    return RandomStationPatchDataset(
        da,
        land_mask_path=cfg.land_mask_path,
        density=cfg.station_density,
        patch_size=cfg.patch_size,
        stride=cfg.stride,
        norm_stats=norm_stats,
    )


def pretrain(
    model: nn.Module,
    da_era5: xr.DataArray,
    da_val: xr.DataArray,
    cfg: PretrainConfig,
    norm_stats: NormStats,
) -> Dict[str, List[float]]:
    """Train ``model`` in place on ERA5 and report APHRODITE validation skill.

    Args:
        model: UNet with the same architecture as the fine-tuning model.
        da_era5: ERA5 pretraining data.
        da_val: APHRODITE validation data.
        cfg: Pretraining settings.
        norm_stats: APHRODITE training-period statistics
            (``NormStats.from_dataarray`` of ``cfg.train_path``), used for
            both ERA5 and validation data.

    Returns:
        Per-epoch ``train_loss``, ``val_mse`` and ``val_rmse`` (normalised
        units, comparable with the federated server evaluation).
    """
    train_loader = DataLoader(
        build_pretrain_dataset(da_era5, cfg, norm_stats),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    val_ds = StationPatchDataset(
        da_val,
        input_mask_path=cfg.val_input_mask_path,
        output_mask_path=cfg.land_mask_path,
        patch_size=cfg.patch_size,
        stride=cfg.stride,
        norm_stats=norm_stats,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    history: Dict[str, List[float]] = {"train_loss": [], "val_mse": [], "val_rmse": []}
    # One optimizer for the whole run, so Adam's state carries across epochs
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for epoch in range(cfg.epochs):
        loss = train_sparse_pixel(model, train_loader, optimizer=optimizer)
        val = evaluate_sparse_pixel(model, val_loader)
        history["train_loss"].append(loss)
        history["val_mse"].append(val["mse"])
        history["val_rmse"].append(val["rmse"])
        print(
            f"  Epoch {epoch + 1}/{cfg.epochs}: train_loss={loss:.4f}, "
            f"val_mse={val['mse']:.6f}, val_rmse={val['rmse']:.6f}",
            flush=True,
        )
    return history
