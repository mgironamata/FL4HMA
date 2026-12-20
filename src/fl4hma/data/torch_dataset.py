import copy
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, Optional

import numpy as np
import torch
import xarray as xr
from torch.utils.data import DataLoader, Dataset, Subset


@dataclass(frozen=True)
class NormStats:
    """Per-channel z-score statistics, shared by every dataset of an experiment.

    Compute them once from the APHRODITE training period and pass them to every
    dataset (training, validation, test, ERA5 pretraining), so a model always
    sees inputs and targets on the same scale and predictions are denormalised
    with the statistics the model was trained on.

    Attributes:
        mean: Channel means, shape ``(n_channels,)``.
        std: Channel standard deviations (including the ``1e-6`` floor), shape
            ``(n_channels,)``.
    """

    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32).reshape(-1)
        std = np.asarray(self.std, dtype=np.float32).reshape(-1)
        if mean.shape != std.shape:
            raise ValueError(f"mean {mean.shape} and std {std.shape} differ in shape")
        if not (np.isfinite(mean).all() and np.isfinite(std).all()) or np.any(std <= 0):
            raise ValueError("NormStats must be finite with positive std")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    @property
    def n_channels(self) -> int:
        return self.mean.size

    @classmethod
    def from_dataarray(
        cls,
        dataarray: xr.DataArray,
        log_transform_channel: Optional[int] = None,
        log_eps: float = 1.0,
    ) -> "NormStats":
        """Compute statistics as :class:`StationPatchDataset` would on ``dataarray``.

        Args:
            dataarray: Data with dims ``(variable, time, lat, lon)``, normally
                the APHRODITE training period.
            log_transform_channel: Channel log-transformed before the
                statistics, as in :class:`StationPatchDataset`.
            log_eps: Epsilon of that log transform.

        Returns:
            The channel statistics.
        """
        data = dataarray.transpose("variable", "time", "lat", "lon").values
        return cls._from_array(data.astype(np.float32), log_transform_channel, log_eps)

    @classmethod
    def _from_array(
        cls,
        data: np.ndarray,
        log_transform_channel: Optional[int],
        log_eps: float,
    ) -> "NormStats":
        means, stds = [], []
        for channel, values in enumerate(data):
            if channel == log_transform_channel:
                values = np.log(values + log_eps)
            means.append(np.nanmean(values))
            stds.append(np.nanstd(values) + 1e-6)
        return cls(np.array(means), np.array(stds))


class StationPatchDataset(Dataset):
    """
    PyTorch Dataset that extracts spatial patches from an xarray DataArray
    and applies station-based or random masking.

    Parameters
    ----------
    dataarray : xr.DataArray
        Shape (variable, time, lat, lon).
    input_mask_path : str or None
        Path to a ``.npy`` binary mask for input masking.
        Supports 2D (lat, lon) or 3D (year, lat, lon) masks.
        If None, ``input_sparsity`` is used (random mask).
    output_mask_path : str or None
        Path to a ``.npy`` binary mask for output masking.
        If None, ``output_sparsity`` is used (random mask).
    input_sparsity : float or None
        Probability a pixel is visible when no mask file is given.
    output_sparsity : float or None
        Probability a pixel has a label when no mask file is given.
    patch_size : int
    stride : int
    normalize : bool
    log_transform_channel : int or None
        Channel index to apply ``log(x + log_eps)`` before z-scoring.
        Use ``0`` for precipitation (the climate-variable channel).
    log_eps : float
        Epsilon added before the log transform to avoid ``log(0)``.
        Default 1.0 is appropriate for daily precipitation in mm.
    mask_start_year : int
        The first year covered by a 3D yearly mask (default 1998).
    norm_stats : NormStats or None
        Statistics to normalise with. Pass the training-period statistics to
        every dataset of an experiment (see :class:`NormStats`). If None, they
        are computed from ``dataarray`` itself, which is only right for the
        training data.
    """

    def __init__(
        self,
        dataarray: xr.DataArray,
        input_mask_path: Optional[str] = None,
        output_mask_path: Optional[str] = None,
        input_sparsity: Optional[float] = None,
        output_sparsity: Optional[float] = None,
        patch_size: int = 32,
        stride: int = 32,
        normalize: bool = True,
        log_transform_channel: Optional[int] = None,
        log_eps: float = 1.0,
        dtype: torch.dtype = torch.float32,
        mask_start_year: int = 1998,
        norm_stats: Optional[NormStats] = None,
    ):
        assert set(dataarray.dims) == {
            "variable",
            "time",
            "lat",
            "lon",
        }, "DataArray must have dims ('variable', 'time', 'lat', 'lon')"

        years = dataarray.time.dt.year
        self.start_year = int(years.min().item())
        self.end_year = int(years.max().item())
        self.patch_size = patch_size
        self.stride = stride
        self.dtype = dtype
        self.mask_start_year = mask_start_year
        self.log_transform_channel = log_transform_channel
        self.log_eps = log_eps

        # Convert to numpy
        self.data = dataarray.transpose("variable", "time", "lat", "lon").values.astype(
            np.float32
        )
        n_channels = self.data.shape[0]

        if norm_stats is not None:
            if not normalize:
                raise ValueError("norm_stats requires normalize=True")
            if norm_stats.n_channels != n_channels:
                raise ValueError(
                    f"norm_stats has {norm_stats.n_channels} channels, "
                    f"data has {n_channels}"
                )
        elif normalize:
            norm_stats = NormStats._from_array(
                self.data, log_transform_channel, log_eps
            )
        else:
            norm_stats = NormStats(np.zeros(n_channels), np.ones(n_channels))
        self.norm_stats = norm_stats

        if log_transform_channel is not None:
            self.data[log_transform_channel] = np.log(
                self.data[log_transform_channel] + log_eps
            )

        self.mean = norm_stats.mean.reshape(n_channels, 1, 1, 1)
        self.std = norm_stats.std.reshape(n_channels, 1, 1, 1)
        if normalize:
            self.data = (self.data - self.mean) / self.std

        self.channels, self.time_len, self.lat_len, self.lon_len = self.data.shape

        # Precompute patch indices
        self.indices = []
        for t in range(self.time_len):
            for i in range(0, self.lat_len - patch_size + 1, stride):
                for j in range(0, self.lon_len - patch_size + 1, stride):
                    self.indices.append((t, i, j))

        # Training crop origins; None = anywhere (see with_output_region)
        self.allowed_origins: Optional[np.ndarray] = None

        # Input mask
        if input_mask_path is not None:
            self.station_mask = self._load_input_mask(input_mask_path)
        elif input_sparsity is not None:
            self.input_sparsity = input_sparsity
        else:
            raise ValueError("Provide input_mask_path or input_sparsity")

        # Output mask
        if output_mask_path is not None:
            self.output_mask = np.load(output_mask_path)
        elif output_sparsity is not None:
            self.output_sparsity = output_sparsity
        else:
            raise ValueError("Provide output_mask_path or output_sparsity")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if idx >= len(self.indices) or idx < -len(self.indices):
            raise IndexError(
                f"index {idx} out of range for dataset of length {len(self)}"
            )

        t, i, j = self.indices[idx]
        ps = self.patch_size

        patch = self.data[:, t, i : i + ps, j : j + ps]
        patch = torch.tensor(patch, dtype=self.dtype)

        np.random.seed(idx)

        # Input mask
        if hasattr(self, "station_mask"):
            if self.station_mask.ndim == 2:
                input_mask = torch.tensor(
                    self.station_mask[i : i + ps, j : j + ps],
                    dtype=torch.bool,
                )
            else:
                input_mask = torch.tensor(
                    self.station_mask[t, i : i + ps, j : j + ps],
                    dtype=torch.bool,
                )
        else:
            input_mask = torch.rand(ps, ps) < self.input_sparsity

        # Output mask
        if hasattr(self, "output_mask"):
            output_mask = torch.tensor(
                self.output_mask[i : i + ps, j : j + ps],
                dtype=torch.bool,
            )
        else:
            output_mask = torch.rand(ps, ps) < self.output_sparsity

        # Apply input mask (zero out missing pixels in channel 0)
        sparse_input = patch.clone()
        sparse_input[0, ~input_mask] = 0.0

        # Sparse target (only labelled pixels; unlabelled = -1)
        sparse_target = patch[0].clone().unsqueeze(0)
        sparse_target[0, ~output_mask] = -1.0

        return sparse_input, sparse_target, input_mask.float(), output_mask.float()

    def denormalise(self, pred: torch.Tensor, channel: int = 0) -> torch.Tensor:
        """Invert z-score (and log transform if applied) for model predictions.

        Args:
            pred: Model predictions in normalised space, any shape.
            channel: Which dataset channel the predictions correspond to.
                Defaults to 0 (the climate variable channel).

        Returns:
            Predictions in physical units (same shape as ``pred``).
        """
        mean = float(self.mean[channel].flat[0])
        std = float(self.std[channel].flat[0])
        out = pred * std + mean
        if self.log_transform_channel == channel:
            out = torch.exp(out) - self.log_eps
        return out

    def with_input_mask(self, input_mask_path: str) -> "StationPatchDataset":
        """Return a dataset that shares this one's data but uses another input mask.

        The normalised data array, patch indices and output mask are shared by
        reference rather than copied, so many per-client datasets built from
        the same data cost one array in memory (and in a single pickle).

        Args:
            input_mask_path: Path to a ``.npy`` 2D (lat, lon) or 3D
                (year, lat, lon) station mask.

        Returns:
            A new ``StationPatchDataset`` with ``station_mask`` loaded from
            ``input_mask_path``.
        """
        derived = copy.copy(self)
        derived.__dict__.pop("input_sparsity", None)
        derived.station_mask = self._load_input_mask(input_mask_path)
        return derived

    def with_output_region(self, region_mask_path: str) -> "StationPatchDataset":
        """Return a dataset whose loss is restricted to a region of the output mask.

        Used for federated clients that hold data only for their own region
        (e.g. a country): the loss mask becomes ``region & output_mask``, the
        fixed evaluation grid keeps only patches with at least one labelled
        pixel, and :func:`training_patch_origins` draws training crops only
        from origins whose patch overlaps the region. Data and input mask are
        shared by reference.

        Args:
            region_mask_path: Path to a 2D ``(lat, lon)`` ``.npy`` mask.

        Returns:
            A new ``StationPatchDataset``; empty if the region has no labelled
            pixel.

        Raises:
            ValueError: If the dataset has no output mask file or the region's
                shape differs from the grid.
        """
        if not hasattr(self, "output_mask"):
            raise ValueError("with_output_region requires an output mask file")
        region = np.load(region_mask_path).astype(bool)
        if region.shape != (self.lat_len, self.lon_len):
            raise ValueError(
                f"Region mask shape {region.shape} does not match the grid "
                f"{(self.lat_len, self.lon_len)}"
            )
        output_mask = (region & self.output_mask.astype(bool)).astype(
            self.output_mask.dtype
        )
        touches = _patch_overlap(output_mask.astype(bool), self.patch_size)
        derived = copy.copy(self)
        derived.output_mask = output_mask
        derived.indices = [(t, i, j) for t, i, j in self.indices if touches[i, j]]
        derived.allowed_origins = np.argwhere(touches)
        return derived

    def _load_input_mask(self, input_mask_path: str) -> np.ndarray:
        mask = np.load(input_mask_path)
        if mask.ndim > 2:
            mask = self._expand_yearly_to_daily(mask)
        return mask

    def _expand_yearly_to_daily(self, yearly_mask: np.ndarray) -> np.ndarray:
        """
        Expand a yearly mask (year, lat, lon) to daily resolution (time, lat, lon),
        sliced to the dataset's time period and accounting for leap years.
        """
        start_year = self.start_year
        end_year = self.end_year
        yearly_mask = yearly_mask[
            start_year - self.mask_start_year : end_year - self.mask_start_year + 1
        ]

        daily_mask = []
        for year in range(start_year, end_year + 1):
            year_mask = yearly_mask[year - start_year]
            days_in_year = (
                366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
            )
            daily_mask.append(
                np.repeat(year_mask[np.newaxis, :, :], days_in_year, axis=0)
            )

        return np.concatenate(daily_mask, axis=0)


def _patch_overlap(mask: np.ndarray, patch_size: int) -> np.ndarray:
    """For every valid patch origin ``(i, j)``, whether the patch touches ``mask``.

    Args:
        mask: 2D boolean mask.
        patch_size: Patch edge length.

    Returns:
        Boolean array of shape ``(H - patch_size + 1, W - patch_size + 1)``.
    """
    c = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    p = patch_size
    window = c[p:, p:] - c[:-p, p:] - c[p:, :-p] + c[:-p, :-p]
    return window > 0


@contextmanager
def training_patch_origins(loader: DataLoader) -> Iterator[None]:
    """Temporarily sample fresh uniform crop origins for one training epoch.

    Time indices and sample counts are preserved. All channels and masks use
    the same crop through the dataset's existing item extraction. The fixed
    evaluation grid is restored on exit, including when training raises.

    Args:
        loader: Training loader. Station datasets, including those wrapped in
            Subset, receive random origins; other dataset types are unchanged.
            Persistent worker processes are unsupported because they retain
            stale copies of the dataset indices.

    Yields:
        Control while the sampled training indices are active.

    Raises:
        ValueError: If persistent workers would prevent refreshing origins.
    """
    dataset = loader.dataset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    if not isinstance(dataset, StationPatchDataset):
        yield
        return
    if loader.persistent_workers:
        raise ValueError("Random training origins require persistent_workers=False")
    original = dataset.indices
    if not original:
        yield
        return
    allowed = getattr(dataset, "allowed_origins", None)
    if allowed is not None:
        pick = torch.randint(len(allowed), (len(original),)).numpy()
        rows, cols = torch.from_numpy(allowed[pick, 0]), torch.from_numpy(
            allowed[pick, 1]
        )
    else:
        rows = torch.randint(dataset.lat_len - dataset.patch_size + 1, (len(original),))
        cols = torch.randint(dataset.lon_len - dataset.patch_size + 1, (len(original),))
    dataset.indices = [
        (time, row, col)
        for (time, _, _), row, col in zip(original, rows.tolist(), cols.tolist())
    ]
    try:
        yield
    finally:
        dataset.indices = original


def build_country_datasets(
    da: xr.DataArray,
    country_masks: Dict[str, str],
    output_mask_path: str,
    patch_size: int = 32,
    stride: int = 32,
    client_output_masks: Optional[Dict[str, str]] = None,
    norm_stats: Optional[NormStats] = None,
) -> Dict[str, StationPatchDataset]:
    """Create one ``StationPatchDataset`` per country.

    The data array is normalised once and shared by every country dataset;
    only the station (input) mask, and optionally the loss region, differ.

    Args:
        da: Data with dims (variable, time, lat, lon).
        country_masks: ``{country_name: path_to_station_mask.npy}``.
        output_mask_path: Path to the output (land) mask.
        patch_size: Patch edge length in pixels.
        stride: Patch stride in pixels.
        client_output_masks: Optional ``{country_name: region_mask.npy}``.
            If given, each client's loss is restricted to its region (see
            :meth:`StationPatchDataset.with_output_region`); otherwise every
            client is scored on the whole output mask.
        norm_stats: Normalisation statistics; if None, computed from ``da``.

    Returns:
        ``{country_name: dataset}`` in the order of ``country_masks``.

    Raises:
        ValueError: If ``client_output_masks`` lacks a country.
    """
    if client_output_masks is not None:
        missing = [c for c in country_masks if c not in client_output_masks]
        if missing:
            raise ValueError(f"client_output_masks has no region for {missing}")
    mask_paths = list(country_masks.values())
    if not mask_paths:
        return {}
    base = StationPatchDataset(
        dataarray=da,
        input_mask_path=mask_paths[0],
        output_mask_path=output_mask_path,
        patch_size=patch_size,
        stride=stride,
        norm_stats=norm_stats,
    )
    datasets = {
        country: base if k == 0 else base.with_input_mask(mask_path)
        for k, (country, mask_path) in enumerate(country_masks.items())
    }
    if client_output_masks is not None:
        datasets = {
            country: ds.with_output_region(client_output_masks[country])
            for country, ds in datasets.items()
        }
    return datasets
