import copy
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, Optional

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
        # Year of each time index, so training days can be filtered by year
        self.time_years = years.values.astype(int)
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

        # Fixed patch grid, with a last patch flush with each far edge so the
        # whole domain is covered whatever the stride.
        row_starts = _patch_starts(self.lat_len, patch_size, stride)
        col_starts = _patch_starts(self.lon_len, patch_size, stride)
        self.indices = [
            (t, i, j)
            for t in range(self.time_len)
            for i in row_starts
            for j in col_starts
        ]
        # Where grid patches overlap, each pixel is scored by one patch only
        # (the one whose centre is nearest), so metrics count it once.
        self._row_owned = _owned_positions(row_starts, patch_size, self.lat_len)
        self._col_owned = _owned_positions(col_starts, patch_size, self.lon_len)
        # True while training_patch_origins has replaced the grid by random crops
        self.random_origins = False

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

        # Training crops may hang off the domain (see training_patch_origins);
        # off-domain cells are zero, never stations and never labelled.
        patch = torch.tensor(_crop(self.data[:, t], i, j, ps, 0.0), dtype=self.dtype)
        inside = torch.from_numpy(_inside(i, j, ps, self.lat_len, self.lon_len))

        np.random.seed(idx)

        # Input mask
        if hasattr(self, "station_mask"):
            stations = (
                self.station_mask
                if self.station_mask.ndim == 2
                else self.station_mask[t]
            )
            input_mask = torch.tensor(_crop(stations, i, j, ps, 0), dtype=torch.bool)
        else:
            input_mask = torch.rand(ps, ps) < self.input_sparsity
        input_mask &= inside

        # Output mask
        if hasattr(self, "output_mask"):
            output_mask = torch.tensor(
                _crop(self.output_mask, i, j, ps, 0), dtype=torch.bool
            )
        else:
            output_mask = torch.rand(ps, ps) < self.output_sparsity
        output_mask &= inside

        # On the fixed grid, score each pixel in one patch only
        if not self.random_origins:
            output_mask &= self._owned_mask(i, j)

        # Apply input mask (zero out missing pixels in channel 0)
        sparse_input = patch.clone()
        sparse_input[0, ~input_mask] = 0.0

        # Sparse target (only labelled pixels; unlabelled = -1)
        sparse_target = patch[0].clone().unsqueeze(0)
        sparse_target[0, ~output_mask] = -1.0

        return sparse_input, sparse_target, input_mask.float(), output_mask.float()

    def _owned_mask(self, i: int, j: int) -> torch.Tensor:
        """Pixels of the grid patch at ``(i, j)`` that this patch scores.

        Args:
            i: Patch row origin, a fixed-grid start.
            j: Patch column origin, a fixed-grid start.

        Returns:
            Boolean ``(patch_size, patch_size)`` mask; all True for an origin
            that is not on the grid.
        """
        ps = self.patch_size
        rows = self._row_owned.get(i, np.ones(ps, dtype=bool))
        cols = self._col_owned.get(j, np.ones(ps, dtype=bool))
        return torch.from_numpy(np.outer(rows, cols))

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

    def without_years(self, years: Iterable[int]) -> "StationPatchDataset":
        """Return a dataset without the patches of some years.

        The time axis is unchanged, so daily masks expanded from yearly masks
        stay aligned; only the patch indices of the excluded years are dropped.
        Arrays and masks are shared with this dataset, which is not modified.

        Args:
            years: Years to exclude.

        Returns:
            A shallow copy whose ``indices`` skip every day of ``years``.

        Raises:
            ValueError: If a year is outside the dataset's period.
        """
        years = set(int(y) for y in years)
        outside = sorted(y for y in years if not self.start_year <= y <= self.end_year)
        if outside:
            raise ValueError(
                f"years {outside} are outside the dataset period "
                f"{self.start_year}-{self.end_year}"
            )
        derived = copy.copy(self)
        derived.indices = [
            (t, i, j) for t, i, j in self.indices if self.time_years[t] not in years
        ]
        return derived

    def with_output_region(self, region_mask_path: str) -> "StationPatchDataset":
        """Return a dataset whose loss is restricted to a region of the output mask.

        Used for federated clients that hold data only for their own region
        (e.g. a country): the loss mask becomes ``region & output_mask``, the
        fixed evaluation grid keeps only patches that score at least one
        labelled pixel (see :meth:`_owned_mask`), and
        :func:`training_patch_origins` draws training crops only from (padded)
        origins whose patch overlaps the region, so every region cell is
        trained on equally often. Data and input mask are shared by
        reference.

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
        derived = copy.copy(self)
        derived.output_mask = output_mask
        labelled = output_mask.astype(bool)
        ps = self.patch_size
        scores = {
            (i, j): bool(
                (
                    labelled[i : i + ps, j : j + ps] & self._owned_mask(i, j).numpy()
                ).any()
            )
            for i, j in {(i, j) for _, i, j in self.indices}
        }
        derived.indices = [(t, i, j) for t, i, j in self.indices if scores[(i, j)]]
        # Padded training origins (as in training_patch_origins) touching the region
        pad = ps - 1
        touches = _patch_overlap(np.pad(labelled, pad), ps)
        derived.allowed_origins = np.argwhere(touches) - pad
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


def _crop(array: np.ndarray, i: int, j: int, size: int, fill) -> np.ndarray:
    """Crop the last two axes at origin ``(i, j)``, filling cells off the array.

    Args:
        array: Array whose last two axes are ``(lat, lon)``.
        i: Row origin; may be negative or run past the far edge.
        j: Column origin; same.
        size: Crop edge length.
        fill: Value for cells outside ``array``.

    Returns:
        Array of shape ``array.shape[:-2] + (size, size)``; a view when the
        crop lies inside ``array``.
    """
    h, w = array.shape[-2:]
    if i >= 0 and j >= 0 and i + size <= h and j + size <= w:
        return array[..., i : i + size, j : j + size]
    out = np.full(array.shape[:-2] + (size, size), fill, dtype=array.dtype)
    r0, r1 = max(i, 0), min(i + size, h)
    c0, c1 = max(j, 0), min(j + size, w)
    if r0 < r1 and c0 < c1:
        out[..., r0 - i : r1 - i, c0 - j : c1 - j] = array[..., r0:r1, c0:c1]
    return out


def _inside(i: int, j: int, size: int, height: int, width: int) -> np.ndarray:
    """Boolean ``(size, size)`` mask of the crop's cells that lie in the domain."""
    rows = np.arange(i, i + size)
    cols = np.arange(j, j + size)
    return ((rows >= 0) & (rows < height))[:, None] & ((cols >= 0) & (cols < width))


def _patch_starts(length: int, patch_size: int, stride: int) -> list:
    """Patch origins along one axis, the last one flush with the far edge.

    Args:
        length: Axis length in pixels.
        patch_size: Patch edge length.
        stride: Spacing between origins.

    Returns:
        Ascending origins covering ``[0, length)``; empty if the axis is
        shorter than a patch.
    """
    last = length - patch_size
    if last < 0:
        return []
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def _owned_positions(
    starts: list, patch_size: int, length: int
) -> Dict[int, np.ndarray]:
    """Positions each patch scores, so every position is scored exactly once.

    A position belongs to the covering patch whose centre is nearest (ties go
    to the earlier patch), where the prediction has the most context.

    Args:
        starts: Patch origins along the axis, from :func:`_patch_starts`.
        patch_size: Patch edge length.
        length: Axis length in pixels.

    Returns:
        ``{start: bool array of shape (patch_size,)}``.
    """
    if not starts:
        return {}
    origins = np.asarray(starts)
    pos = np.arange(length)[:, None]
    covers = (pos >= origins) & (pos < origins + patch_size)
    dist = np.where(covers, np.abs(pos - (origins + (patch_size - 1) / 2)), np.inf)
    owner = np.argmin(dist, axis=1)
    return {s: owner[s : s + patch_size] == k for k, s in enumerate(starts)}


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

    Origins range over ``[1 - patch_size, length - 1]`` on each axis, so crops
    may hang off the domain (off-domain cells have zero input and no label).
    Every cell is then covered by the same number of origins and is trained
    on equally often, edges included; crops kept inside the domain would see
    an edge cell up to ``patch_size`` times less often per axis. Region
    clients draw from their padded ``allowed_origins`` instead.

    Time indices and sample counts are preserved. All channels and masks use
    the same crop through the dataset's existing item extraction, and the loss
    covers every labelled pixel of the crop (the fixed grid instead scores
    each pixel in one patch only). The fixed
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
        # Padded origins: a crop may hang up to patch_size - 1 cells off each
        # edge, so every cell is covered by the same number of origins.
        low = 1 - dataset.patch_size
        rows = torch.randint(low, dataset.lat_len, (len(original),))
        cols = torch.randint(low, dataset.lon_len, (len(original),))
    dataset.indices = [
        (time, row, col)
        for (time, _, _), row, col in zip(original, rows.tolist(), cols.tolist())
    ]
    # Random crops are scored on every labelled pixel, not one owner per pixel
    dataset.random_origins = True
    try:
        yield
    finally:
        dataset.indices = original
        dataset.random_origins = False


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
