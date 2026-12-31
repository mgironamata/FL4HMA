from typing import Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import BaseModel, ConfigDict, model_validator

HMA_AREA: Tuple[float, float, float, float] = (39.875, 60.125, 20.125, 104.875)


class Era5Variable(BaseModel):
    """How to retrieve one ERA5 field and turn it into an APHRODITE variable.

    Attributes:
        name: APHRODITE variable name the daily field is written as.
        param: MARS parameter id, e.g. ``"167.128"`` (2 m temperature).
        grib_name: Variable name cfgrib gives the field, e.g. ``"t2m"``.
        short_name: Short name used in file names, e.g. ``"2t"``.
        units: Units of the daily field after ``scale``/``offset``.
        accumulated: ``True`` for fluxes such as precipitation, which ERA5
            stores as hourly accumulations in the 06/18 UTC short forecasts
            (each value covers the hour ending at its valid time). ``False``
            for instantaneous analysis fields.
        daily: Daily aggregation: ``"mean"`` or ``"sum"``.
        scale: Multiplier applied after aggregation (e.g. m -> mm).
        offset: Added after scaling (e.g. K -> degC).
        min_value: Lower clip after conversion, e.g. 0 for precipitation,
            whose post-processed accumulations can be slightly negative.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    param: str
    grib_name: str
    short_name: str
    units: str
    accumulated: bool = False
    daily: Literal["mean", "sum"] = "mean"
    scale: float = 1.0
    offset: float = 0.0
    min_value: Optional[float] = None

    @model_validator(mode="after")
    def _check(self) -> "Era5Variable":
        if self.accumulated and self.daily != "sum":
            raise ValueError("accumulated variables must use daily='sum'")
        return self


ERA5_VARIABLES: Dict[str, Era5Variable] = {
    "tave": Era5Variable(
        name="tave",
        param="167.128",
        grib_name="t2m",
        short_name="2t",
        units="degC",
        daily="mean",
        offset=-273.15,
    ),
    "precip": Era5Variable(
        name="precip",
        param="228.128",
        grib_name="tp",
        short_name="tp",
        units="mm",
        accumulated=True,
        daily="sum",
        scale=1000.0,
        min_value=0.0,
    ),
}


def mars_request(
    year: int,
    target: str,
    variable: Era5Variable,
    area: Tuple[float, float, float, float] = HMA_AREA,
    grid: float = 0.25,
) -> str:
    """Build a MARS request for one year of hourly ERA5 values.

    Instantaneous variables are hourly analyses. Accumulated variables come
    from the 06/18 UTC short forecasts, steps 1-12, starting with the
    previous year's 31 Dec 18 UTC run so that 1 Jan is complete; the extra
    hours are dropped by :func:`hourly_to_daily`.

    Args:
        year: Calendar year to retrieve.
        target: Output GRIB path.
        variable: Field to retrieve, e.g. ``ERA5_VARIABLES["tave"]``.
        area: ``(north, west, south, east)`` in degrees. MARS anchors the
            output grid on the area corners, so the default (the outermost
            APHRODITE cell centres of the 20-40N, 60-105E box) makes MARS
            interpolate ERA5 directly onto the APHRODITE 0.25 deg cell
            centres (x.125, x.375, ...).
        grid: Regular lat/lon resolution in degrees.

    Returns:
        The request text, to be passed to the ``mars`` command.
    """
    north, west, south, east = area
    if variable.accumulated:
        timing = (
            "  type=fc,\n"
            f"  date={year - 1}-12-31/to/{year}-12-31,\n"
            "  time=06/18, step=1/to/12/by/1,\n"
        )
    else:
        timing = (
            "  type=an,\n"
            f"  date={year}-01-01/to/{year}-12-31,\n"
            "  time=00/to/23/by/1,\n"
        )
    return (
        "retrieve,\n"
        "  class=ea, expver=1, stream=oper, levtype=sfc,\n"
        f"  param={variable.param},\n"
        f"{timing}"
        f"  area={north}/{west}/{south}/{east},\n"
        f"  grid={grid}/{grid},\n"
        f'  target="{target}"\n'
    )


def standardise_era5(da: xr.DataArray) -> xr.DataArray:
    """Reshape a cfgrib ERA5 field to ``(time, lat, lon)``, ascending lat/lon.

    Forecast fields with ``(time, step)`` dims are flattened to one axis of
    valid times; analysis fields keep their (valid) time.

    Args:
        da: ERA5 field as read by cfgrib.

    Returns:
        The field with dims ``(time, lat, lon)``, sorted by time.
    """
    da = da.rename({"latitude": "lat", "longitude": "lon"})
    if "step" in da.dims:
        da = da.transpose("time", "step", "lat", "lon")
        valid = da["valid_time"].values.reshape(-1)
        values = da.values.reshape(-1, da.sizes["lat"], da.sizes["lon"])
        da = xr.DataArray(
            values,
            dims=("time", "lat", "lon"),
            coords={"time": valid, "lat": da.lat.values, "lon": da.lon.values},
            name=da.name,
            attrs=da.attrs,
        )
    elif "valid_time" in da.dims:
        da = da.drop_vars("time", errors="ignore").rename(valid_time="time")
    drop = [c for c in da.coords if c not in ("time", "lat", "lon")]
    da = da.drop_vars(drop)
    return da.transpose("time", "lat", "lon").sortby("time").sortby("lat").sortby("lon")


def hourly_to_daily(
    da: xr.DataArray, variable: Era5Variable, day_start_hour: int = 0
) -> xr.DataArray:
    """Aggregate hourly ERA5 values to daily values in the variable's units.

    A day ``D`` covers ``[D + day_start_hour, D + 1 + day_start_hour)``. For
    accumulated variables each value is the total over the hour *ending* at
    its time, so it is assigned to the day containing the start of that hour
    (the 00 UTC value belongs to the previous day). Incomplete days at the
    start or end of ``da`` are dropped.

    Args:
        da: Hourly field with dims ``(time, lat, lon)`` in ERA5 units.
        variable: Aggregation and unit conversion to apply.
        day_start_hour: UTC hour at which a day starts (0 = UTC day). Set it
            to match the target dataset's day definition.

    Returns:
        Daily field labelled by day, ``float32``.

    Raises:
        ValueError: If there is no complete day, or a day inside the period
            does not have exactly 24 hourly values.
    """
    shift = pd.Timedelta(hours=day_start_hour)
    if variable.accumulated:
        shift += pd.Timedelta(hours=1)
    shifted = da.assign_coords(time=da.time.values - shift.to_timedelta64())
    counts = shifted.time.resample(time="1D").count()
    complete = (counts == 24).values
    if not complete.any():
        raise ValueError("No complete day with 24 hourly values")
    first, last = np.flatnonzero(complete)[[0, -1]]
    if not complete[first : last + 1].all():
        bad = counts.time.values[first : last + 1][~complete[first : last + 1]]
        raise ValueError(f"Expected 24 hourly values per day; incomplete days: {bad}")
    resampled = shifted.resample(time="1D")
    daily = resampled.sum() if variable.daily == "sum" else resampled.mean()
    daily = daily.isel(time=slice(first, last + 1))
    daily = daily * variable.scale + variable.offset
    if variable.min_value is not None:
        daily = daily.clip(min=variable.min_value)
    daily.attrs = {
        "units": variable.units,
        "long_name": f"ERA5 daily {variable.daily} of {variable.short_name}",
    }
    return daily.astype(np.float32)


def align_to_template(
    da: xr.DataArray, lat: np.ndarray, lon: np.ndarray, atol: float = 1e-6
) -> xr.DataArray:
    """Check a field already lies on the target grid and adopt its coordinates.

    No interpolation is done: ERA5 must be retrieved on the APHRODITE cell
    centres (see :func:`mars_request`).

    Args:
        da: Field with dims ``(time, lat, lon)`` and ascending coordinates.
        lat: Target latitudes (ascending), e.g. APHRODITE cell centres.
        lon: Target longitudes (ascending).
        atol: Tolerance in degrees for coordinate equality.

    Returns:
        The field with coordinates set exactly to ``lat`` and ``lon``.

    Raises:
        ValueError: If the grids differ in size or any coordinate is offset.
    """
    for name, target in (("lat", lat), ("lon", lon)):
        source = da[name].values
        if source.shape != target.shape or not np.allclose(source, target, atol=atol):
            raise ValueError(
                f"{name} grid is not aligned with the template: source "
                f"{source[:2]}...{source[-1:]} (n={source.size}), template "
                f"{target[:2]}...{target[-1:]} (n={target.size})"
            )
    return da.assign_coords(lat=lat, lon=lon)


def to_aphro_dataset(daily: xr.DataArray, variable: str) -> xr.Dataset:
    """Wrap a daily field as an APHRODITE-like dataset readable by the loaders.

    Args:
        daily: Daily field with dims ``(time, lat, lon)``.
        variable: Variable name the loaders expect, e.g. ``"tave"`` or
            ``"precip"``.

    Returns:
        Dataset with a single data variable ``variable``.
    """
    ds = daily.rename(variable).to_dataset()
    ds.attrs["source"] = "ERA5 hourly (MARS class=ea), daily aggregate"
    return ds
