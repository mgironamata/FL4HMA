import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

from fl4hma.data.era5 import (
    ERA5_VARIABLES,
    HMA_AREA,
    Era5Variable,
    align_to_template,
    hourly_to_daily,
    mars_request,
    standardise_era5,
    to_aphro_dataset,
)

TAVE = ERA5_VARIABLES["tave"]
PRECIP = ERA5_VARIABLES["precip"]


def _hourly(days=2, lat=(20.0, 20.5, 21.0), lon=(60.0, 60.5, 61.0), value=280.0):
    times = pd.date_range("1979-01-01", periods=24 * days, freq="h")
    values = np.full((len(times), len(lat), len(lon)), value, dtype=np.float32)
    return xr.DataArray(
        values,
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": list(lat), "longitude": list(lon)},
        name="t2m",
    )


def _forecast(inits, value=0.001, lat=(20.0, 20.5), lon=(60.0, 60.5)):
    """cfgrib-like ERA5 forecast field: dims (time, step, latitude, longitude)."""
    time = pd.to_datetime(inits)
    step = pd.to_timedelta(np.arange(1, 13), unit="h")
    values = np.full((len(time), len(step), len(lat), len(lon)), value, np.float32)
    valid = time.values[:, None] + step.values[None, :]
    return xr.DataArray(
        values,
        dims=("time", "step", "latitude", "longitude"),
        coords={
            "time": time,
            "step": step,
            "valid_time": (("time", "step"), valid),
            "latitude": list(lat),
            "longitude": list(lon),
        },
        name="tp",
    )


class TestEra5Variable:
    def test_registry_matches_aphrodite_names(self):
        assert set(ERA5_VARIABLES) == {"tave", "precip"}
        assert TAVE.grib_name == "t2m" and TAVE.daily == "mean"
        assert PRECIP.grib_name == "tp" and PRECIP.daily == "sum"
        assert PRECIP.accumulated and not TAVE.accumulated

    def test_accumulated_must_be_summed(self):
        with pytest.raises(ValidationError, match="sum"):
            Era5Variable(
                name="x",
                param="228.128",
                grib_name="tp",
                short_name="tp",
                units="mm",
                accumulated=True,
                daily="mean",
            )

    def test_rejects_unknown_fields(self):
        with pytest.raises(ValidationError):
            Era5Variable(
                name="x",
                param="1",
                grib_name="x",
                short_name="x",
                units="u",
                foo=1,
            )


class TestMarsRequest:
    def test_instantaneous_is_hourly_analysis_for_year(self):
        req = mars_request(1985, "/tmp/era5_1985.grib", TAVE)
        assert "class=ea" in req
        assert "type=an" in req
        assert "param=167.128" in req
        assert "date=1985-01-01/to/1985-12-31" in req
        assert "time=00/to/23/by/1" in req
        assert "step" not in req
        assert 'target="/tmp/era5_1985.grib"' in req

    def test_accumulated_uses_short_forecasts_from_previous_evening(self):
        req = mars_request(1985, "x.grib", PRECIP)
        assert "type=fc" in req
        assert "param=228.128" in req
        assert "date=1984-12-31/to/1985-12-31" in req
        assert "time=06/18" in req
        assert "step=1/to/12/by/1" in req

    def test_area_and_grid(self):
        req = mars_request(1985, "x.grib", TAVE)
        assert "area=39.875/60.125/20.125/104.875" in req
        assert "grid=0.25/0.25" in req


class TestStandardiseEra5:
    def test_renames_and_sorts_lat_ascending(self):
        out = standardise_era5(_hourly(lat=(21.0, 20.5, 20.0)))
        assert set(out.dims) == {"time", "lat", "lon"}
        assert np.all(np.diff(out.lat.values) > 0)

    def test_valid_time_used_as_time(self):
        out = standardise_era5(_hourly().rename(time="valid_time"))
        assert "time" in out.dims

    def test_flattens_forecast_steps_to_valid_time(self):
        out = standardise_era5(_forecast(["1979-01-01T06", "1979-01-01T18"]))
        assert out.dims == ("time", "lat", "lon")
        assert out.sizes["time"] == 24
        assert out.time.values[0] == np.datetime64("1979-01-01T07:00")
        assert out.time.values[-1] == np.datetime64("1979-01-02T06:00")
        assert np.all(np.diff(out.time.values) > np.timedelta64(0))


class TestHourlyToDaily:
    def test_mean_in_celsius(self):
        da = standardise_era5(_hourly(days=2))
        da[:24] = 273.15
        da[24:] = 283.15
        daily = hourly_to_daily(da, TAVE)
        assert daily.sizes["time"] == 2
        np.testing.assert_allclose(daily.isel(time=0), 0.0, atol=1e-4)
        np.testing.assert_allclose(daily.isel(time=1), 10.0, atol=1e-4)
        assert daily.attrs["units"] == "degC"
        assert daily.dtype == np.float32

    def test_accumulated_sum_in_mm_over_utc_day(self):
        inits = ["1978-12-31T18", "1979-01-01T06", "1979-01-01T18"]
        hourly = standardise_era5(_forecast(inits, value=0.001))
        daily = hourly_to_daily(hourly, PRECIP)
        assert list(daily.time.values) == [np.datetime64("1979-01-01")]
        np.testing.assert_allclose(daily.values, 24.0, rtol=1e-5)
        assert daily.attrs["units"] == "mm"

    def test_accumulation_assigned_to_hour_it_ends(self):
        inits = ["1978-12-31T18", "1979-01-01T06", "1979-01-01T18"]
        hourly = standardise_era5(_forecast(inits, value=0.0))
        hourly.loc[{"time": "1979-01-02T00:00"}] = 0.005
        daily = hourly_to_daily(hourly, PRECIP)
        np.testing.assert_allclose(daily.sel(time="1979-01-01").values, 5.0)

    def test_negative_accumulations_clipped(self):
        inits = ["1978-12-31T18", "1979-01-01T06", "1979-01-01T18"]
        hourly = standardise_era5(_forecast(inits, value=-1e-6))
        assert float(hourly_to_daily(hourly, PRECIP).min()) == 0.0

    def test_day_start_hour_shifts_day_boundary(self):
        da = standardise_era5(_hourly(days=3))
        da[:] = np.arange(72, dtype=np.float32)[:, None, None]
        daily = hourly_to_daily(da, TAVE, day_start_hour=6)
        assert daily.sizes["time"] == 2
        np.testing.assert_allclose(
            daily.sel(time="1979-01-01").values, np.mean(np.arange(6, 30)) - 273.15
        )

    def test_drops_partial_edge_days(self):
        da = standardise_era5(_hourly(days=3)).isel(time=slice(5, 67))
        assert hourly_to_daily(da, TAVE).sizes["time"] == 1

    def test_rejects_gap_inside_period(self):
        da = standardise_era5(_hourly(days=3)).drop_isel(time=30)
        with pytest.raises(ValueError, match="24 hourly"):
            hourly_to_daily(da, TAVE)

    def test_rejects_no_complete_day(self):
        da = standardise_era5(_hourly(days=1)).isel(time=slice(0, 23))
        with pytest.raises(ValueError, match="complete"):
            hourly_to_daily(da, TAVE)


class TestAlignToTemplate:
    def _field(self, lat, lon):
        times = pd.date_range("1979-01-01", periods=1)
        return xr.DataArray(
            np.zeros((1, len(lat), len(lon)), dtype=np.float32),
            dims=("time", "lat", "lon"),
            coords={"time": times, "lat": lat, "lon": lon},
        )

    def test_accepts_aligned_grid_and_adopts_template_coords(self):
        lat = np.array([20.125, 20.375])
        lon = np.array([60.125, 60.375])
        out = align_to_template(self._field(lat + 1e-9, lon), lat, lon)
        np.testing.assert_array_equal(out.lat.values, lat)

    def test_rejects_half_cell_offset(self):
        lat = np.array([20.125, 20.375])
        lon = np.array([60.125, 60.375])
        with pytest.raises(ValueError, match="lat grid is not aligned"):
            align_to_template(self._field(lat - 0.125, lon), lat, lon)

    def test_rejects_size_mismatch(self):
        lat = np.array([20.125, 20.375])
        lon = np.array([60.125, 60.375])
        with pytest.raises(ValueError, match="lon grid is not aligned"):
            align_to_template(self._field(lat, lon[:1]), lat, lon)

    def test_default_area_is_on_aphrodite_cell_centres(self):
        north, west, south, east = HMA_AREA
        for corner in (north, west, south, east):
            assert (corner - 0.125) % 0.25 == 0
        assert round((north - south) / 0.25) + 1 == 80
        assert round((east - west) / 0.25) + 1 == 180


class TestToAphroDataset:
    @pytest.mark.parametrize("name", ["tave", "precip"])
    def test_loader_compatible(self, tmp_path, name):
        from fl4hma.data.data_loading import create_data_array

        daily = hourly_to_daily(standardise_era5(_hourly(days=3)), TAVE)
        path = tmp_path / "era5.nc"
        to_aphro_dataset(daily, variable=name).to_netcdf(path)
        da = create_data_array(name, str(path), lon_slice=(60, 61), lat_slice=(20, 21))
        assert list(da["variable"].values) == [name, "lats", "lons"]
        assert da.sizes["time"] == 3
