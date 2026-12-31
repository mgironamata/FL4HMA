import numpy as np
import pandas as pd
import pytest

from fl4hma.data.station_masks import assign_countries_by_boundary


def _boundaries():
    # 4 x 4 grid at 1 degree from (20N, 60E); row 0 is the southern edge.
    south = np.zeros((4, 4), dtype=bool)
    south[:2] = True
    north = np.zeros((4, 4), dtype=bool)
    north[2:, :2] = True
    return {"south": south, "north": north}


def _assign(df, boundaries=None):
    return assign_countries_by_boundary(
        df, boundaries or _boundaries(), lon_slice=(60, 64), lat_slice=(20, 24), res=1.0
    )


def test_assigns_station_to_containing_boundary():
    df = pd.DataFrame(
        {"lat": [20.5, 23.5], "lon": [63.5, 60.5], "country": [None, None]}
    )
    assert _assign(df)["country"].tolist() == ["south", "north"]


def test_station_outside_every_boundary_keeps_no_country():
    df = pd.DataFrame({"lat": [23.5], "lon": [63.5], "country": [None]})
    assert _assign(df)["country"].isna().all()


def test_existing_country_is_kept():
    df = pd.DataFrame({"lat": [20.5], "lon": [60.5], "country": ["india"]})
    assert _assign(df)["country"].tolist() == ["india"]


def test_input_is_not_modified():
    df = pd.DataFrame({"lat": [20.5], "lon": [60.5], "country": [None]})
    _assign(df)
    assert df["country"].isna().all()


def test_overlapping_boundaries_raise():
    boundaries = _boundaries()
    boundaries["north"][0, 0] = True
    df = pd.DataFrame({"lat": [20.5], "lon": [60.5], "country": [None]})
    with pytest.raises(ValueError, match="several boundaries"):
        _assign(df, boundaries)
