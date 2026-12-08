import numpy as np
import pytest
import torch
from pydantic import ValidationError

from fl4hma.models.unet import UNetCNN
from fl4hma.training.pretraining import (
    PretrainConfig,
    RandomStationPatchDataset,
    build_pretrain_dataset,
    pretrain,
)
from fl4hma.training.training import get_parameters
from tests.test_datasets import make_dataarray


def _mask(tmp_path, name, value=True, shape=(32, 32)):
    path = tmp_path / f"{name}.npy"
    np.save(path, np.full(shape, value, dtype=bool))
    return str(path)


def _cfg(tmp_path, **overrides):
    base = dict(
        era5_path="era5.nc",
        val_path="val.nc",
        land_mask_path=_mask(tmp_path, "land"),
        val_input_mask_path=_mask(tmp_path, "stations"),
        results_dir=str(tmp_path / "out"),
        in_channels=3,
        base_filters=4,
        epochs=2,
        batch_size=2,
        patch_size=32,
        stride=32,
    )
    base.update(overrides)
    return PretrainConfig(**base)


class TestPretrainConfig:
    def test_default_station_density_close_to_real_network(self, tmp_path):
        assert _cfg(tmp_path).station_density == pytest.approx(0.015)

    def test_stride_cannot_exceed_patch(self, tmp_path):
        with pytest.raises(ValidationError):
            _cfg(tmp_path, patch_size=16, stride=32)

    @pytest.mark.parametrize("density", [0.0, 1.5])
    def test_density_in_unit_interval(self, tmp_path, density):
        with pytest.raises(ValidationError):
            _cfg(tmp_path, station_density=density)

    def test_pretraining_must_end_before_validation(self, tmp_path):
        with pytest.raises(ValidationError, match="2008"):
            _cfg(tmp_path, end_year=2008)

    def test_rejects_unknown_fields(self, tmp_path):
        with pytest.raises(ValidationError):
            _cfg(tmp_path, station_mask="x.npy")


def _half_land(cfg):
    land = np.zeros((32, 32), dtype=bool)
    land[:, :16] = True
    np.save(cfg.land_mask_path, land)
    return land


class TestRandomStations:
    def test_stations_only_on_land_and_loss_on_land(self, tmp_path):
        cfg = _cfg(tmp_path, station_density=0.5)
        land = _half_land(cfg)
        ds = build_pretrain_dataset(make_dataarray(n_time=2, n_lat=32, n_lon=32), cfg)
        assert isinstance(ds, RandomStationPatchDataset)
        sparse_in, _, input_mask, output_mask = ds[0]
        visible = input_mask.bool().numpy()
        assert visible.any()
        assert not visible[~land].any()
        np.testing.assert_array_equal(output_mask.bool().numpy(), land)
        assert torch.all(sparse_in[0][~input_mask.bool()] == 0)

    def test_visible_pixels_keep_their_values(self, tmp_path):
        cfg = _cfg(tmp_path, station_density=0.5)
        _half_land(cfg)
        ds = build_pretrain_dataset(make_dataarray(n_time=2, n_lat=32, n_lon=32), cfg)
        sparse_in, target, input_mask, _ = ds[0]
        visible = input_mask.bool()
        torch.testing.assert_close(sparse_in[0][visible], target[0][visible])

    def test_locations_differ_between_samples_and_draws(self, tmp_path):
        cfg = _cfg(tmp_path, station_density=0.1)
        ds = build_pretrain_dataset(make_dataarray(n_time=2, n_lat=32, n_lon=32), cfg)
        first = ds[0][2]
        assert not torch.equal(first, ds[0][2])
        assert not torch.equal(first, ds[1][2])

    def test_differ_within_a_batch(self, tmp_path):
        cfg = _cfg(tmp_path, station_density=0.1)
        ds = build_pretrain_dataset(make_dataarray(n_time=4, n_lat=32, n_lon=32), cfg)
        _, _, masks, _ = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
        assert len({m.numpy().tobytes() for m in masks}) == 4

    def test_density_matches_config(self, tmp_path):
        cfg = _cfg(tmp_path, station_density=0.05)
        ds = build_pretrain_dataset(make_dataarray(n_time=2, n_lat=32, n_lon=32), cfg)
        frac = np.mean([ds[0][2].mean().item() for _ in range(200)])
        assert frac == pytest.approx(0.05, abs=0.01)

    def test_rejects_data_after_end_year(self, tmp_path):
        cfg = _cfg(tmp_path, end_year=1997)
        da = make_dataarray(n_time=2, n_lat=32, n_lon=32)
        with pytest.raises(ValueError, match="after"):
            build_pretrain_dataset(da, cfg)


class TestPretrain:
    def test_updates_weights_and_records_history(self, tmp_path):
        cfg = _cfg(tmp_path)
        da = make_dataarray(n_time=4, n_lat=32, n_lon=32)
        model = UNetCNN(in_channels=3, out_channels=1, base_filters=4)
        before = [p.copy() for p in get_parameters(model)]
        history = pretrain(model, da, da, cfg)
        assert len(history["train_loss"]) == cfg.epochs
        assert len(history["val_rmse"]) == cfg.epochs
        after = get_parameters(model)
        assert any(not np.array_equal(a, b) for a, b in zip(before, after))
