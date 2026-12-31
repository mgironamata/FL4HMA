import json
import os

import numpy as np
import pytest

import experiments.run_local_country_models as local
from fl4hma.federation import federation
from tests.test_datasets import make_dataarray

H = W = 32


def _save(tmp_path, name, mask):
    path = tmp_path / f"{name}.npy"
    np.save(path, mask)
    return str(path)


@pytest.fixture
def masks(tmp_path):
    land = np.ones((H, W), dtype=bool)
    land[:, -4:] = False
    rng = np.random.default_rng(0)
    stations = {
        name: _save(tmp_path, f"{name}_stations", rng.random((H, W)) > 0.9)
        for name in ("north", "south", "nowhere")
    }
    north = np.zeros((H, W), dtype=bool)
    north[:8, :10] = True
    south = np.zeros((H, W), dtype=bool)
    south[-6:, 5:20] = True
    sea_only = np.zeros((H, W), dtype=bool)
    sea_only[:, -2:] = True  # entirely in the sea
    return {
        "output_mask_path": _save(tmp_path, "land", land),
        "centralised_mask_path": _save(tmp_path, "all", rng.random((H, W)) > 0.8),
        "country_masks": stations,
        "client_output_masks": {
            "north": _save(tmp_path, "north", north),
            "south": _save(tmp_path, "south", south),
            "nowhere": _save(tmp_path, "nowhere", sea_only),
        },
    }


@pytest.fixture
def cfg(tmp_path, masks, monkeypatch):
    da = make_dataarray(n_time=4, n_lat=H, n_lon=W)
    monkeypatch.setattr(local, "load_aphro_data", lambda **kwargs: (da, da + 1.0))
    return {
        "experiment_name": "local_test",
        "description": "test",
        "data": {
            "train_path": "train.nc",
            "test_path": "test.nc",
            "variable": "tave",
            "lon_slice": [60, 105],
            "lat_slice": [20, 40],
        },
        "masks": masks,
        "model": {"in_channels": 3, "base_filters": 4},
        "training": {
            "num_epochs": 1,
            "batch_size": 4,
            "lr": 1e-3,
            "patch_size": 16,
            "stride": 8,
        },
        "output": {"results_dir": str(tmp_path / "results"), "save_model": True},
    }


class TestRunCentralisedRegion:
    def _run(self, masks, region, monkeypatch):
        seen = {}

        def fake_train(model, loader, **kwargs):
            seen["train"] = loader.dataset
            return 0.0

        def fake_evaluate(model, loader):
            seen["test"] = loader.dataset
            return {"loss": 0.0, "mse": 0.0, "rmse": 0.0}

        monkeypatch.setattr(federation, "train_sparse_pixel", fake_train)
        monkeypatch.setattr(federation, "evaluate_sparse_pixel", fake_evaluate)
        da = make_dataarray(n_time=2, n_lat=H, n_lon=W)
        federation.run_centralised(
            da_train=da,
            da_test=da,
            input_mask_path=masks["country_masks"]["north"],
            output_mask_path=masks["output_mask_path"],
            output_region_path=region,
            num_epochs=1,
            base_filters=4,
            patch_size=16,
            stride=8,
        )
        return seen

    def test_train_and_test_restricted_to_region(self, masks, monkeypatch):
        region_path = masks["client_output_masks"]["north"]
        seen = self._run(masks, region_path, monkeypatch)
        expected = np.load(region_path) & np.load(masks["output_mask_path"])
        for ds in (seen["train"], seen["test"]):
            np.testing.assert_array_equal(ds.output_mask.astype(bool), expected)
        assert seen["train"].allowed_origins is not None
        assert seen["test"].norm_stats is seen["train"].norm_stats

    def test_without_region_scores_whole_land(self, masks, monkeypatch):
        seen = self._run(masks, None, monkeypatch)
        land = np.load(masks["output_mask_path"])
        np.testing.assert_array_equal(seen["train"].output_mask, land)
        assert seen["train"].allowed_origins is None

    def test_region_without_land_raises(self, masks, monkeypatch):
        with pytest.raises(ValueError, match="No labelled pixel"):
            self._run(masks, masks["client_output_masks"]["nowhere"], monkeypatch)


class TestRunExperiment:
    def test_trains_each_country_and_skips_regions_without_land(self, cfg):
        path = local.run_experiment(cfg)
        results_dir = cfg["output"]["results_dir"]
        with open(path) as f:
            summary = json.load(f)
        per_country = summary["variants"]["local"]["per_country"]
        assert sorted(per_country) == ["north", "south"]
        assert summary["skipped"] == ["nowhere"]
        for country in ("north", "south"):
            for kind in ("own", "boundary"):
                assert np.isfinite(per_country[country][kind]["rmse"])
            with open(f"{results_dir}/{country}/results.json") as f:
                assert json.load(f)["country"] == country
            assert os.path.exists(f"{results_dir}/{country}/model.pt")
        assert not os.path.exists(f"{results_dir}/nowhere")

    def test_country_subset_and_summary_gathers_earlier_runs(self, cfg):
        local.run_experiment(cfg, countries=["north"])
        path = local.run_experiment(cfg, countries=["south"])
        with open(path) as f:
            per_country = json.load(f)["variants"]["local"]["per_country"]
        assert sorted(per_country) == ["north", "south"]

    def test_uses_country_stations_and_region(self, cfg, monkeypatch):
        calls = []
        real = local.run_centralised

        def spy(**kwargs):
            calls.append(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(local, "run_centralised", spy)
        local.run_experiment(cfg, countries=["south"])
        (call,) = calls
        assert call["input_mask_path"] == cfg["masks"]["country_masks"]["south"]
        assert (
            call["output_region_path"] == cfg["masks"]["client_output_masks"]["south"]
        )

    def test_boundary_eval_uses_all_stations_and_training_stats(self, cfg, monkeypatch):
        seen = {}
        real = local.evaluate_region

        def spy(model, da_test, **kwargs):
            seen.update(kwargs)
            return real(model, da_test, **kwargs)

        monkeypatch.setattr(local, "evaluate_region", spy)
        local.run_experiment(cfg, countries=["north"])
        assert seen["input_mask_path"] == cfg["masks"]["centralised_mask_path"]
        assert seen["region_path"] == cfg["masks"]["client_output_masks"]["north"]
        train, _ = local.load_aphro_data()
        expected = local.NormStats.from_dataarray(train)
        np.testing.assert_allclose(seen["norm_stats"].mean, expected.mean)

    def test_rejects_unknown_country(self, cfg):
        with pytest.raises(ValueError, match="Unknown"):
            local.run_experiment(cfg, countries=["atlantis"])

    def test_rejects_country_without_region(self, cfg):
        del cfg["masks"]["client_output_masks"]["south"]
        with pytest.raises(ValueError, match="no region"):
            local.run_experiment(cfg, countries=["south"])


def test_main_passes_countries(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        local,
        "run_experiment",
        lambda cfg, countries=None: seen.update(cfg=cfg, countries=countries),
    )
    path = tmp_path / "cfg.yaml"
    path.write_text("experiment_name: x\n")
    local.main([str(path), "--country", "nepal", "--country", "india"])
    assert seen["countries"] == ["nepal", "india"]
    local.main([str(path)])
    assert seen["countries"] is None
