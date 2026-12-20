import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from fl4hma.data.torch_dataset import (
    NormStats,
    StationPatchDataset,
    _crop,
    _patch_starts,
    build_country_datasets,
    training_patch_origins,
)


def make_dataarray(n_vars=3, n_time=4, n_lat=64, n_lon=64):
    """Create a synthetic DataArray with the expected dimensions."""
    rng = np.random.default_rng(42)
    data = rng.standard_normal((n_vars, n_time, n_lat, n_lon)).astype(np.float32)
    return xr.DataArray(
        data,
        dims=("variable", "time", "lat", "lon"),
        coords={
            "variable": [f"v{i}" for i in range(n_vars)],
            "time": pd.to_datetime(np.arange(n_time), unit="D", origin="1998-01-01"),
            "lat": np.linspace(25, 40, n_lat),
            "lon": np.linspace(60, 105, n_lon),
        },
    )


def make_precip_dataarray(n_vars=3, n_time=4, n_lat=64, n_lon=64):
    """DataArray whose channel 0 is non-negative (precipitation-like)."""
    rng = np.random.default_rng(7)
    data = rng.standard_normal((n_vars, n_time, n_lat, n_lon)).astype(np.float32)
    data[0] = np.abs(data[0]) * 5.0  # non-negative precip channel in mm
    return xr.DataArray(
        data,
        dims=("variable", "time", "lat", "lon"),
        coords={
            "variable": [f"v{i}" for i in range(n_vars)],
            "time": pd.to_datetime(np.arange(n_time), unit="D", origin="1998-01-01"),
            "lat": np.linspace(25, 40, n_lat),
            "lon": np.linspace(60, 105, n_lon),
        },
    )


# ── constructor tests ─────────────────────────────────────────────────────────


class TestInit:
    def test_wrong_dims_raises(self):
        bad = xr.DataArray(np.zeros((3, 4, 64, 64)), dims=("a", "b", "c", "d"))
        with pytest.raises(AssertionError, match="must have dims"):
            StationPatchDataset(bad, input_sparsity=0.5, output_sparsity=0.5)

    def test_missing_mask_and_sparsity_raises(self):
        with pytest.raises(ValueError, match="input_mask_path or input_sparsity"):
            StationPatchDataset(make_dataarray(), output_sparsity=0.5)
        with pytest.raises(ValueError, match="output_mask_path or output_sparsity"):
            StationPatchDataset(make_dataarray(), input_sparsity=0.5)

    def test_stores_patch_size_and_stride(self):
        ds = StationPatchDataset(
            make_dataarray(),
            patch_size=16,
            stride=8,
            input_sparsity=0.5,
            output_sparsity=0.5,
        )
        assert ds.patch_size == 16
        assert ds.stride == 8

    def test_sparsity_attributes(self):
        ds = StationPatchDataset(
            make_dataarray(),
            input_sparsity=0.3,
            output_sparsity=0.7,
        )
        assert ds.input_sparsity == 0.3
        assert ds.output_sparsity == 0.7

    def test_input_mask_from_file(self, tmp_path):
        mask = np.ones((64, 64), dtype=bool)
        mask_path = tmp_path / "mask.npy"
        np.save(mask_path, mask)
        ds = StationPatchDataset(
            make_dataarray(),
            input_mask_path=str(mask_path),
            output_sparsity=0.5,
        )
        np.testing.assert_array_equal(ds.station_mask, mask)


# ── normalization tests ───────────────────────────────────────────────────────


class TestNormalization:
    def test_normalized_mean_near_zero(self):
        ds = StationPatchDataset(
            make_dataarray(),
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=True,
        )
        for c in range(ds.channels):
            assert abs(np.nanmean(ds.data[c])) < 1e-5

    def test_no_normalization(self):
        da = make_dataarray()
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=False,
        )
        np.testing.assert_array_equal(ds.data, da.values.astype(np.float32))


class TestNormStats:
    def test_from_dataarray_matches_dataset_stats(self):
        da = make_dataarray()
        ds = StationPatchDataset(da, input_sparsity=0.5, output_sparsity=0.5)
        stats = NormStats.from_dataarray(da)
        np.testing.assert_allclose(stats.mean, ds.norm_stats.mean, rtol=1e-6)
        np.testing.assert_allclose(stats.std, ds.norm_stats.std, rtol=1e-6)

    def test_from_dataarray_applies_log_transform(self):
        da = make_precip_dataarray()
        stats = NormStats.from_dataarray(da, log_transform_channel=0, log_eps=1.0)
        expected = np.log(da.values[0].astype(np.float32) + 1.0)
        assert stats.mean[0] == pytest.approx(expected.mean(), rel=1e-5)
        assert stats.mean[1] == pytest.approx(da.values[1].mean(), rel=1e-5, abs=1e-6)

    def test_ignores_nan(self):
        da = make_dataarray()
        da[0, 0, 0, 0] = np.nan
        stats = NormStats.from_dataarray(da)
        assert np.isfinite(stats.mean).all() and np.isfinite(stats.std).all()

    @pytest.mark.parametrize(
        "mean, std",
        [([0.0, 0.0], [1.0]), ([0.0], [0.0]), ([np.nan], [1.0])],
    )
    def test_rejects_invalid_stats(self, mean, std):
        with pytest.raises(ValueError):
            NormStats(mean, std)


class TestGivenNormStats:
    def test_uses_given_stats_not_its_own(self):
        da = make_dataarray()
        stats = NormStats([1.0, 2.0, 3.0], [2.0, 4.0, 8.0])
        ds = StationPatchDataset(
            da, input_sparsity=0.5, output_sparsity=0.5, norm_stats=stats
        )
        expected = (da.values - np.array([1.0, 2.0, 3.0])[:, None, None, None]) / (
            np.array([2.0, 4.0, 8.0])[:, None, None, None]
        )
        np.testing.assert_allclose(ds.data, expected, rtol=1e-5, atol=1e-6)
        assert ds.norm_stats is stats

    def test_test_set_scaled_with_training_stats(self):
        train = make_dataarray()
        test = train + 10.0  # warmer period
        train_ds = StationPatchDataset(train, input_sparsity=0.5, output_sparsity=0.5)
        test_ds = StationPatchDataset(
            test,
            input_sparsity=0.5,
            output_sparsity=0.5,
            norm_stats=train_ds.norm_stats,
        )
        # The shift stays visible in normalised units instead of being removed
        shift = 10.0 / train_ds.norm_stats.std
        np.testing.assert_allclose(
            test_ds.data.mean(axis=(1, 2, 3)) - train_ds.data.mean(axis=(1, 2, 3)),
            shift,
            rtol=1e-4,
        )

    def test_denormalise_uses_given_stats(self):
        stats = NormStats([5.0, 0.0, 0.0], [2.0, 1.0, 1.0])
        ds = StationPatchDataset(
            make_dataarray(), input_sparsity=0.5, output_sparsity=0.5, norm_stats=stats
        )
        out = ds.denormalise(torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(out, torch.tensor([5.0, 7.0]))

    def test_log_transform_applied_before_given_stats(self):
        da = make_precip_dataarray()
        stats = NormStats.from_dataarray(da, log_transform_channel=0)
        own = StationPatchDataset(
            da, input_sparsity=0.5, output_sparsity=0.5, log_transform_channel=0
        )
        given = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            log_transform_channel=0,
            norm_stats=stats,
        )
        np.testing.assert_allclose(given.data, own.data, rtol=1e-5, atol=1e-5)

    def test_rejects_channel_mismatch(self):
        with pytest.raises(ValueError, match="channels"):
            StationPatchDataset(
                make_dataarray(),
                input_sparsity=0.5,
                output_sparsity=0.5,
                norm_stats=NormStats([0.0, 0.0], [1.0, 1.0]),
            )

    def test_rejects_stats_without_normalize(self):
        with pytest.raises(ValueError, match="normalize"):
            StationPatchDataset(
                make_dataarray(),
                input_sparsity=0.5,
                output_sparsity=0.5,
                normalize=False,
                norm_stats=NormStats([0.0] * 3, [1.0] * 3),
            )


# ── indexing & length tests ───────────────────────────────────────────────────


class TestIndexing:
    def test_length_non_overlapping(self):
        # 64x64 grid, patch 32, stride 32 → 2x2 spatial, 4 time steps → 16
        ds = StationPatchDataset(
            make_dataarray(n_time=4, n_lat=64, n_lon=64),
            patch_size=32,
            stride=32,
            input_sparsity=0.5,
            output_sparsity=0.5,
        )
        assert len(ds) == 4 * 2 * 2

    def test_length_overlapping(self):
        # 64x64 grid, patch 32, stride 16 → 3x3 spatial, 2 time steps → 18
        ds = StationPatchDataset(
            make_dataarray(n_time=2, n_lat=64, n_lon=64),
            patch_size=32,
            stride=16,
            input_sparsity=0.5,
            output_sparsity=0.5,
        )
        lat_patches = len(range(0, 64 - 32 + 1, 16))
        lon_patches = len(range(0, 64 - 32 + 1, 16))
        assert len(ds) == 2 * lat_patches * lon_patches

    def test_length_single_patch(self):
        ds = StationPatchDataset(
            make_dataarray(n_time=1, n_lat=32, n_lon=32),
            patch_size=32,
            stride=32,
            input_sparsity=0.5,
            output_sparsity=0.5,
        )
        assert len(ds) == 1


# ── __getitem__ shape & dtype tests ──────────────────────────────────────────


class TestGetItem:
    @pytest.fixture
    def ds(self):
        return StationPatchDataset(
            make_dataarray(n_vars=3, n_time=2, n_lat=64, n_lon=64),
            patch_size=32,
            stride=32,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=True,
        )

    def test_output_count(self, ds):
        result = ds[0]
        assert len(result) == 4

    def test_sparse_input_shape(self, ds):
        sparse_input, _, _, _ = ds[0]
        assert sparse_input.shape == (3, 32, 32)

    def test_sparse_target_shape(self, ds):
        _, sparse_target, _, _ = ds[0]
        assert sparse_target.shape == (1, 32, 32)

    def test_input_mask_shape(self, ds):
        _, _, input_mask, _ = ds[0]
        assert input_mask.shape == (32, 32)

    def test_output_mask_shape(self, ds):
        _, _, _, output_mask = ds[0]
        assert output_mask.shape == (32, 32)

    def test_dtypes(self, ds):
        sparse_input, sparse_target, input_mask, output_mask = ds[0]
        assert sparse_input.dtype == torch.float32
        assert sparse_target.dtype == torch.float32
        assert input_mask.dtype == torch.float32
        assert output_mask.dtype == torch.float32

    def test_valid_index_range(self, ds):
        # first and last index should work without error
        _ = ds[0]
        _ = ds[len(ds) - 1]

    def test_out_of_range_raises(self, ds):
        with pytest.raises(IndexError):
            _ = ds[len(ds)]


# ── masking behaviour ────────────────────────────────────────────────────────


class TestMasking:
    def test_sparse_input_zeros_where_unmasked(self):
        ds = StationPatchDataset(
            make_dataarray(n_vars=3, n_time=1, n_lat=32, n_lon=32),
            patch_size=32,
            stride=32,
            input_sparsity=0.5,
            output_sparsity=1.0,
            normalize=False,
        )
        sparse_input, _, input_mask, _ = ds[0]
        # Where mask is 0 (False), channel-0 of sparse_input must be 0
        assert (sparse_input[0][input_mask == 0] == 0).all()

    def test_sparse_target_minus_one_where_unmasked(self):
        ds = StationPatchDataset(
            make_dataarray(n_vars=3, n_time=1, n_lat=32, n_lon=32),
            patch_size=32,
            stride=32,
            input_sparsity=1.0,
            output_sparsity=0.5,
            normalize=False,
        )
        _, sparse_target, _, output_mask = ds[0]
        # Where output mask is 0, target should be -1
        assert (sparse_target[0][output_mask == 0] == -1.0).all()

    def test_full_input_sparsity_keeps_all(self):
        ds = StationPatchDataset(
            make_dataarray(n_vars=3, n_time=1, n_lat=32, n_lon=32),
            patch_size=32,
            stride=32,
            input_sparsity=1.0,
            output_sparsity=1.0,
            normalize=False,
        )
        _, _, input_mask, output_mask = ds[0]
        # sparsity=1.0 → all pixels kept
        assert input_mask.sum() == 32 * 32
        assert output_mask.sum() == 32 * 32

    def test_zero_input_sparsity_keeps_none(self):
        ds = StationPatchDataset(
            make_dataarray(n_vars=3, n_time=1, n_lat=32, n_lon=32),
            patch_size=32,
            stride=32,
            input_sparsity=0.0,
            output_sparsity=0.0,
            normalize=False,
        )
        _, _, input_mask, output_mask = ds[0]
        assert input_mask.sum() == 0
        assert output_mask.sum() == 0

    def test_nonstationary_mask_slicing(self, tmp_path):
        """Assumes the mask starts in 1998 and the dataset sits with the masked period."""
        # Create a yearly mask with shape (year, lat, lon)
        yearly_mask = np.random.default_rng(0).random((5, 64, 64)) > 0.5
        mask_path = tmp_path / "yearly_mask.npy"
        np.save(mask_path, yearly_mask)
        ds = StationPatchDataset(
            make_dataarray(n_time=365 * 3, n_lat=64, n_lon=64),
            input_mask_path=str(mask_path),
            output_sparsity=0.5,
        )
        # The dataset should slice the yearly mask to the first 3 years and convert it
        # to a daily resolution with one leap day
        assert ds.station_mask.shape == (365 * 3 + 1, 64, 64)


# ── reproducibility ──────────────────────────────────────────────────────────


class TestReproducibility:
    def test_file_mask_is_deterministic(self, tmp_path):
        """File-based masks should return the same result on repeated access."""
        mask = np.random.default_rng(0).random((64, 64)) > 0.5
        mask_path = tmp_path / "mask.npy"
        np.save(mask_path, mask)
        ds = StationPatchDataset(
            make_dataarray(n_time=2, n_lat=64, n_lon=64),
            input_mask_path=str(mask_path),
            output_sparsity=0.5,
        )
        _, _, m1, _ = ds[0]
        _, _, m2, _ = ds[0]
        torch.testing.assert_close(m1, m2)

    def test_different_indices_can_differ(self):
        ds = StationPatchDataset(
            make_dataarray(n_time=2, n_lat=64, n_lon=64),
            input_sparsity=0.5,
            output_sparsity=0.5,
        )
        _, _, m0, _ = ds[0]
        _, _, m1, _ = ds[1]
        # With 50% sparsity on different seeds the masks should (almost certainly) differ
        assert not torch.equal(m0, m1)

    def test_random_mask_not_reproducible_flag(self):
        """Note: np.random.seed in __getitem__ does not seed torch.rand used
        in generate_mask, so random sparsity masks are NOT reproducible across
        repeated calls. This test documents that behaviour."""
        ds = StationPatchDataset(
            make_dataarray(n_time=1, n_lat=32, n_lon=32),
            input_sparsity=0.5,
            output_sparsity=0.5,
        )
        _, _, m1, _ = ds[0]
        _, _, m2, _ = ds[0]
        # Masks may differ — just assert shapes are correct
        assert m1.shape == m2.shape == (32, 32)


# ── DataLoader compatibility ────────────────────────────────────────────────


class TestDataLoader:
    def test_batched_loading(self):
        ds = StationPatchDataset(
            make_dataarray(n_time=2, n_lat=64, n_lon=64),
            patch_size=32,
            stride=32,
            input_sparsity=0.5,
            output_sparsity=0.5,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)
        batch = next(iter(loader))
        sparse_input, sparse_target, input_mask, output_mask = batch
        assert sparse_input.shape == (4, 3, 32, 32)
        assert sparse_target.shape == (4, 1, 32, 32)
        assert input_mask.shape == (4, 32, 32)
        assert output_mask.shape == (4, 32, 32)


# ── log transform tests ───────────────────────────────────────────────────────


class TestLogTransform:
    def test_log_transform_applied_to_correct_channel(self):
        da = make_precip_dataarray()
        raw_ch0 = da.values[0].astype(np.float32)
        log_eps = 1.0
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=False,
            log_transform_channel=0,
            log_eps=log_eps,
        )
        expected = np.log(raw_ch0 + log_eps)
        np.testing.assert_allclose(ds.data[0], expected, rtol=1e-5)

    def test_log_transform_does_not_affect_other_channels(self):
        da = make_precip_dataarray()
        raw_ch1 = da.values[1].astype(np.float32)
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=False,
            log_transform_channel=0,
        )
        np.testing.assert_array_equal(ds.data[1], raw_ch1)

    def test_no_log_transform_by_default(self):
        da = make_precip_dataarray()
        raw_ch0 = da.values[0].astype(np.float32)
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=False,
        )
        np.testing.assert_array_equal(ds.data[0], raw_ch0)

    def test_log_transform_then_zscore_mean_near_zero(self):
        da = make_precip_dataarray()
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=True,
            log_transform_channel=0,
        )
        assert abs(float(np.nanmean(ds.data[0]))) < 1e-5


# ── denormalise tests ─────────────────────────────────────────────────────────


class TestDenormalise:
    def test_denormalise_inverts_zscore(self):
        da = make_dataarray()
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=True,
        )
        raw_ch0 = da.values[0].astype(np.float32)
        # Take a normalised tensor and denormalise it
        normalised = torch.tensor(ds.data[0])
        recovered = ds.denormalise(normalised, channel=0).numpy()
        np.testing.assert_allclose(recovered, raw_ch0, rtol=1e-4, atol=1e-4)

    def test_denormalise_no_normalize_is_identity(self):
        da = make_dataarray()
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=False,
        )
        pred = torch.tensor([0.5, -1.0, 3.0])
        recovered = ds.denormalise(pred)
        torch.testing.assert_close(recovered, pred)

    def test_denormalise_inverts_log_and_zscore(self):
        da = make_precip_dataarray()
        raw_ch0 = da.values[0].astype(np.float32)
        log_eps = 1.0
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=True,
            log_transform_channel=0,
            log_eps=log_eps,
        )
        normalised = torch.tensor(ds.data[0])
        recovered = ds.denormalise(normalised, channel=0).numpy()
        np.testing.assert_allclose(recovered, raw_ch0, rtol=1e-4, atol=1e-4)

    def test_denormalise_non_log_channel_unaffected_by_log_flag(self):
        da = make_precip_dataarray()
        ds = StationPatchDataset(
            da,
            input_sparsity=0.5,
            output_sparsity=0.5,
            normalize=True,
            log_transform_channel=0,
        )
        # Channel 1 is not log-transformed; denormalise should only invert z-score
        normalised = torch.tensor(ds.data[1])
        recovered = ds.denormalise(normalised, channel=1).numpy()
        expected = da.values[1].astype(np.float32)
        np.testing.assert_allclose(recovered, expected, rtol=1e-4, atol=1e-4)


# ── shared data across country datasets ─────────────────────────────────────


def _save_masks(tmp_path, n_masks, shape=(64, 64)):
    rng = np.random.default_rng(1)
    paths = []
    for k in range(n_masks):
        path = tmp_path / f"mask_{k}.npy"
        np.save(path, rng.random(shape) > 0.5)
        paths.append(str(path))
    return paths


class TestSharedData:
    def test_does_not_keep_dataarray(self):
        ds = StationPatchDataset(
            make_dataarray(n_time=2), input_sparsity=0.5, output_sparsity=0.5
        )
        assert not hasattr(ds, "da")

    def test_with_input_mask_shares_data(self, tmp_path):
        mask_a, mask_b = _save_masks(tmp_path, 2)
        base = StationPatchDataset(
            make_dataarray(n_time=2),
            input_mask_path=mask_a,
            output_sparsity=0.5,
        )
        other = base.with_input_mask(mask_b)
        assert other.data is base.data
        assert other.indices is base.indices
        assert other is not base

    def test_with_input_mask_replaces_mask_only(self, tmp_path):
        mask_a, mask_b = _save_masks(tmp_path, 2)
        base = StationPatchDataset(
            make_dataarray(n_time=2),
            input_mask_path=mask_a,
            output_sparsity=0.5,
        )
        other = base.with_input_mask(mask_b)
        np.testing.assert_array_equal(base.station_mask, np.load(mask_a))
        np.testing.assert_array_equal(other.station_mask, np.load(mask_b))

    def test_with_input_mask_matches_fresh_dataset(self, tmp_path):
        mask_a, mask_b = _save_masks(tmp_path, 2)
        da = make_dataarray(n_time=2)
        base = StationPatchDataset(da, input_mask_path=mask_a, output_mask_path=mask_a)
        derived = base.with_input_mask(mask_b)
        fresh = StationPatchDataset(da, input_mask_path=mask_b, output_mask_path=mask_a)
        for got, expected in zip(derived[1], fresh[1]):
            torch.testing.assert_close(got, expected)

    def test_with_input_mask_expands_yearly_mask(self, tmp_path):
        yearly = np.random.default_rng(0).random((5, 64, 64)) > 0.5
        mask_path = tmp_path / "yearly_mask.npy"
        np.save(mask_path, yearly)
        base = StationPatchDataset(
            make_dataarray(n_time=365 * 3),
            input_sparsity=0.5,
            output_sparsity=0.5,
        )
        derived = base.with_input_mask(str(mask_path))
        assert derived.station_mask.shape == (365 * 3 + 1, 64, 64)

    def test_getitem_works_on_read_only_data(self, tmp_path):
        (mask,) = _save_masks(tmp_path, 1)
        ds = StationPatchDataset(
            make_dataarray(n_time=2), input_mask_path=mask, output_sparsity=0.5
        )
        ds.data.setflags(write=False)
        ds.station_mask.setflags(write=False)
        sparse_input, _, _, _ = ds[0]
        assert sparse_input.shape == (3, 32, 32)


class TestBuildCountryDatasets:
    def test_passes_norm_stats_to_every_country(self, tmp_path):
        paths = _save_masks(tmp_path, 3)
        stats = NormStats([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
        datasets = build_country_datasets(
            make_dataarray(n_time=2),
            {f"c{k}": p for k, p in enumerate(paths)},
            output_mask_path=paths[0],
            norm_stats=stats,
        )
        assert all(ds.norm_stats is stats for ds in datasets.values())

    def test_all_countries_share_one_array(self, tmp_path):
        paths = _save_masks(tmp_path, 3)
        datasets = build_country_datasets(
            make_dataarray(n_time=2),
            {f"c{k}": p for k, p in enumerate(paths)},
            output_mask_path=paths[0],
        )
        arrays = {id(ds.data) for ds in datasets.values()}
        assert len(arrays) == 1

    def test_each_country_gets_its_own_mask(self, tmp_path):
        paths = _save_masks(tmp_path, 3)
        datasets = build_country_datasets(
            make_dataarray(n_time=2),
            {f"c{k}": p for k, p in enumerate(paths)},
            output_mask_path=paths[0],
        )
        for ds, path in zip(datasets.values(), paths):
            np.testing.assert_array_equal(ds.station_mask, np.load(path))

    def test_pickled_size_does_not_scale_with_countries(self, tmp_path):
        paths = _save_masks(tmp_path, 4)
        da = make_dataarray(n_time=8)
        one = build_country_datasets(da, {"c0": paths[0]}, output_mask_path=paths[0])
        four = build_country_datasets(
            da,
            {f"c{k}": p for k, p in enumerate(paths)},
            output_mask_path=paths[0],
        )
        size_one = len(pickle.dumps(list(one.values())))
        size_four = len(pickle.dumps(list(four.values())))
        assert size_four < 1.5 * size_one


# ── edge coverage of the fixed patch grid ────────────────────────────────────


class TestPatchGridCoverage:
    @pytest.mark.parametrize(
        "length, patch, stride, expected",
        [
            (80, 32, 32, [0, 32, 48]),
            (64, 32, 32, [0, 32]),
            (180, 32, 16, list(range(0, 145, 16)) + [148]),
            (32, 32, 16, [0]),
            (20, 32, 16, []),
        ],
    )
    def test_patch_starts_end_flush_with_edge(self, length, patch, stride, expected):
        assert _patch_starts(length, patch, stride) == expected

    @staticmethod
    def _dataset(tmp_path, n_lat, n_lon, patch, stride, n_time=2):
        path = tmp_path / "mask.npy"
        np.save(path, np.ones((n_lat, n_lon), dtype=bool))
        return StationPatchDataset(
            make_dataarray(n_time=n_time, n_lat=n_lat, n_lon=n_lon),
            input_mask_path=str(path),
            output_mask_path=str(path),
            patch_size=patch,
            stride=stride,
        )

    @pytest.mark.parametrize("stride", [8, 6, 5])
    def test_grid_scores_every_pixel_exactly_once_per_day(self, tmp_path, stride):
        ds = self._dataset(tmp_path, n_lat=20, n_lon=27, patch=8, stride=stride)
        for day in range(ds.time_len):
            scored = np.zeros((20, 27), dtype=int)
            for k, (t, i, j) in enumerate(ds.indices):
                if t == day:
                    scored[i : i + 8, j : j + 8] += ds[k][3].numpy().astype(int)
            np.testing.assert_array_equal(scored, 1)

    def test_pixel_scored_by_patch_with_nearest_centre(self, tmp_path):
        ds = self._dataset(tmp_path, n_lat=8, n_lon=12, patch=8, stride=4, n_time=1)
        # Column starts 0 and 4: columns 0-5 go to the first patch, 6-11 to the second
        first = ds[ds.indices.index((0, 0, 0))][3].numpy()
        second = ds[ds.indices.index((0, 0, 4))][3].numpy()
        assert first[:, :6].all() and not first[:, 6:].any()
        assert second[:, 2:].all() and not second[:, :2].any()

    def test_training_crops_score_all_labelled_pixels(self, tmp_path):
        ds = self._dataset(tmp_path, n_lat=20, n_lon=27, patch=8, stride=5)
        loader = torch.utils.data.DataLoader(ds, batch_size=4)
        with training_patch_origins(loader):
            assert ds.random_origins
            for k, (_, i, j) in enumerate(ds.indices):
                rows = np.arange(i, i + 8)
                cols = np.arange(j, j + 8)
                n_inside = ((rows >= 0) & (rows < 20)).sum() * (
                    (cols >= 0) & (cols < 27)
                ).sum()
                assert ds[k][3].sum() == n_inside
        assert not ds.random_origins
        assert not all(ds[k][3].all() for k in range(len(ds)))

    def test_grid_restored_after_training_raises(self, tmp_path):
        ds = self._dataset(tmp_path, n_lat=20, n_lon=27, patch=8, stride=5)
        loader = torch.utils.data.DataLoader(ds, batch_size=4)
        with pytest.raises(RuntimeError):
            with training_patch_origins(loader):
                raise RuntimeError
        assert not ds.random_origins


# ── padded training crops ────────────────────────────────────────────────────


class TestCrop:
    def test_inside_returns_view(self):
        a = np.arange(30).reshape(5, 6)
        out = _crop(a, 1, 2, 3, -1)
        np.testing.assert_array_equal(out, a[1:4, 2:5])
        assert np.shares_memory(out, a)

    def test_off_edges_filled(self):
        a = np.arange(30).reshape(5, 6)
        out = _crop(a, -1, 4, 3, -1)
        expected = np.array([[-1, -1, -1], [4, 5, -1], [10, 11, -1]])
        np.testing.assert_array_equal(out, expected)

    def test_leading_axes_kept(self):
        a = np.ones((2, 5, 6))
        assert _crop(a, -2, -2, 4, 0).shape == (2, 4, 4)


class TestPaddedTrainingCrops:
    H, W, P = 10, 12, 4

    def _dataset(self, tmp_path, n_time=4, region=None):
        path = tmp_path / "mask.npy"
        np.save(path, np.ones((self.H, self.W), dtype=bool))
        ds = StationPatchDataset(
            make_dataarray(n_time=n_time, n_lat=self.H, n_lon=self.W),
            input_mask_path=str(path),
            output_mask_path=str(path),
            patch_size=self.P,
            stride=self.P,
        )
        if region is not None:
            rpath = tmp_path / "region.npy"
            np.save(rpath, region)
            ds = ds.with_output_region(str(rpath))
        return ds

    def _coverage(self, ds, epochs):
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        counts = np.zeros((self.H, self.W))
        for _ in range(epochs):
            with training_patch_origins(loader):
                for k, (_, i, j) in enumerate(ds.indices):
                    scored = ds[k][3].numpy()
                    rows = np.arange(i, i + self.P)
                    cols = np.arange(j, j + self.P)
                    keep_r = (rows >= 0) & (rows < self.H)
                    keep_c = (cols >= 0) & (cols < self.W)
                    counts[np.ix_(rows[keep_r], cols[keep_c])] += scored[
                        np.ix_(keep_r, keep_c)
                    ]
        return counts

    def test_origins_span_padded_range(self, tmp_path):
        torch.manual_seed(0)
        ds = self._dataset(tmp_path)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        rows, cols = set(), set()
        for _ in range(100):
            with training_patch_origins(loader):
                rows.update(i for _, i, _ in ds.indices)
                cols.update(j for _, _, j in ds.indices)
        assert rows == set(range(1 - self.P, self.H))
        assert cols == set(range(1 - self.P, self.W))

    def test_edges_trained_as_often_as_centre(self, tmp_path):
        torch.manual_seed(0)
        counts = self._coverage(self._dataset(tmp_path), epochs=400)
        corner, centre = counts[0, 0], counts[self.H // 2, self.W // 2]
        assert corner == pytest.approx(centre, rel=0.25)
        assert counts.max() / counts.min() < 1.6

    def test_off_domain_cells_are_empty(self, tmp_path):
        ds = self._dataset(tmp_path, n_time=1)
        ds.random_origins = True
        ds.indices = [(0, -2, self.W - 1)]
        sparse_in, target, input_mask, output_mask = ds[0]
        inside = np.zeros((self.P, self.P), dtype=bool)
        inside[2:, :1] = True
        np.testing.assert_array_equal(output_mask.bool().numpy(), inside)
        np.testing.assert_array_equal(input_mask.bool().numpy(), inside)
        assert torch.all(sparse_in[:, ~torch.from_numpy(inside)] == 0)
        assert torch.all(target[0, ~torch.from_numpy(inside)] == -1)
        torch.testing.assert_close(
            target[0, 2:, 0], torch.from_numpy(ds.data[0, 0, :2, self.W - 1])
        )

    def test_random_sparsity_masks_stay_on_domain(self):
        ds = StationPatchDataset(
            make_dataarray(n_time=1, n_lat=self.H, n_lon=self.W),
            input_sparsity=1.0,
            output_sparsity=1.0,
            patch_size=self.P,
            stride=self.P,
        )
        ds.random_origins = True
        ds.indices = [(0, -3, -3)]
        _, _, input_mask, output_mask = ds[0]
        assert input_mask.sum() == 1 and output_mask.sum() == 1

    def test_region_client_covers_region_cells_equally(self, tmp_path):
        torch.manual_seed(0)
        region = np.zeros((self.H, self.W), dtype=bool)
        region[:3, :3] = True  # in the corner of the domain
        ds = self._dataset(tmp_path, region=region)
        assert (ds.allowed_origins < 0).any()
        counts = self._coverage(ds, epochs=400)[region]
        assert counts.min() > 0
        assert counts.max() / counts.min() < 1.3
