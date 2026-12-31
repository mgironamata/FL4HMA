import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fl4hma.training.training import evaluate_sparse_pixel, train_sparse_pixel


class ChannelZeroModel(nn.Module):
    """Returns channel 0 of the input, so predictions are fully controllable."""

    def __init__(self):
        super().__init__()
        self.unused = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1]


def make_loader(
    errors: np.ndarray,
    output_mask: np.ndarray,
    batch_size: int,
) -> DataLoader:
    """Build a loader whose predictions are 0 and whose targets are *errors*.

    Args:
        errors: Array of shape (n, h, w); the target minus the prediction.
        output_mask: Array of shape (n, h, w); 1 where a pixel is labelled.
        batch_size: Loader batch size.

    Returns:
        DataLoader yielding ``(sparse_in, sparse_tgt, input_mask, output_mask)``.
    """
    errors = np.asarray(errors, dtype=np.float32)
    output_mask = np.asarray(output_mask, dtype=np.float32)
    n, h, w = errors.shape

    sparse_in = torch.zeros(n, 3, h, w)
    sparse_tgt = torch.from_numpy(errors).unsqueeze(1)
    input_mask = torch.ones(n, h, w)
    out_mask = torch.from_numpy(output_mask)

    ds = TensorDataset(sparse_in, sparse_tgt, input_mask, out_mask)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


@pytest.fixture
def model():
    return ChannelZeroModel()


class TestBatchSizeInvariance:
    """The reported MSE must not depend on how the loader is batched."""

    @pytest.mark.parametrize("batch_size", [1, 2, 3, 8, 16, 64])
    def test_mse_independent_of_batch_size(self, model, batch_size):
        rng = np.random.default_rng(0)
        errors = rng.standard_normal((32, 4, 4))
        mask = np.ones((32, 4, 4))

        metrics = evaluate_sparse_pixel(model, make_loader(errors, mask, batch_size))

        assert metrics["mse"] == pytest.approx(float((errors**2).mean()), rel=1e-5)

    def test_partial_final_batch_does_not_skew(self, model):
        rng = np.random.default_rng(1)
        errors = rng.standard_normal((10, 4, 4))  # 10 samples, batch 4 -> 4/4/2
        mask = np.ones((10, 4, 4))

        batched = evaluate_sparse_pixel(model, make_loader(errors, mask, 4))
        unbatched = evaluate_sparse_pixel(model, make_loader(errors, mask, 1))

        assert batched["mse"] == pytest.approx(unbatched["mse"], rel=1e-5)


class TestMSEValue:
    def test_matches_analytic_mse(self, model):
        errors = np.full((4, 4, 4), 3.0)
        mask = np.ones((4, 4, 4))

        metrics = evaluate_sparse_pixel(model, make_loader(errors, mask, 2))

        assert metrics["mse"] == pytest.approx(9.0, rel=1e-6)

    def test_rmse_is_sqrt_of_mse(self, model):
        rng = np.random.default_rng(2)
        errors = rng.standard_normal((8, 4, 4))
        mask = np.ones((8, 4, 4))

        metrics = evaluate_sparse_pixel(model, make_loader(errors, mask, 3))

        assert metrics["rmse"] == pytest.approx(np.sqrt(metrics["mse"]), rel=1e-6)


class TestMasking:
    def test_unlabelled_pixels_are_ignored(self, model):
        errors = np.full((4, 4, 4), 2.0)
        errors[:, 2:, :] = 1000.0  # huge errors, but unlabelled
        mask = np.ones((4, 4, 4))
        mask[:, 2:, :] = 0.0

        metrics = evaluate_sparse_pixel(model, make_loader(errors, mask, 2))

        assert metrics["mse"] == pytest.approx(4.0, rel=1e-6)

    def test_pooled_over_pixels_not_averaged_over_samples(self, model):
        # Sample 0: one labelled pixel with error 4 -> per-sample MSE 16
        # Sample 1: three labelled pixels with error 0 -> per-sample MSE 0
        # Pixel-pooled MSE = 16 / 4 = 4.0 (sample-averaged would be 8.0)
        errors = np.zeros((2, 2, 2))
        errors[0, 0, 0] = 4.0
        mask = np.zeros((2, 2, 2))
        mask[0, 0, 0] = 1.0
        mask[1, 0, :] = 1.0
        mask[1, 1, 0] = 1.0

        metrics = evaluate_sparse_pixel(model, make_loader(errors, mask, 2))

        assert metrics["mse"] == pytest.approx(4.0, rel=1e-6)

    def test_samples_without_labels_do_not_dilute(self, model):
        errors = np.full((4, 4, 4), 5.0)
        mask = np.ones((4, 4, 4))
        mask[2:] = 0.0  # last two samples carry no labels at all

        metrics = evaluate_sparse_pixel(model, make_loader(errors, mask, 4))

        assert metrics["mse"] == pytest.approx(25.0, rel=1e-6)


class TestDegenerateCases:
    def test_no_labelled_pixels_returns_nan(self, model):
        errors = np.ones((4, 4, 4))
        mask = np.zeros((4, 4, 4))

        metrics = evaluate_sparse_pixel(model, make_loader(errors, mask, 2))

        assert np.isnan(metrics["mse"])
        assert np.isnan(metrics["rmse"])

    def test_empty_loader_returns_nan(self, model):
        errors = np.zeros((0, 4, 4))
        mask = np.zeros((0, 4, 4))

        metrics = evaluate_sparse_pixel(model, make_loader(errors, mask, 2))

        assert np.isnan(metrics["loss"])
        assert np.isnan(metrics["mse"])
        assert np.isnan(metrics["rmse"])


def make_regression_loader(n: int = 16, size: int = 4) -> DataLoader:
    """Loader with random inputs and targets so every weight gets a gradient."""
    gen = torch.Generator().manual_seed(0)
    sparse_in = torch.randn(n, 3, size, size, generator=gen)
    sparse_tgt = torch.randn(n, 1, size, size, generator=gen) * 5.0
    input_mask = torch.ones(n, size, size)
    out_mask = torch.ones(n, size, size)
    ds = TensorDataset(sparse_in, sparse_tgt, input_mask, out_mask)
    return DataLoader(ds, batch_size=4, shuffle=False)


def _train_and_measure_drift(proximal_mu: float, **kwargs) -> tuple:
    torch.manual_seed(0)
    model = nn.Conv2d(3, 1, kernel_size=1)
    start = [p.detach().clone() for p in model.parameters()]
    loss = train_sparse_pixel(
        model,
        make_regression_loader(),
        epochs=20,
        lr=0.05,
        proximal_mu=proximal_mu,
        **kwargs,
    )
    drift = sum(
        ((p.detach().cpu() - s) ** 2).sum() for p, s in zip(model.parameters(), start)
    )
    return loss, float(drift)


class TestProximalTerm:
    def test_zero_mu_matches_default(self):
        torch.manual_seed(0)
        model = nn.Conv2d(3, 1, kernel_size=1)
        train_sparse_pixel(model, make_regression_loader(), epochs=2, lr=0.05)
        default = [p.detach().clone() for p in model.parameters()]

        torch.manual_seed(0)
        model = nn.Conv2d(3, 1, kernel_size=1)
        train_sparse_pixel(
            model, make_regression_loader(), epochs=2, lr=0.05, proximal_mu=0.0
        )

        for a, b in zip(default, model.parameters()):
            torch.testing.assert_close(a, b.detach())

    def test_positive_mu_keeps_weights_near_start(self):
        _, drift_free = _train_and_measure_drift(0.0)
        _, drift_prox = _train_and_measure_drift(100.0)

        assert drift_prox < 0.5 * drift_free

    def test_drift_decreases_with_mu(self):
        drifts = [_train_and_measure_drift(mu)[1] for mu in (0.0, 1.0, 100.0)]

        assert drifts[0] > drifts[1] > drifts[2]

    def test_negative_mu_raises(self):
        with pytest.raises(ValueError, match="proximal_mu"):
            train_sparse_pixel(
                nn.Conv2d(3, 1, kernel_size=1),
                make_regression_loader(),
                proximal_mu=-1.0,
            )


class TestOptimizerReuse:
    def _model(self):
        torch.manual_seed(0)
        return nn.Conv2d(3, 1, kernel_size=1)

    def test_shared_optimizer_matches_one_continuous_run(self):
        continuous = self._model()
        train_sparse_pixel(continuous, make_regression_loader(), epochs=2, lr=0.05)

        split = self._model()
        optimizer = torch.optim.Adam(split.parameters(), lr=0.05)
        for _ in range(2):
            train_sparse_pixel(split, make_regression_loader(), optimizer=optimizer)

        for a, b in zip(continuous.parameters(), split.parameters()):
            torch.testing.assert_close(a, b)

    def test_without_optimizer_each_call_restarts_adam(self):
        continuous = self._model()
        train_sparse_pixel(continuous, make_regression_loader(), epochs=2, lr=0.05)

        restarted = self._model()
        for _ in range(2):
            train_sparse_pixel(restarted, make_regression_loader(), lr=0.05)

        assert any(
            not torch.allclose(a, b)
            for a, b in zip(continuous.parameters(), restarted.parameters())
        )

    def test_uses_the_given_optimizer(self):
        model = self._model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        before = [p.detach().clone() for p in model.parameters()]
        train_sparse_pixel(
            model, make_regression_loader(), lr=0.05, optimizer=optimizer
        )
        for a, b in zip(before, model.parameters()):
            torch.testing.assert_close(a, b.detach())
