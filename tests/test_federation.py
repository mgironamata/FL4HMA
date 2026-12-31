import numpy as np
import pytest
import torch
from flwr.server.history import History
from flwr.server.strategy import FedAvg, FedYogi
from torch.utils.data import TensorDataset

from fl4hma.federation import federation
from fl4hma.federation.federation import run_federated
from fl4hma.federation.strategies import AggregationConfig
from tests.test_datasets import make_dataarray


def _tiny_federated_inputs(tmp_path):
    rng = np.random.default_rng(0)
    masks = {}
    for name in ("a", "b"):
        path = tmp_path / f"{name}.npy"
        np.save(path, rng.random((32, 32)) > 0.5)
        masks[name] = str(path)
    out_mask = tmp_path / "out.npy"
    np.save(out_mask, np.ones((32, 32), dtype=bool))
    da = make_dataarray(n_time=4, n_lat=32, n_lon=32)
    return dict(
        da_train=da,
        da_test=da,
        country_masks=masks,
        output_mask_path=str(out_mask),
        centralised_mask_path=masks["a"],
        num_rounds=2,
        batch_size=2,
        base_filters=4,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "aggregation",
    [
        None,
        AggregationConfig(method="fedprox", proximal_mu=0.1),
        AggregationConfig(method="fedadam"),
        AggregationConfig(method="fedyogi"),
        AggregationConfig(method="fedadagrad"),
    ],
    ids=["fedavg", "fedprox", "fedadam", "fedyogi", "fedadagrad"],
)
def test_run_federated_updates_global_model(tmp_path, monkeypatch, aggregation):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")

    result = run_federated(**_tiny_federated_inputs(tmp_path), aggregation=aggregation)

    losses = result["losses"]
    assert len(losses) == 3
    assert set(result["client_parameters"]) == {"a", "b"}
    assert result["global_parameters_before_final_round"]
    assert losses[1] != losses[0]
    expected = (aggregation or AggregationConfig()).model_dump()
    assert result["config"]["aggregation"] == expected


class TestRunFederatedStrategy:
    @pytest.fixture
    def captured(self, monkeypatch):
        seen = {}

        def fake_simulation(client_list, build_client, num_rounds, strategy):
            seen["strategy"] = strategy
            return History()

        monkeypatch.setattr(federation, "run_ray_simulation", fake_simulation)
        return seen

    def test_defaults_to_fedavg(self, tmp_path, captured):
        run_federated(**_tiny_federated_inputs(tmp_path))
        assert type(captured["strategy"]) is FedAvg

    def test_uses_configured_strategy(self, tmp_path, captured):
        run_federated(
            **_tiny_federated_inputs(tmp_path),
            aggregation=AggregationConfig(method="fedyogi", server_lr=0.02),
        )
        strategy = captured["strategy"]
        assert type(strategy) is FedYogi
        assert strategy.eta == 0.02
        assert strategy.min_fit_clients == 2
        assert strategy.fraction_evaluate == 0.0

    def test_seeds_strategy_with_initial_parameters(self, tmp_path, captured):
        from flwr.common import parameters_to_ndarrays

        from fl4hma.models.unet import UNetCNN
        from fl4hma.training.training import get_parameters

        torch.manual_seed(123)
        pretrained = get_parameters(
            UNetCNN(in_channels=3, out_channels=1, base_filters=4)
        )
        run_federated(**_tiny_federated_inputs(tmp_path), initial_parameters=pretrained)
        seeded = parameters_to_ndarrays(captured["strategy"].initial_parameters)
        assert len(seeded) == len(pretrained)
        for got, want in zip(seeded, pretrained):
            np.testing.assert_array_equal(got, want)

    def test_rejects_mismatched_initial_parameters(self, tmp_path, captured):
        from fl4hma.models.unet import UNetCNN
        from fl4hma.training.training import get_parameters

        wrong = get_parameters(UNetCNN(in_channels=3, out_channels=1, base_filters=8))
        with pytest.raises(ValueError, match="initial_parameters"):
            run_federated(**_tiny_federated_inputs(tmp_path), initial_parameters=wrong)


class TestClientProximalMu:
    @pytest.fixture
    def client(self, monkeypatch):
        calls = []

        def fake_train(model, loader, epochs, lr, proximal_mu=0.0):
            calls.append(proximal_mu)
            return 0.0

        monkeypatch.setattr(federation, "train_sparse_pixel", fake_train)
        ds = TensorDataset(torch.zeros(2, 3, 8, 8))
        client = federation.AphroFlowerClient(ds, base_filters=4)
        return client, calls

    def test_fit_uses_proximal_mu_from_config(self, client):
        client, calls = client
        client.fit(client.get_parameters({}), {"proximal_mu": 0.25})
        assert calls == [0.25]

    def test_fit_defaults_to_no_proximal_term(self, client):
        client, calls = client
        client.fit(client.get_parameters({}), {})
        assert calls == [0.0]


class TestRunCentralisedInit:
    def _inputs(self, tmp_path):
        inputs = _tiny_federated_inputs(tmp_path)
        return dict(
            da_train=inputs["da_train"],
            da_test=inputs["da_test"],
            input_mask_path=inputs["centralised_mask_path"],
            output_mask_path=inputs["output_mask_path"],
            num_epochs=1,
            batch_size=2,
            base_filters=4,
        )

    def test_starts_from_initial_parameters(self, tmp_path, monkeypatch):
        from fl4hma.models.unet import UNetCNN
        from fl4hma.training.training import get_parameters

        torch.manual_seed(123)
        pretrained = get_parameters(
            UNetCNN(in_channels=3, out_channels=1, base_filters=4)
        )
        seen = {}

        def fake_train(model, loader, **kwargs):
            seen["start"] = get_parameters(model)
            return 0.0

        monkeypatch.setattr(federation, "train_sparse_pixel", fake_train)
        federation.run_centralised(
            **self._inputs(tmp_path), initial_parameters=pretrained
        )
        for got, want in zip(seen["start"], pretrained):
            np.testing.assert_array_equal(got, want)

    def test_rejects_mismatched_initial_parameters(self, tmp_path):
        from fl4hma.models.unet import UNetCNN
        from fl4hma.training.training import get_parameters

        wrong = get_parameters(UNetCNN(in_channels=3, out_channels=1, base_filters=8))
        with pytest.raises(ValueError, match="initial_parameters"):
            federation.run_centralised(
                **self._inputs(tmp_path), initial_parameters=wrong
            )


class TestTestSetScaling:
    """The test set is scaled with the training-period statistics."""

    @staticmethod
    def _inputs(tmp_path):
        inputs = _tiny_federated_inputs(tmp_path)
        inputs["da_test"] = inputs["da_train"] + 10.0  # different climate
        return inputs

    def test_centralised(self, tmp_path, monkeypatch):
        inputs = self._inputs(tmp_path)
        seen = {}

        def fake_train(model, loader, **kwargs):
            seen["train"] = loader.dataset.norm_stats
            return 0.0

        def fake_evaluate(model, loader):
            seen["test"] = loader.dataset.norm_stats
            return {"loss": 0.0, "mse": 0.0, "rmse": 0.0}

        monkeypatch.setattr(federation, "train_sparse_pixel", fake_train)
        monkeypatch.setattr(federation, "evaluate_sparse_pixel", fake_evaluate)
        federation.run_centralised(
            da_train=inputs["da_train"],
            da_test=inputs["da_test"],
            input_mask_path=inputs["centralised_mask_path"],
            output_mask_path=inputs["output_mask_path"],
            num_epochs=1,
            batch_size=2,
            base_filters=4,
        )
        assert seen["test"] is seen["train"]

    def test_federated(self, tmp_path, monkeypatch):
        built = []

        class Recording(federation.StationPatchDataset):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                built.append(self)

        seen = {}

        def fake_simulation(client_list, build_client, num_rounds, strategy):
            seen["clients"] = client_list
            return History()

        monkeypatch.setattr(federation, "StationPatchDataset", Recording)
        monkeypatch.setattr(federation, "run_ray_simulation", fake_simulation)
        inputs = self._inputs(tmp_path)
        run_federated(**inputs)

        (test_ds,) = built
        expected = federation.NormStats.from_dataarray(inputs["da_train"])
        for ds in [test_ds, *(client_ds for _, client_ds in seen["clients"])]:
            np.testing.assert_allclose(ds.norm_stats.mean, expected.mean)
            np.testing.assert_allclose(ds.norm_stats.std, expected.std)


def test_run_centralised_keeps_one_optimizer_across_epochs(tmp_path, monkeypatch):
    inputs = _tiny_federated_inputs(tmp_path)
    optimizers = []

    def fake_train(model, loader, optimizer=None, **kwargs):
        optimizers.append(optimizer)
        return 0.0

    monkeypatch.setattr(federation, "train_sparse_pixel", fake_train)
    federation.run_centralised(
        da_train=inputs["da_train"],
        da_test=inputs["da_test"],
        input_mask_path=inputs["centralised_mask_path"],
        output_mask_path=inputs["output_mask_path"],
        num_epochs=3,
        batch_size=2,
        base_filters=4,
        lr=0.01,
    )
    assert len(optimizers) == 3
    assert optimizers[0] is not None
    assert all(opt is optimizers[0] for opt in optimizers)
    assert optimizers[0].param_groups[0]["lr"] == 0.01


def test_run_federated_excludes_years(tmp_path, monkeypatch):
    seen = {}

    def fake_simulation(client_list, build_client, num_rounds, strategy):
        seen["clients"] = client_list
        return History()

    monkeypatch.setattr(federation, "run_ray_simulation", fake_simulation)
    inputs = _tiny_federated_inputs(tmp_path)
    inputs["da_train"] = make_dataarray(n_time=368, n_lat=32, n_lon=32)
    result = run_federated(**inputs, exclude_years=[1998])
    for _, ds in seen["clients"]:
        assert {t for t, _, _ in ds.indices} == {365, 366, 367}
    assert result["config"]["exclude_years"] == [1998]
