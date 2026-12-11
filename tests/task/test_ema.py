import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch_ema import ExponentialMovingAverage as TorchEMA

from schnetpack.lightning import ExponentialMovingAverage
from schnetpack.train import EMA


def test_foreach_update_matches_torch_ema():
    g = torch.Generator().manual_seed(0)
    params = [
        torch.nn.Parameter(torch.randn(s, generator=g, dtype=torch.float64))
        for s in ((12, 7), (7,), (3, 5, 2))
    ]
    reference, ema = TorchEMA(params, decay=0.995), EMA(params, decay=0.995)
    for _ in range(50):
        with torch.no_grad():
            for p in params:
                p.add_(0.1 * torch.randn(p.shape, generator=g, dtype=p.dtype))
        reference.update()
        ema.update()
    for a, b in zip(ema.shadow_params, reference.shadow_params):
        torch.testing.assert_close(a, b)
    assert ema.state_dict()["num_updates"] == reference.state_dict()["num_updates"]


class LinearFit(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(1, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return ((self.model(x) - y) ** 2).mean()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        self.log("val_loss", ((self.model(x) - y) ** 2).mean())

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


class WeightProbe(pl.Callback):
    """Records the weights around every training batch and at every validation."""

    def __init__(self, ema):
        self.ema = ema
        self.train_steps = []
        self.validations = []

    @staticmethod
    def weights(pl_module):
        return torch.cat([p.detach().flatten() for p in pl_module.model.parameters()])

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.train_steps.append(("start", self.weights(pl_module)))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.train_steps.append(("end", self.weights(pl_module)))

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, *args):
        average = torch.cat([p.flatten() for p in self.ema.ema.shadow_params])
        self.validations.append((self.weights(pl_module), average))


@pytest.mark.parametrize(
    "trainer_kwargs",
    [{}, {"check_val_every_n_epoch": 2}, {"val_check_interval": 2}],
    ids=["validate_every_epoch", "validate_every_2nd_epoch", "validate_within_epoch"],
)
def test_training_continues_on_the_raw_weights(trainer_kwargs):
    """Every training batch must start from the weights the previous one ended
    with, however often validation swaps the EMA average in, and validation
    must see the average."""
    torch.manual_seed(0)
    x = torch.randn(8, 1)
    loader = DataLoader(TensorDataset(x, 3 * x + 5), batch_size=2)
    ema = ExponentialMovingAverage(decay=0.9)
    probe = WeightProbe(ema)
    trainer = pl.Trainer(
        max_epochs=4,
        accelerator="cpu",
        callbacks=[ema, probe],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        **trainer_kwargs,
    )
    trainer.fit(LinearFit(), loader, loader)

    steps = probe.train_steps
    for (kind, ended), (next_kind, started) in zip(steps[:-1], steps[1:]):
        if (kind, next_kind) == ("end", "start"):
            torch.testing.assert_close(started, ended, rtol=0, atol=0)

    assert probe.validations
    for weights, average in probe.validations:
        torch.testing.assert_close(weights, average, rtol=0, atol=0)


def test_validate_without_a_fit(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(8, 1)
    loader = DataLoader(TensorDataset(x, 3 * x + 5), batch_size=2)
    quiet = dict(
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    best = pl.callbacks.ModelCheckpoint(dirpath=tmp_path, monitor="val_loss")
    ema = ExponentialMovingAverage(0.9)
    trainer = pl.Trainer(
        max_epochs=2, callbacks=[ema, best], num_sanity_val_steps=0, **quiet
    )
    trainer.fit(LinearFit(), loader, loader)
    # saved at validation: the state_dict holds the average
    state = torch.load(best.best_model_path, weights_only=False)
    shadow = state["callbacks"]["ExponentialMovingAverage"]["ema"]["shadow_params"]
    assert all(torch.equal(s, w) for s, w in zip(shadow, state["state_dict"].values()))

    # a validation without a fit scores the checkpoint's weights and keeps them
    module = LinearFit()
    validate = pl.Trainer(callbacks=[ExponentialMovingAverage(0.9)], **quiet).validate
    result = validate(module, loader, ckpt_path=best.best_model_path)
    assert result[0]["val_loss"] == pytest.approx(float(best.best_model_score))
    for name, value in module.state_dict().items():
        assert torch.equal(value, state["state_dict"][name])
    validate(LinearFit(), loader)  # and without a checkpoint
