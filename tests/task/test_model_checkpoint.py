import shutil

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from schnetpack.lightning import ModelCheckpoint


class ConstantValLossModule(pl.LightningModule):
    """Trains a linear layer but always reports the same validation loss, so
    only the first epoch produces a new best checkpoint."""

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return torch.nn.functional.mse_loss(self.layer(x), y)

    def validation_step(self, batch, batch_idx):
        self.log("val_loss", torch.tensor(1.0))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def save_model(self, model_path, do_postprocessing=None):
        self.saved_with = getattr(self, "saved_with", []) + [do_postprocessing]
        torch.save(self.layer, model_path)


@pytest.mark.parametrize("save_on_train_epoch_end", [False, True])
def test_last_checkpoint_holds_latest_epoch(tmp_path, save_on_train_epoch_end):
    """`last.ckpt` must hold the latest epoch even when the monitored metric
    stops improving, so that resuming from it does not repeat epochs."""
    data = TensorDataset(torch.randn(8, 2), torch.randn(8, 1))
    checkpoint = ModelCheckpoint(
        model_path=str(tmp_path / "best_model"),
        dirpath=str(tmp_path / "checkpoints"),
        monitor="val_loss",
        save_top_k=1,
        save_last=True,
        save_on_train_epoch_end=save_on_train_epoch_end,
    )
    trainer = pl.Trainer(
        max_epochs=3,
        callbacks=[checkpoint],
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(
        ConstantValLossModule(),
        train_dataloaders=DataLoader(data, batch_size=4),
        val_dataloaders=DataLoader(data, batch_size=4),
    )

    last = torch.load(checkpoint.last_model_path, weights_only=False)
    assert last["epoch"] == 2
    assert last["global_step"] == trainer.global_step

    # the best checkpoint stays at the only improving epoch
    best = torch.load(checkpoint.best_model_path, weights_only=False)
    assert best["epoch"] == 0


@pytest.mark.parametrize("do_postprocessing", [True, False])
def test_best_model_is_saved_with_the_given_postprocessing(tmp_path, do_postprocessing):
    data = TensorDataset(torch.randn(8, 2), torch.randn(8, 1))
    checkpoint = ModelCheckpoint(
        model_path=str(tmp_path / "best_model"),
        dirpath=str(tmp_path / "checkpoints"),
        monitor="val_loss",
        do_postprocessing=do_postprocessing,
    )
    trainer = pl.Trainer(
        max_epochs=1,
        callbacks=[checkpoint],
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=str(tmp_path),
    )
    module = ConstantValLossModule()
    trainer.fit(
        module,
        train_dataloaders=DataLoader(data, batch_size=4),
        val_dataloaders=DataLoader(data, batch_size=4),
    )

    assert module.saved_with == [do_postprocessing]


class ScriptedValLossModule(ConstantValLossModule):
    """Reports the validation losses 3, 2, 1, 5 in epochs 0 to 3."""

    def validation_step(self, batch, batch_idx):
        self.log("val_loss", (3.0, 2.0, 1.0, 5.0)[self.current_epoch])


def test_a_run_folder_that_moved_resumes_with_its_checkpoint_state(tmp_path):
    """A job chain that copies the run folder to a new place: the resumed run
    keeps the best score, does not overwrite the best model with a worse one,
    and writes last.ckpt (not last-v1.ckpt) in the new folder."""
    data = TensorDataset(torch.randn(8, 2), torch.randn(8, 1))

    def fit(root, epochs, ckpt_path=None):
        checkpoint = ModelCheckpoint(
            model_path=str(root / "best_model"),
            dirpath=str(root / "checkpoints"),
            monitor="val_loss",
            save_top_k=1,
            save_last=True,
        )
        trainer = pl.Trainer(
            max_epochs=epochs,
            callbacks=[checkpoint],
            accelerator="cpu",
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            default_root_dir=str(root),
        )
        module = ScriptedValLossModule()
        trainer.fit(
            module,
            train_dataloaders=DataLoader(data, batch_size=4),
            val_dataloaders=DataLoader(data, batch_size=4),
            ckpt_path=ckpt_path,
        )
        return checkpoint, module, trainer

    fit(tmp_path / "a", 3)
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    b = tmp_path / "b"
    checkpoint, module, trainer = fit(b, 4, ckpt_path=b / "checkpoints" / "last.ckpt")

    assert float(checkpoint.best_model_score) == 1.0
    assert not hasattr(module, "saved_with")  # best_model stays epoch 2's
    assert sorted(p.name for p in (b / "checkpoints").iterdir()) == [
        "epoch=2-step=6.ckpt",
        "last.ckpt",
    ]
    last = torch.load(b / "checkpoints" / "last.ckpt", weights_only=False)
    assert last["global_step"] == trainer.global_step == 8
