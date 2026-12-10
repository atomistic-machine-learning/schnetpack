import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics import MeanAbsoluteError

from schnetpack.lightning import AtomisticTask
from schnetpack.model.base import AtomisticModel
from schnetpack.objectives import (
    AtomMask,
    LossMask,
    ModelOutput,
    UnsupervisedModelOutput,
    calculate_loss,
    extract_targets,
    predict_without_postprocessing,
)


class LinearModel(AtomisticModel):
    """Minimal AtomisticModel: predicts y = w * x."""

    def __init__(self):
        super().__init__(postprocessors=None, do_postprocessing=False)
        self.linear = nn.Linear(1, 1, bias=False)
        self.collect_derivatives()

    def forward(self, inputs):
        inputs["y"] = self.linear(inputs["x"])
        return inputs


def make_batch(n=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, generator=generator)
    return {"x": x, "y_ref": 2.0 * x, "_idx": torch.arange(n)}


def make_output(loss_weight=1.0):
    return ModelOutput(
        name="y",
        loss_fn=nn.MSELoss(),
        loss_weight=loss_weight,
        metrics={"mae": MeanAbsoluteError()},
        target_property="y_ref",
    )


def batch_loss(outputs, model, batch):
    """The loss of a hand-written training loop."""
    targets = extract_targets(outputs, batch)
    pred = model(batch)
    return calculate_loss(outputs, pred, targets)


def test_calculate_loss_weighted_composite():
    model = LinearModel()
    outputs = [make_output(loss_weight=0.5)]
    batch = make_batch()

    loss = batch_loss(outputs, model, batch)

    expected = 0.5 * nn.functional.mse_loss(batch["y"], batch["y_ref"])
    assert torch.isclose(loss, expected)


def test_targets_extracted_before_the_forward_pass_survive_overwrite():
    """SchNetPack models write predictions into the input dict. If the output
    name equals the target property (the common case, e.g. energy_U0), the
    targets must be extracted before the forward pass — otherwise the loss
    silently compares the prediction with itself and is always zero."""
    model = LinearModel()  # writes pred to inputs["y"]
    outputs = [ModelOutput(name="y", loss_fn=nn.MSELoss(), metrics={})]
    batch = make_batch()
    batch["y"] = batch.pop("y_ref")  # target under the same key as the output

    loss = batch_loss(outputs, model, batch)

    assert loss.item() > 0.0
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )


def test_plain_torch_training_loop_reduces_loss():
    """Model + outputs must be trainable in a hand-written loop, no Lightning."""
    torch.manual_seed(0)
    model = LinearModel()
    outputs = [make_output()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    batch = make_batch()

    initial = batch_loss(outputs, model, batch).item()
    for _ in range(100):
        loss = batch_loss(outputs, model, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < 0.01 * initial
    assert torch.isclose(model.linear.weight.squeeze(), torch.tensor(2.0), atol=0.1)


def test_task_and_plain_loop_compute_identical_loss():
    model = LinearModel()
    outputs = [make_output(loss_weight=0.7)]
    task = AtomisticTask(model=model, outputs=outputs, optimizer_args={"lr": 1e-3})
    batch = make_batch()

    plain = batch_loss(outputs, model, dict(batch))
    via_task = task.training_step(dict(batch), 0)

    assert torch.isclose(plain, via_task)


def test_predict_without_postprocessing_restores_the_flag():
    class Failing(LinearModel):
        def forward(self, inputs):
            assert not self.do_postprocessing
            raise RuntimeError("forward failed")

    model = Failing()
    model.do_postprocessing = True
    with pytest.raises(RuntimeError, match="forward failed"):
        predict_without_postprocessing(model, make_batch())
    assert model.do_postprocessing


def test_save_model_restores_the_flag_when_saving_fails(tmp_path):
    model = LinearModel()
    task = AtomisticTask(
        model=model, outputs=[make_output()], optimizer_args={"lr": 1e-3}
    )
    # LinearModel is not registered, so it cannot be saved
    with pytest.raises(ValueError, match="no record of its constructor arguments"):
        task.save_model(str(tmp_path / "model"), do_postprocessing=True)
    assert not model.do_postprocessing
    assert not (tmp_path / "model").exists()


def masked_output(masks, target_property="y_ref"):
    return ModelOutput(
        name="y",
        target_property=target_property,
        loss_fn=nn.MSELoss(),
        metrics={"mae": MeanAbsoluteError()},
        masks=masks,
    )


def test_a_mask_restricts_loss_and_metrics_to_the_selected_entries():
    model = LinearModel()
    batch = make_batch()
    keep = torch.arange(16) % 2 == 0
    batch["considered"] = keep
    output = masked_output([AtomMask("considered")])

    targets = extract_targets([output], batch)
    pred = model(batch)
    loss = output.calculate_loss(pred, targets)
    output.update_metrics(pred, targets, "train")

    y, y_ref = pred["y"][keep], batch["y_ref"][keep]
    assert torch.isclose(loss, nn.functional.mse_loss(y, y_ref))
    mae = output.metrics["train"]["mae"].compute()
    assert torch.isclose(mae, (y - y_ref).abs().mean())


def test_a_mask_on_one_output_leaves_another_on_the_same_prediction_whole():
    """Two terms on the same prediction, e.g. forces against labels and
    against the teacher: masking one must not shrink the other's prediction."""
    model = LinearModel()
    batch = make_batch()
    batch["y_other"] = torch.zeros(16, 1)
    keep = torch.arange(16) < 4
    batch["considered"] = keep
    outputs = [
        masked_output([AtomMask("considered")]),
        ModelOutput(
            name="y", target_property="y_other", loss_fn=nn.MSELoss(), metrics={}
        ),
    ]

    loss = batch_loss(outputs, model, batch)

    y = batch["y"]
    expected = nn.functional.mse_loss(
        y[keep], batch["y_ref"][keep]
    ) + nn.functional.mse_loss(y, batch["y_other"])
    assert torch.isclose(loss, expected)


def test_the_masks_of_one_output_combine():
    model = LinearModel()
    batch = make_batch()
    batch["first_half"] = torch.arange(16) < 8
    batch["even"] = torch.arange(16) % 2 == 0
    output = masked_output([AtomMask("first_half"), AtomMask("even")])

    loss = batch_loss([output], model, batch)

    keep = batch["first_half"] & batch["even"]
    expected = nn.functional.mse_loss(batch["y"][keep], batch["y_ref"][keep])
    assert torch.isclose(loss, expected)


def test_a_mask_key_missing_from_the_batch_names_mask_and_output():
    output = masked_output([AtomMask("considered")])

    with pytest.raises(KeyError, match="AtomMask of output 'y' reads 'considered'"):
        extract_targets([output], make_batch())


def test_a_mask_of_the_wrong_length_names_the_output():
    batch = make_batch()
    batch["considered"] = torch.ones(3, dtype=torch.bool)
    output = masked_output([AtomMask("considered")])

    with pytest.raises(ValueError, match="output 'y'"):
        batch_loss([output], LinearModel(), batch)


def test_the_state_of_a_custom_mask_belongs_to_its_output():
    """A mask's buffers follow its output into the state dict and across
    devices and dtypes."""

    class ThresholdMask(LossMask):
        def __init__(self):
            super().__init__()
            self.register_buffer("threshold", torch.tensor(0.0))

        def forward(self, targets):
            return targets["y_ref"].squeeze(-1) > self.threshold

    output = masked_output([ThresholdMask()])

    assert "masks.0.threshold" in output.state_dict()
    assert output.double().masks[0].threshold.dtype == torch.float64


def test_an_unsupervised_output_takes_no_masks():
    with pytest.raises(ValueError, match="masks"):
        UnsupervisedModelOutput(
            name="y",
            loss_fn=nn.MSELoss(),
            metrics={},
            masks=[AtomMask("considered")],
        )


def test_trainer_fast_dev_run(tmp_path):
    model = LinearModel()
    task = AtomisticTask(
        model=model, outputs=[make_output()], optimizer_args={"lr": 1e-3}
    )

    batch = make_batch()
    dataset = TensorDataset(batch["x"], batch["y_ref"], batch["_idx"])
    loader = DataLoader(
        dataset,
        batch_size=8,
        collate_fn=lambda samples: {
            "x": torch.stack([s[0] for s in samples]),
            "y_ref": torch.stack([s[1] for s in samples]),
            "_idx": torch.stack([s[2] for s in samples]),
        },
    )

    trainer = pl.Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(task, train_dataloaders=loader, val_dataloaders=loader)


def test_extract_targets_skips_keys_supplied_elsewhere():
    """Teacher targets are not in the batch; extracting them must not fail."""
    outputs = [
        make_output(),
        ModelOutput(
            name="y", target_property="teacher_y", loss_fn=nn.MSELoss(), metrics={}
        ),
    ]
    batch = make_batch()

    targets = extract_targets(outputs, batch, skip=("teacher_y",))

    assert set(targets) == {"y_ref"}


def test_outputs_on_one_prediction_log_their_metrics_apart(tmp_path):
    """Two targets for one prediction, as a label and a teacher target in
    distillation: each output's metrics are named after its target."""
    outputs = [
        make_output(),
        ModelOutput(
            name="y",
            target_property="y_alt",
            loss_fn=nn.MSELoss(),
            metrics={"mae": MeanAbsoluteError()},
        ),
    ]
    task = AtomisticTask(
        model=LinearModel(), outputs=outputs, optimizer_args={"lr": 1e-3}
    )
    batch = make_batch()
    batch["y_alt"] = 3.0 * batch["x"]
    keys = list(batch)
    loader = DataLoader(
        TensorDataset(*batch.values()),
        batch_size=8,
        collate_fn=lambda samples: {
            key: torch.stack([s[i] for s in samples]) for i, key in enumerate(keys)
        },
    )
    trainer = pl.Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )

    trainer.fit(task, train_dataloaders=loader, val_dataloaders=loader)

    assert {"val_y_ref_mae", "val_y_alt_mae"} <= set(trainer.callback_metrics)


class RecordingLogger(pl.loggers.Logger):
    """The metrics of every write, as Lightning hands them to a logger."""

    def __init__(self):
        super().__init__()
        self.rows = []

    @property
    def name(self):
        return "recording"

    @property
    def version(self):
        return 0

    def log_hyperparams(self, params, *args, **kwargs):
        pass

    def log_metrics(self, metrics, step=None):
        self.rows.append((step, dict(metrics)))


def test_train_metrics_only_on_the_steps_whose_logs_are_written(tmp_path):
    """Training metrics and train_loss are computed only on the steps Lightning
    writes (every log_every_n_steps), with that step's values."""
    output = make_output()
    task = AtomisticTask(
        model=LinearModel(), outputs=[output], optimizer_args={"lr": 1e-3}
    )
    updates, losses = [], []
    update_metrics = output.update_metrics
    training_step = task.training_step

    def counted_update(pred, target, subset):
        updates.append(subset)
        update_metrics(pred, target, subset)

    def recorded_step(batch, batch_idx):
        loss = training_step(batch, batch_idx)
        losses.append(float(loss))
        return loss

    output.update_metrics = counted_update
    task.training_step = recorded_step
    batch = make_batch()
    loader = DataLoader(
        TensorDataset(batch["x"], batch["y_ref"], batch["_idx"]),
        batch_size=2,
        collate_fn=lambda samples: {
            "x": torch.stack([s[0] for s in samples]),
            "y_ref": torch.stack([s[1] for s in samples]),
            "_idx": torch.stack([s[2] for s in samples]),
        },
    )
    logger = RecordingLogger()
    trainer = pl.Trainer(
        max_steps=12,
        log_every_n_steps=4,
        limit_val_batches=0,
        accelerator="cpu",
        logger=logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(task, train_dataloaders=loader)

    written = [m for _, m in logger.rows if "train_loss" in m]
    assert len(written) == 3  # steps 3, 7, 11
    assert all("train_y_ref_mae" in m for m in written)
    assert updates.count("train") == 3
    # the value written is the loss of the step it is written at, not a stale one
    assert [float(m["train_loss"]) for m in written] == pytest.approx(
        [losses[3], losses[7], losses[11]]
    )


def test_the_task_takes_the_optimizers_default_lr():
    # optimizer_args=None used to fail with KeyError: 'lr'
    task = AtomisticTask(model=LinearModel(), outputs=[make_output()])
    assert task.configure_optimizers().defaults["lr"] == 1e-3


@pytest.mark.parametrize("args, lr", [(None, 1e-3), ({"lr": 5e-4}, 5e-4)])
def test_warmup_scales_the_optimizers_lr(args, lr):
    task = AtomisticTask(
        LinearModel(), [make_output()], optimizer_args=args, warmup_steps=4
    )
    optimizer = task.configure_optimizers()
    task._warmup(optimizer)  # global_step is 0 without a trainer
    assert optimizer.param_groups[0]["lr"] == pytest.approx(lr / 4)


class SlopeModel(LinearModel):
    """Predicts y = d(w x^2 / 2)/dx, a derivative like the forces."""

    def __init__(self):
        super().__init__()
        self.required_derivatives = ["x"]

    def forward(self, inputs):
        inputs = self.initialize_derivatives(inputs)
        energy = self.linear(inputs["x"] ** 2 / 2).sum()
        inputs["y"] = torch.autograd.grad(energy, inputs["x"], create_graph=True)[0]
        return inputs


def test_evaluating_a_derivative_names_the_trainers_inference_mode():
    task = AtomisticTask(SlopeModel(), [make_output()], optimizer_args={"lr": 1e-3})
    loader = DataLoader([make_batch()], batch_size=None)

    def trainer(**kwargs):
        return pl.Trainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            **kwargs,
        )

    for evaluate in (trainer().test, trainer().validate):
        with pytest.raises(ValueError, match="inference_mode=False"):
            evaluate(task, dataloaders=loader, verbose=False)
    trainer(inference_mode=False).test(task, dataloaders=loader, verbose=False)
    trainer().fit(task, train_dataloaders=loader, val_dataloaders=loader)
