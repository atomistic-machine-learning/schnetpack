"""LossPerTime, AdaptTimes and SampleValidity: the callbacks of a generative model
that look at its validation, trained for two epochs on the CPU."""

import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from ase import Atoms
from omegaconf import OmegaConf
from pytorch_lightning.loggers import TensorBoardLogger
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import schnetpack as spk
import schnetpack.properties as properties
import schnetpack.transform as trn
from schnetpack.data import ASEAtomsData
from schnetpack.generative import (
    AdaptiveTimes,
    Diffuse,
    EpsParametrization,
    FlowMatching,
    GaussianInterpolant,
    GaussianPrior,
    Interpolant,
    InverseSigmoidSNR,
    UniformTimes,
    Variable,
    VariableOutput,
    VELinear,
    VelocityParametrization,
)
from schnetpack.lightning import (
    AdaptTimes,
    AtomisticTask,
    AtomsDataModule,
    ExponentialMovingAverage,
    LossPerTime,
    SampleValidity,
)

SIGMA_MAX = 5.0
CUTOFF = 5 * SIGMA_MAX
NOISING = {
    "_target_": "schnetpack.generative.GaussianInterpolant",
    "schedule": {
        "_target_": "schnetpack.generative.VELinear",
        "sigma_max": SIGMA_MAX,
        "t_min": 0.0,
    },
    "prior": {
        "_target_": "schnetpack.generative.GaussianPrior",
        "std": SIGMA_MAX,
        "centered": False,
    },
}
# the blocks spk train saves on the task, for the variable below
BLOCKS = {
    "generative": {
        "noising": NOISING,
        "positions": {
            "_target_": "schnetpack.generative.Variable",
            "name": "positions",
            "view": properties.R,
            "per": "atom",
            "noising": NOISING,
            "parametrization": {"_target_": "schnetpack.generative.EpsParametrization"},
            "output_key": "eps_pred",
        },
    },
    "sample": {"n_steps": [3], "batch_size": 8},
}


def make_db(path):
    db = ASEAtomsData.create(path, distance_unit="Ang", property_unit_dict={})
    rng = np.random.RandomState(0)
    atoms = [
        Atoms(numbers=rng.randint(1, 10, 3 + i % 5), positions=rng.randn(3 + i % 5, 3))
        for i in range(48)
    ]
    db.add_systems([{} for _ in atoms], atoms)


def fit(run_dir, callbacks, logger=False, max_epochs=2, adaptive=False, ckpt=None):
    """Two epochs of a small eps model on 32 molecules, validated on 16 in one
    batch, times uniform on [1e-3, 1] (adaptive: an AdaptiveTimes of 8 bins)."""
    pl.seed_everything(0, workers=True)
    db = str(run_dir.parent / "mols.db")
    if not os.path.exists(db):
        make_db(db)
    os.makedirs(run_dir, exist_ok=True)
    split = str(run_dir / "split.npz")
    np.savez(split, train_idx=np.arange(32), val_idx=np.arange(32, 48), test_idx=[])
    noising = GaussianInterpolant(
        VELinear(sigma_max=SIGMA_MAX, t_min=0.0),
        prior=GaussianPrior(std=SIGMA_MAX, centered=False),
    )
    v = Variable(
        name="positions",
        view=properties.R,
        per="atom",
        noising=noising,
        parametrization=EpsParametrization(),
        output_key="eps_pred",
    )
    dm = AtomsDataModule(
        ASEAtomsData(
            db,
            load_properties=[],
            transforms=[trn.SubtractCenterOfGeometry(), trn.AllToAllNeighborList()],
        ),
        batch_size=8,
        num_train=32,
        num_val=16,
        split_file=split,
        val_batch_size=16,
        batch_transforms=[
            Diffuse(
                [v],
                t_sampler=(
                    AdaptiveTimes(noising, n_bins=8, t_min=1e-3)
                    if adaptive
                    else UniformTimes(noising, t_min=1e-3, t_max=1.0)
                ),
            ),
            trn.CastTo32(),
        ],
    )
    model = spk.model.NeuralNetworkPotential(
        representation=spk.model.PaiNN(
            n_atom_basis=8,
            n_interactions=1,
            radial_basis=spk.nn.GaussianRBF(n_rbf=10, cutoff=CUTOFF),
            cutoff_fn=spk.nn.CosineCutoff(CUTOFF),
        ),
        input_modules=[spk.model.PairwiseDistances()],
        output_modules=[spk.model.AtomwiseVector(n_in=8, output_key=v.output_key)],
    )
    task = AtomisticTask(
        model=model,
        outputs=[VariableOutput(v)],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={"lr": 1e-3},
    )
    task.model_blocks = BLOCKS
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[*callbacks, ExponentialMovingAverage(decay=0.9)],
        accelerator="cpu",
        devices=1,
        deterministic=True,
        logger=logger,
        enable_checkpointing=adaptive,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(run_dir),
    )
    trainer.fit(task, datamodule=dm, ckpt_path=ckpt)
    return task, trainer


def test_the_bins_give_back_the_validation_loss_and_go_to_tensorboard(tmp_path):
    log_file = tmp_path / "run" / "loss_per_time.jsonl"
    callback = LossPerTime(n_bins=8, t_min=1e-3, t_max=1.0, log_file=str(log_file))
    logger = TensorBoardLogger(save_dir=str(tmp_path / "run"), name="tb", version=0)
    _, trainer = fit(tmp_path / "run", [callback], logger=logger)

    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert [r["epoch"] for r in records] == [0, 1]
    assert records[-1]["variables"] == ["positions"]
    # the bins are equal steps of ln t on VELinear
    assert records[-1]["t"] == pytest.approx(
        [1e-3 * 1e3 ** ((k + 0.5) / 8) for k in range(8)], rel=1e-6
    )
    losses = torch.tensor(records[-1]["losses"][0])
    rows = torch.tensor(records[-1]["rows"][0])
    # every validation time is inside the axis: 3 coordinates of every atom
    assert int(rows.sum()) == 3 * sum(3 + i % 5 for i in range(32, 48))
    seen = rows > 0
    total = float((losses[seen] * rows[seen]).sum() / rows.sum())
    val_loss = float(trainer.callback_metrics["val_loss"])
    assert total == pytest.approx(val_loss, rel=1e-5)
    # the best linear model of a bin is no worse than predicting 0
    baseline = torch.tensor(records[-1]["baseline"][0])[seen]
    power = torch.tensor(records[-1]["power"][0])[seen]
    assert bool((baseline >= 0).all()) and bool((baseline <= power + 1e-12).all())

    events = EventAccumulator(logger.log_dir, size_guidance={"images": 0})
    events.Reload()
    assert len(events.Images("loss_per_time")) == 2


@pytest.mark.parametrize(
    "schedule",
    [
        VELinear(t_min=0.0),
        VELinear(),
        FlowMatching(),
        InverseSigmoidSNR(variance="preserving"),
        InverseSigmoidSNR(variance="exploding"),
    ],
    ids=["velinear-0", "velinear", "flow", "sigmoid-vp", "sigmoid-ve"],
)
def test_the_stock_loss_per_time_config_builds_its_axis(schedule):
    config = os.path.join(
        os.path.dirname(spk.__file__), "configs", "callbacks", "loss_per_time.yaml"
    )
    values = OmegaConf.to_container(OmegaConf.load(config).loss_per_time)
    values.pop("_target_")
    variable = Variable(
        name="positions",
        view=properties.R,
        per="atom",
        noising=Interpolant(schedule),
        parametrization=VelocityParametrization(),
        output_key="velocity",
    )
    axis = LossPerTime(**values)._axis(Diffuse([variable]))
    assert math.isfinite(axis.u_min) and math.isfinite(axis.u_max)


def test_even_times_fill_the_bins_alike_and_leave_training_alone(tmp_path):
    log_file = tmp_path / "even" / "loss_per_time.jsonl"
    callback = LossPerTime(
        n_bins=8, t_min=1e-3, even_times=True, log_file=str(log_file), plot=False
    )
    task, trainer = fit(tmp_path / "even", [callback])
    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    rows = torch.tensor(records[-1]["rows"][0])
    assert int(rows.sum()) == 3 * sum(3 + i % 5 for i in range(32, 48))
    assert bool((rows > 0).all())  # 16 structures: two in each of the 8 bins
    # the same times and noise in both passes
    assert records[0]["rows"] == records[1]["rows"]
    # training draws as without the callback
    plain, _ = fit(tmp_path / "plain", [])
    for (name, p), q in zip(task.state_dict().items(), plain.state_dict().values()):
        assert torch.equal(p, q), name


def test_the_linear_baseline_of_a_bin():
    """label = gain (x - mean of the structure) + noise: the baseline is the noise,
    for one gain per bin (all rows at one time) and for a gain that changes with
    the row's place inside the bin."""
    from schnetpack.lightning.callbacks import _ValidationLossBins

    torch.manual_seed(0)
    noising = GaussianInterpolant(VELinear(sigma_max=SIGMA_MAX, t_min=0.0))
    v = Variable("positions", properties.R, "atom", noising, EpsParametrization(), "y")
    task = SimpleNamespace(outputs=[VariableOutput(v)])
    axis = AdaptiveTimes(noising, n_bins=2, t_min=0.01)  # bins [0.01, 0.1, 1]
    bins = _ValidationLossBins("test", Diffuse([v]), task, axis)
    n_atoms = torch.tensor([3, 5, 4, 6] * 50)
    idx_m = torch.repeat_interleave(torch.arange(200), n_atoms)
    x = torch.randn(len(idx_m), 3, dtype=torch.float64) + 7.0
    mean = torch.zeros(200, 3, dtype=torch.float64).index_add_(0, idx_m, x)
    centred = x - (mean / n_atoms[:, None])[idx_m]
    noise = 0.1 * torch.randn_like(x)
    batch = {
        properties.R: x,
        properties.idx_m: idx_m,
        properties.n_atoms: n_atoms,
        v.weight_key: torch.ones(len(idx_m), dtype=torch.float64),
    }

    class Trainer:
        class strategy:
            reduce = staticmethod(lambda x, reduce_op: x)

    # every structure at t = 0.05 or 0.5: one gain per bin; Diffuse writes the
    # shared time and the variable's own
    batch[properties.t] = torch.tensor([0.05, 0.5], dtype=torch.float64)[
        torch.arange(200) % 2
    ][idx_m]
    batch[v.time_key] = batch[properties.t]
    batch[v.label_key] = 2.0 * centred + noise
    bins.start("cpu")
    bins.add({"y": torch.zeros_like(x)}, batch)
    result = bins.result(Trainer)
    assert int(result["rows"].sum()) == 3 * len(idx_m)
    # a prediction of 0: the loss is the label's power
    assert torch.allclose(result["losses"], result["power"])
    expected = torch.full((1, 2), 0.01, dtype=torch.float64)
    assert torch.allclose(result["baseline"], expected, rtol=0.1)
    assert torch.allclose(result["spread"], (centred**2).mean().expand(1, 2), rtol=0.1)

    # times spread over the bins, the gain linear in the place inside the bin
    t = torch.exp(torch.rand(200, dtype=torch.float64) * math.log(100.0)) / 100.0
    batch[properties.t] = batch[v.time_key] = t[idx_m]
    place = axis.position(batch[properties.t])
    place = place - place.floor() - 0.5
    batch[v.label_key] = (2.0 + 3.0 * place)[:, None] * centred
    bins.start("cpu")
    bins.add({"y": torch.zeros_like(x)}, batch)
    result = bins.result(Trainer)
    assert bool((result["baseline"].abs() < 1e-9 * result["power"]).all())


def test_adapt_times_sets_the_density_from_the_validation_loss(tmp_path):
    log_file = tmp_path / "run" / "time_sampler.jsonl"
    callback = AdaptTimes(rule="sym", floor=0.2, log_file=str(log_file))
    _, trainer = fit(tmp_path / "run", [callback], adaptive=True)
    sampler = trainer.datamodule.batch_transforms[0].t_sampler
    record = [json.loads(line) for line in log_file.read_text().splitlines()][-1]
    probs = torch.tensor(record["probs"], dtype=torch.float64)
    assert torch.allclose(sampler.probs, probs)
    assert float(probs.sum()) == pytest.approx(1.0)
    assert float(probs.min()) >= 0.2 / 8 - 1e-12
    # rule "sym": w abs(B - L) over the label's power, plus the floor
    loss, baseline, power, weight = (
        torch.tensor(record[k][0], dtype=torch.float64)
        for k in ("losses", "baseline", "power", "weight")
    )
    density = weight * (baseline - loss).abs().clamp(max=power) / power
    total = density.sum() * (sampler.u_max - sampler.u_min) / 8
    share = 0.8 * total / (total + AdaptTimes.QUIET)
    assert torch.allclose(probs, share * density / density.sum() + (1 - share) / 8)
    # validation draws evenly, not from the density: two structures in every bin
    assert min(record["rows"][0]) > 0

    # the density comes back from the checkpoint
    resumed = AdaptTimes(rule="sym", floor=0.2, log_file=None)
    ckpt = trainer.checkpoint_callback.best_model_path
    assert ckpt
    _, trainer = fit(
        tmp_path / "resumed", [resumed], adaptive=True, ckpt=ckpt, max_epochs=2
    )
    assert torch.allclose(trainer.datamodule.batch_transforms[0].t_sampler.probs, probs)


@pytest.mark.parametrize("rule", ["gap", "sym"])
@pytest.mark.parametrize("fit_density", [None, "normal"])
def test_the_rules_of_adapt_times(rule, fit_density):
    callback = AdaptTimes(rule=rule, floor=0.1, fit=fit_density, log_file=None)
    noising = GaussianInterpolant(VELinear(sigma_max=SIGMA_MAX, t_min=0.0))
    v = Variable("positions", properties.R, "atom", noising, EpsParametrization(), "y")
    callback.axis = AdaptiveTimes(noising, n_bins=4, t_min=1e-3)
    callback._bins = SimpleNamespace(variables=[(v, 1.0)])
    # x_t = x0 + sigma eps with a data spread of (0.1 A)^2: w = sigma / sqrt(...)
    sigma = SIGMA_MAX * callback.axis.centres()
    spread = (0.01 + sigma**2)[None]
    weight = callback.noise_share(spread).sqrt()
    assert torch.allclose(weight, (sigma / (0.01 + sigma**2).sqrt())[None])
    power = torch.ones(1, 4, dtype=torch.float64)
    baseline = torch.tensor([[1.0, 0.8, 0.5, 0.1]], dtype=torch.float64)
    rows = torch.full((1, 4), 9.0, dtype=torch.float64)
    first = dict(
        losses=power.clone(), baseline=baseline, power=power, spread=spread, rows=rows
    )
    callback.use(None, None, first)
    if rule == "sym":  # behind the linear model: the most where the noise is large
        assert int(callback.axis.probs.argmax()) == 3
    else:  # nothing learned yet: even
        assert torch.allclose(callback.axis.probs, torch.full((4,), 0.25).double())
    loss = torch.tensor([[1.0, 0.4, 0.45, 0.1]], dtype=torch.float64)
    callback.use(None, None, dict(first, losses=loss))
    probs = callback.axis.probs
    assert float(probs.sum()) == pytest.approx(1.0)
    assert float(probs.min()) >= 0.1 / 4 - 1e-12
    # the second bin is the furthest below the baseline; the first and the last
    # are at it
    assert int(probs.argmax()) == 1
    if fit_density is None:
        assert float(probs[0]) == float(probs[3]) == float(probs.min())
    # a bin above its baseline counts for "sym" alone
    behind = torch.tensor([[1.0, 0.8, 0.5, 0.9]], dtype=torch.float64)
    callback.use(None, None, dict(first, losses=behind))
    if fit_density is None:
        assert int(callback.axis.probs.argmax()) == (3 if rule == "sym" else 0)
    # a loss that is not finite, or a bin without rows, moves nothing there
    before = callback.axis.probs
    callback.use(None, None, dict(first, losses=loss * math.nan))
    assert torch.equal(callback.axis.probs, before)
    rows = torch.tensor([[9.0, 0.0, 9.0, 9.0]], dtype=torch.float64)
    callback.use(None, None, dict(first, losses=loss, rows=rows))
    if fit_density is None:
        assert float(callback.axis.probs[1]) == float(callback.axis.probs.min())
    # a rule that has found next to nothing stays close to even
    faint = baseline.clone()
    faint[0, 1] -= 1e-5
    callback.use(None, None, dict(first, losses=faint))
    if rule == "gap":
        assert torch.allclose(
            callback.axis.probs, torch.full((4,), 0.25).double(), atol=5e-3
        )


def test_adapt_times_needs_an_adaptive_sampler(tmp_path):
    with pytest.raises(ValueError, match="AdaptiveTimes"):
        fit(tmp_path / "run", [AdaptTimes(log_file=None)])
    with pytest.raises(ValueError, match="rule"):
        AdaptTimes(rule="best")
    for dropped in ("half", "loss", "progress"):
        with pytest.raises(ValueError, match="rule"):
            AdaptTimes(rule=dropped)
    assert AdaptTimes(log_file=None).rule == "gap"


def test_sampled_validity_is_logged_and_training_is_unchanged(tmp_path):
    pytest.importorskip("rdkit")
    validity = SampleValidity(every_n_epochs=1, n_samples=6, seed=3)
    task, trainer = fit(tmp_path / "with", [validity])
    valid = float(trainer.callback_metrics["validity_3steps"])
    unique = float(trainer.callback_metrics["uniqueness_3steps"])
    assert 0.0 <= valid <= 1.0
    # uniqueness is of the valid molecules: NaN without one
    assert (valid == 0.0 and np.isnan(unique)) or 0.0 <= unique <= 1.0
    plain, _ = fit(tmp_path / "without", [])
    for (name, p), q in zip(task.state_dict().items(), plain.state_dict().values()):
        assert torch.equal(p, q), name


def test_sampled_validity_needs_the_runs_blocks(tmp_path):
    pytest.importorskip("rdkit")
    validity = SampleValidity(every_n_epochs=1, n_samples=6)
    task, trainer = fit(tmp_path / "run", [], max_epochs=1)
    task.model_blocks = {}
    with pytest.raises(ValueError, match="generative"):
        validity.evaluate(trainer, task)
