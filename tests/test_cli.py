"""The spk commands, each run as `spk <command> key=value ...` in its own process, on
runs trained for two epochs on the test QM9 db."""

import json
import logging
import os
import re
import shutil
import subprocess
import sys
from unittest import mock

import ase.io
import h5py
import hydra
import numpy as np
import pytest
import pytorch_lightning as pl
import torch
import yaml
from ase.build import bulk, molecule
from ase.db import connect
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import schnetpack
from schnetpack import load_hyperparameters, properties
from schnetpack.cli import _run_config, main
from schnetpack.cli import train as spk_train  # its test_checkpoint is no test
from schnetpack.data import ASEAtomsData, AtomsLoader
from schnetpack.transform import CastTo32, MatScipyNeighborList, SubtractCenterOfMass

CONFIG_DIR = os.path.join(os.path.dirname(schnetpack.__file__), "configs")
TESTDATA = os.path.join(os.path.dirname(__file__), "testdata")
TEST_QM9 = os.path.join(TESTDATA, "test_qm9.db")

# a small GPFF: the positions variable of the run, trained for 2 epochs
GENERATIVE = """\
# @package _global_
defaults:
  - override /model: nnp
  - override /data: custom

seed: 3

generative:
  noising:
    _target_: schnetpack.generative.GaussianInterpolant
    schedule:
      _target_: schnetpack.generative.VELinear
      sigma_max: 30.0
      t_min: 0.0
    prior:
      _target_: schnetpack.generative.GaussianPrior
      std: 30.0
      centered: false
  positions:
    _target_: schnetpack.generative.Variable
    name: positions
    view: _positions
    per: atom
    noising: ${generative.noising}
    parametrization:
      _target_: schnetpack.generative.PseudoForceParametrization
    output_key: pseudo_force_pred

sample:
  grid:
    t_min: 3.3333333333333335e-4
    rho: 5.0

data:
  dataset:
    datapath: ${run.data_dir}/qm9.db
    load_properties: []
    transforms:
      - _target_: schnetpack.transform.SubtractCenterOfGeometry
      - _target_: schnetpack.transform.AllToAllNeighborList
  batch_transforms:
    - _target_: schnetpack.generative.Diffuse
      _convert_: all
      variables:
        - ${generative.positions}
    - _target_: schnetpack.transform.CastTo32
  batch_size: 5
  num_train: 10
  num_val: 5
  num_test: 5
  num_workers: 0

globals:
  lr: 1e-3
  cutoff: 150.0

model:
  representation:
    n_atom_basis: 16
    n_interactions: 1
    radial_basis:
      n_rbf: 8
  output_modules:
    - _target_: schnetpack.model.AtomwiseVector
      n_in: 16
      n_layers: 2
      output_key: pseudo_force_pred

task:
  outputs:
    - _target_: schnetpack.generative.VariableOutput
      variable: ${generative.positions}
"""


def spk(*args, cwd, pythonpath=None):
    """`spk <args>` in its own process; ``pythonpath`` is a folder it can import from."""
    env = dict(os.environ)
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    result = subprocess.run(
        [sys.executable, "-c", "from schnetpack.cli import main; main()", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result


def spk_error(monkeypatch, capsys, *args):
    """The error of `spk <args>`, run in this process: for a command that fails
    before it starts work."""
    monkeypatch.delenv("HYDRA_FULL_ERROR", raising=False)  # else Hydra raises
    root = logging.getLogger()  # Hydra sets up logging for the command
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(sys, "argv", ["spk", *args])
    __main__ = sys.modules["__main__"]
    monkeypatch.setattr(__main__, "__spec__", __main__.__spec__)  # main sets it
    try:
        main()
    except SystemExit as exit:
        assert exit.code == 1
        return capsys.readouterr().err
    except Exception as error:  # Hydra re-raises under a tracer (coverage, debugger)
        return str(error)
    pytest.fail(f"spk {' '.join(args)} did not fail")


def train(root, *overrides):
    """A spk train run on the test QM9 db, in ``root/runs/run``."""
    os.makedirs(root / "data", exist_ok=True)
    shutil.copy(TEST_QM9, root / "data" / "qm9.db")
    spk(
        "train",
        f"run.data_dir={root / 'data'}",
        f"run.path={root / 'runs'}",
        "run.id=run",
        "trainer.accelerator=cpu",
        "print_config=False",
        *overrides,
        cwd=root,
    )
    return root / "runs" / "run"


QM9 = (
    "experiment=qm9_atomwise",
    "data.num_train=10",
    "data.num_val=5",
    "data.num_test=5",
    "data.batch_size=5",
    "data.num_workers=0",
)


@pytest.fixture(scope="module")
def qm9_run(tmp_path_factory):
    """One epoch, then resumed for a second."""
    root = tmp_path_factory.mktemp("qm9")
    train(root, *QM9, "trainer.max_epochs=1")
    return train(root, *QM9, "trainer.max_epochs=2")


@pytest.fixture(scope="module")
def generative_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("generative")
    os.makedirs(root / "configs" / "experiment")
    (root / "configs" / "experiment" / "gen.yaml").write_text(GENERATIVE)
    return train(root, "experiment=gen", "trainer.max_epochs=2")


def test_spk_lists_its_commands(monkeypatch, capsys):
    for argv, code in ((["spk"], 0), (["spk", "fit"], 2)):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exit:
            main()
        assert exit.value.code == code
    listing = capsys.readouterr().out
    assert "train, test, predict, sample, md, evaluate, convert, deploy" in listing


@pytest.mark.parametrize("trainer", ["default_trainer", "debug_trainer"])
def test_trainer_config_builds_a_trainer(trainer):
    with initialize_config_dir(CONFIG_DIR, version_base="1.2"):
        config = compose("train", overrides=[f"trainer={trainer}"])

    assert isinstance(hydra.utils.instantiate(config.trainer, logger=False), pl.Trainer)


def test_spk_train_without_a_model_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    error = spk_error(monkeypatch, capsys, "train", "trainer.accelerator=cpu")
    assert "experiment=" in error


def test_the_train_help_examples_compose():
    with initialize_config_dir(CONFIG_DIR, version_base="1.2"):
        help_text = compose("train", return_hydra_config=True).hydra.help.template
        examples = [
            line.split()[3:]
            for line in help_text.splitlines()
            if line.strip().startswith("> spk train ") and "--config-dir" not in line
        ]
        for overrides in examples:
            compose("train", overrides=overrides)

    assert len(examples) == 2
    assert "db=mysql" not in help_text


def test_spk_train_keeps_the_random_seed_on_resume(qm9_run):
    run = qm9_run
    seed = yaml.safe_load((run / "config.yaml").read_text())["seed"]
    assert isinstance(seed, int)

    logs = "".join(p.read_text() for p in run.glob("*.log"))
    logged = re.findall(r"Seed (?:randomly )?with <(\d+)>", logs)
    assert [int(s) for s in logged] == [seed, seed]

    # config.yaml holds the last start, config.old.1.yaml the first
    config = yaml.safe_load((run / "config.yaml").read_text())
    first = yaml.safe_load((run / "config.old.1.yaml").read_text())
    assert config["trainer"]["max_epochs"] == 2 and first["trainer"]["max_epochs"] == 1
    assert first["seed"] == seed

    # the resumed run loaded last.ckpt weights-only; the best model is a folder
    assert sorted(os.listdir(run / "best_model")) == [
        "hyperparameters.json",
        "model.safetensors",
    ]
    assert not (run / "best_model.task").exists()
    model = schnetpack.load_model(str(run / "best_model"))
    assert model.postprocessors[1].mean.shape == (1,)
    for checkpoint in (run / "checkpoints").glob("*.ckpt"):
        assert "hyper_parameters" not in torch.load(checkpoint, weights_only=True)


LAUNCH = (
    *("RANK", "LOCAL_RANK", "SLURM_PROCID", "SPK_RUN_ID", "TORCHELASTIC_RUN_ID"),
    *("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_STEP_NUM_TASKS"),
)


def started_config(monkeypatch, capsys, root, *overrides, **env):
    """The config `spk train` starts training with in ``root``, run in this process
    with the launch variables ``env``; it stops before the data."""
    for name in LAUNCH:  # set first, so the undo also drops what spk train sets
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    configs = []

    def stop(config):
        configs.append(config.copy())
        raise RuntimeError("stopped before the data")

    monkeypatch.setattr(spk_train, "_datamodule", stop)
    os.makedirs(root, exist_ok=True)
    monkeypatch.chdir(root)
    spk_error(
        monkeypatch,
        capsys,
        "train",
        "experiment=qm9_atomwise",
        f"run.path={root / 'runs'}",
        f"run.data_dir={root / 'data'}",
        "print_config=False",
        *overrides,
    )
    return configs[0]


def test_the_tasks_of_an_srun_step_agree_on_run_id_and_seed(
    tmp_path, monkeypatch, capsys
):
    def task(root, rank, step="0"):
        slurm = dict(SLURM_JOB_ID="123", SLURM_STEP_NUM_TASKS="2")
        return started_config(
            monkeypatch,
            capsys,
            root,
            SLURM_STEP_ID=step,
            SLURM_PROCID=str(rank),
            **slurm,
        )

    first, second = task(tmp_path / "a", 0), task(tmp_path / "b", 1)
    assert (first.run.id, first.seed) == (second.run.id, second.seed)
    assert task(tmp_path / "c", 0, step="1").run.id != first.run.id


@pytest.mark.parametrize("env", [{}, {"SLURM_JOB_ID": "123"}])
def test_a_single_process_draws_its_own_run_id_and_seed(
    tmp_path, monkeypatch, capsys, env
):
    first = started_config(monkeypatch, capsys, tmp_path / "a", **env)
    second = started_config(monkeypatch, capsys, tmp_path / "b", **env)
    assert first.run.id != second.run.id
    assert first.seed != second.seed


def test_a_relaunched_rank_follows_the_run_rank_0_started(
    tmp_path, monkeypatch, capsys
):
    """Lightning starts rank 1 in rank 0's run folder after rank 0 wrote config.yaml."""
    run = tmp_path / "runs" / "rank0"
    os.makedirs(run)
    (run / "config.yaml").write_text("seed: 7\n")
    config = started_config(
        monkeypatch, capsys, tmp_path, LOCAL_RANK="1", SPK_RUN_ID="rank0"
    )
    assert (config.run.id, config.seed) == ("rank0", 7)
    assert (run / "config.yaml").read_text() == "seed: 7\n"
    assert not list(run.glob("config.old.*.yaml"))


def test_spk_train_reads_relative_paths_from_the_start_folder(tmp_path):
    os.makedirs(tmp_path / "data")
    shutil.copy(TEST_QM9, tmp_path / "data" / "qm9.db")
    relative = ("run.path=runs", "run.data_dir=data", "+data.dataset.download=false")
    common = (*QM9, "trainer.max_epochs=1", "trainer.accelerator=cpu")
    spk("train", *common, *relative, "run.id=run", "print_config=False", cwd=tmp_path)

    run = tmp_path / "runs" / "run"
    assert (run / "split.npz").exists()
    assert not (run / "runs").exists() and not (run / "data").exists()
    config = yaml.safe_load((run / "config.yaml").read_text())
    assert config["run"]["data_dir"] == str(tmp_path / "data")

    # from another folder, without data_dir=: the run's data and split
    os.makedirs(tmp_path / "elsewhere")
    result = spk("test", f"run_dir={run}", "device=cpu", cwd=tmp_path / "elsewhere")
    assert "Writing new split" not in result.stdout + result.stderr
    assert os.listdir(tmp_path / "elsewhere") == []

    # a split file in the data folder, as the benchmark configs give it
    shutil.copy(run / "split.npz", tmp_path / "data" / "split.npz")
    split = "data.split_file=${run.data_dir}/split.npz"
    spk("train", *common, *relative, "run.id=bench", split, cwd=tmp_path)
    bench = tmp_path / "runs" / "bench"
    assert not (bench / "data").exists()
    assert json.loads((bench / "test_metrics.json").read_text())["n_test"] == 5


def test_test_checkpoint_writes_only_on_global_rank_zero(
    qm9_run, tmp_path, monkeypatch
):
    shutil.copy(TEST_QM9, tmp_path / "qm9.db")
    run = _run_config(qm9_run, tmp_path)
    (best,) = [c for c in (qm9_run / "checkpoints").glob("*.ckpt") if c.stem != "last"]
    trainer = pl.Trainer(logger=False, accelerator="cpu", enable_progress_bar=False)
    path = tmp_path / "m.json"
    synced = {}
    log = pl.LightningModule.log

    def record(self, name, value, **kwargs):
        synced[name] = kwargs.get("sync_dist", False)
        return log(self, name, value, **kwargs)

    monkeypatch.setattr(pl.LightningModule, "log", record)
    with mock.patch.object(
        pl.Trainer, "is_global_zero", new_callable=mock.PropertyMock
    ) as is_global_zero:
        is_global_zero.return_value = False
        spk_train.test_checkpoint(
            trainer,
            spk_train._datamodule(run),
            spk_train._task(run),
            str(best),
            str(path),
        )
    assert not path.exists()

    spk_train.test_checkpoint(
        trainer, spk_train._datamodule(run), spk_train._task(run), str(best), str(path)
    )
    assert json.loads(path.read_text())["n_test"] == 5
    # every rank's test loss enters the one written
    assert synced["test_loss"] is True


def test_spk_test_refuses_a_run_without_its_split_file(
    qm9_run, tmp_path, monkeypatch, capsys
):
    copy = tmp_path / "run"
    shutil.copytree(qm9_run, copy)
    (copy / "split.npz").unlink()
    before = (copy / "test_metrics.json").read_bytes()

    monkeypatch.chdir(tmp_path)
    error = spk_error(monkeypatch, capsys, "test", f"run_dir={copy}", "device=cpu")
    assert "split file is missing" in error
    assert not (copy / "split.npz").exists()
    assert (copy / "test_metrics.json").read_bytes() == before


@pytest.mark.slow
def test_spk_train_starts_every_ddp_rank(tmp_path):
    """Lightning starts rank 1 itself (about a minute on two CPU ranks)."""
    run = train(tmp_path, *QM9, "trainer=ddp_debug", "trainer.max_epochs=1", "seed=0")

    assert (run / "train_ddp_process_1.log").exists()
    assert (run / "best_model" / "model.safetensors").exists()
    assert json.loads((run / "test_metrics.json").read_text())["n_test"] == 5
    logs = "".join(p.read_text() for p in run.glob("*.log"))
    assert logs.count("Best model stored") == 1
    assert logs.count("Test metrics stored") == 1


def test_spk_test_writes_the_test_metrics_spk_train_wrote(qm9_run, tmp_path):
    trained = json.loads((qm9_run / "test_metrics.json").read_text())
    # the data moved since training
    shutil.move(qm9_run.parent.parent / "data", tmp_path / "moved")

    result = spk(
        "test",
        f"run_dir={qm9_run}",
        f"data_dir={tmp_path / 'moved'}",
        cwd=tmp_path,
    )
    tested = json.loads((qm9_run / "test_metrics.json").read_text())

    # on the run's trainer.accelerator (cpu), also where a GPU is available
    assert "used: False" in result.stdout + result.stderr

    assert os.listdir(tmp_path) == ["moved"]  # no Hydra output folder
    assert trained["checkpoint"].startswith("checkpoints/epoch=")
    assert trained["n_test"] == 5
    units = {k: m["unit"] for k, m in trained["metrics"].items()}
    assert units == {
        "test_loss": None,
        "test_energy_U0_mae": "eV",
        "test_energy_U0_rmse": "eV",
    }
    for key in ("checkpoint", "epoch", "n_test"):
        assert tested[key] == trained[key]
    for name, metric in trained["metrics"].items():
        assert tested["metrics"][name]["unit"] == metric["unit"]
        assert tested["metrics"][name]["value"] == pytest.approx(
            metric["value"], rel=1e-6
        )


def test_a_run_without_a_best_checkpoint_is_tested_on_its_last(tmp_path):
    # shorter than every_n_epochs: Lightning writes no top-k checkpoint
    short = ("trainer.max_epochs=2", "+callbacks.model_checkpoint.every_n_epochs=50")
    run = train(tmp_path, *QM9, *short)
    assert os.listdir(run / "checkpoints") == ["last.ckpt"]
    assert (run / "best_model" / "model.safetensors").exists()
    trained = json.loads((run / "test_metrics.json").read_text())
    assert trained["checkpoint"] == os.path.join("checkpoints", "last.ckpt")

    spk("test", f"run_dir={run}", "device=cpu", cwd=tmp_path)
    tested = json.loads((run / "test_metrics.json").read_text())
    assert tested["checkpoint"] == trained["checkpoint"]

    shutil.rmtree(run)
    with pytest.raises(AssertionError, match="every_n_epochs"):
        train(tmp_path, *QM9, *short, "callbacks.model_checkpoint.save_last=False")


def test_spk_predict_runs_the_runs_best_model_on_every_structure(qm9_run, tmp_path):
    spk(
        "predict",
        f"model_dir={qm9_run}",
        f"db={TEST_QM9}",
        "out=predictions",
        "trainer.accelerator=cpu",
        cwd=tmp_path,
    )

    assert os.listdir(tmp_path) == ["predictions"]
    predicted = torch.load(tmp_path / "predictions" / "predictions.pt")
    model = schnetpack.load_model(str(qm9_run / "best_model"))
    dataset = ASEAtomsData(
        TEST_QM9,
        transforms=[
            SubtractCenterOfMass(),
            MatScipyNeighborList(cutoff=float(model.representation.cutoff)),
            CastTo32(),
        ],
    )
    batch = next(iter(AtomsLoader(dataset, batch_size=len(dataset))))
    expected = model(batch)["energy_U0"].detach()
    torch.testing.assert_close(predicted["energy_U0"], expected)


def test_spk_predict_computes_the_forces_of_a_force_model(tmp_path):
    model_dir = os.path.join(TESTDATA, "model_format_1")
    spk(
        "predict",
        f"model_dir={model_dir}",
        f"db={TEST_QM9}",
        "out=predictions",
        "trainer.accelerator=cpu",
        cwd=tmp_path,
    )

    predicted = torch.load(tmp_path / "predictions" / "predictions.pt")
    model = schnetpack.load_model(model_dir)
    dataset = ASEAtomsData(
        TEST_QM9,
        transforms=[
            SubtractCenterOfMass(),
            MatScipyNeighborList(cutoff=float(model.representation.cutoff)),
            CastTo32(),
        ],
    )
    batch = next(iter(AtomsLoader(dataset, batch_size=len(dataset))))
    torch.testing.assert_close(predicted["forces"], model(batch)["forces"].detach())


def test_spk_sample_samples_the_runs_variables_on_its_test_compositions(
    generative_run, tmp_path
):
    run = generative_run
    spk(
        "sample",
        f"model_dir={run}",
        "sample.n_samples=7",
        "sample.batch_size=4",
        "sample.n_steps=[3,5]",
        cwd=tmp_path,
    )

    assert os.listdir(tmp_path) == []
    test_idx = np.load(run / "split.npz")["test_idx"].tolist()
    with connect(TEST_QM9) as db:
        test_formulas = {db.get(id=i + 1).formula for i in test_idx}
    for n_steps in (3, 5):
        with connect(run / "samples" / f"steps{n_steps}_seed3.db") as db:
            rows = list(db.select())
            meta = db.metadata
        assert len(rows) == 7
        assert {row.formula for row in rows} <= test_formulas
        assert all(np.isfinite(row.positions).all() for row in rows)
        assert meta["n_steps"] == n_steps and meta["seed"] == 3
        assert meta["sample"]["grid"]["rho"] == 5.0  # the model's sample: block
        assert meta["variables"]["positions"]["output_key"] == "pseudo_force_pred"

    # the model folder carries the run's resolved generative: and sample: blocks
    blocks = load_hyperparameters(str(run / "best_model"))
    assert blocks["sample"] == {"grid": {"t_min": 3.3333333333333335e-4, "rho": 5.0}}
    noising = blocks["generative"]["positions"]["noising"]
    assert noising == blocks["generative"]["noising"]
    assert noising["schedule"]["sigma_max"] == 30.0


def test_spk_sample_takes_a_model_folder_and_the_compositions_of_a_db(
    generative_run, tmp_path, monkeypatch, capsys
):
    model = generative_run / "best_model"
    monkeypatch.chdir(tmp_path)
    assert "db=<ASE db>" in spk_error(
        monkeypatch, capsys, "sample", f"model_dir={model}"
    )

    spk(
        "sample",
        f"model_dir={model}",
        f"db={TEST_QM9}",
        "out=samples",
        "sample.seed=4",
        "sample.n_samples=3",
        "sample.batch_size=3",
        "sample.n_steps=[2]",
        "sample.grid.rho=6.0",
        cwd=tmp_path,
    )

    with connect(TEST_QM9) as db:
        formulas = {row.formula for row in db.select()}
    with connect(tmp_path / "samples" / "steps2_seed4.db") as db:
        rows = list(db.select())
        grid = db.metadata["sample"]["grid"]
    assert len(rows) == 3 and {row.formula for row in rows} <= formulas
    # the command line over the model's sample: block over the command's defaults
    assert grid["rho"] == 6.0
    assert grid["t_min"] == 3.3333333333333335e-4
    assert grid["_target_"] == "schnetpack.dynamics.KarrasGrid"


# the positions variable of the untrained models below
POSITIONS = {
    "_target_": "schnetpack.generative.Variable",
    "name": "positions",
    "view": "_positions",
    "per": "atom",
    "noising": {
        "_target_": "schnetpack.generative.GaussianInterpolant",
        "schedule": {
            "_target_": "schnetpack.generative.VELinear",
            "sigma_max": 30.0,
            "t_min": 0.0,
        },
        "prior": {
            "_target_": "schnetpack.generative.GaussianPrior",
            "std": 30.0,
            "centered": False,
        },
    },
    "parametrization": {"_target_": "schnetpack.generative.EpsParametrization"},
    "output_key": "eps_pred",
}


def painn(output_module, electronic_embeddings=None):
    return schnetpack.model.NeuralNetworkPotential(
        representation=schnetpack.model.PaiNN(
            n_atom_basis=16,
            n_interactions=1,
            radial_basis=schnetpack.nn.GaussianRBF(n_rbf=8, cutoff=150.0),
            cutoff_fn=schnetpack.nn.CosineCutoff(150.0),
            electronic_embeddings=electronic_embeddings,
        ),
        input_modules=[schnetpack.model.PairwiseDistances()],
        output_modules=[output_module],
    )


@pytest.fixture
def conditional_model(tmp_path):
    """An untrained model of the positions, conditioned on a gap."""
    torch.manual_seed(0)
    model = painn(
        schnetpack.model.AtomwiseVector(n_in=16, output_key="eps_pred"),
        [schnetpack.nn.ConditionEmbedding("gap", 16, mean=6.0, std=2.0)],
    )
    path = tmp_path / "conditional"
    schnetpack.save_model(
        model, str(path), blocks={"generative": {"positions": POSITIONS}}
    )
    return path


def sampled_positions(tmp_path, model, out, *overrides):
    spk(
        "sample",
        f"model_dir={model}",
        f"db={TEST_QM9}",
        f"out={out}",
        "sample.seed=1",
        "sample.n_samples=3",
        "sample.batch_size=3",
        "sample.n_steps=[3]",
        *overrides,
        cwd=tmp_path,
    )
    with connect(tmp_path / out / "steps3_seed1.db") as db:
        rows = list(db.select())
        return np.concatenate([row.positions for row in rows]), db.metadata


def test_spk_sample_conditions_a_model_and_applies_cfg(conditional_model, tmp_path):
    model = conditional_model
    # a condition that is not given: the model's unconditional branch
    unconditional, _ = sampled_positions(tmp_path, model, "unconditional")
    conditional, _ = sampled_positions(
        tmp_path, model, "conditional", "sample.condition={gap: 9.0}"
    )
    # scale -1 mixes the two heads into the unconditional one
    mixed, meta = sampled_positions(
        tmp_path, model, "mixed", "sample.condition={gap: 9.0}", "sample.cfg_scale=-1.0"
    )

    assert np.isfinite(conditional).all()
    assert not np.allclose(conditional, unconditional, atol=1e-2)
    np.testing.assert_allclose(mixed, unconditional, atol=1e-2)
    assert meta["sample"]["cfg_scale"] == -1.0
    assert meta["sample"]["condition"] == {"gap": 9.0}


def test_spk_sample_takes_cfg_only_for_a_conditional_model(
    generative_run, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    error = spk_error(
        monkeypatch,
        capsys,
        "sample",
        f"model_dir={generative_run}",
        "sample.cfg_scale=2.0",
    )
    assert "needs a conditional model" in error


def test_spk_sample_adds_the_guidance_of_an_update(conditional_model, tmp_path):
    torch.manual_seed(1)
    predictor = painn(
        schnetpack.model.Atomwise(n_in=16, output_key="gap", aggregation_mode="avg")
    )
    schnetpack.save_model(predictor, str(tmp_path / "predictor"))

    def update(weight):
        term = (
            "{_target_: schnetpack.dynamics.ClassifierGuidance, "
            f"model: {{_target_: schnetpack.load_model, path: '{tmp_path}/predictor'}}, "
            f"output_key: gap, target_key: gap_target, weight: {weight}}}"
        )
        return (
            "sample.updates.positions={_target_: schnetpack.dynamics.SDEUpdate, "
            f"_partial_: true, guidance: [{term}]}}"
        )

    target = "sample.condition={gap_target: 9.0}"
    free, _ = sampled_positions(
        tmp_path, conditional_model, "free", update(0.0), target
    )
    guided, meta = sampled_positions(
        tmp_path, conditional_model, "guided", update(50.0), target
    )

    assert np.isfinite(guided).all()
    assert not np.allclose(guided, free, atol=1e-2)
    guidance = meta["sample"]["updates"]["positions"]["guidance"]
    assert guidance[0]["target_key"] == "gap_target"


MD = ("device=cpu", "precision=64", "seed=5", "dynamics.progress=false")
LJ = (
    "calculator=lj",
    "calculator.neighbor_list.cutoff=6.0",
    "system.molecule_file=ar.xyz",
)


@pytest.fixture
def argon(tmp_path):
    """A folder with ar.xyz: 32 argon atoms in a periodic box, off their lattice."""
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat(2)
    atoms.rattle(0.05, seed=0)
    ase.io.write(tmp_path / "ar.xyz", atoms)
    return tmp_path


def md_run(cwd, out, *overrides):
    """The final checkpoint of a spk md run in ``cwd/out``."""
    spk("md", f"out={out}", *MD, *overrides, cwd=cwd)
    return torch.load(cwd / out / "checkpoint.chk", weights_only=True)


def test_spk_md_runs_a_model_folder_at_the_models_cutoff(tmp_path):
    state = md_run(
        tmp_path,
        "nvt",
        f"model_dir={os.path.join(TESTDATA, 'md_ethanol.model')}",
        f"system.molecule_file={os.path.join(TESTDATA, 'md_ethanol.xyz')}",
        "calculator.compile=false",
        "+dynamics/thermostat=langevin",
        "dynamics.n_steps=5",
        "callbacks.tensorboard.every_n_steps=1",
    )

    assert state["_md_step"].tolist() == [5]
    with h5py.File(tmp_path / "nvt" / "simulation.hdf5") as f:
        assert f["molecules"].shape[:2] == (5, 1)
    assert os.listdir(tmp_path / "nvt" / "logs")
    assert OmegaConf.load(tmp_path / "nvt" / ".hydra" / "config.yaml").seed == 5


RPMD = ("dynamics/integrator=rpmd", "system.n_replicas=2")


@pytest.mark.parametrize(
    "overrides",
    [
        (*RPMD, "+dynamics/thermostat=pile_local"),
        ("+dynamics/barostat=nhc_iso",),
        (*RPMD, "+dynamics/thermostat=pile_local", "+dynamics/barostat=pile_rpmd"),
    ],
    ids=["rpmd", "npt", "rpmd_npt"],
)
def test_spk_md_runs_ring_polymers_and_constant_pressure(argon, overrides):
    n_beads = 2 if RPMD[0] in overrides else 1
    npt = any("barostat" in override for override in overrides)

    state = md_run(argon, "run", *LJ, "dynamics.n_steps=4", *overrides)

    with h5py.File(argon / "run" / "simulation.hdf5") as f:
        assert f["molecules"].shape[:2] == (4, n_beads)
    cell = torch.tensor(ase.io.read(argon / "ar.xyz").cell[:])
    assert bool((state[properties.cell] != cell).any()) == npt


def test_rpmd_config_sets_the_springs_at_the_thermostat_temperature():
    def integrator(*overrides):
        """The rpmd integrator of spk md's config, on a model without forces."""
        with initialize_config_dir(os.path.join(CONFIG_DIR, "md"), version_base="1.2"):
            config = compose("md", overrides=[*RPMD, *overrides])
        build = hydra.utils.instantiate(
            config.dynamics.integrator, _partial_=True, _convert_="all"
        )
        return build(lambda inputs: {})

    pile = (
        "+dynamics/thermostat=pile_local",
        "dynamics.thermostat.temperature_bath=500",
    )
    assert integrator(*pile).bead_temperature == 500
    given = integrator("dynamics.integrator.bead_temperature=400")
    assert given.bead_temperature == 400
    with pytest.raises(ValueError, match="bead_temperature"):
        integrator()


def test_spk_md_restarts_where_the_run_stopped(argon):
    thermostat = "+dynamics/thermostat=langevin"
    once = md_run(argon, "once", *LJ, thermostat, "dynamics.n_steps=6")
    md_run(argon, "first", *LJ, thermostat, "dynamics.n_steps=3")

    twice = md_run(
        argon,
        "second",
        "load_config=first/.hydra/config.yaml",
        "restart=first/checkpoint.chk",
        "dynamics.n_steps=3",
    )

    for key in (properties.R, properties.momenta):
        torch.testing.assert_close(twice[key], once[key], rtol=0, atol=0)


SIGTERM_AT = """\
import os
import signal

from schnetpack.dynamics import Hook


class SigtermAt(Hook):
    def __init__(self, step):
        self.step = step

    def after_step(self, batch, step, n_steps):
        if step == self.step:
            os.kill(os.getpid(), signal.SIGTERM)
        return batch
"""


def test_spk_md_ends_on_sigterm_with_trajectory_and_checkpoint_in_step(argon):
    """SIGTERM, as SLURM sends at the time limit, ends the run after its step:
    the trajectory and the checkpoint hold 3 steps, and a restart appends."""
    (argon / "sigterm_at.py").write_text(SIGTERM_AT)
    hook = "dynamics.simulation_hooks=[{_target_:sigterm_at.SigtermAt,step:3}]"
    result = subprocess.run(
        [sys.executable, "-c", "from schnetpack.cli import main; main()", "md"]
        + ["out=run", *MD, *LJ, "dynamics.n_steps=1000", hook],
        cwd=argon,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 128 + 15, result.stderr[-3000:]
    state = torch.load(argon / "run" / "checkpoint.chk", weights_only=True)
    assert state["_md_step"].tolist() == [3]
    with h5py.File(argon / "run" / "simulation.hdf5") as f:
        assert f["molecules"].attrs["entries"] == 3

    md_run(argon, "run", *LJ, "restart=run/checkpoint.chk", "dynamics.n_steps=2")
    with h5py.File(argon / "run" / "simulation.hdf5") as f:
        assert f["molecules"].attrs["entries"] == 5


def test_spk_md_refuses_a_group_written_without_its_path(argon, monkeypatch, capsys):
    monkeypatch.chdir(argon)
    error = spk_error(
        monkeypatch, capsys, "md", "out=run", *MD, *LJ, "+dynamic/thermostat=langevin"
    )
    assert "+dynamics/thermostat=langevin" in error


def test_spk_samples_grid_starts_at_the_t_max_of_the_variables():
    """A grid that sets no t_start starts where the schedule ends, as the
    Sampler's own default grid: an exploding InverseSigmoidSNR is infinite at 1."""
    from schnetpack.cli.sample import build_sampler, sample_settings

    target = "schnetpack.generative."
    schedule = {"_target_": target + "InverseSigmoidSNR", "variance": "exploding"}
    positions = {
        "_target_": target + "Variable",
        "name": "positions",
        "view": properties.R,
        "per": "atom",
        "noising": {"_target_": target + "GaussianInterpolant", "schedule": schedule},
        "parametrization": {"_target_": target + "EpsParametrization"},
        "output_key": "eps",
    }

    dataset = ASEAtomsData(TEST_QM9)

    def first_time(saved):
        sampler = build_sampler(
            torch.nn.Identity(),
            {"positions": positions},
            sample_settings(saved),
            dataset,
            "cpu",
        )
        return float(sampler.grids["positions"](4)[0])

    assert first_time({}) == pytest.approx(0.999)
    assert first_time({"grid": {"t_start": 0.5}}) == pytest.approx(0.5)
    uniform = {"_target_": "schnetpack.dynamics.UniformGrid"}
    assert first_time({"grids": {"positions": uniform}}) == pytest.approx(0.999)
    # a grid without t_start keeps its own times
    listed = {"_target_": "schnetpack.dynamics.ListGrid", "times": [0.9, 0.5, 0.0]}
    assert first_time({"grids": {"positions": listed}}) == pytest.approx(0.9)


def test_spk_evaluate_writes_one_entry_per_db_to_eval_json(tmp_path):
    pytest.importorskip("rdkit")
    for name in ("steps5_seed3", "steps7_seed3"):
        with connect(tmp_path / f"{name}.db") as db:
            for atoms in [molecule("CH3CH2OH"), molecule("CH3CH2OH"), molecule("H2O")]:
                db.write(atoms)
            db.write(molecule("CH3"))

    spk("evaluate", f"dbs={tmp_path}/*.db", cwd=tmp_path)
    spk("evaluate", f"dbs=[{tmp_path / 'steps5_seed3.db'}]", cwd=tmp_path)

    results = json.loads((tmp_path / "eval.json").read_text())
    assert sorted(results) == ["steps5_seed3", "steps7_seed3"]
    result = results["steps5_seed3"]
    assert (result["n"], result["n_valid"], result["n_unique"]) == (4, 3, 2)
    assert result["validity"] == 0.75
    assert result["uniqueness"] == pytest.approx(2 / 3)


def test_spk_evaluate_relaxes_crystals_with_the_calculator_it_is_given(
    tmp_path, monkeypatch, capsys
):
    pytest.importorskip("pymatgen")
    pytest.importorskip("smact")
    from ase.build import bulk
    from ase.calculators.emt import EMT

    def alloy():  # Cu and Au in alternating layers of fcc
        atoms = bulk("Cu", cubic=True, a=3.9) * (1, 1, 2)
        atoms.symbols = ["Cu", "Au"] * 4
        return atoms

    copper = bulk("Cu", cubic=True, a=3.7)
    close = copper.copy()
    close.positions[1] = close.positions[0] + 0.2
    with connect(tmp_path / "samples.db") as db:
        for seed in (1, 2):  # one crystal twice
            atoms = copper.copy()
            atoms.rattle(0.05, seed=seed)
            db.write(atoms)
        db.write(alloy())
        db.write(close)  # structurally invalid
        db.write(bulk("Al", cubic=True, a=4.2))
    with connect(tmp_path / "known.db") as db:
        db.write(bulk("Cu", a=3.6))  # row 0, train
        db.write(alloy())  # row 1, test
        db.write(bulk("Al", a=4.05))  # row 2, val
    np.savez(tmp_path / "split.npz", train_idx=[0], val_idx=[2], test_idx=[1])
    with connect(tmp_path / "hull.db") as db:
        for atoms in (bulk("Cu", a=3.6), bulk("Au", a=4.08), bulk("Al", a=4.05)):
            atoms.calc = EMT()
            energy = atoms.get_potential_energy()
            atoms.calc = None
            db.write(atoms, data={"energy": np.array([energy])})

    spk("evaluate", "dbs=samples.db", cwd=tmp_path)
    result = json.loads((tmp_path / "eval.json").read_text())["samples"]
    assert result["scored"] == "generated"
    assert (result["structure_validity"], result["composition_validity"]) == (0.8, 1.0)
    assert result["uniqueness"] == 0.6  # copper once, the alloy, aluminium
    assert "novelty" not in result and "stability" not in result

    # ase's EMT as the model of a ForceCalculator; two crystals per batch
    emt = "tests.dynamics.relax.test_relaxer_vs_ase.EMTModel"
    spk(
        "evaluate",
        "dbs=samples.db",
        "known=known.db",
        "split=split.npz",
        "calculator={_target_: schnetpack.dynamics.ForceCalculator, "
        f"model: {{_target_: {emt}, stress: true}}, stress_key: stress}}",
        "batch_size=2",
        "hull=hull.db",
        cwd=tmp_path,
        pythonpath=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    result = json.loads((tmp_path / "eval.json").read_text())["samples"]
    assert result["scored"] == "relaxed"
    assert (result["n_relaxed"], result["n_converged"]) == (4, 4)
    assert result["energy_gap"] > 0  # eV per atom released
    assert result["force_generated"] > 0
    assert 0 <= result["near_minimum"] <= 0.8  # the invalid crystal is not
    assert result["uniqueness"] == 0.6  # copper once, the alloy, aluminium
    assert result["novelty"] == 0.2  # the alloy: its known copy is a test crystal
    assert result["novel_unique"] == 0.2
    assert result["stability"] == 0.8
    assert result["sun"] == 0.2
    with connect(tmp_path / "relaxed" / "samples.db") as db:
        rows = list(db.select())
    assert [row.generated_id for row in rows] == [1, 2, 3, 5]
    assert all(row.converged for row in rows)
    assert all(row.data["energy"] < row.data["energy_generated"] for row in rows)
    assert [row.data["forces_generated"].shape for row in rows] == [
        (4, 3),
        (4, 3),
        (8, 3),
        (4, 3),
    ]
    # relaxed with EMT: its own lattice constant of copper, to the stop test
    assert rows[0].toatoms().cell.lengths() == pytest.approx([3.59] * 3, abs=0.01)

    # the energies of a hull come from a calculator
    monkeypatch.chdir(tmp_path)
    error = spk_error(monkeypatch, capsys, "evaluate", "dbs=samples.db", "hull=hull.db")
    assert "hull= needs calculator=" in error


def test_spk_evaluate_counts_as_converged_what_its_relaxer_stopped_on():
    """A strained Ag crystal the relaxer stops on with fmax 0.05: its largest
    generalized force (cell rows n log F) is below it, a raw virial row is not."""
    from schnetpack.cli.evaluate import _relax
    from schnetpack.dynamics import ForceCalculator

    from .dynamics.relax.test_relaxer_vs_ase import EMTModel

    crystal = bulk("Ag", cubic=True)
    strain = np.random.default_rng(109).normal(scale=0.08, size=(3, 3))
    crystal.set_cell(crystal.cell @ (np.eye(3) + strain), scale_atoms=True)
    crystal.rattle(0.05, seed=109)
    calculator = ForceCalculator(EMTModel(stress=True), stress_key="stress")
    assert _relax([crystal], calculator, 0.05, 500, 1)[3] == [True]


def test_spk_evaluates_known_crystals_by_the_split_of_the_known_db(tmp_path):
    """Without split=, the train and val rows of the split in the db's metadata
    (as MP20 writes it, split 0) are known; without one there, every row."""
    from ase import Atoms

    from schnetpack.cli.evaluate import _known

    def db(path, metadata):
        with connect(path) as db:
            for z in (3, 11, 19):
                db.write(Atoms([z], cell=[3, 3, 3], pbc=True))
            db.metadata = metadata
        return str(path)

    splits = {"splits": {"train": [[0]], "val": [[2]], "test": [[1]]}}
    known = _known(db(tmp_path / "mp20.db", splits), None)
    assert [a.get_chemical_symbols() for a in known] == [["Li"], ["K"]]
    np.savez(tmp_path / "split.npz", train_idx=[0], val_idx=[2], test_idx=[1])
    known = _known(db(tmp_path / "plain.db", {}), str(tmp_path / "split.npz"))
    assert [a.get_chemical_symbols() for a in known] == [["Li"], ["K"]]
    with pytest.warns(UserWarning, match="every crystal"):
        assert len(_known(str(tmp_path / "plain.db"), None)) == 3


def test_spk_evaluate_names_an_empty_db(tmp_path, monkeypatch, capsys):
    connect(tmp_path / "empty.db").count()  # an ASE db without rows
    monkeypatch.chdir(tmp_path)
    error = spk_error(monkeypatch, capsys, "evaluate", "dbs=empty.db")
    assert "empty.db holds no structures" in error


def test_spk_evaluate_matches_predicted_crystals_with_their_truth(tmp_path):
    pytest.importorskip("pymatgen")
    pytest.importorskip("smact")
    from ase.build import bulk

    def rattled(atoms, seed):
        atoms = atoms.copy()
        atoms.rattle(0.05, seed=seed)
        return atoms

    salt = bulk("NaCl", "rocksalt", a=5.64)  # primitive cells, which the matcher
    magnesia = bulk("MgO", "rocksalt", a=4.21)  # does not reduce further
    potash = bulk("KCl", "rocksalt", a=6.29)
    with connect(tmp_path / "truth.db") as db:
        for atoms in (salt, magnesia, potash):
            db.write(atoms)
    with connect(tmp_path / "samples.db") as db:
        db.write(rattled(salt, 1), source_idx=0)  # a match
        db.write(bulk("MgO", "cesiumchloride", a=2.6), source_idx=1)  # no match
        db.write(bulk("KCl", "cesiumchloride", a=3.6), source_idx=2)  # two samples,
        db.write(rattled(potash, 2), source_idx=2)  # one matches

    spk("evaluate", "dbs=samples.db", "truth=truth.db", cwd=tmp_path)

    result = json.loads((tmp_path / "eval.json").read_text())["samples"]
    assert result["n_compositions"] == 3
    assert result["match_rate"] == pytest.approx(2 / 3)
    assert 0 < result["match_rmse"] < 0.1  # no unit: per (volume per atom)^(1/3)


def test_spk_convert_updates_the_metadata_of_an_old_db(tmp_path):
    with connect(tmp_path / "data.db") as db:
        db.write(molecule("H2O"), data={"dipole": np.zeros(3)})
        db.metadata = {"atomrefs": [[0.0], [-0.5]], "atref_labels": "energy"}

    spk(
        "convert",
        "db=data.db",
        "distunit=Ang",
        "propunit={energy:kcal/mol,dipole:Debye}",
        "expand_property_dims=[dipole]",
        cwd=tmp_path,
    )

    assert os.listdir(tmp_path) == ["data.db"]
    with connect(tmp_path / "data.db") as db:
        meta = db.metadata
        dipole = db.get(1).data["dipole"]
    assert meta["atomrefs"] == {"energy": [0.0, -0.5]}
    assert "atref_labels" not in meta
    assert meta["_distance_unit"] == "Ang"
    assert meta["_property_unit_dict"] == {"energy": "kcal/mol", "dipole": "Debye"}
    assert dipole.shape == (1, 3)


def test_spk_convert_refuses_a_missing_db(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    error = spk_error(monkeypatch, capsys, "convert", "db=missing.db", "distunit=Ang")
    assert "missing.db" in error
    assert os.listdir(tmp_path) == []
