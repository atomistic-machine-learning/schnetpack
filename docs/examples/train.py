# %% [markdown]
# # Train a model on your data
#
# After this page you have a model folder trained on energies and forces, and its
# errors on a test set; every command and cell below ran on a CPU when these docs
# were built, on a small stand-in database. The page does the training twice: first
# with the `spk` command, then with the same objects in Python.

# %% tags=["remove-cell"]
# Settings of the docs build, set before torch is imported; not shown on the page.
import os
import sys

# the shell cells find the `spk` of the Python that runs this notebook
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # a CPU on every build machine
os.environ["OMP_NUM_THREADS"] = "1"  # one thread: reproducible on any core count
for name in ("FORCE_COLOR", "CLICOLOR", "CLICOLOR_FORCE"):  # no colour codes
    os.environ.pop(name, None)

# %% [markdown]
# ## The stand-in database
#
# The stand-in is a molecular dynamics run of acetic acid: 500 frames, each with
# the energy and the forces of ASE's EMT calculator, a cheap empirical potential.
# {class}`~schnetpack.data.ASEAtomsData` writes them into an ASE database together
# with their units. Your own database, with the energies and forces of your
# reference method, comes from [Your data as a database](database.py); the
# database written on that page is a different, smaller one and is not read here.

# %%
import os
import tempfile

import numpy as np
from ase import units
from ase.build import molecule
from ase.calculators.emt import EMT
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import BFGS

from schnetpack.data import ASEAtomsData

os.chdir(tempfile.mkdtemp())  # everything this page writes goes into a new folder

rng = np.random.default_rng(0)
atoms = molecule("CH3COOH")
atoms.calc = EMT()
BFGS(atoms, logfile=None).run(fmax=0.01)  # start from the EMT minimum
MaxwellBoltzmannDistribution(atoms, temperature_K=500, rng=rng)
md = Langevin(
    atoms, 0.5 * units.fs, temperature_K=500, friction=0.01 / units.fs, rng=rng
)

db = ASEAtomsData.create(
    "acetic_acid_emt.db",
    distance_unit="Ang",
    property_unit_dict={"energy": "eV", "forces": "eV/Ang"},
)
for _ in range(500):
    md.run(10)  # 5 fs between frames
    db.add_system(
        atoms,
        energy=np.array([atoms.get_potential_energy()]),
        forces=atoms.get_forces(),
    )
print(f"{len(db)} structures with {db.available_properties}")

# %% [markdown]
# ## Why forces
#
# The force on atom $i$ is the negative gradient of the energy $E$ with respect to
# the position $\mathbf{R}_i$ of the atom:
#
# $$
# \mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{R}_i}.
# $$
#
# A frame of acetic acid (8 atoms) has one energy but 24 force components, so
# nearly all the reference numbers of a frame are forces. The model on this page
# predicts the energy and takes its forces from this formula, so a simulation with
# them conserves the energy.
#
# ## With spk
#
# `spk train` puts a training run together from YAML files. An *experiment* is one
# such file: it fixes the data pipeline, the model and the loss for one kind of
# training. The experiment `forcefield` trains PaiNN, a neural network in which
# every atom exchanges scalar and vector messages with its neighbors, on a
# database that names its two properties `energy` and `forces`. It asks for three
# values: the path of the database and the sizes of the training and the
# validation split, as counts or as fractions such as 0.8; the structures that are
# left over are the test set.
#
# The first two lines below are the command to type in a terminal (`%%bash` and
# `!` mark shell commands on this page); `run.id` names the run folder. The third
# line is for the docs build: 15 epochs, data loading in the main process, and the
# seed that the Python part uses too. The fourth sends the long output to a file,
# and the cell after it shows the table that output ends with. Without
# `trainer.max_epochs` a run ends when the validation loss has not improved for
# 200 epochs, and it uses a GPU when there is one.

# %% language="bash"
# spk train experiment=forcefield data.dataset.datapath=acetic_acid_emt.db \
#     data.num_train=350 data.num_val=50 run.id=spk_run \
#     trainer.max_epochs=15 data.num_workers=0 seed=0 \
#     > spk_train.log 2>&1

# %%
# !grep -w -B 1 -A 7 "Test metric" spk_train.log

# %% [markdown]
# These are the errors of the best model on the test set: `mae` is the mean
# absolute error and `rmse` the root mean squared error, in the units of the
# database (eV and eV/Å here).
#
# `spk train` writes everything into the run folder, `runs/<run.id>` below the
# folder you started from:

# %%
# !ls runs/spk_run

# %% [markdown]
# `best_model` is the model with the lowest validation loss, stored as a *model
# folder*: `hyperparameters.json` names its classes and their arguments, and
# `model.safetensors` holds its weights. `config.yaml` is the complete config of
# the run. `test_metrics.json` holds the table from above with its units;
# `spk test` writes it again for a finished run. The file starts like this:

# %%
# !spk test run_dir=runs/spk_run > spk_test.log 2>&1
# !head -n 9 runs/spk_run/test_metrics.json

# %% [markdown]
# ## In Python
#
# The cells below build the objects that `config.yaml` describes, with the same
# settings; from its defaults `spk train` adds a learning rate schedule and early
# stopping, and neither acts within 15 epochs.
#
# The dataset reads one structure at a time, moves its center of mass to the
# origin and builds its *neighbor list*: for every atom, the atoms within the
# cutoff of 5 Å. The {class}`~schnetpack.lightning.AtomsDataModule` draws the
# split, makes batches of 10 structures and, on every batch, subtracts the mean
# energy per atom of the training set and casts to single precision.

# %%
import csv
import json

import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
import torchmetrics

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack.lightning import (
    AtomisticTask,
    AtomsDataModule,
    ExponentialMovingAverage,
    ModelCheckpoint,
)

pl.seed_everything(0)  # the `seed=0` of the command
cutoff = 5.0

dataset = ASEAtomsData(
    "acetic_acid_emt.db",
    transforms=[trn.SubtractCenterOfMass(), trn.MatScipyNeighborList(cutoff=cutoff)],
)
datamodule = AtomsDataModule(
    dataset,
    batch_size=10,
    num_train=350,
    num_val=50,
    split_file="python_run/split.npz",
    batch_transforms=[trn.RemoveOffsets("energy", remove_mean=True), trn.CastTo32()],
)

# %% [markdown]
# The model is a chain of modules.
# {class}`~schnetpack.model.PairwiseDistances` computes the vectors between
# neighbors, {class}`~schnetpack.model.PaiNN` turns them into a feature vector per
# atom, {class}`~schnetpack.model.Atomwise` predicts an energy per atom and sums
# them, and {class}`~schnetpack.model.Forces` differentiates that energy with
# respect to the positions. The postprocessors run when the saved model is used,
# not in a training step: they return double precision and add the mean energy
# back. `config.yaml` writes the two output modules like this, and the cell below
# it writes the same two as Python calls:

# %%
# !grep -A 7 "output_modules:" runs/spk_run/config.yaml

# %%
n_atom_basis = 128

model = spk.model.NeuralNetworkPotential(
    representation=spk.model.PaiNN(
        n_atom_basis=n_atom_basis,
        n_interactions=3,
        radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
    ),
    input_modules=[spk.model.PairwiseDistances()],
    output_modules=[
        spk.model.Atomwise(n_in=n_atom_basis, output_key="energy"),
        spk.model.Forces(energy_key="energy", force_key="forces"),
    ],
    postprocessors=[trn.CastTo64(), trn.AddOffsets("energy", add_mean=True)],
)

# %% [markdown]
# Each {class}`~schnetpack.objectives.ModelOutput` is one term of the loss: the
# property, its loss function, its weight and the metrics to log. The forces get
# nearly all of the weight; the energy term stays because forces fix the energy
# only up to a constant. The {class}`~schnetpack.lightning.AtomisticTask` holds
# the model, the loss terms and the optimizer.

# %%
outputs = [
    spk.ModelOutput(
        name=name,
        loss_fn=torch.nn.MSELoss(),
        loss_weight=weight,
        metrics={
            "mae": torchmetrics.MeanAbsoluteError(),
            "rmse": torchmetrics.MeanSquaredError(squared=False),
        },
    )
    for name, weight in [("energy", 0.01), ("forces", 0.99)]
]
task = AtomisticTask(
    model=model,
    outputs=outputs,
    optimizer_cls=torch.optim.AdamW,
    optimizer_args={"lr": 1e-3, "weight_decay": 0.0},
)

# %% [markdown]
# The task is a PyTorch Lightning module, so Lightning's `Trainer` runs the
# training. {class}`~schnetpack.lightning.ExponentialMovingAverage` keeps a
# running average of the weights, which is less noisy than the weights of the
# last step; validation and the saved model use it. After every epoch
# {class}`~schnetpack.lightning.ModelCheckpoint` compares the validation loss with
# the best one so far; at a new minimum it writes a checkpoint and the model
# folder `python_run/best_model`.

# %%
checkpoint = ModelCheckpoint(
    model_path="python_run/best_model",
    dirpath="python_run/checkpoints",
    monitor="val_loss",
)
logger = pl.loggers.CSVLogger("python_run", name="csv")
trainer = pl.Trainer(
    max_epochs=15,
    callbacks=[checkpoint, ExponentialMovingAverage(decay=0.995)],
    logger=logger,
    inference_mode=False,  # forces are gradients: validation needs autograd too
    enable_progress_bar=False,
    enable_model_summary=False,
)
trainer.fit(task, datamodule=datamodule)

# %% [markdown]
# `trainer.test` with `ckpt_path="best"` loads the best checkpoint and computes
# the errors on the test set. The cell prints them beside those of the spk run:

# %%
errors = trainer.test(task, datamodule=datamodule, ckpt_path="best", verbose=False)
with open("runs/spk_run/test_metrics.json") as f:
    spk_errors = json.load(f)["metrics"]

print(f"{'':17s} {'Python':>9s} {'spk train':>10s}")
for name, value in errors[0].items():
    unit = spk_errors[name]["unit"] or ""
    print(f"{name:17s} {value:9.6f} {spk_errors[name]['value']:10.6f} {unit}")

# %% tags=["remove-cell"]
# The docs build fails here when the two columns differ; not shown on the page.
for name, value in errors[0].items():
    assert np.isclose(value, spk_errors[name]["value"], rtol=1e-5, atol=0), name

# %% [markdown]
# The two columns are equal: both runs drew the same split and the same start
# weights from seed 0 and then took the same steps. This docs build computes on
# one CPU thread, where a repeated run gives the same numbers; on several threads,
# repeats of one run differ in the second or third digit of these errors.
#
# ## Check the result
#
# Both checks use the Python run. For the spk run,
# `tensorboard --logdir=runs/spk_run/tensorboard` shows the curves, and the model
# folder is `runs/spk_run/best_model`.
#
# The learning curve shows whether more epochs would help. The CSV logger wrote
# the validation errors after every epoch, and the dotted line marks the epoch
# whose model was kept. The force error falls by a factor of ten and is still
# falling slowly at the end: 15 epochs are the length of a docs build, and a run
# of your own goes on until early stopping ends it.

# %%
with open(os.path.join(logger.log_dir, "metrics.csv")) as f:
    val = [row for row in csv.DictReader(f) if row["val_loss"]]
epochs = [int(row["epoch"]) for row in val]
best = min(val, key=lambda row: float(row["val_loss"]))

fig, ax = plt.subplots(figsize=(5, 3))
for key, label in [("energy", "energy (eV)"), ("forces", "forces (eV/Å)")]:
    ax.plot(epochs, [float(row[f"val_{key}_mae"]) for row in val], label=label)
ax.axvline(int(best["epoch"]), color="gray", linestyle=":", label="kept")
ax.set(xlabel="epoch", ylabel="validation MAE", yscale="log")
ax.legend()
plt.show()

# %% [markdown]
# The parity plot sets every force component that the model predicts on the test
# set against its reference value;
# {func}`spk.load_model <schnetpack.load_model>` reads the model folder. The
# points follow the diagonal over the whole range of about ±3.5 eV/Å, and their
# mean absolute error, in the title, is the `test_forces_mae` from above.

# %%
best_model = spk.load_model("python_run/best_model")

f_ref, f_pred = [], []
for batch in datamodule.test_dataloader():
    # the model writes its forces into the batch, so take the reference out first
    f_ref.append(batch["forces"].numpy())
    f_pred.append(best_model(batch)["forces"].detach().numpy())
f_ref, f_pred = np.concatenate(f_ref).ravel(), np.concatenate(f_pred).ravel()

fig, ax = plt.subplots(figsize=(3.5, 3.5))
ax.scatter(f_ref, f_pred, s=2)
lim = np.abs(f_ref).max() * 1.05
ax.plot([-lim, lim], [-lim, lim], color="gray", linewidth=0.8)
ax.set_title(f"MAE {np.abs(f_ref - f_pred).mean():.4f} eV/Å", fontsize=10)
ax.set(xlabel="EMT force (eV/Å)", ylabel="model force (eV/Å)", aspect="equal")
plt.show()

# %% [markdown]
# ## Next
#
# - Run molecular dynamics with the model:
#   [Molecular dynamics and relaxation](molecular_dynamics.py)
# - Predict on structures of your own, or use the model from ASE or LAMMPS:
#   [Use a trained model: predict, ASE, LAMMPS](trained_model.md)
# - Every setting of a training run, with its key:
#   [Reference: Training](../reference/training.md)
# - How the data pipeline, the model and a training step are built:
#   [Data, models and training](../design/data_models_training.md)
# - Experiment files of your own:
#   [Your own configs](own_configs.md)
