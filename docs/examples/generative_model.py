# %% [markdown]
# # A generative model part by part
#
# After this page you can read and write the `generative:` block of an experiment
# file and the four entries that go with it, and build the same objects in
# Python. The blocks are printed from the shipped preset `qm9_diffusion`. The model
# is trained once, in Python, on a small stand-in for QM9, on a CPU when these docs
# are built; `spk sample` and `spk evaluate` then sample and score that model. The
# page assumes [Generate molecules with the preset](generate_molecules.md) and
# needs RDKit (`pip install "schnetpack[rdkit]"`).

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
# Hydra warns that the start folder has no configs/ folder
os.environ["PYTHONWARNINGS"] = "ignore:provider=hydra.searchpath in main"

# %% [markdown]
# ## The stand-in database
#
# The model of this page generates the positions of a molecule's atoms, given its
# atom types. Such a model needs no labels, so the database holds structures only.
# The stand-in is ASE's G2 collection of small molecules, reduced to those that
# consist of H, C, N and O and that the validity check at the end of this page
# accepts (it rejects radicals, for example).

# %%
import os
import tempfile

from ase.collections import g2

from schnetpack.data import ASEAtomsData
from schnetpack.generative import molecule_smiles

os.chdir(tempfile.mkdtemp())  # everything this page writes goes into a new folder

molecules = [
    mol
    for mol in g2
    if len(mol) > 1 and set(mol.numbers) <= {1, 6, 7, 8} and molecule_smiles(mol)
]
db = ASEAtomsData.create("g2.db", distance_unit="Ang", property_unit_dict={})
db.add_systems([{} for _ in molecules], molecules)
print(
    f"{len(db)} molecules with {min(map(len, molecules))} to "
    f"{max(map(len, molecules))} atoms"
)

# %% [markdown]
# ## With spk: the blocks of the preset
#
# An experiment file of a generative model has five entries that an experiment of
# a force field lacks or fills differently. `spk train --cfg job` prints the config
# of a run without starting it, and `--package` limits the output to one entry;
# neither reads the data.
#
# The `generative:` block says what is generated. `positions` is a *variable*: one
# generated quantity with everything that training and sampling share about it.
# `view` is where it lives in the batch, `per` whether it has one row per atom or
# per structure, `noising` how noise is added to it, `parametrization` what the
# network predicts (here the noise), and `output_key` the model output that holds
# the prediction. The noising stands beside the variable because the time sampler
# of `Diffuse` in the next block refers to it as well
# (`process: ${generative.noising}`).

# %%
# !spk train experiment=qm9_diffusion --cfg job --package generative

# %% [markdown]
# The data pipeline noises every batch with
# {class}`~schnetpack.generative.Diffuse`. It refers to the variable with
# `${generative.positions}` and does not repeat its settings. `t_sampler` draws
# the time of each structure, which sets how much noise it gets:

# %%
# !spk train experiment=qm9_diffusion --cfg job --package data.batch_transforms

# %% [markdown]
# The model gets two output modules: one that feeds the time into the atom
# features, and a head that returns one vector per atom under the variable's
# `output_key`:

# %%
# !spk train experiment=qm9_diffusion --cfg job --package model.output_modules

# %% [markdown]
# The loss has one term, which again refers to the variable:

# %%
# !spk train experiment=qm9_diffusion --cfg job --package task.outputs

# %% [markdown]
# The `sample:` block holds the settings with which `spk sample` runs this model,
# where they differ from the defaults of the command: 64 steps on a time grid
# whose last noise level above zero is 0.01 Å.

# %%
# !spk train experiment=qm9_diffusion --cfg job --package sample

# %% [markdown]
# `spk train` saves the `generative:` and the `sample:` block with the model, so
# `spk sample` reads the variable and its settings from the model folder.
#
# ## In Python: the variable
#
# The rest of the page builds these five entries as Python objects and trains
# them on the stand-in. The model is smaller than the preset's and the largest
# noise is 10 Å in place of 30 Å, so that the training fits into a docs build.
#
# The noising of the preset adds Gaussian noise $\epsilon$ to the clean positions
# $x_0$. The time $t$ runs from 0, the data, to 1, the largest noise:
#
# $$
# x_t = x_0 + \sigma(t)\,\epsilon, \qquad \sigma(t) = \sigma_{\max}\,t .
# $$
#
# {class}`~schnetpack.generative.VELinear` is this $\sigma(t)$, and
# {class}`~schnetpack.generative.GaussianInterpolant` adds the noise
# ([Noising](../generative/theory/noising.md#3-gaussian-interpolant) has the
# general form). The
# {class}`~schnetpack.generative.GaussianPrior` is the distribution at $t=1$, from
# which sampling starts: a Gaussian of width $\sigma_{\max}$ whose center lies at
# the origin for every molecule.

# %%
import numpy as np
import pytorch_lightning as pl
import torch

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.generative import (
    Diffuse,
    EpsParametrization,
    GaussianInterpolant,
    GaussianPrior,
    LogNormalTimes,
    Variable,
    VariableOutput,
    VELinear,
)

pl.seed_everything(0)
sigma_max = 10.0

noising = GaussianInterpolant(
    VELinear(sigma_max=sigma_max, t_min=0.0),
    prior=GaussianPrior(std=sigma_max),
)
positions = Variable(
    name="positions",
    view=properties.R,  # the batch key "_positions"
    per="atom",
    noising=noising,
    parametrization=EpsParametrization(),
    output_key="eps_pred",
)

# %% [markdown]
# ## In Python: noising in the data pipeline
#
# The transforms of the dataset run once per structure, when `cache=True` reads
# the database into memory: they move the structure's center to the origin, where
# the prior has its center too, and list all pairs of atoms as neighbors, which
# does not depend on the positions. {class}`~schnetpack.generative.Diffuse` runs
# on every batch, so each epoch sees new noise. For every structure it draws a
# time, replaces the clean positions by $x_t$ and writes what the loss needs. The
# times follow the preset's density, $\ln\sigma\sim\mathcal N(-0.7,\,1.2^2)$,
# which {class}`~schnetpack.generative.LogNormalTimes` takes in
# $t=\sigma/\sigma_{\max}$.

# %%
from schnetpack.lightning import AtomisticTask, AtomsDataModule, ModelCheckpoint

diffuse = Diffuse(
    [positions],
    t_sampler=LogNormalTimes(noising, mean=-0.7 - np.log(sigma_max), std=1.2),
)
dataset = ASEAtomsData(
    "g2.db",
    transforms=[trn.SubtractCenterOfGeometry(), trn.AllToAllNeighborList()],
)
datamodule = AtomsDataModule(
    dataset,
    batch_transforms=[diffuse, trn.CastTo32()],
    batch_size=16,
    num_train=45,
    num_val=6,
    split_file="split.npz",
    cache=True,
)
datamodule.setup()

batch = next(iter(datamodule.train_dataloader()))
print([key for key in sorted(batch) if key.startswith(("label", "weight", "t"))])

# %% [markdown]
# `label_positions` is the noise $\epsilon$ that was added, the target of the
# head, and `weight_positions` the weight of each atom in the loss. `t` is the time
# per atom, which the network reads, and `t_structure` the time per structure;
# `t_positions` is the time of this variable, equal to `t` as long as all
# variables share one time.
#
# ## In Python: time input, head, loss and training
#
# The network reads the noisy positions and the time.
# {class}`~schnetpack.model.TimeConditioning` adds an embedding of the time to the
# atom features that PaiNN returns, and {class}`~schnetpack.model.AtomwiseVector`
# turns them into one vector per atom, the predicted noise. `norm_epsilon=1.0`
# keeps the messages of PaiNN bounded when noise puts two atoms on top of each
# other. All pairs of a molecule are neighbors, so the cutoff has to span the
# noised molecule; as in the preset it is 5 $\sigma_{\max}$, with radial basis
# functions 0.25 Å apart.

# %%
n_atom_basis = 64
cutoff = 5 * sigma_max

model = spk.model.NeuralNetworkPotential(
    representation=spk.model.PaiNN(
        n_atom_basis=n_atom_basis,
        n_interactions=3,
        radial_basis=spk.nn.GaussianRBF(n_rbf=200, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
        norm_epsilon=1.0,
    ),
    input_modules=[spk.model.PairwiseDistances()],
    output_modules=[
        spk.model.TimeConditioning(n_atom_basis=n_atom_basis, condition_key="t"),
        spk.model.AtomwiseVector(n_in=n_atom_basis, output_key="eps_pred"),
    ],
)

# %% [markdown]
# {class}`~schnetpack.generative.VariableOutput` is the loss term of the variable:
# the squared error between `eps_pred` and `label_positions`, weighted per atom
# and averaged over atoms and components. The task is the one of any other
# model.
#
# `spk sample` builds the variable from the model folder, so the folder has to
# hold the two blocks. `spk train` copies them from the config; in Python they are
# written as dicts in the form of the YAML above, with numbers in place of the
# `${...}` references, and {class}`~schnetpack.lightning.ModelCheckpoint` saves
# them with the model.

# %%
task = AtomisticTask(
    model=model,
    outputs=[VariableOutput(positions)],
    optimizer_cls=torch.optim.AdamW,
    optimizer_args={"lr": 1e-3},
    grad_clip=1.0,
)
task.model_blocks = {
    "generative": {
        "positions": {
            "_target_": "schnetpack.generative.Variable",
            "name": "positions",
            "view": "_positions",
            "per": "atom",
            "noising": {
                "_target_": "schnetpack.generative.GaussianInterpolant",
                "schedule": {
                    "_target_": "schnetpack.generative.VELinear",
                    "sigma_max": sigma_max,
                    "t_min": 0.0,
                },
                "prior": {
                    "_target_": "schnetpack.generative.GaussianPrior",
                    "std": sigma_max,
                },
            },
            "parametrization": {"_target_": "schnetpack.generative.EpsParametrization"},
            "output_key": "eps_pred",
        }
    },
    "sample": {"n_steps": [64], "grid": {"t_min": 0.01 / sigma_max, "rho": 5.0}},
}

# %% [markdown]
# The training runs for 300 epochs and validates every 50; the checkpoint callback
# keeps the model with the lowest validation loss in the model folder
# `best_model`.

# %%
trainer = pl.Trainer(
    max_epochs=300,
    check_val_every_n_epoch=50,
    callbacks=[
        ModelCheckpoint(
            model_path="best_model", dirpath="checkpoints", monitor="val_loss"
        )
    ],
    logger=False,
    enable_progress_bar=False,
    enable_model_summary=False,
)
trainer.fit(task, datamodule=datamodule)
print(f"validation loss: {trainer.callback_metrics['val_loss']:.3f}")

# %% [markdown]
# A head that returned zero would have a loss between 0.5 and 1. The noise has
# unit variance per component, and moving the center of a molecule of $n$ atoms to
# the origin removes the share $1/n$ of it.
#
# ## Sample and score
#
# The model generates positions for given atom types, so sampling needs
# compositions: here those of the 57 molecules of `g2.db`, one sample each. Most of
# them are training molecules, so the scores below say little about compositions
# the model has not seen; on QM9, `spk sample` takes the compositions of the run's
# test split.
#
# A {class}`~schnetpack.dynamics.Sampler` runs the noising backwards. It draws the
# positions of every structure from the prior and steps them down a time grid from
# $t=1$ to $t=0$:
#
# - {class}`~schnetpack.dynamics.DatasetStructures` gives the compositions. Its
#   transforms run on every batch: the neighbor list of all pairs and the cast to
#   the single precision of the model.
# - {class}`~schnetpack.dynamics.FieldCalculator` calls the model at each step with
#   the current time.
# - {class}`~schnetpack.dynamics.AncestralUpdate` converts the predicted noise into
#   an estimate of the clean positions and, given that estimate, draws the
#   positions at the next, smaller noise level.
# - {class}`~schnetpack.dynamics.KarrasGrid` places the 64 steps closer together
#   toward the clean end, from $\sigma=\sigma_{\max}$ down to $\sigma=0.01$ Å, and
#   then goes to 0.

# %%
from schnetpack.dynamics import (
    AncestralUpdate,
    DatasetStructures,
    FieldCalculator,
    KarrasGrid,
    Sampler,
)
from schnetpack.interfaces.ase_interface import batch_to_atoms

sampler = Sampler(
    FieldCalculator(spk.load_model("best_model")),
    updates=[AncestralUpdate(positions)],
    start=[positions],
    grid=KarrasGrid(t_min=0.01 / sigma_max, rho=5.0),
    structures=DatasetStructures(
        ASEAtomsData("g2.db", load_properties=[], transforms=[]),
        transforms=[trn.AllToAllNeighborList(), trn.CastTo32()],
    ),
)
torch.manual_seed(0)
generated = batch_to_atoms(sampler.sample(n_samples=len(db), n_steps=64))
print(f"{len(generated)} molecules, the first: {generated[0].get_chemical_formula()}")

# %% [markdown]
# A generated molecule is *valid* if RDKit can assign bonds to its geometry such
# that it is one connected fragment and no atom keeps a radical electron.
# {func}`~schnetpack.generative.molecule_smiles` returns the canonical SMILES of a
# valid molecule and None otherwise, and
# {func}`~schnetpack.generative.uniqueness` is the share of distinct SMILES among
# the valid molecules.

# %%
from schnetpack.generative import uniqueness

smiles = [molecule_smiles(atoms) for atoms in generated]
valid = [s for s in smiles if s is not None]
print(f"validity:   {len(valid) / len(smiles):.3f}")
print(f"uniqueness: {uniqueness(smiles):.3f}")
print("valid molecules:", sorted(set(valid)))

# %% [markdown]
# About a third of the generated molecules are valid: a model this small, trained
# for 300 epochs on 45 molecules, gets only part of them right.
#
# `spk sample` builds the same sampler from the blocks in the model folder and
# writes the molecules to an ASE database, one row per molecule. A model folder
# saved from Python holds no split, so `db=` names the database whose compositions
# it samples. With the same seed it draws the same molecules as the cell above:

# %%
# !spk sample model_dir=best_model db=g2.db sample.n_samples=57 sample.seed=0

# %% [markdown]
# `spk evaluate` computes the two scores for every database it is given and
# writes them to `eval.json` beside the database:

# %%
# !spk evaluate dbs=samples/steps64_seed0.db
# !cat samples/eval.json

# %% tags=["remove-cell"]
# The docs build fails here when spk and Python disagree; not shown on the page.
import json

from ase.db import connect

with open("samples/eval.json") as f:
    scores = json.load(f)["steps64_seed0"]
assert np.isclose(scores["validity"], len(valid) / len(smiles)), scores
assert np.isclose(scores["uniqueness"], uniqueness(smiles)), scores
with connect("samples/steps64_seed0.db") as rows:
    for row, atoms in zip(rows.select(), generated, strict=True):
        assert np.allclose(row.positions, atoms.positions, atol=1e-3), row.id

# %% [markdown]
# Every part of this page can be exchanged for another shipped class: the
# schedule, the prior, the parametrization, the time sampler, the update and the
# grid. [Reference: Generation](../reference/generation.md) lists the classes of
# each slot and which of them work together.
#
# ## Next
#
# - The shipped classes of every slot, and the keys of `spk sample` and
#   `spk evaluate`: [Reference: Generation](../reference/generation.md)
# - How a variable is built, and parts of your own:
#   [Generative models](../design/generative.md)
# - The theory behind the noising, the parametrization and the sampler:
#   [Theory of generative models](../generative/overview.md)
# - Sample toward a target property, generate atom types and crystals:
#   [Conditional generation, atom types and crystals](conditional_generation.md)
# - An experiment file of your own with these blocks:
#   [Your own configs](own_configs.md)
