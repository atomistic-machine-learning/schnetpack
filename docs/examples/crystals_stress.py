# %% [markdown]
# # Crystals with stress
#
# After this page you have a model trained on the energies, forces and stress of
# periodic structures, its errors on a test set, its equation of state and relaxed
# cells; every command and cell below ran on a CPU when these docs were built, on a
# small stand-in database. The page trains twice: first with the `spk` command, then
# with the same objects in Python. You need:
# [Train a model on your data](train.py), which explains the steps shared with
# molecules.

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
# A periodic structure is a cell, three vectors that span a box, and the atoms in
# it; along each direction where the periodic boundary conditions (pbc) are on, the
# box repeats without end. The stand-in holds 300 cubic cells of copper, 4 atoms
# each, every cell strained at random (its volume changes by up to about 12 %) and
# every atom displaced. ASE's EMT calculator, a cheap empirical potential, labels
# each structure with its energy, the forces on the atoms and the stress on the
# cell.
# {class}`~schnetpack.data.ASEAtomsData` stores each `Atoms` object with its cell
# and pbc, so a periodic structure needs nothing extra. Your own database comes
# from the page [Your data as a database](database.py).

# %%
import os
import tempfile

import numpy as np
from ase import units
from ase.build import bulk
from ase.calculators.emt import EMT

import schnetpack.properties as properties
from schnetpack.data import ASEAtomsData

os.chdir(tempfile.mkdtemp())  # everything this page writes goes into a new folder

crystal = bulk("Cu", "fcc", a=3.59, cubic=True)  # 3.59 Å: EMT's lattice constant
rng = np.random.default_rng(0)
atoms_list, property_list = [], []
for _ in range(300):
    strain = rng.uniform(-0.04, 0.04) * np.eye(3)  # changes the volume
    shear = rng.normal(scale=0.01, size=(3, 3))
    strain += (shear + shear.T) / 2  # changes the shape
    atoms = crystal.copy()
    atoms.set_cell(crystal.cell[:] @ (np.eye(3) + strain), scale_atoms=True)
    atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
    atoms.calc = EMT()
    atoms_list.append(atoms)
    property_list.append(
        {
            "energy": np.array([atoms.get_potential_energy()]),
            "forces": atoms.get_forces(),
            "stress": atoms.get_stress(voigt=False)[None],  # shape (1, 3, 3)
        }
    )

db = ASEAtomsData.create(
    "copper_emt.db",
    distance_unit="Ang",
    property_unit_dict={"energy": "eV", "forces": "eV/Ang", "stress": "eV/Ang/Ang/Ang"},
)
db.add_systems(property_list, atoms_list)

np.set_printoptions(suppress=True)  # 0.002, not 2.000e-03
row = db[0]
print("cell (Å):\n", row[properties.cell][0].numpy().round(3))
print("pbc:", row[properties.pbc].numpy())
print("stress (eV/Å³):\n", row["stress"][0].numpy().round(4))

# %% [markdown]
# The stress is a 3×3 tensor per structure, stored with a leading axis of length
# one; its shape, unit and sign are in
# [Batch keys and units](../reference/batch_keys.md).
#
# ## Why stress
#
# The stress $\boldsymbol{\sigma}$ of a cell with volume $V$ is the derivative of
# the energy $E$ with respect to a strain $\boldsymbol{\varepsilon}$ of the cell:
#
# $$
# \boldsymbol{\sigma} = \frac{1}{V} \frac{\partial E}{\partial \boldsymbol{\varepsilon}}.
# $$
#
# A model that knows the stress can change the cell, in a relaxation or in
# molecular dynamics at constant pressure. Like the forces, the model takes the
# stress from its energy: the input module {class}`~schnetpack.model.Strain`, the
# first of the model, adds a strain of zeros and deforms the cell, the positions and
# the offsets of the neighbor pairs with it, and
# {class}`~schnetpack.model.Forces` with `calc_stress=True` differentiates the
# energy with respect to the positions and to that strain.
#
# ## With spk
#
# The experiment `forcefield_stress` is the experiment `forcefield` of
# [Train a model on your data](train.py) with these two changes and the stress as a
# third term of the loss. It asks for the same three values: the path of the
# database and the sizes of the training and the validation split.
# `data.cache=true` reads every structure once and keeps it in memory with its
# neighbor list, which for periodic structures is worth computing only once.
#
# The first two lines below are the command; the rest is for the docs build:
# 10 epochs, a PaiNN with 32 features per atom in place of 128, data loading in the
# main process, the seed that the Python part uses too, and the long output sent
# to a file. The cell after it shows the table that the output ends with.

# %% language="bash"
# spk train experiment=forcefield_stress data.dataset.datapath=copper_emt.db \
#     data.num_train=240 data.num_val=30 data.cache=true run.id=spk_run \
#     trainer.max_epochs=10 model.representation.n_atom_basis=32 \
#     data.num_workers=0 seed=0 > spk_train.log 2>&1

# %%
# !grep -w -B 1 -A 9 "Test metric" spk_train.log

# %% [markdown]
# The stress errors are in the unit of the database, eV/Å³. The best model is the
# model folder `runs/spk_run/best_model`.
#
# ## In Python
#
# ### Neighbors in the periodic images
#
# With periodic boundary conditions a neighbor may lie in a copy of the cell; the
# neighbor list then stores the index `j` of the atom in the cell and an offset, the
# vector from the cell to the copy. The cell below builds the list of the first
# structure and prints the offsets of the pairs in which atom 0 meets itself:

# %%
import schnetpack.transform as trn

cutoff = 5.0

row = trn.MatScipyNeighborList(cutoff=cutoff)(db[0])
idx_i, idx_j = row[properties.idx_i], row[properties.idx_j]
print(f"{len(idx_i)} pairs for {len(row[properties.R])} atoms")
own = (idx_i == 0) & (idx_j == 0)
print(
    "offsets of atom 0 to its own copies (Å):\n",
    row[properties.offsets][own].numpy().round(2),
)

# %% [markdown]
# Atom 0 is its own neighbor six times: its copies in the six adjacent cells lie one
# cell edge away, about 3.6 Å, within the cutoff of 5 Å. The model computes the
# vector of a pair as `R[j] - R[i] + offset`, so without the offsets these pairs
# would have length zero. How neighbor lists of periodic structures are built is on
# [Data, models and training](../design/data_models_training.md#neighbors-in-periodic-images).
#
# ### Data, model and loss
#
# The dataset and the data module are those of the molecules, with `cache=True` as
# in the command:

# %%
import pytorch_lightning as pl
import torch
import torchmetrics

import schnetpack as spk
from schnetpack.lightning import (
    AtomisticTask,
    AtomsDataModule,
    ExponentialMovingAverage,
    ModelCheckpoint,
)

pl.seed_everything(0)  # the `seed=0` of the command

dataset = ASEAtomsData(
    "copper_emt.db",
    transforms=[trn.SubtractCenterOfMass(), trn.MatScipyNeighborList(cutoff=cutoff)],
)
datamodule = AtomsDataModule(
    dataset,
    batch_size=10,
    num_train=240,
    num_val=30,
    split_file="python_run/split.npz",
    batch_transforms=[trn.RemoveOffsets("energy", remove_mean=True), trn.CastTo32()],
    cache=True,
)

# %% [markdown]
# The model differs from the molecules' in two places: `Strain` comes before
# {class}`~schnetpack.model.PairwiseDistances`, so that the distances depend on the
# strain, and `Forces` gets `calc_stress=True`.

# %%
n_atom_basis = 32

model = spk.model.NeuralNetworkPotential(
    representation=spk.model.PaiNN(
        n_atom_basis=n_atom_basis,
        n_interactions=3,
        radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
    ),
    input_modules=[spk.model.Strain(), spk.model.PairwiseDistances()],
    output_modules=[
        spk.model.Atomwise(n_in=n_atom_basis, output_key="energy"),
        spk.model.Forces(
            energy_key="energy",
            force_key="forces",
            calc_stress=True,
            stress_key="stress",
        ),
    ],
    postprocessors=[trn.CastTo64(), trn.AddOffsets("energy", add_mean=True)],
)

# %% [markdown]
# The loss has a third term. Stress values in eV/Å³ are small numbers, so the stress
# gets a weight of 100 to count about as much as the forces.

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
    for name, weight in [("energy", 0.01), ("forces", 0.99), ("stress", 100.0)]
]
task = AtomisticTask(
    model=model,
    outputs=outputs,
    optimizer_cls=torch.optim.AdamW,
    optimizer_args={"lr": 1e-3, "weight_decay": 0.0},
)

checkpoint = ModelCheckpoint(
    model_path="python_run/best_model",
    dirpath="python_run/checkpoints",
    monitor="val_loss",
)
trainer = pl.Trainer(
    max_epochs=10,
    callbacks=[checkpoint, ExponentialMovingAverage(decay=0.995)],
    logger=False,
    inference_mode=False,  # forces and stress are gradients: testing needs autograd
    enable_progress_bar=False,
    enable_model_summary=False,
)
trainer.fit(task, datamodule=datamodule)

# %% [markdown]
# The test errors of both runs, per atom for the energy and in GPa for the stress:

# %%
import json

errors = trainer.test(task, datamodule=datamodule, ckpt_path="best", verbose=False)[0]
with open("runs/spk_run/test_metrics.json") as f:
    spk_errors = {k: v["value"] for k, v in json.load(f)["metrics"].items()}

n_atoms = len(crystal)
print(f"{'':16s} {'Python':>8s} {'spk train':>10s}")
for key, scale, unit in [
    ("test_energy_mae", 1000 / n_atoms, "meV/atom"),
    ("test_forces_mae", 1.0, "eV/Å"),
    ("test_stress_mae", 1 / units.GPa, "GPa"),
]:
    print(
        f"{key:16s} {errors[key] * scale:8.4f} {spk_errors[key] * scale:10.4f} {unit}"
    )

# %% tags=["remove-cell"]
# The docs build checks the sentence below the table.
for key, value in errors.items():
    assert np.isclose(value, spk_errors[key], rtol=1e-5), (key, value, spk_errors[key])

# %% [markdown]
# The two columns are equal: both runs drew the same split and the same start
# weights from seed 0 and then took the same steps.
#
# ## Check the result
#
# ### Equation of state
#
# The equation of state is the energy as a function of the volume. The cell below
# compresses and stretches the perfect crystal and computes energy and pressure,
# the negative mean of the diagonal of the stress, with the model and with EMT.
# {class}`~schnetpack.interfaces.ase_interface.SpkCalculator` makes the model an
# ASE calculator; `stress_key` names its stress output, so that ASE can ask for
# the stress.

# %%
import matplotlib.pyplot as plt
from ase.eos import EquationOfState

calculator = spk.interfaces.SpkCalculator(
    model="python_run/best_model",
    neighbor_list=trn.MatScipyNeighborList(cutoff=cutoff),
    stress_key="stress",
    energy_unit="eV",
    position_unit="Ang",
)

volumes = []
curves = {"EMT": ([], []), "model": ([], [])}
for scale in np.linspace(0.96, 1.04, 9):
    atoms = crystal.copy()
    atoms.set_cell(crystal.cell[:] * scale, scale_atoms=True)
    volumes.append(atoms.get_volume() / n_atoms)
    for name, calc in [("EMT", EMT()), ("model", calculator)]:
        atoms.calc = calc
        curves[name][0].append(atoms.get_potential_energy() / n_atoms)
        curves[name][1].append(-atoms.get_stress()[:3].mean() / units.GPa)

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for name, style in [("EMT", "-"), ("model", "o")]:
    axes[0].plot(volumes, curves[name][0], style, label=name)
    axes[1].plot(volumes, curves[name][1], style, label=name)
axes[0].set(xlabel="volume per atom (Å³)", ylabel="energy per atom (eV)")
axes[1].set(xlabel="volume per atom (Å³)", ylabel="pressure (GPa)")
axes[0].legend()
plt.tight_layout()
plt.show()

for name in curves:
    v0, _, bulk_modulus = EquationOfState(volumes, curves[name][0]).fit()
    bulk_modulus /= units.GPa
    print(f"{name:5s}  V0 = {v0:.3f} Å³/atom   B = {bulk_modulus:.0f} GPa")

# %% [markdown]
# A fit of each energy curve gives the equilibrium volume `V0` and the bulk
# modulus `B`. The model's `V0` is 0.2 % below EMT's and its `B` 5 % lower: the
# model's error after 10 epochs on 240 structures.
#
# ### Relaxing cells
#
# With the stress, an optimizer moves the cell as well as the atoms.
# {class}`~schnetpack.dynamics.LBFGS` with `relax_cell=True` relaxes a batch of
# structures at once; the {class}`~schnetpack.dynamics.ForceCalculator` runs the
# model folder on the batch, and its {class}`~schnetpack.dynamics.BatchNeighborList`
# rebuilds the periodic neighbor list as atoms and cells move. The two structures
# are a sheared cell of 2×2×2 cubic cells (32 atoms) with displaced atoms, larger
# than any structure in the database, and a single cubic cell stretched by 3 %. The
# model handles the larger cell because the energy of an atom depends only on its
# neighbors within the cutoff.
# EMT then checks the relaxed structures: its forces and stress should be close to
# zero. Relaxation itself is the job of
# [Molecular dynamics and relaxation](molecular_dynamics.py).

# %%
from schnetpack.dynamics import LBFGS, BatchNeighborList, ForceCalculator
from schnetpack.interfaces import atoms_to_batch, batch_to_atoms

sheared = crystal.repeat(2)
shear = np.array([[0.03, 0.01, 0.0], [0.01, -0.02, 0.0], [0.0, 0.0, 0.01]])
sheared.set_cell(sheared.cell[:] @ (np.eye(3) + shear), scale_atoms=True)
sheared.positions += rng.normal(scale=0.05, size=sheared.positions.shape)
stretched = crystal.copy()
stretched.set_cell(stretched.cell[:] * 1.03, scale_atoms=True)

relax_calculator = ForceCalculator(
    "python_run/best_model",
    neighbor_list=BatchNeighborList(trn.MatScipyNeighborList(cutoff=cutoff)),
    stress_key="stress",
)
relaxer = LBFGS(relax_calculator, fmax=0.01, relax_cell=True)
relaxed = relaxer.run(atoms_to_batch([sheared, stretched]), n_steps=300)

for name, atoms in zip(["sheared", "stretched"], batch_to_atoms(relaxed)):
    atoms.calc = EMT()
    print(
        f"{name:9s} cell lengths {atoms.cell.lengths().round(3)} Å, "
        f"angles {atoms.cell.angles().round(2)}°\n"
        f"{'':9s} EMT: largest force {np.abs(atoms.get_forces()).max():.3f} eV/Å, "
        f"largest stress {np.abs(atoms.get_stress()).max() / units.GPa:.2f} GPa"
    )

# %% [markdown]
# Both cells come back to cubes: the single cell with an edge of 3.589 Å and the
# 32-atom cell with edges within 0.01 Å of twice EMT's 3.59 Å. What EMT still
# finds on them is the model's error: forces up to 0.08 eV/Å and stresses up to
# 0.2 GPa.
#
# ## Next
#
# - `relax_cell`, barostats and the NPT command of `spk md`:
#   [Reference: Dynamics](../reference/dynamics.md)
# - The model in ASE with a cell filter, and NPT in LAMMPS:
#   [Use a trained model: predict, ASE, LAMMPS](trained_model.md)
# - Every setting of a training run, with its key:
#   [Reference: Training](../reference/training.md)
# - Real crystals: Materials Project, MPtraj and MP-20 in
#   [Benchmark datasets](../reference/datasets.md)
# - How the derivatives are collected and how periodic neighbors are built:
#   [Data, models and training](../design/data_models_training.md)
