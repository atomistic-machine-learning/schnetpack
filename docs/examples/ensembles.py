# %% [markdown]
# # Ensembles and uncertainty
#
# After this page you run several trained models as one ensemble, with `spk md` and
# in Python, and flag the structures on which the models disagree; every command and
# cell below ran on a CPU when these docs were built, with the five PaiNN models of
# ethanol that ship in the SchNetPack repository. You need:
# [Train a model on your data](train.py) and
# [Molecular dynamics and relaxation](molecular_dynamics.py).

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
# ## Why an ensemble
#
# A single model gives no sign of when it is wrong. An *ensemble* is a set of $M$
# models trained for the same task that differ in their start weights and in their
# training split. Near their training data they agree; away from it each model
# extrapolates in its own way, and their predictions drift apart. The spread of the
# predictions is therefore an estimate of the error that costs only $M$ model calls.
#
# This page measures the spread of the forces. For atom $i$ and direction
# $\alpha$, $\sigma_{i\alpha}$ is the standard deviation of the $M$ predicted force
# components $F^{(m)}_{i\alpha}$ around their mean $\bar F_{i\alpha}$. The force
# uncertainty $u_F$ of a structure with $N$ atoms is the length of this spread per
# atom, averaged over the atoms:
#
# $$
# u_F = \frac{1}{N} \sum_{i=1}^{N} \sqrt{\sum_{\alpha \in \{x,y,z\}} \sigma_{i\alpha}^2},
# \qquad
# \sigma_{i\alpha}^2 = \frac{1}{M} \sum_{m=1}^{M} \left(F^{(m)}_{i\alpha} - \bar F_{i\alpha}\right)^2 .
# $$
#
# It is one number per structure, in the unit of the forces (eV/Å on this page).
#
# ## With spk
#
# ### Train the members
#
# Each member is one `spk train` run with its own `seed`, which sets the start
# weights and the random split. The loop below trains five PaiNN models on the
# ethanol structures of rMD17, with energies and forces in eV and eV/Å and
# 32 features per atom, and puts the runs side by side in the folder `ensemble`.
# `run.path` is an absolute path, as
# [The spk command](spk_command.md#folders-and-paths) explains.
#
# ```bash
# for i in 1 2 3 4 5; do
#     spk train experiment=rmd17 data.molecule=ethanol seed=$i \
#         data.dataset.property_units.energy=eV \
#         data.dataset.property_units.forces=eV/Ang \
#         model.representation.n_atom_basis=32 trainer.max_epochs=1000 \
#         run.path=$PWD/ensemble run.id=painn_$i
# done
# ```
#
# To train all members on the same split instead, add
# `data.split_file=$PWD/split.npz`: the first run writes the file and the others
# read it. Keep the file outside `ensemble`, since every entry of that folder is
# taken as a run.
#
# The models of this page came from this loop on a GPU, each with 950 training and
# 50 validation structures. This page does not train them again: the cell below
# makes `ensemble` a link to the copies in the repository,
# `examples/trained_models/rmd17_ethanol`, and copies two ethanol structure files
# from `tests/testdata`.

# %%
import os
import shutil
import tempfile

repository = os.path.abspath("../..")  # this page is docs/examples/ensembles.py
os.chdir(tempfile.mkdtemp())  # everything this page writes goes into a new folder

os.symlink(f"{repository}/examples/trained_models/rmd17_ethanol", "ensemble")
for name in ("md_ethanol.xyz", "ethanol_conformers.xyz"):
    shutil.copy(f"{repository}/tests/testdata/{name}", name)

# %%
# !ls ensemble ensemble/painn_1

# %% [markdown]
# The ensemble reads only the model folder `best_model` of each run; the shipped
# copies keep it and the test errors in `test_metrics.json`:

# %%
import json

for i in range(1, 6):
    with open(f"ensemble/painn_{i}/test_metrics.json") as f:
        mae = json.load(f)["metrics"]["test_forces_mae"]["value"]
    print(f"painn_{i}: force MAE {mae:.4f} eV/Å")

# %% [markdown]
# On their test sets the five models have force errors (MAE) between 0.0092 and
# 0.0096 eV/Å.
#
# ### Run them together
#
# `calculator=spk_ensemble` makes `spk md` run every model in `model_dir` on each
# step and move the atoms with the mean of their forces. The preset assumes models in
# kcal/mol, so `calculator.energy_unit=eV` tells it the unit of these models. The
# calculator adds the force uncertainty $u_F$ to its outputs under the key
# `uncertainty`; `dynamics.outputs` keeps it in the state of the run, and
# `callbacks.hdf5.properties` writes it into the trajectory file beside the energy.
#
# The first four lines are the command: a run at 300 K with a Langevin thermostat,
# started from one ethanol structure. The fifth line is for the docs build: 200 steps
# of 0.5 fs, a CPU, a fixed seed and no progress bar; the last sends the log to a
# file.

# %% language="bash"
# spk md calculator=spk_ensemble model_dir=ensemble calculator.energy_unit=eV \
#     system.molecule_file=md_ethanol.xyz out=ensemble_md \
#     +dynamics/thermostat=langevin \
#     'dynamics.outputs=[uncertainty]' 'callbacks.hdf5.properties=[energy,uncertainty]' \
#     dynamics.n_steps=200 device=cpu seed=0 dynamics.progress=false \
#     > spk_md.log 2>&1

# %% [markdown]
# {class}`~schnetpack.dynamics.HDF5Loader` reads the trajectory file
# `ensemble_md/simulation.hdf5`, one entry per step. The cell prints the temperature
# and the force uncertainty of every 25th step:

# %%
import numpy as np

from schnetpack.dynamics import HDF5Loader

trajectory = HDF5Loader("ensemble_md/simulation.hdf5")
temperature = trajectory.get_temperature()
u_md = trajectory.get_property("uncertainty", atomistic=False)

print(f"{'step':>4s} {'T (K)':>6s} {'u_F (eV/Å)':>11s}")
for step in range(0, len(u_md), 25):
    print(f"{step:4d} {temperature[step]:6.0f} {u_md[step]:11.4f}")
print(f"u_F over the run: {u_md.min():.4f} to {u_md.max():.4f} eV/Å")

# %% [markdown]
# The uncertainty stays between 0.0048 and 0.0103 eV/Å, of the order of the force
# error of a single model on its test set: at 300 K the molecule stays among
# structures like those the models were trained on.
#
# ## In Python
#
# ### The members as one model
#
# {func}`spk.load_model <schnetpack.load_model>` reads each model folder, and
# {class}`~schnetpack.model.NNEnsemble` holds the five models and runs them on the
# same batch. Every property it collects comes back with a leading axis over the
# models, so the caller takes the mean, the spread or both. The batch holds the
# three conformers of ethanol (*anti* and the two mirror-image *gauche*
# conformers); {class}`~schnetpack.interfaces.ase_interface.AtomsConverter` builds
# it with the neighbor list of the models' cutoff of 5 Å.

# %%
from ase.io import read

import schnetpack as spk
from schnetpack.interfaces import AtomsConverter
from schnetpack.model import NNEnsemble
from schnetpack.uncertainty import AbsoluteUncertainty

members = [spk.load_model(f"ensemble/painn_{i}/best_model") for i in range(1, 6)]
ensemble = NNEnsemble(members, properties=["energy", "forces"])

conformers = read("ethanol_conformers.xyz", index=":")
converter = AtomsConverter(neighbor_list=spk.transform.MatScipyNeighborList(cutoff=5.0))
batch = converter(conformers)

predictions = {key: value.detach() for key, value in ensemble(batch).items()}
for key, value in predictions.items():
    print(f"{key:>6s} {tuple(value.shape)}")

# %% [markdown]
# Five models, three structures, 27 atoms in total.
# {class}`~schnetpack.uncertainty.AbsoluteUncertainty` computes $u_F$ from these
# predictions; `n_atoms` tells it which atoms belong to which structure:

# %%
u_direct = AbsoluteUncertainty()(predictions, batch[spk.properties.n_atoms])
print("u_F (eV/Å):", u_direct.numpy().round(4))

# %% [markdown]
# ### The ensemble as a calculator
#
# {class}`~schnetpack.dynamics.EnsembleCalculator` is the class behind
# `calculator=spk_ensemble`. It takes the folder of runs, as `model_dir` above, and
# returns the mean energy and forces, so the drivers of
# {mod}`schnetpack.dynamics` run on it as on a single model; it adds
# $u_F$ per structure under `uncertainty`. The models are in eV, the calculator's
# default unit, and
# {class}`~schnetpack.dynamics.BatchNeighborList` rebuilds the neighbor list when
# the atoms have moved. {func}`~schnetpack.interfaces.ase_interface.atoms_to_batch`
# makes the batch without neighbors, as the calculator builds them itself.

# %%
from schnetpack.dynamics import BatchNeighborList, EnsembleCalculator
from schnetpack.interfaces.ase_interface import atoms_to_batch

calculator = EnsembleCalculator(
    "ensemble",
    neighbor_list=BatchNeighborList(spk.transform.MatScipyNeighborList(cutoff=5.0)),
)
outputs = calculator(atoms_to_batch(conformers))
for key, value in outputs.items():
    print(f"{key:>11s} {tuple(value.shape)}")
print("u_F (eV/Å):", outputs["uncertainty"].numpy().round(4))

# %% tags=["remove-cell"]
# the calculator reports the number computed directly above
assert np.allclose(outputs["uncertainty"].numpy(), u_direct.numpy(), rtol=1e-4)

# %% [markdown]
# The calculator gives the same $u_F$ as the direct computation.
#
# ## Flag structures after a relaxation
#
# {class}`~schnetpack.dynamics.LBFGS` relaxes a batch of structures on the mean
# force of the ensemble as on any calculator. The cell below distorts five copies of
# each conformer with Gaussian noise of 0.1 Å on the positions, relaxes all 15
# together until the largest force is below 0.01 eV/Å, and flags every structure
# whose uncertainty at the end is more than five times the median of the batch.


# %%
from schnetpack.dynamics import LBFGS


def distort(structures, noise, n_copies, rng):
    # n_copies of every structure, each with Gaussian noise on its positions
    distorted = []
    for atoms in structures:
        for _ in range(n_copies):
            copy = atoms.copy()
            copy.positions += rng.normal(scale=noise, size=copy.positions.shape)
            distorted.append(copy)
    return distorted


start = atoms_to_batch(distort(conformers, 0.1, 5, np.random.default_rng(0)))
relaxed = LBFGS(calculator, fmax=0.01).run(start, 500)  # at most 500 steps

u_start = calculator(start)["uncertainty"].numpy()
final = calculator(relaxed)
u_end = final["uncertainty"].numpy()
energy = final["energy"].detach().numpy()
flagged = u_end > 5 * np.median(u_end)

print(f"{'structure':>9s} {'conformer':>9s} {'u_F start':>9s} {'u_F end':>8s}")
for i in range(len(u_end)):
    mark = "  <- flagged" if flagged[i] else ""
    print(f"{i:9d} {i // 5:9d} {u_start[i]:9.4f} {u_end[i]:8.4f}{mark}")

# %% [markdown]
# For 14 of the 15 structures the uncertainty falls by a factor of 7 to 180 while
# they relax: they come back to the minima of the conformers, which the models know
# well, and end at 0.0059 eV/Å (*anti*) or 0.0033 eV/Å (*gauche*), near the values
# of the undistorted conformers. Structure 8 ends at 37 times the median. It has
# converged too, so the optimizer gives no sign of trouble. Its covalent bonds (with
# the cutoffs of ASE's `natural_cutoffs`) against those of the conformer it started
# from, and its energy above the lowest copy of that conformer, show what happened:

# %%
from ase.neighborlist import NeighborList, natural_cutoffs

from schnetpack.interfaces.ase_interface import batch_to_atoms


def bonds(atoms):
    # the covalent bonds, as pairs of atom symbols and indices
    neighbors = NeighborList(
        natural_cutoffs(atoms), self_interaction=False, bothways=False
    )
    neighbors.update(atoms)
    symbols = atoms.get_chemical_symbols()
    return {
        (f"{symbols[i]}{i}", f"{symbols[j]}{j}")
        for i in range(len(atoms))
        for j in neighbors.get_neighbors(i)[0]
    }


relaxed_atoms = batch_to_atoms(relaxed)
for i in np.flatnonzero(flagged):
    conformer = i // 5
    reference, found = bonds(conformers[conformer]), bonds(relaxed_atoms[i])
    e_min = energy[5 * conformer : 5 * conformer + 5].min()
    print(
        f"structure {i}: broken {sorted(reference - found)}, new {sorted(found - reference)}"
    )
    print(
        f"{'':13s}{energy[i] - e_min:.2f} eV above the lowest copy of conformer {conformer}"
    )

# %% [markdown]
# With this seed the flagged structure lost a C–H bond and came to rest 0.44 eV
# above the lowest copy of its conformer, in a minimum of the mean force field that
# lies far from every training structure. With another seed a run may flag no structure,
# or several.
#
# ## Check the result
#
# The uncertainty is useful if it grows with the distance from the training data.
# The cell below distorts the *anti* conformer with noise of growing amplitude,
# 16 copies per amplitude, and computes $u_F$ of every copy.

# %%
import matplotlib.pyplot as plt

amplitudes = [0.0, 0.01, 0.02, 0.05, 0.075, 0.1, 0.15, 0.2]  # Å
rng = np.random.default_rng(0)
u_sweep = np.array(
    [
        calculator(atoms_to_batch(distort(conformers[:1], amplitude, 16, rng)))[
            "uncertainty"
        ].numpy()
        for amplitude in amplitudes
    ]
)  # (amplitude, copy)

fig, ax = plt.subplots(figsize=(5, 3))
for amplitude, u in zip(amplitudes, u_sweep):
    ax.scatter(np.full_like(u, amplitude), u, s=6, color="gray")
ax.plot(amplitudes, np.median(u_sweep, axis=1), marker="o", label="median of 16 copies")
ax.set(xlabel="noise amplitude (Å)", ylabel="$u_F$ (eV/Å)", yscale="log")
ax.legend()
plt.show()
print("median u_F (eV/Å):", np.median(u_sweep, axis=1).round(4))
ratio = u_sweep.max(axis=1) / u_sweep.min(axis=1)
print("largest / smallest u_F:", np.round(ratio).astype(int))

# %% [markdown]
# Up to 0.02 Å the median stays within 20 % of the 0.0049 eV/Å of the undistorted
# structure. Beyond that it grows with the amplitude, to 0.18 eV/Å at 0.1 Å and
# 1.9 eV/Å at 0.2 Å, so the uncertainty does follow the distance from the training
# data. The largest $u_F$ among the copies of one amplitude is up to about 4600 times
# the smallest: the uncertainty of a single structure ranks it roughly, not exactly.
#
# In ASE, {class}`~schnetpack.interfaces.ase_interface.SpkEnsembleCalculator` runs
# the same models and reports the same $u_F$ for one structure at a time.
#
# ## Next
#
# - Calculator presets, the other uncertainty measures and their weights:
#   [Reference: Dynamics](../reference/dynamics.md)
# - Thermostats, trajectories and relaxations with a single model:
#   [Molecular dynamics and relaxation](molecular_dynamics.py)
# - The models in ASE and LAMMPS:
#   [Use a trained model: predict, ASE, LAMMPS](trained_model.md)
# - A calculator or an uncertainty measure of your own:
#   [Dynamics](../design/dynamics.py)
