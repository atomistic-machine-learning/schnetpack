# %% [markdown]
# # Molecular dynamics and relaxation
#
# After this page you have run molecular dynamics (MD) of ethanol at constant
# temperature with a trained model, once with the `spk md` command and once in
# Python, read the trajectory back, continued the run from a checkpoint, and relaxed
# a batch of structures; every command and cell below ran on a CPU when these docs
# were built. For one structure in ASE, or a large system in LAMMPS, see
# [Use a trained model: predict, ASE, LAMMPS](trained_model.md).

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
# ## The model and the structure
#
# The model is a model folder that ships in the SchNetPack repository,
# `examples/trained_models/rmd17_ethanol/painn_1/best_model`: a small PaiNN with 32
# features per atom, trained on 950 ethanol structures of the rMD17 dataset with
# the energies converted to eV and the forces to eV/Å. So the model predicts
# energies in eV from positions in Å. It was trained on a GPU with this command:
#
# ```bash
# spk train experiment=rmd17 data.molecule=ethanol seed=1 \
#     model.representation.n_atom_basis=32 trainer.max_epochs=1000 data.num_test=1000 \
#     'data.dataset.property_units={energy: eV, forces: eV/Ang}'
# ```
#
# The structures are ethanol molecules from SchNetPack's tests. The cell copies the
# model and the structures into a new folder, where everything this page writes
# goes.

# %%
import os
import shutil
import tempfile

from ase.io import read

import schnetpack as spk
from schnetpack import properties

workdir = tempfile.mkdtemp()
shutil.copytree(
    "../../examples/trained_models/rmd17_ethanol/painn_1/best_model",
    os.path.join(workdir, "ethanol_model"),
)
for name in ("md_ethanol.xyz", "ethanol_conformers.xyz"):
    shutil.copy(f"../../tests/testdata/{name}", workdir)
os.chdir(workdir)

model = spk.load_model("ethanol_model")
cutoff = model.representation.cutoff.item()  # Angstrom
print(f"{type(model.representation).__name__}, cutoff {cutoff} Å")

molecule = read("md_ethanol.xyz")
print(molecule.get_chemical_formula())

# %% [markdown]
# ## With spk
#
# `spk md` runs MD of every structure in `system.molecule_file` with the model in
# `model_dir` and writes everything into the folder `out`. A *thermostat* keeps the
# temperature close to that of a heat bath; `+dynamics/thermostat=langevin` adds a
# Langevin thermostat at 300 K, which pulls the temperature towards the bath with a
# time constant of 100 fs. The run takes 1000 steps of 0.5 fs, 500 fs in all, and
# starts from momenta drawn at 300 K.
#
# `spk md` assumes that the model works in kcal/mol unless `calculator.energy_unit`
# says otherwise. Without `calculator.energy_unit=eV` this model would run with
# forces 23 times too small, and no error would tell you; the units of each stage
# are in [Batch keys and units](../reference/batch_keys.md#units).
#
# The first two lines are the command to type in a terminal. The third line is for
# the docs build: the CPU, a fixed seed, and the model run as it is instead of
# compiled. `spk md` compiles the model by default, which needs PyTorch 2.14 or
# newer (the `compile` extra); `calculator.compile=false` runs it on older
# versions too. The fourth line sends the output to a file.

# %% language="bash"
# spk md model_dir=ethanol_model system.molecule_file=md_ethanol.xyz out=nvt \
#     calculator.energy_unit=eV dynamics.n_steps=1000 +dynamics/thermostat=langevin \
#     device=cpu seed=0 calculator.compile=false \
#     > nvt.log 2>&1

# %%
# !ls -A nvt

# %% [markdown]
# `simulation.hdf5` is the trajectory: positions, velocities and the energy after
# every step, in Å, eV and fs. `checkpoint.chk` is the state of the run, saved every
# 10 steps and at the end. `logs` holds TensorBoard logs of the energies and the
# temperature, `md.log` the log, and `.hydra/config.yaml` the complete config of
# the run, its seed included.
#
# The checkpoint holds the structures, the momenta, the step count, the state of
# the thermostat and that of the random generator, so `restart=` continues the run
# as if it had never stopped. `load_config=` takes the config of the earlier run,
# so only what changes goes on the command line. 200 more steps into a new folder:

# %% language="bash"
# spk md out=nvt2 load_config=nvt/.hydra/config.yaml restart=nvt/checkpoint.chk \
#     dynamics.n_steps=200 > nvt2.log 2>&1

# %% [markdown]
# A new run that starts from the structures and momenta of a checkpoint is under
# [Checkpoints](../reference/dynamics.md#checkpoints) in Reference: Dynamics.
#
# ## In Python
#
# The cells below build the run that `nvt/.hydra/config.yaml` describes, without
# the TensorBoard logs. Three objects share the work: the *batch* holds the state
# (atom types, positions, masses, momenta), the same dictionary of tensors a data
# loader yields; the *calculator* computes energies and forces for the current
# positions with the model; the *driver* moves the batch forward in time, with one
# calculator call per step. The driver works in Å, eV and amu, with time steps and
# time constants in fs and temperatures in K.
#
# {func}`~schnetpack.interfaces.ase_interface.atoms_to_batch` turns the ASE
# structure into a batch. {func}`~schnetpack.dynamics.maxwell_boltzmann` draws
# momenta at 300 K, removes the motion and the rotation of the whole molecule, and
# with `exact=True` rescales the momenta so that the molecule starts at exactly
# 300 K, as `spk md` does.

# %%
import torch

from schnetpack.dynamics import maxwell_boltzmann
from schnetpack.interfaces.ase_interface import atoms_to_batch

torch.manual_seed(0)
temperature = 300.0  # K

start = atoms_to_batch(molecule, dtype=torch.float64)
start = maxwell_boltzmann(start, temperature, exact=True, remove_rotation=True)
print(sorted(start))

# %% [markdown]
# {class}`~schnetpack.dynamics.ForceCalculator` loads the model folder and runs the
# model in single precision. `energy_unit` is the unit the model works in; the
# calculator converts the energy and forces to eV and eV/Å, and here there is
# nothing to convert. Its *neighbor list*, the atoms within the cutoff of each
# atom, comes from {class}`~schnetpack.dynamics.BatchNeighborList`: it builds the
# list out to the cutoff plus a skin of 2 Å and rebuilds it for a structure only
# after one of its atoms has moved half the skin.

# %%
from schnetpack.dynamics import BatchNeighborList, ForceCalculator

calculator = ForceCalculator(
    "ethanol_model",
    energy_unit="eV",
    neighbor_list=BatchNeighborList(
        spk.transform.MatScipyNeighborList(cutoff=cutoff), cutoff_skin=2.0
    ),
    device="cuda" if torch.cuda.is_available() else "cpu",
    dtype=torch.float32,
)

# %% [markdown]
# {class}`~schnetpack.dynamics.MolecularDynamics` integrates the equations of
# motion with velocity Verlet steps of 0.5 fs. The thermostat is an argument of the
# driver; {class}`~schnetpack.dynamics.LangevinThermostat` takes the bath
# temperature in K and the time constant in fs, and draws its noise from the
# driver's random generator, seeded with `seed`. *Hooks* run at fixed points of a
# run: {class}`~schnetpack.dynamics.TrajectoryWriter` writes the positions,
# velocities and the energy after every step, and
# {class}`~schnetpack.dynamics.Checkpoint` saves the batch every 10 steps and at
# the end. `run` returns the batch after the last step.

# %%
from schnetpack.dynamics import (
    Checkpoint,
    LangevinThermostat,
    MolecularDynamics,
    TrajectoryWriter,
)

md = MolecularDynamics(
    calculator,
    time_step=0.5,  # fs
    thermostat=LangevinThermostat(temperature, time_constant=100.0),  # K, fs
    hooks=[
        TrajectoryWriter("simulation.hdf5", properties=[properties.energy]),
        Checkpoint("checkpoint.chk", every_n_steps=10),
    ],
    seed=0,
)
batch = md.run(start, 1000)
print("step", batch[md.step_key].item())

# %% [markdown]
# {func}`~schnetpack.dynamics.load_checkpoint` reads the checkpoint back, and the
# same driver continues the run; the trajectory writer sees a batch that has
# already run and appends to its file.

# %%
from schnetpack.dynamics import load_checkpoint

batch = load_checkpoint("checkpoint.chk")
batch = md.run(batch, 200)
print("step", batch[md.step_key].item())

# %% [markdown]
# ## Check the result
#
# Without a thermostat the driver keeps the total energy, kinetic plus potential,
# constant. A change that is small against the kinetic energy shows that the time
# step is small enough and the forces are the gradient of the energy. A run of zero
# steps only computes the energy and forces of the start; then 200 steps follow.


# %%
from schnetpack.dynamics import kinetic_energy


def kinetic_and_total(batch):
    """Kinetic and total energy of the first structure, in eV."""
    kinetic = kinetic_energy(
        batch[properties.momenta],
        batch[properties.masses],
        batch[properties.idx_m],
        len(batch[properties.n_atoms]),
    )
    return kinetic[0].item(), (kinetic + batch[properties.energy])[0].item()


nve = MolecularDynamics(calculator, time_step=0.5)
batch = nve.run(start, 0)
kinetic_start, total_start = kinetic_and_total(batch)
batch = nve.run(batch, 200)
change = kinetic_and_total(batch)[1] - total_start
print(f"kinetic energy at the start {kinetic_start:.3f} eV")
print(f"total energy changed by {change:.1e} eV")

# %% [markdown]
# {class}`~schnetpack.dynamics.HDF5Loader` reads a trajectory file into NumPy
# arrays in Å, eV and fs. The cell reads the temperature after every step from the
# Python run and from the spk run with its continuation in `nvt2`. Both runs drew
# their momenta and the thermostat noise from seed 0 and took the same steps, so
# the two files hold the same numbers, the continuation from the checkpoint
# included.

# %%
import matplotlib.pyplot as plt
import numpy as np

from schnetpack.dynamics import HDF5Loader

spk_run = [HDF5Loader("nvt/simulation.hdf5"), HDF5Loader("nvt2/simulation.hdf5")]
spk_temperatures = np.concatenate([data.get_temperature() for data in spk_run])
python_temperatures = HDF5Loader("simulation.hdf5").get_temperature()
difference = np.abs(spk_temperatures - python_temperatures).max()
print(f"{len(spk_temperatures)} steps, largest difference {difference} K")

# %% tags=["remove-cell"]
assert difference == 0.0

# %% [markdown]
# The plot shows this temperature with the bath temperature as a dotted line. In
# the first few fs part of the kinetic energy of the start goes into stretching and
# bending the bonds, so the temperature drops; the thermostat brings it up to the
# bath within about 200 fs. A single molecule of 9 atoms has few degrees of
# freedom, so its temperature fluctuates strongly around that of the bath; its mean
# after the first 200 fs is in the title.

# %%
time = np.arange(1, len(spk_temperatures) + 1) * spk_run[0].time_step  # fs

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(time, spk_temperatures, lw=0.8)
ax.axhline(temperature, color="k", ls=":", lw=1)
ax.set_title(f"mean after 200 fs: {spk_temperatures[time > 200].mean():.0f} K")
ax.set(xlabel="time (fs)", ylabel="temperature (K)")
plt.show()

# %% [markdown]
# ## Relax a batch of structures
#
# Relaxation has no `spk` command; it runs in Python with the calculator from
# above. The structures are three conformers of ethanol, each in four copies with
# Gaussian noise of 0.05 Å on every atom, twelve structures in one batch.

# %%
conformers = read("ethanol_conformers.xyz", index=":")

rng = np.random.default_rng(0)
structures = []
for _ in range(4):
    for conformer in conformers:
        atoms = conformer.copy()
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        structures.append(atoms)

noisy = atoms_to_batch(structures)

# %% [markdown]
# {class}`~schnetpack.dynamics.LBFGS` steps every structure on its own, with one
# history and one step length per structure and one model call per step for all of
# them. `run` stops once the largest force on any atom of every structure is below
# `fmax`, in the unit of the calculator's forces (eV/Å), or after the given number
# of steps; a structure that has converged stops moving while the others go on.

# %%
from schnetpack.dynamics import LBFGS

relaxed = LBFGS(calculator, fmax=0.001).run(noisy, 1000)

# %% [markdown]
# `run` does not say whether it stopped at the step limit, so the cell computes the
# largest force on an atom of every structure:

# %%
forces = calculator.forces(relaxed).detach().norm(dim=-1)
max_force = forces.new_zeros(len(structures)).scatter_reduce(
    0, relaxed[properties.idx_m], forces, "amax"
)
print("largest force per structure (eV/Å):", max_force.cpu().numpy().round(4))

# %% [markdown]
# The four copies of a conformer should end in the same minimum. Their energies
# from `calculator.energy`, in eV, agree:

# %%
energies = calculator.energy(relaxed).detach().cpu().numpy()
print("copies of conformer 0:", np.round(energies[0::3], 5), "eV")

# %% [markdown]
# {func}`~schnetpack.interfaces.ase_interface.batch_to_atoms` turns the result back
# into ASE structures, for example to write them to a file with `ase.io.write`.

# %%
from schnetpack.interfaces.ase_interface import batch_to_atoms

relaxed_atoms = batch_to_atoms(relaxed)
print(len(relaxed_atoms), relaxed_atoms[0].get_chemical_formula())

# %% [markdown]
# ## Next
#
# - Thermostats, barostats, ring polymers, the trajectory file and every key of
#   `spk md`: [Reference: Dynamics](../reference/dynamics.md)
# - The model in ASE, in LAMMPS, or on a database:
#   [Use a trained model: predict, ASE, LAMMPS](trained_model.md)
# - Several models as one, and where they disagree:
#   [Ensembles and uncertainty](ensembles.py)
# - How the drivers are built, and hooks of your own:
#   [Dynamics](../design/dynamics.py)
# - Runs of `schnetpack.md` from SchNetPack 2 in the new form:
#   [Porting MD from 2.x](../migrating/md.md)
