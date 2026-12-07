# %% [markdown]
# # Molecular dynamics in SchNetPack
#
# The [force field tutorial](force_fields.py) trained a model on forces and ran
# molecular dynamics (MD) with it through ASE. SchNetPack also runs MD itself, with
# {class}`~schnetpack.dynamics.MolecularDynamics` in `schnetpack.dynamics`
# ([API](../api/dynamics.rst)). It keeps the whole simulation in PyTorch tensors, so it
#
# - runs on a GPU and moves many molecules, or the beads of a ring polymer, with one
#   model call per step,
# - offers thermostats, barostats and ring-polymer MD,
# - shares its calculators, neighbor list and hooks with batch-wise relaxation and
#   sampling.
#
# This page sets up a simulation of ethanol piece by piece, adds a thermostat, a
# trajectory file and checkpoints, reads the results, and then runs ring-polymer MD
# and MD through ASE. The [MD command line guide](../guides/md_cli.md) runs the same
# simulations from config files with `spk md`. Coming from SchNetPack 2's
# `schnetpack.md`? The [migration page](../migrating_md.md) sets each old run next to
# its new form.

# %%
import os
import tempfile
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from ase.io import read, write

import schnetpack as spk
from schnetpack import properties

# the example model is a pickled file saved by an older SchNetPack, which warns
# about it on loading; `spk.load_model` loads such files as well as model folders
warnings.filterwarnings("ignore", message="Model was saved without version")

torch.manual_seed(0)

# everything this page writes goes here; use a directory of your own instead
workdir = tempfile.mkdtemp()

# %% [markdown]
# ## Model and structure
#
# No training on this page: it uses a converged PaiNN model of ethanol and an
# ethanol structure, both shipped with SchNetPack's tests. The model predicts
# energies in kcal/mol from positions in Å. Its cutoff sets the neighbor list we
# need below.

# %%
model_path = "../../tests/testdata/md_ethanol.model"
molecule_path = "../../tests/testdata/md_ethanol.xyz"

model = spk.load_model(model_path)
cutoff = model.representation.cutoff.item()  # Angstrom
print(f"{type(model.representation).__name__}, cutoff {cutoff} Å")

molecule = read(molecule_path)
print(molecule.get_chemical_formula())

# %% [markdown]
# ## The pieces of a simulation
#
# An MD code keeps track of the positions $\mathbf{R}$ and momenta $\mathbf{p}$ of
# all nuclei. In every step it computes the forces $\mathbf{F}$ and uses them to
# integrate Newton's equations of motion. In SchNetPack three objects share this
# work:
#
# - the **batch** holds the state: atom types, positions, cells, masses and momenta,
#   the same dictionary of tensors a data loader yields;
# - the **calculator** computes energies and forces for the current positions,
#   here with the trained model;
# - the **driver**, `MolecularDynamics`, moves the batch forward in time steps,
#   calling the calculator once per step.
#
# Everything is in ASE's units: positions in Å, energies in eV, masses in amu.
# Time steps and time constants are given in fs, temperatures in K.
#
# ### The state: a batch
#
# `atoms_to_batch` turns ASE `Atoms` into a batch. A list of structures gives one
# batch in which the atoms of all structures follow each other, so structures of
# different size need no padding. We keep the state in float64; the calculator
# runs the model in its own precision.

# %%
from schnetpack.interfaces.ase_interface import atoms_to_batch

batch = atoms_to_batch(molecule, dtype=torch.float64)
print(sorted(batch))

# %% [markdown]
# The batch has masses but no momenta yet, so the molecule would start at rest.
# {func}`~schnetpack.dynamics.maxwell_boltzmann` draws momenta from the
# Maxwell–Boltzmann distribution at a temperature in K. It removes the motion of
# the centre of mass, here also the overall rotation, and `exact=True` rescales the
# momenta so that every structure starts exactly at the temperature.

# %%
from schnetpack.dynamics import maxwell_boltzmann

temperature = 300.0  # K

batch = maxwell_boltzmann(batch, temperature, exact=True, remove_rotation=True)

# %% [markdown]
# ### Calculator
#
# The calculator connects the model to the driver. It needs a neighbor list first.
# {class}`~schnetpack.dynamics.BatchNeighborList` wraps any SchNetPack neighbor list
# transform. It adds a skin to the cutoff and only rebuilds the list of a structure
# after one of its atoms has moved far enough to cross it.
#
# {class}`~schnetpack.dynamics.ForceCalculator` loads the model from its file and
# runs it in the given precision and on the given device; single precision is
# enough for MD with this model. It needs the units the model works in, energies
# in kcal/mol and positions in Å (the default; write `"Angstrom"` or `"Ang"`, since
# `"A"` would mean ampere), and converts the model's outputs to eV and Å. The
# energies include the model's mean energy per atom (its `AddOffsets`), so they
# match `spk predict` and ASE.

# %%
from schnetpack.dynamics import BatchNeighborList, ForceCalculator

device = "cuda" if torch.cuda.is_available() else "cpu"

calculator = ForceCalculator(
    model_path,
    energy_unit="kcal/mol",
    neighbor_list=BatchNeighborList(
        spk.transform.MatScipyNeighborList(cutoff=cutoff),
        cutoff_skin=2.0,  # Angstrom
    ),
    device=device,
    dtype=torch.float32,
)

# %% [markdown]
# ### Driver
#
# {class}`~schnetpack.dynamics.MolecularDynamics` integrates the equations of motion
# with velocity Verlet steps of a fixed length; 0.5 fs is small enough for the fast
# O–H and C–H vibrations of ethanol. Without a thermostat it keeps the total energy
# constant (an $NVE$ simulation).
#
# `run` takes a batch and a number of steps and returns the batch after the last
# step, with the momenta, the energy and forces of that step, and the step count.
# Running the returned batch again continues the trajectory: two runs of 100 steps
# are one run of 200. 100 steps of 0.5 fs are 50 fs. `spk.dynamics.temperature`
# computes the temperature of every structure from the momenta of a batch.

# %%
from schnetpack.dynamics import MolecularDynamics


def batch_temperature(batch):
    """The temperature of every structure in a batch, in K."""
    return spk.dynamics.temperature(
        batch[properties.momenta],
        batch[properties.masses],
        batch[properties.idx_m],
        batch[properties.n_atoms],
    )


md = MolecularDynamics(calculator, time_step=0.5)  # fs

batch = md.run(batch, 100)
batch = md.run(batch, 100)
print("steps:", batch[md.step_key].item())
print(f"temperature: {batch_temperature(batch).item():.0f} K")

# %% [markdown]
# This run kept no record of what happened. A thermostat changes the dynamics, and
# hooks record it.
#
# ## Thermostat and hooks
#
# ### Thermostat
#
# A thermostat keeps the temperature close to that of a heat bath. The number of
# particles $N$, the volume $V$ and the mean temperature $T$ stay constant, so this
# is called an $NVT$ or canonical simulation. The driver calls the thermostat on the
# momenta before and after every step.
# {class}`~schnetpack.dynamics.LangevinThermostat` takes the bath temperature in K
# and a time constant in fs, which sets how fast it pulls the system towards the
# bath temperature. 100 fs is short, which speeds up equilibration.
# `schnetpack.dynamics` also has the Berendsen, Nosé–Hoover chain
# ({class}`~schnetpack.dynamics.NHCThermostat`) and GLE thermostats.
#
# A stochastic thermostat draws its noise from the driver's own random generator,
# seeded with `seed`.

# %%
from schnetpack.dynamics import LangevinThermostat

thermostat = LangevinThermostat(temperature, time_constant=100.0)  # K, fs

# %% [markdown]
# ### Hooks
#
# A hook is called by the driver at fixed points of a run: once at its start and
# end, and before and after every step. It can change the batch, e.g. to wrap atoms
# back into their cell (`WrapPositions`), or record it. We add three that record:
#
# - {class}`~schnetpack.dynamics.TrajectoryWriter` writes the trajectory to an HDF5
#   file: positions, velocities and the properties listed, here the energy. It
#   holds `buffer_size` entries in memory between writes, and `every_n_steps` sets
#   how often it records.
# - {class}`~schnetpack.dynamics.Checkpoint` saves the batch every `every_n_steps`
#   steps and at the end of the run, so the simulation can be continued after a
#   crash or used as the start of another run.
# - {class}`~schnetpack.dynamics.TensorBoardLogger` logs the energies and the
#   temperature, and for constant-pressure runs the pressure and volume, to watch
#   a running simulation with `tensorboard --logdir=<log directory>`.

# %%
from schnetpack.dynamics import Checkpoint, TensorBoardLogger, TrajectoryWriter

log_file = os.path.join(workdir, "simulation.hdf5")
checkpoint_file = os.path.join(workdir, "simulation.chk")

hooks = [
    TrajectoryWriter(log_file, every_n_steps=1, properties=[properties.energy]),
    Checkpoint(checkpoint_file, every_n_steps=100),
    TensorBoardLogger(os.path.join(workdir, "logs"), every_n_steps=100),
]

# %% [markdown]
# ### Running with a thermostat and hooks
#
# A new driver with the thermostat and the hooks starts from a fresh batch, since
# the trajectory file should start at step 0. 2000 steps are 1 ps.

# %%
md = MolecularDynamics(
    calculator, time_step=0.5, thermostat=thermostat, hooks=hooks, seed=0
)

start = maxwell_boltzmann(
    atoms_to_batch(molecule, dtype=torch.float64),
    temperature,
    exact=True,
    remove_rotation=True,
)
batch = md.run(start, 2000)

print(sorted(os.listdir(workdir)))

# %% [markdown]
# ## Restarting a simulation
#
# A checkpoint is the batch, saved with `torch.save` and read back with
# {func}`~schnetpack.dynamics.load_checkpoint`. It holds the step count and the
# state of the random generator, so the same driver continues the run as if it had
# never stopped. The trajectory writer sees a batch that has already run and
# appends to its file, which now holds 2200 steps.

# %%
from schnetpack.dynamics import load_checkpoint

batch = load_checkpoint(checkpoint_file)
print("restarting at step", batch[md.step_key].item())

batch = md.run(batch, 200)

# %% [markdown]
# To take only the structures, masses and momenta, e.g. to start a production run
# from an equilibrated structure with a different thermostat, load the checkpoint
# with `load_checkpoint(checkpoint_file, extended=False)`.

# %% [markdown]
# ## Reading the trajectory
#
# {class}`~schnetpack.dynamics.HDF5Loader` reads the trajectory file. Its
# `properties` holds everything the file contains, in Å, eV and fs.

# %%
from schnetpack.dynamics import HDF5Loader

data = HDF5Loader(log_file)
print(list(data.properties))
print("entries:", data.entries)

# %% [markdown]
# Most keys are the standard SchNetPack
# [batch keys](../concepts/glossary.md#batch-keys). The energy is there twice:
# `energy_system` is stored with the positions, and `energy` is the property the
# writer was asked for; both are the model's potential energy in eV. `get_property`
# reads any of them.
# It needs to know whether the property is per atom (`atomistic=True`, e.g. forces)
# or per molecule (e.g. energies). Helpers such as `get_potential_energy`,
# `get_kinetic_energy` and `get_temperature` compute common quantities.
#
# The temperature of the run, with the bath temperature as a dotted line. A single
# molecule of 9 atoms has few degrees of freedom, so its temperature fluctuates
# strongly, and its running mean approaches 300 K only slowly.

# %%
temperature_trace = data.get_temperature()  # K
running_mean = np.cumsum(temperature_trace) / np.arange(1, data.entries + 1)
time = np.arange(1, data.entries + 1) * data.time_step  # fs

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(time, temperature_trace, lw=0.8, label="instantaneous")
ax.plot(time, running_mean, label="running mean")
ax.axhline(temperature, color="k", ls=":", lw=1)
ax.set_xlabel("time (fs)")
ax.set_ylabel("temperature (K)")
ax.legend()
plt.show()

# %% [markdown]
# The first part of a trajectory is equilibration, and averages should leave it
# out. `skip_initial` drops that many entries when loading. How long equilibration
# takes depends on the system and the thermostat; here we drop the first 500 steps
# (250 fs). Over a run this short, the mean temperature still scatters by a few tens
# of kelvin around 300 K.

# %%
equilibrated = HDF5Loader(log_file, skip_initial=500)
print("entries:", equilibrated.entries)
print(f"mean temperature: {equilibrated.get_temperature().mean():.0f} K")

# %% [markdown]
# ### Structures
#
# `convert_to_atoms` returns the trajectory as a list of ASE `Atoms`, which ASE can
# write to any of its file formats:

# %%
trajectory = data.convert_to_atoms()
write(os.path.join(workdir, "trajectory.xyz"), trajectory)
print(len(trajectory), "structures")

# %% [markdown]
# ### Vibrational spectrum
#
# `schnetpack.dynamics` computes vibrational spectra from a trajectory:
# {class}`~schnetpack.dynamics.PowerSpectrum` from the velocities, and `IRSpectrum`
# and `RamanSpectrum` for models that also predict dipole moments or
# polarizabilities. A power spectrum is the vibrational density of states. It shows
# every mode that *can* appear in an IR or Raman spectrum, but not which ones do, or
# how strongly.
#
# `resolution` is the number of time lags of the velocity autocorrelation. More
# lags give sharper peaks but need a longer trajectory. Ours is under 1 ps, so the
# peaks are broad.

# %%
from schnetpack.dynamics import PowerSpectrum

spectrum = PowerSpectrum(equilibrated, resolution=512)
spectrum.compute_spectrum(molecule_idx=0)
frequencies, intensities = spectrum.get_spectrum()

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(frequencies, intensities)
ax.set_xlim(0, 4000)
ax.set_ylim(0)
ax.set_xlabel("wavenumber (cm$^{-1}$)")
ax.set_ylabel("intensity (a.u.)")
plt.show()

# %% [markdown]
# The bands are those expected for ethanol (compare an
# [IR absorption table](https://chem.libretexts.org/Ancillary_Materials/Reference/Reference_Tables/Spectroscopic_Parameters/Infrared_Spectroscopy_Absorption_Table)):
# the O–H stretch near 3700 cm⁻¹, the C–H stretches around 3000 cm⁻¹ and the
# bending modes around 1400 cm⁻¹. A spectrum like this is a quick check of a
# machine-learned potential.
#
# ## Ring-polymer MD
#
# Classical MD treats the nuclei as point particles and misses nuclear quantum
# effects such as zero-point energy. Ring-polymer MD (RPMD) recovers part of them.
# Each atom is replaced by several copies, called beads, that are joined by
# harmonic springs into a ring. This is a discretised path integral: the more
# beads, the closer the result to quantum mechanics.
#
# RPMD needs a model evaluation for every bead in every step, which makes cheap
# machine-learned potentials a good fit. The beads are copies of the structures in
# one batch, so one model call computes all of them. Compared to classical MD, two
# things change:
#
# - {func}`~schnetpack.dynamics.ring_polymer` copies the batch into beads,
# - the driver gets `n_beads`, which adds the springs to its step.
#
# We use 4 beads to keep the run short; converged results need more.
# `maxwell_boltzmann` draws each bead on its own, and in equilibrium the beads are
# at `n_beads` times the temperature, so we draw them there.

# %%
from schnetpack.dynamics import ring_polymer

n_beads = 4

beads = ring_polymer(atoms_to_batch(molecule, dtype=torch.float64), n_beads)
beads = maxwell_boltzmann(beads, n_beads * temperature)

# %% [markdown]
# The springs are as stiff as the temperature of the ring polymer sets them;
# by default it is the thermostat's. RPMD needs a smaller time step than classical
# MD to stay stable. On a ring polymer, `LangevinThermostat` acts on the normal
# modes of the ring: it is the PILE-L thermostat. `centroid="global"` makes it
# PILE-G, and `centroid=None` TRPMD; `NHCThermostat` and `GLEThermostat` have
# ring-polymer forms too ([API](../api/dynamics.rst)).

# %%
rpmd_log_file = os.path.join(workdir, "rpmd.hdf5")

rpmd = MolecularDynamics(
    calculator,
    time_step=0.25,  # fs
    thermostat=LangevinThermostat(temperature, time_constant=100.0),
    n_beads=n_beads,
    hooks=[TrajectoryWriter(rpmd_log_file, properties=[properties.energy])],
    seed=0,
)

# %% [markdown]
# 800 steps of 0.25 fs are 200 fs.

# %%
beads = rpmd.run(beads, 800)

# %% [markdown]
# For a ring polymer, `HDF5Loader` returns the centroid, the mean over all beads,
# unless `replica_idx` selects a bead. We skip the first 50 fs.
#
# Two quantum effects are visible even with 4 beads. The mean potential energy is
# higher than in classical MD at the same temperature: this is part of the
# zero-point energy. And the beads of an atom spread out around their centroid,
# the lighter the atom the more: hydrogen is far more delocalised than carbon or
# oxygen.

# %%
rpmd_data = HDF5Loader(rpmd_log_file, skip_initial=200)

# potential energy of every bead, averaged over beads and steps, in eV
rpmd_energy = np.mean(
    [rpmd_data.get_potential_energy(replica_idx=k) for k in range(n_beads)]
)
classical_energy = equilibrated.get_potential_energy().mean()
print(
    "mean potential energy, RPMD - classical MD: "
    f"{rpmd_energy - classical_energy:.2f} eV"
)

# distance of every bead from its centroid, in Angstrom
positions = np.stack([rpmd_data.get_positions(replica_idx=k) for k in range(n_beads)])
spread = np.linalg.norm(positions - positions.mean(axis=0), axis=-1)
spread = spread.mean(axis=(0, 1))

symbols = np.array(molecule.get_chemical_symbols())
for element in ["H", "C", "O"]:
    print(f"mean bead spread {element}: {spread[symbols == element].mean():.3f} Å")

# %% [markdown]
# Over long runs, RPMD also shifts vibrational bands: the O–H and C–H stretches
# move to lower wavenumbers and closer to experiment. Power spectra of RPMD
# trajectories are computed exactly as above.
#
# ## MD with ASE
#
# {class}`~schnetpack.interfaces.ase_interface.SpkCalculator` is an ASE calculator
# for one structure at a time, so every ASE method runs on a SchNetPack model. It
# builds the neighbor list for each structure and converts the model's units to
# ASE's eV and Å. Here it relaxes the molecule with ASE's `QuasiNewton`, computes
# its normal modes with `Vibrations`, and drives ASE's Langevin dynamics at 300 K
# for 500 steps of 0.5 fs. Relaxation and normal modes need double precision.

# %%
from ase import units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import QuasiNewton
from ase.vibrations import Vibrations

atoms = molecule.copy()
atoms.calc = spk.interfaces.SpkCalculator(
    model=model_path,
    neighbor_list=spk.transform.MatScipyNeighborList(cutoff=cutoff),
    energy_unit="kcal/mol",
    position_unit="Angstrom",
    device=device,
    dtype=torch.float64,
)

QuasiNewton(atoms, logfile=None).run(fmax=1e-4)  # eV/Angstrom

vibrations = Vibrations(atoms, name=os.path.join(workdir, "vibrations"))
vibrations.run()
wavenumbers = vibrations.get_frequencies()[6:].real  # cm^-1, rotations dropped
print("highest normal modes (cm⁻¹):", np.round(wavenumbers[-3:]))

rng = np.random.default_rng(0)
MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=rng)
dynamics = Langevin(
    atoms,
    timestep=0.5 * units.fs,
    temperature_K=temperature,
    friction=0.01 / units.fs,
    rng=rng,
)

ase_temperatures = []
dynamics.attach(lambda: ase_temperatures.append(atoms.get_temperature()), interval=10)
dynamics.run(500)
print(f"mean temperature: {np.mean(ase_temperatures):.0f} K")

# %% [markdown]
# ASE is the simpler route for a single structure, and it offers ASE's whole set of
# integrators, optimizers and analysis tools. `MolecularDynamics` is the one for
# GPUs, many molecules or beads at once, ring-polymer MD and custom hooks.
#
# ## Summary
#
# A simulation in SchNetPack is a batch, a `ForceCalculator` and a
# `MolecularDynamics` driver. Thermostats and barostats are arguments of the
# driver, hooks write the trajectory and checkpoints, and `HDF5Loader` reads the
# trajectory back for analysis. Ring-polymer MD needs only `ring_polymer` and
# `n_beads`. For routine runs, the [`spk md` command line](../guides/md_cli.md) sets
# all of this up from config files.
