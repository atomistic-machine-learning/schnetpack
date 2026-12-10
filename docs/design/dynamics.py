# %% [markdown]
# # Dynamics: how the engine is built and the contract of each part
#
# This page is for readers who steer or replace a piece of molecular dynamics (MD),
# relaxation or sampling. It says how `schnetpack.dynamics`, called the dynamics engine
# in these docs, is built, and what a class of your own has to provide in each place:
# a hook, a guidance term, a model or calculator, a thermostat, a step rule and a
# structure provider. You need
# [Molecular dynamics and relaxation](../examples/molecular_dynamics.py). Every cell
# below ran on a CPU when these docs were built. The classes that ship for each place
# are the tables of [Reference: Dynamics](../reference/dynamics.md).

# %% tags=["remove-cell"]
# Settings of the docs build, set before torch is imported; not shown on the page.
import os
import sys

os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # a CPU on every build machine
os.environ["OMP_NUM_THREADS"] = "1"  # one thread: reproducible on any core count
for name in ("FORCE_COLOR", "CLICOLOR", "CLICOLOR_FORCE"):  # no colour codes
    os.environ.pop(name, None)

# %% [markdown]
# ## How it is built
#
# A **driver** is the object that owns a step loop. Every driver is a
# {class}`~schnetpack.dynamics.Dynamics`, built from a calculator that runs the
# model, an optional source of starting structures with an optional prior, and a list
# of hooks:
#
# ```python
# Dynamics(calculator, structures=None, prior=None, hooks=())
# ```
#
# Its loop is the same in every driver, so the hooks run at the same points
# everywhere:
#
# ```python
# self.start_run(batch)                              # hook.start
# for i in range(n_steps):
#     batch = self.before_step(batch, i, n_steps)    # hook.before_step
#     batch = <one step of the driver>
#     batch = self.after_step(batch, i + 1, n_steps) # hook.after_step
# self.end_run(batch)                                # hook.end, also after an early stop
# ```
#
# The drivers differ in what a step does, which calculator they take and when they
# stop:
#
# | Driver | A step | Calculator | Stops |
# |---|---|---|---|
# | {class}`~schnetpack.dynamics.MolecularDynamics` | velocity Verlet on positions and momenta, with a thermostat and a barostat | physical `ForceCalculator` | after `n_steps` |
# | {class}`~schnetpack.dynamics.LBFGS`, {class}`~schnetpack.dynamics.GradientDescent` | a step along the force; with `relax_cell` also the cell | physical or pseudo-force `ForceCalculator` | once the largest force in every structure is below `fmax`, or after `n_steps` |
# | {class}`~schnetpack.dynamics.DirectDenoising` | a jump to the model's estimate of the clean structure, $x \leftarrow x + F/2$ | pseudo-force `ForceCalculator` | after `n_steps`, or below `fmax` |
# | {class}`~schnetpack.dynamics.Sampler` | one step of the reverse process of every generated variable, along a time grid | `FieldCalculator` | after `n_steps` grid steps |
#
# `LBFGS`, `GradientDescent` and `DirectDenoising` share the base
# {class}`~schnetpack.dynamics.Optimizer`, which owns the stop test and holds
# converged structures and fixed atoms in place; a subclass adds only its step rule
# ([Optimizer and Dynamics](#optimizer-and-dynamics-a-driver-of-your-own)). The `Sampler` and its parts are on
# [Generative models](generative.md#sampling-side).
#
# Every driver runs in three ways: `run(batch, n_steps)` on the structures it is
# given; `sample(n_samples, n_steps)` on structures drawn from its `structures`
# provider and redrawn by its `prior`; and `sample_batches(n_samples, n_steps,
# batch_size)`, which does the same in runs of at most `batch_size` structures and
# yields the final batch of each.
#
# **The batch is the state.** A run is a batch, the dictionary of tensors that a data
# loader yields ([Batch keys and units](../reference/batch_keys.md)). At the start of
# a run the calculator moves it to its device and precision. A driver moves the keys
# of its state and carries every other key along: an optimizer moves the positions,
# and with `relax_cell` the cell; MD adds the momenta, a step count, the state of its
# random generator, the energy and forces of the last step, the keys of its
# thermostat and barostat, and the masses where the batch has none. Because the state
# is in the batch, MD continues where a batch left off: `run(batch, n)` twice is one
# run of `2n` steps. The structures of a batch can differ in size and composition,
# run with one model call per step for all of them, and each keeps its own state,
# such as its L-BFGS history or its convergence.
#
# The loop works in Å, eV and amu; MD adds time steps and time constants in fs,
# temperatures in K and pressures in bar, and keeps the momenta in amu Å per ASE time
# unit; one ASE time unit is Å $\sqrt{\text{amu}/\text{eV}}$, about 10.18 fs.
#
# **The calculator hands the model a copy.** A calculator runs the model on a shallow
# copy of the batch, with the neighbor list of the current positions, so the keys the
# model and the neighbor list add never land in the driver's state.
# {class}`~schnetpack.dynamics.BatchNeighborList` is that neighbor list; when it
# rebuilds the pairs is on
# [Reference: Dynamics](../reference/dynamics.md#neighbor-lists).

# %% [markdown]
# ## Setup
#
# The examples steer a batch-wise relaxation of three ethanol conformers with the
# first of the small PaiNN models in `examples/trained_models/rmd17_ethanol`. The model
# works in eV and Å, so the `ForceCalculator` converts nothing. `relaxer` builds an
# `LBFGS` optimizer on a new calculator with the given guidance and hooks, and the
# conformers are relaxed once with it, so that their bond lengths are the
# unrestrained reference.

# %%
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from ase.io import read

import schnetpack as spk
from schnetpack import properties
from schnetpack.dynamics import (
    LBFGS,
    BatchNeighborList,
    ForceCalculator,
    GradientDescent,
    Guidance,
    HarmonicRestraint,
    Hook,
    MolecularDynamics,
    Optimizer,
    StructureProvider,
    Thermostat,
    temperature,
)
from schnetpack.interfaces.ase_interface import atoms_to_batch, batch_to_atoms

model_path = "../../examples/trained_models/rmd17_ethanol/painn_1/best_model"
conformers = read("../../tests/testdata/ethanol_conformers.xyz", index=":")
cutoff = spk.load_model(model_path).representation.cutoff.item()  # Angstrom

FMAX = 0.001  # converged once no force exceeds this, in eV/Angstrom
MAX_STEPS = 1000  # give up after this many optimizer steps


def relaxer(guidance=(), hooks=()):
    """An ``LBFGS`` optimizer on a new calculator carrying ``guidance``."""
    calculator = ForceCalculator(
        model_path,
        energy_unit="eV",
        neighbor_list=BatchNeighborList(
            spk.transform.MatScipyNeighborList(cutoff=cutoff), cutoff_skin=0.3
        ),
        dtype=torch.float32,
        guidance=guidance,
    )
    return LBFGS(calculator, fmax=FMAX, hooks=hooks)


batch = relaxer().run(atoms_to_batch(conformers), MAX_STEPS)
n_structures = len(conformers)

# %% [markdown]
# Ethanol comes out of the file as `C C O H H H H H H`, so atoms `(0, 2)` are the
# C–O bond, which the examples follow.

# %%
BOND = (0, 2)  # the C-O bond of ethanol


def bond_lengths(batch):
    """The C-O bond length of every structure of ``batch``, in Angstrom."""
    positions = batch[properties.R].reshape(n_structures, -1, 3)
    distance = positions[:, BOND[1]] - positions[:, BOND[0]]
    return torch.norm(distance, dim=-1).cpu().numpy()


print("relaxed C-O bonds [Ang]:", bond_lengths(batch).round(3))

# %% [markdown]
# ## Hook versus guidance
#
# A driver can be steered in two ways:
#
# | | Hook | Guidance |
# |---|---|---|
# | What it changes | the batch, between two steps | the field the driver steps on |
# | When it runs | before and after every step, and at the start and end of a run | at every point the field is evaluated, also inside a step with several stages |
# | Where it goes | `hooks=` of the driver | `guidance=` of a `ForceCalculator`, or of a sampler's update |
# | Examples | {class}`~schnetpack.dynamics.FreezeScaffold`, {class}`~schnetpack.dynamics.TrajectoryWriter` | {class}`~schnetpack.dynamics.HarmonicRestraint`, {class}`~schnetpack.dynamics.ClassifierGuidance` |
#
# A driver refuses a guidance term among its hooks:

# %%
try:
    LBFGS(relaxer().calculator, hooks=[HarmonicRestraint()])
except TypeError as error:
    print(error)

# %% [markdown]
# (design-hook)=
# ## Hook
#
# A hook is a subclass of {class}`~schnetpack.dynamics.Hook`. Every driver calls its
# hooks in the order given, at the points of the loop above. Each method defaults to
# doing nothing:
#
# | Method | Called | Returns |
# |---|---|---|
# | `start(dynamics, batch)` | once before the first step | nothing |
# | `before_step(batch, step, n_steps)` | before every step: edits what the model sees | the batch |
# | `after_step(batch, step, n_steps)` | after every step: edits what the step produced | the batch |
# | `end(dynamics, batch)` | once after the last step, also when a driver stops early | nothing |
#
# `step` counts completed steps: `before_step` sees the index of the step about to
# run, `after_step` the count including it. `start` and `end` get the driver, so a
# hook can read its settings (the time step, the number of beads) and open or close
# files. A hook that changes the batch returns a new dict rather than editing it in
# place. An optimizer that converges early never calls `after_step` with
# `step == n_steps`; `end` runs either way.
#
# What ships is the table [Hooks and guidance
# terms](../reference/dynamics.md#hooks-and-guidance-terms). One of them,
# {class}`~schnetpack.dynamics.FreezeScaffold`, shows how a hook reads its settings
# from batch keys. MD and the optimizers already hold atoms marked in
# `batch[properties.fixed_atoms]` in place; `FreezeScaffold` is for a sampler that
# generates the rest of a structure around a fixed scaffold. It overwrites the marked
# atoms with `batch[properties.R_reference]` before and after every step, and a
# transform of the structure provider writes the two keys:
#
# ```python
# def hold_heavy_atoms(batch):
#     """Keep the heavy atoms where they are in the dataset; generate the hydrogens."""
#     batch[properties.fixed_atoms] = batch[properties.Z] != 1
#     batch[properties.R_reference] = batch[properties.R].clone()
#     return batch
#
#
# sampler = Sampler(
#     calculator,
#     [AncestralUpdate(positions)],
#     start=[positions],
#     structures=DatasetStructures(dataset, transforms=[..., hold_heavy_atoms]),
#     hooks=[FreezeScaffold()],
# )
# ```
#
# Give the reference in the frame the model was trained in, for example centred if
# the training structures were centred. During sampling, the batch a hook sees also
# holds the current time per atom and per structure.
#
# A hook of your own that only records returns the batch unchanged. This one keeps
# the C–O bond length of every structure after each step; the next section uses it:


# %%
class BondLengthLog(Hook):
    """Record the C-O bond length of every structure after each step."""

    def start(self, dynamics, batch):
        self.lengths = [bond_lengths(batch)]

    def after_step(self, batch, step, n_steps):
        self.lengths.append(bond_lengths(batch))
        return batch


# %% [markdown]
# A hook that moves atoms during an `LBFGS` run makes the optimizer's history
# describe a path the structures did not take; overwriting fixed atoms is harmless,
# since their forces are zero. `spk md` takes a hook of your own as an entry of
# `dynamics.simulation_hooks` ([Your own configs](../examples/own_configs.md#configs-of-spk-md)).
#
# Theory: a hook is how a constraint enters the loop,
# [generation §3.1](../generative/theory/generation.md#31-constraints).
#
# (design-guidance)=
# ## Guidance
#
# A guidance term is a subclass of {class}`~schnetpack.dynamics.Guidance`, a
# `torch.nn.Module`:
#
# - `forward(batch)` returns the term, unweighted and shaped like the field it is
#   added to, and leaves the batch unchanged;
# - `energy(batch)` returns the energy whose negative gradient `forward` is, one
#   value per structure, or `None` (the default) for a term without one;
# - `weight` scales the term and carries it into the unit of the field.
#
# Whoever holds the terms adds the weighted sum of all of them to its field, so their
# order does not matter:
#
# | Holder | Field | Weight of a force in eV/Å |
# |---|---|---|
# | {class}`~schnetpack.dynamics.ForceCalculator`, `kind="physical"` | the model's forces, eV/Å | a plain factor |
# | `ForceCalculator`, `kind="pseudo"` | the pseudo-force, Å | Å²/eV |
# | {class}`~schnetpack.dynamics.SDEUpdate` | the score | 1/kT, in 1/eV |
# | {class}`~schnetpack.dynamics.ODEUpdate` | the velocity | no rule: choose it for the field |
# | {class}`~schnetpack.dynamics.AncestralUpdate`, {class}`~schnetpack.dynamics.RedrawUpdate` | the estimate of the clean structure | no rule: choose it for the field |
#
# A `ForceCalculator` adds the terms in its `forces` method, and the weighted
# energies of the terms that have one in its `energy` method. The optimizers and MD
# call these two methods, so they only ever see the guided force, and an MD run
# conserves the guided total energy. A plain call of the calculator,
# `calculator(batch)`, returns the model's outputs alone. Guidance has no stress, so a
# cell relaxation or a barostat sees the model's stress only.
#
# What ships is {class}`~schnetpack.dynamics.HarmonicRestraint`, harmonic
# restraints on the distances of atom pairs, $E = \tfrac{1}{2}\, k\, (d - d_0)^2$
# summed per structure, and {class}`~schnetpack.dynamics.ClassifierGuidance` for a
# sampler. The pairs, target distances and force constants of a restraint are batch
# keys ([Batch keys and units](../reference/batch_keys.md#dynamics-and-generative-models)),
# so they collate with the structures and every structure may carry its own
# restraints, or none. Unrestrained, the C–O bond of the model is about 1.42 Å; here
# it is restrained to 1.8 Å in every conformer, and the hook logs it along the run:

# %%
BOND_LENGTH = 1.8  # Angstrom, well beyond the equilibrium C-O distance
FORCE_CONSTANT = 100.0  # eV / Angstrom**2

restrained_batch = {
    **batch,
    HarmonicRestraint.n_restraints: torch.ones(n_structures, dtype=torch.long),
    HarmonicRestraint.restraint_pairs: torch.tensor([BOND] * n_structures),
    HarmonicRestraint.restraint_lengths: torch.full((n_structures,), BOND_LENGTH),
    HarmonicRestraint.restraint_constants: torch.full((n_structures,), FORCE_CONSTANT),
}

log = BondLengthLog()
restrained = relaxer(guidance=[HarmonicRestraint()], hooks=[log]).run(
    restrained_batch, MAX_STEPS
)

print(f"{'':<14}{'C-O bond [Ang]':>16}")
for label, relaxed in [("unrestrained", batch), ("restrained", restrained)]:
    print(f"{label:<14}{bond_lengths(relaxed).mean():>16.3f}")
print(f"{'target':<14}{BOND_LENGTH:>16.3f}")

# %% [markdown]
# The bond settles where the restraint's pull balances the model's: the stiffer the
# force constant, the closer to the target. The hook recorded how it got there:

# %%
lengths = np.stack(log.lengths)

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(lengths)
ax.axhline(BOND_LENGTH, color="k", ls=":", lw=1)
ax.set_xlabel("optimizer step")
ax.set_ylabel("C–O bond (Å)")
plt.show()

# %% [markdown]
# The restraint's `energy` method gives its own energy per structure, here beside the
# model's energy of the restrained structures:

# %%
print("restraint energy [eV]:", HarmonicRestraint().energy(restrained).cpu().numpy())
print(
    "model energy [eV]:    ",
    relaxer().calculator(restrained)[properties.energy].cpu().numpy(),
)

# %% [markdown]
# A term of your own with an energy can return its forces by autograd. This one pulls
# two atoms of every structure apart with a constant force $f$, $E = -f\,d$. It reads
# the positions of a batch through the index of each structure's first atom:


# %%
class PullApart(Guidance):
    """A constant force pulling atoms i and j of every structure apart: E = -f d."""

    def __init__(self, i, j, force, weight=1.0):
        super().__init__(weight=weight)
        self.i, self.j, self.force = i, j, force  # force in eV/Angstrom

    def energy(self, batch):
        positions, n_atoms = batch[properties.R], batch[properties.n_atoms]
        first = torch.cumsum(n_atoms, 0) - n_atoms
        distance = positions[first + self.j] - positions[first + self.i]
        return -self.force * torch.norm(distance, dim=-1)

    def forward(self, batch):
        with torch.enable_grad():
            positions = batch[properties.R].detach().requires_grad_()
            energy = self.energy({**batch, properties.R: positions}).sum()
            return -torch.autograd.grad(energy, positions)[0]


pulled = relaxer(guidance=[PullApart(*BOND, force=1.0)]).run(batch, MAX_STEPS)
print("C-O bond pulled with 1 eV/Ang [Ang]:", bond_lengths(pulled).round(3))

# %% [markdown]
# The updates of a {class}`~schnetpack.dynamics.Sampler` take guidance in the same
# way, one list per update, and add it to the field they step on:
#
# ```python
# kT = 0.0259  # eV at 300 K
# update = SDEUpdate(positions, guidance=[HarmonicRestraint(weight=1 / kT)])
# ```
#
# Two things differ from a `ForceCalculator`:
#
# - The update adds the term as it is; nothing converts between score, velocity and
#   clean-structure estimate. Only the score has a physical rule for the weight.
# - A term reads the batch as the sampler holds it, in the units of the training
#   data, and the batch carries the path time per atom and per structure.
#   `HarmonicRestraint` reads positions as Å, so on a sampler it fits only models
#   trained on positions in Å.
#
# `spk sample` takes guidance terms under `sample.updates.<variable>.guidance`.
#
# Theory: [generation §3.2](../generative/theory/generation.md#32-guidance).
#
# (design-calculator)=
# ## Calculator
#
# A calculator runs a model on a batch: `calculator(batch)` returns the model's
# outputs, computed on a copy of the batch with the current neighbor list (see
# [How it is built](#how-it-is-built)). Each driver asks for its kind. Three ship, in
# [Calculators and neighbor lists](../reference/dynamics.md#calculators-and-neighbor-lists):
#
# - {class}`~schnetpack.dynamics.ForceCalculator` for MD and the optimizers: the
#   force, energy and stress converted to eV and Å, with its guidance added;
# - {class}`~schnetpack.dynamics.FieldCalculator` for the `Sampler`: the raw outputs
#   of a generative model at time $t$;
# - {class}`~schnetpack.dynamics.EnsembleCalculator`: a `ForceCalculator` for
#   several models, their mean and an uncertainty per structure.
#
# The usual place for code of your own is the model, not the calculator: a calculator
# runs any callable that maps a batch to a dictionary with `energy` (one value per
# structure) and `forces` (one row per atom), and the stress if it is asked for one.
# A physical `ForceCalculator` runs the callable with autograd on and hands it
# detached positions, so a callable that differentiates its energy marks them
# itself. This one is a soft-sphere repulsion between all atoms closer than
# $\sigma$; it reads the neighbor pairs that the calculator's `BatchNeighborList`
# adds to its copy:

# %%
SIGMA = 1.5  # Angstrom: pairs closer than this repel
EPSILON = 1.0  # eV


def soft_spheres(batch):
    """E = EPSILON * (1 - d / SIGMA)**2 summed over the pairs closer than SIGMA."""
    positions = batch[properties.R].requires_grad_()
    idx_i, idx_j = batch[properties.idx_i], batch[properties.idx_j]
    vectors = positions[idx_j] - positions[idx_i] + batch[properties.offsets]
    pair = EPSILON * (1 - torch.norm(vectors, dim=-1) / SIGMA).clamp(min=0) ** 2
    energy = torch.zeros(len(batch[properties.n_atoms]), dtype=pair.dtype)
    energy = energy.index_add(0, batch[properties.idx_m][idx_i], pair / 2)  # i-j, j-i
    forces = -torch.autograd.grad(energy.sum(), positions)[0]
    return {properties.energy: energy, properties.forces: forces}


calculator = ForceCalculator(
    soft_spheres,
    neighbor_list=BatchNeighborList(spk.transform.MatScipyNeighborList(cutoff=SIGMA)),
)
spread = LBFGS(calculator, fmax=0.01).run(batch, MAX_STEPS)
print("repulsion before [eV]:", calculator.energy(batch).detach().numpy().round(4))
print("repulsion after [eV]: ", calculator.energy(spread).detach().numpy().round(4))

# %% [markdown]
# The repulsion of each structure falls from about 0.46 eV to zero in the first four
# decimals: every distance ends close to $\sigma$ or beyond it, where the repulsion is
# zero.
# {class}`~schnetpack.model.LJModel` and
# {class}`~schnetpack.interfaces.ase_interface.AseModel` are two such models that
# ship.
#
# (design-uncertainty)=
# ## Uncertainty
#
# An `EnsembleCalculator` turns the spread of its models into one number per
# structure through an {class}`~schnetpack.uncertainty.Uncertainty`. A measure of
# your own subclasses it and gives `measure(spread, magnitude)`: for each term, the
# spread over the models and the length of their mean, both per structure for the
# energy, per atom for the forces and per row for the stress. The base class then
# averages the force term over the atoms of a structure and the stress term over its
# three rows, and adds the terms with the weights `energy_weight`, `force_weight` and
# `stress_weight`, normalized to sum to one. This measure keeps the relative spread
# finite where the forces go to zero:
#
# ```python
# from schnetpack.uncertainty import Uncertainty
#
#
# class FlooredRelativeUncertainty(Uncertainty):
#     """The spread over the magnitude of the mean, the magnitude at least `floor`."""
#
#     def __init__(self, floor=0.1, **weights):
#         super().__init__(**weights)
#         self.floor = floor
#
#     def measure(self, spread, magnitude):
#         return spread / magnitude.clamp(min=self.floor)
#
#
# calculator = EnsembleCalculator(paths, uncertainty=FlooredRelativeUncertainty())
# ```
#
# (design-thermostat-and-barostat)=
# ## Thermostat and Barostat
#
# {class}`~schnetpack.dynamics.MolecularDynamics` calls a
# {class}`~schnetpack.dynamics.Thermostat` twice per step, each time over half the
# time step: once before the first kick of velocity Verlet and once after the second.
# A thermostat gives
#
# - `keys`, a class attribute: the batch keys of its state;
# - `init(batch, md)`: run once at the start of every run; adds the state keys to a
#   batch that lacks them and keeps them otherwise, so a continued run picks up its
#   state;
# - `half_step(batch, md)`: returns the batch with new momenta and state.
#
# `md` is the driver: `md.dt` is the time step in ASE time units, `md.generator` the
# random generator that `seed` seeds, `md.n_beads` the number of beads. The base
# class stores `temperature_bath` (K) and `time_constant` (fs) and gives `kt` in eV
# and `tau` in ASE time units. The state lives in the batch, so a checkpoint holds it.
# On a ring polymer the thermostat gets the momenta in normal modes and the beads'
# temperature; the example below handles one bead only.
#
# This Andersen thermostat gives an atom a new momentum from the Maxwell–Boltzmann
# distribution with probability $1 - e^{-\Delta t / 2\tau}$ per half step, and counts
# the redraws of every structure in its state key:


# %%
class AndersenThermostat(Thermostat):
    """Redraw the momenta of random atoms at the bath temperature; count them."""

    keys = ("_andersen_redraws",)

    def init(self, batch, md):
        if self.keys[0] in batch:
            return batch  # a continued run keeps its count
        return {**batch, self.keys[0]: torch.zeros_like(batch[properties.n_atoms])}

    def half_step(self, batch, md):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        probability = -math.expm1(-0.5 * md.dt / self.tau)
        redraw = torch.rand(len(masses), generator=md.generator) < probability
        noise = torch.randn(momenta.shape, generator=md.generator, dtype=momenta.dtype)
        new = torch.sqrt(masses * self.kt)[:, None] * noise
        counts = batch[self.keys[0]].index_add(
            0, batch[properties.idx_m], redraw.long()
        )
        momenta = torch.where(redraw[:, None], new, momenta)
        return {**batch, properties.momenta: momenta, self.keys[0]: counts}


md = MolecularDynamics(
    relaxer().calculator,
    time_step=0.5,  # fs
    thermostat=AndersenThermostat(300.0, time_constant=10.0),
    seed=0,
)


state = batch  # from rest at the relaxed structures
for _ in range(2):
    state = md.run(state, 50)  # the second run continues where the first stopped
    p, m = state[properties.momenta], state[properties.masses]
    kelvin = temperature(p, m, state[properties.idx_m], state[properties.n_atoms])
    print(
        f"after {state[md.step_key][0]} steps: redraws",
        state["_andersen_redraws"].tolist(),
        "temperature [K]",
        kelvin.numpy().round().tolist(),
    )
print("keys the runs added:", sorted(set(state) - set(batch)))

# %% [markdown]
# The run starts from rest and is warm after 50 steps. The temperature of a molecule
# of nine atoms scatters widely from step to step.
#
# A {class}`~schnetpack.dynamics.Barostat` moves the cell with the structures. It
# fills five slots of the step, each `(batch, md) -> batch`: `init` at the start of a
# run as for a thermostat, `begin` after the thermostat's first half step, `kick` and
# `drift` in place of the driver's own (the defaults call `md.kick` and `md.drift`),
# and `end` before the thermostat's second half step. It lists its state in `keys`,
# says with `thermostats = True` that it thermostats the particles itself (the
# driver then refuses a thermostat), and with `ring_polymer = True` that it needs
# beads. Its pressure comes from the calculator's stress, so the calculator needs a
# `stress_key`. The thermostats and barostats that ship are in
# [Reference: Dynamics](../reference/dynamics.md#integrators-thermostats-barostats-and-ring-polymers).
#
# (design-driver)=
# ## Optimizer and Dynamics: a driver of your own
#
# A new step rule on a force subclasses {class}`~schnetpack.dynamics.Optimizer`. The
# base class owns the loop: it evaluates the force, stops a structure once its
# largest force is below `fmax`, puts converged structures and fixed atoms back after
# each step, and runs the hooks. A subclass gives
#
# - `step(batch, x, forces, state) -> (x_new, state)`: one step from the rows `x`
#   (the positions, with `relax_cell` followed by three cell rows per structure) with
#   the force on every row;
# - `init_state(batch, idx_m)`, optionally: the history the rule carries from step to
#   step, built once per run; `idx_m` gives the structure of every row.
#
# This rule is gradient descent with momentum: a velocity per row that keeps a
# fraction `beta` of itself and gains `step_size` times the force. It and
# `GradientDescent` relax the same rattled copies of the conformers; the hook from
# above counts the steps:


# %%
class MomentumDescent(Optimizer):
    """x <- x + v, v <- beta v + step_size F: gradient descent with momentum."""

    def __init__(self, calculator, step_size, beta=0.9, **kwargs):
        super().__init__(calculator, **kwargs)
        self.step_size, self.beta = step_size, beta

    def init_state(self, batch, idx_m):
        return batch[properties.R].new_zeros(len(idx_m), 3)  # one velocity per row

    def step(self, batch, x, forces, state):
        velocity = self.beta * state + self.step_size * forces
        return x + velocity, velocity


rattled = batch_to_atoms(batch)
for i, atoms in enumerate(rattled):
    atoms.rattle(0.05, seed=i)  # 0.05 Angstrom of noise on every coordinate

for driver in (GradientDescent, MomentumDescent):
    log = BondLengthLog()
    relaxed = driver(relaxer().calculator, step_size=0.01, fmax=0.01, hooks=[log]).run(
        atoms_to_batch(rattled), 5000
    )
    print(f"{driver.__name__:<16} converged after {len(log.lengths) - 1} steps")

# %% [markdown]
# A driver with a loop of another kind subclasses {class}`~schnetpack.dynamics.Dynamics`
# and gives `run(batch, n_steps)`, which returns the final batch. Its loop calls
# `self.calculator.reset()` and `self.calculator.prepare(batch)` once, then
# `self.start_run(batch)`, `self.before_step` and `self.after_step` around each step
# and `self.end_run(batch)` at the end, as in the pseudocode of
# [How it is built](#how-it-is-built). `sample` and `sample_batches` then come with the
# base class.
#
# (design-structureprovider)=
# ## StructureProvider
#
# `run` takes the structures it is given; `sample` and `sample_batches` draw them from
# the driver's `structures`, a {class}`~schnetpack.dynamics.StructureProvider`. It is
# called as `provider(n_samples)` and returns a collated batch with at least
# `n_atoms`, `idx_m` and `idx`, and the atomic numbers unless a generative model
# generates the types. The driver's `prior`, a function from batch to batch, then
# redraws what the provider leaves out: the positions of a generative model, or the
# momenta of an MD run. The `Sampler` takes no `prior`; it draws each generated
# variable from that variable's own prior. What ships is
# [Structure providers](../reference/dynamics.md#structure-providers).
#
# This provider draws rattled copies of the relaxed conformers. `sample_batches`
# relaxes eight of them in runs of four:


# %%
class RattledConformers(StructureProvider):
    """Copies of random conformers, every coordinate moved by Gaussian noise."""

    def __init__(self, conformers, stdev, seed=0):
        self.conformers, self.stdev = conformers, stdev  # stdev in Angstrom
        self.rng = np.random.default_rng(seed)

    def __call__(self, n_samples):
        picks = self.rng.integers(len(self.conformers), size=n_samples)
        atoms = [self.conformers[i].copy() for i in picks]
        for structure in atoms:
            structure.positions += self.rng.normal(0.0, self.stdev, (len(structure), 3))
        return atoms_to_batch(atoms)


provider = RattledConformers(batch_to_atoms(batch), stdev=0.1)
calculator = relaxer().calculator
for relaxed in LBFGS(calculator, fmax=FMAX, structures=provider).sample_batches(
    8, MAX_STEPS, batch_size=4
):
    largest = calculator.forces(relaxed).norm(dim=-1).max().item()
    print(
        f"{len(relaxed[properties.n_atoms])} relaxed, largest force {largest:.6f} eV/Ang"
    )

# %% [markdown]
# ## Next
#
# - Every hook, calculator, thermostat, provider and `spk md` key that ships, and
#   when to use ASE, the engine or LAMMPS:
#   [Reference: Dynamics](../reference/dynamics.md#ase-the-dynamics-engine-or-lammps)
# - The parts of the sampler (Update, TimeGrid, Integrator):
#   [Generative models](generative.md#sampling-side)
# - A hook or a calculator of your own in an `spk md` config:
#   [Your own configs](../examples/own_configs.md#configs-of-spk-md)
# - Restraints and guidance in the theory of generation:
#   [Generation §3](../generative/theory/generation.md#3-constraints-and-guidance)
