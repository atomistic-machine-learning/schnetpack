"""
Molecular dynamics: velocity Verlet on the forces of a
:class:`~schnetpack.dynamics.calculator.ForceCalculator`, with a thermostat.

The state is the batch: a dataset batch (atomic numbers, positions, cells,
pbc, ``n_atoms``, ``idx_m``) plus the masses, the momenta, the step count per
structure, the keys of the thermostat and the generator state. A run continues
where the batch left off, so ``run(batch, n)`` twice is one run of 2n steps,
and ``torch.save(batch)`` is a checkpoint.

Units are ASE's: Angstrom, eV, amu, and the ASE time unit Angstrom
sqrt(amu/eV) = 10.18 fs for the momenta. Time steps and time constants are
given in fs, temperatures in K.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from ase import units
from ase.data import atomic_masses
from tqdm import trange

from schnetpack import properties
from schnetpack.dynamics.base import Dynamics
from schnetpack.dynamics.calculator import Calculator, ForceCalculator
from schnetpack.dynamics.hooks import Hook
from schnetpack.dynamics.md import observables
from schnetpack.dynamics.md.thermostats import Thermostat
from schnetpack.dynamics.structures import StructureProvider

__all__ = ["MolecularDynamics", "maxwell_boltzmann", "RemoveCOMMotion"]


def _masses(batch: Mapping[str, Any]) -> torch.Tensor:
    """The batch's masses, or the elements' standard masses (amu)."""
    if properties.masses in batch:
        return batch[properties.masses]
    positions = batch[properties.R]
    table = torch.as_tensor(atomic_masses, dtype=positions.dtype)
    return table[batch[properties.Z].cpu()].to(positions.device)


class MolecularDynamics(Dynamics):
    """
    Molecular dynamics with velocity Verlet steps,

        thermostat half step, kick, drift, forces, kick, thermostat half step,

    where a kick adds dt/2 F to the momenta and a drift dt p/m to the
    positions. A step calls the model once: the calculator caches its last
    outputs, and the energy, forces and further ``outputs`` are read from one
    call and written to the batch. Only what is not the driver's own state
    reaches the model: the masses, momenta, step count, thermostat keys and
    the previous outputs are left out of the batch it sees.

    Fixed atoms (``batch[properties.fixed_atoms]``) feel no force and keep
    zero momenta, so they stay where they are.

    Stochastic thermostats draw from the driver's generator, seeded with
    ``seed``. Its state is written to the batch at the end of a run, and a run
    on a batch that carries one continues from it.
    """

    #: batch key of the number of steps each structure has run
    step_key = "_md_step"
    #: batch key of the generator state at the end of a run
    rng_key = "_md_rng"

    def __init__(
        self,
        calculator,
        time_step: float,
        thermostat: Thermostat | None = None,
        outputs: Sequence[str] = (),
        hooks: Sequence[Hook] = (),
        structures: StructureProvider | None = None,
        prior: Callable[[dict], dict] | None = None,
        seed: int | None = None,
        progress: bool = False,
    ):
        """
        Args:
            calculator: a physical
                :class:`~schnetpack.dynamics.calculator.ForceCalculator`, or a
                bare callable batch -> outputs in eV and Angstrom
            time_step: time step, in fs
            thermostat: acts on the momenta around each step; None runs NVE
            outputs: further model outputs written to the batch after every
                step, in the model's units, e.g. for a trajectory
            hooks: run around every step, in order
            structures: source of the structures :meth:`sample` starts from
            prior: batch -> batch run on the drawn structures before
                :meth:`sample` runs them, e.g. :func:`maxwell_boltzmann` at a
                temperature
            seed: seed of the generator of the stochastic thermostats; None
                seeds it at random
            progress: show a progress bar
        """
        if not isinstance(calculator, Calculator):
            calculator = ForceCalculator(calculator)
        if not isinstance(calculator, ForceCalculator) or not calculator.physical:
            raise TypeError(
                "MolecularDynamics needs a physical ForceCalculator; got a "
                f"{getattr(calculator, 'kind', type(calculator).__name__)} force"
            )
        calculator.cache_last = True
        super().__init__(calculator, structures=structures, prior=prior, hooks=hooks)
        self.time_step = time_step
        self.thermostat = thermostat
        self.outputs = tuple(outputs)
        self.seed = seed
        self.progress = progress
        self.generator: torch.Generator | None = None

    @property
    def dt(self) -> float:
        """The time step in ASE time units."""
        return self.time_step * units.fs

    @property
    def state_keys(self) -> set[str]:
        """The batch keys of the driver's state and outputs, kept from the model."""
        keys = {
            properties.masses,
            properties.momenta,
            self.step_key,
            self.rng_key,
            properties.energy,
            properties.forces,
            properties.stress,
            *self.outputs,
        }
        if self.thermostat is not None:
            keys.update(self.thermostat.keys)
        return keys

    def run(self, batch: Mapping[str, Any], n_steps: int) -> dict[str, Any]:
        """
        Run ``n_steps`` steps from the structures in ``batch``.

        Masses default to the elements' standard masses, momenta to zero (see
        :func:`maxwell_boltzmann`), and the thermostat starts its state where
        the batch has none.

        Args:
            batch: structures to move, with positions in Angstrom
            n_steps: number of steps

        Returns:
            The final batch, with the outputs of its last step.
        """
        if n_steps < 0:
            raise ValueError(f"n_steps must be non-negative, got {n_steps}")
        self.calculator.reset()
        batch = self.calculator.prepare(batch)
        positions = batch[properties.R]
        batch = {
            properties.masses: _masses(batch),
            properties.momenta: torch.zeros_like(positions),
            self.step_key: torch.zeros(
                len(batch[properties.n_atoms]),
                dtype=torch.long,
                device=positions.device,
            ),
            **batch,
        }
        self._start_generator(batch)
        if self.thermostat is not None:
            batch = self.thermostat.init(batch, self)
        batch = self._hold(self.evaluate(batch))

        self.start_run(batch)
        for i in trange(n_steps) if self.progress else range(n_steps):
            batch = self.before_step(batch, i, n_steps)
            batch = self.step(batch)
            batch = self.after_step(batch, i + 1, n_steps)
        batch = {**batch, self.rng_key: self.generator.get_state()}
        self.end_run(batch)
        return batch

    def _start_generator(self, batch: Mapping[str, Any]) -> None:
        """A generator on the batch's device, at the batch's state if it has one."""
        device = batch[properties.R].device
        if self.generator is None or self.generator.device != device:
            self.generator = torch.Generator(device=device)
            if self.seed is None:
                self.generator.seed()
            else:
                self.generator.manual_seed(self.seed)
        if self.rng_key in batch:
            self.generator.set_state(batch[self.rng_key].cpu())

    def step(self, batch: dict[str, Any]) -> dict[str, Any]:
        """One step of every structure in ``batch``."""
        if self.thermostat is not None:
            batch = self._hold(self.thermostat.half_step(batch, self))
        batch = self.kick(batch)
        batch = self.drift(batch)
        batch = self.evaluate(batch)
        batch = self.kick(batch)
        if self.thermostat is not None:
            batch = self._hold(self.thermostat.half_step(batch, self))
        return {**batch, self.step_key: batch[self.step_key] + 1}

    def evaluate(self, batch: dict[str, Any]) -> dict[str, Any]:
        """
        The batch with the energy, forces and ``outputs`` at its positions, and
        the stress if the calculator has a ``stress_key``: one model call on
        the batch without the driver's state.
        """
        inputs = {k: v for k, v in batch.items() if k not in self.state_keys}
        calculator = self.calculator
        results = {
            properties.energy: calculator.energy(inputs),
            properties.forces: calculator.forces(inputs),
        }
        if calculator.stress_key is not None:
            results[properties.stress] = calculator.stress(inputs)
        if self.outputs:
            outputs = calculator(inputs)
            results.update({key: outputs[key] for key in self.outputs})
        return {**batch, **{k: v.detach() for k, v in results.items()}}

    def kick(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Half a step of the forces on the momenta, p <- p + dt/2 F."""
        forces = batch[properties.forces]
        fixed = batch.get(properties.fixed_atoms)
        if fixed is not None:
            forces = forces.masked_fill(fixed[:, None], 0.0)
        momenta = batch[properties.momenta] + 0.5 * forces * self.dt
        return {**batch, properties.momenta: momenta}

    def drift(self, batch: dict[str, Any]) -> dict[str, Any]:
        """A step of the momenta on the positions, q <- q + dt p/m."""
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        positions = batch[properties.R] + self.dt * momenta / masses[:, None]
        return {**batch, properties.R: positions}

    @staticmethod
    def _hold(batch: dict[str, Any]) -> dict[str, Any]:
        """Zero momenta on fixed atoms, which a thermostat may have moved."""
        fixed = batch.get(properties.fixed_atoms)
        if fixed is None:
            return batch
        momenta = batch[properties.momenta].masked_fill(fixed[:, None], 0.0)
        return {**batch, properties.momenta: momenta}


def maxwell_boltzmann(
    batch: Mapping[str, Any],
    temperature: float | torch.Tensor,
    exact: bool = False,
    remove_translation: bool = True,
    remove_rotation: bool = False,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """
    ``batch`` with momenta drawn from the Maxwell-Boltzmann distribution, and
    with masses (the elements' standard masses where the batch has none).

    Args:
        batch: structures, positions in Angstrom
        temperature: in K, one for all structures or one per structure
        exact: rescale the momenta of each structure to exactly
            ``temperature``, after removing translation and rotation
        remove_translation: remove the center-of-mass motion of each
            structure, mass-weighted
        remove_rotation: remove the rigid rotation of each structure about its
            center of mass
        generator: generator to draw from; torch's default if None

    Returns:
        A new batch; fixed atoms get zero momenta.
    """
    positions = batch[properties.R]
    idx_m, n_atoms = batch[properties.idx_m], batch[properties.n_atoms]
    n_structures = len(n_atoms)
    masses = _masses(batch).to(positions.dtype)
    target = torch.as_tensor(
        temperature, dtype=positions.dtype, device=positions.device
    )
    target = target.expand(n_structures)
    noise = torch.randn(
        positions.shape,
        generator=generator,
        dtype=positions.dtype,
        device=positions.device,
    )
    momenta = torch.sqrt(masses * units.kB * target[idx_m])[:, None] * noise
    fixed = batch.get(properties.fixed_atoms)
    if remove_translation:
        momenta = observables.remove_translation(momenta, masses, idx_m, n_structures)
    if remove_rotation:
        momenta = observables.remove_rotation(
            positions, momenta, masses, idx_m, n_structures
        )
    if fixed is not None:
        momenta = momenta.masked_fill(fixed[:, None], 0.0)
    if exact:
        current = observables.temperature(momenta, masses, idx_m, n_atoms, fixed)
        momenta = momenta * torch.sqrt(target / current)[idx_m, None]
    return {**batch, properties.masses: masses, properties.momenta: momenta}


class RemoveCOMMotion(Hook):
    """
    Remove the center-of-mass motion of every structure from the momenta,
    mass-weighted, every ``every_n_steps`` steps, and with ``remove_rotation``
    its rigid rotation too. Keeps a deterministic thermostat or NVE from
    drifting.
    """

    def __init__(self, every_n_steps: int = 100, remove_rotation: bool = False):
        """
        Args:
            every_n_steps: steps between removals
            remove_rotation: also remove the rotation about the center of mass
        """
        self.every_n_steps = every_n_steps
        self.remove_rotation = remove_rotation

    def after_step(self, batch, step, n_steps):
        if step % self.every_n_steps:
            return batch
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        idx_m = batch[properties.idx_m]
        n_structures = len(batch[properties.n_atoms])
        momenta = observables.remove_translation(momenta, masses, idx_m, n_structures)
        if self.remove_rotation:
            momenta = observables.remove_rotation(
                batch[properties.R], momenta, masses, idx_m, n_structures
            )
        return {**batch, properties.momenta: momenta}
