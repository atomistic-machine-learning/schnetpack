"""
Molecular dynamics: velocity Verlet on the forces of a
:class:`~schnetpack.dynamics.calculator.ForceCalculator`, with a thermostat.

The state is the batch: a dataset batch (atomic numbers, positions, cells,
pbc, ``n_atoms``, ``idx_m``) plus the masses, the momenta, the step count per
structure, the keys of the thermostat and the generator state. A run continues
where the batch left off, so ``run(batch, n)`` twice is one run of 2n steps,
and ``torch.save(batch)`` is a checkpoint.

With ``n_beads`` > 1 the driver runs ring-polymer molecular dynamics: the batch
holds every structure ``n_beads`` times, bead-major (see :func:`ring_polymer`),
the beads of an atom are joined by harmonic springs, and the drift is the exact
free ring-polymer flow in normal modes (Ceriotti, Parrinello, Markland,
Manolopoulos, J. Chem. Phys. 133, 124104 (2010)).

Units are ASE's: Angstrom, eV, amu, and the ASE time unit Angstrom
sqrt(amu/eV) = 10.18 fs for the momenta. Time steps and time constants are
given in fs, temperatures in K.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from ase import units
from ase.data import atomic_masses
from tqdm import trange

from schnetpack import properties
from schnetpack.dynamics.base import Dynamics
from schnetpack.dynamics.calculator import Calculator, ForceCalculator
from schnetpack.dynamics.hooks import Hook
from schnetpack.dynamics.md import observables
from schnetpack.dynamics.md.barostats import Barostat
from schnetpack.dynamics.md.thermostats import BerendsenThermostat, Thermostat
from schnetpack.dynamics.structures import StructureProvider

__all__ = [
    "MolecularDynamics",
    "maxwell_boltzmann",
    "ring_polymer",
    "normal_modes",
    "ring_polymer_frequencies",
    "RemoveCOMMotion",
    "TensorBoardLogger",
]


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

    A ``barostat`` holds the pressure: it fills the slots of the step (before
    the first kick, the kicks, the drift, after the second kick) and needs a
    calculator with a ``stress_key``.

    With ``n_beads`` > 1 the batch is a ring polymer (:func:`ring_polymer`):
    the drift propagates the free ring polymer in normal modes, at the spring
    frequency n_beads kB T / hbar of ``bead_temperature``, and the thermostat
    gets the momenta in normal modes.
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
        barostat: Barostat | None = None,
        n_beads: int = 1,
        bead_temperature: float | None = None,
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
            barostat: holds the pressure; None keeps the cells
            n_beads: beads of the ring polymer; 1 runs classical dynamics
            bead_temperature: temperature that sets the ring polymer's springs,
                in K; the thermostat's by default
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
        if barostat is not None:
            if calculator.stress_key is None:
                raise ValueError("a barostat needs a calculator with a stress_key")
            if thermostat is not None and barostat.thermostats:
                raise ValueError(
                    f"{type(barostat).__name__} thermostats the particles itself: "
                    "run it without a thermostat"
                )
            if barostat.ring_polymer != (n_beads > 1):
                raise ValueError(
                    f"{type(barostat).__name__} runs "
                    + (
                        "ring polymers only"
                        if barostat.ring_polymer
                        else "one bead only"
                    )
                )
        if n_beads > 1 and isinstance(thermostat, BerendsenThermostat):
            raise ValueError("BerendsenThermostat runs classical dynamics only")
        if n_beads > 1 and bead_temperature is None:
            if thermostat is None:
                raise ValueError(
                    "a ring polymer without a thermostat needs a bead_temperature"
                )
            bead_temperature = thermostat.temperature_bath
        calculator.cache_last = True
        super().__init__(calculator, structures=structures, prior=prior, hooks=hooks)
        self.time_step = time_step
        self.thermostat = thermostat
        self.barostat = barostat
        self.n_beads = n_beads
        self.bead_temperature = bead_temperature
        self.omega = (
            ring_polymer_frequencies(n_beads, bead_temperature)
            if n_beads > 1
            else np.zeros(1)
        )
        self._normal_modes = normal_modes(n_beads)
        self._constants: dict[tuple, torch.Tensor] = {}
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
        for part in (self.thermostat, self.barostat):
            if part is not None:
                keys.update(part.keys)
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
        self._constants.clear()
        self.calculator.reset()
        batch = self.calculator.prepare(batch)
        positions = batch[properties.R]
        self._check_beads(batch)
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
        if self.barostat is not None and properties.fixed_atoms in batch:
            raise ValueError("fixed atoms cannot be held under a barostat")
        for part in (self.thermostat, self.barostat):
            if part is not None:
                batch = part.init(batch, self)
        batch = self._hold(self.evaluate(batch))

        self.start_run(batch)
        try:
            for i in trange(n_steps) if self.progress else range(n_steps):
                batch = self.before_step(batch, i, n_steps)
                batch = self.step(batch)
                batch = self.after_step(batch, i + 1, n_steps)
            batch = {**batch, self.rng_key: self.generator.get_state()}
        finally:
            self.end_run(batch)
        return batch

    def _check_beads(self, batch: Mapping[str, Any]) -> None:
        """Raise unless ``batch`` holds the same structures in each bead."""
        if self.n_beads == 1:
            return
        n_structures = len(batch[properties.n_atoms])
        numbers = batch[properties.Z]
        if (
            n_structures % self.n_beads
            or len(numbers) % self.n_beads
            or not (
                numbers.view(self.n_beads, -1) == numbers.view(self.n_beads, -1)[0]
            ).all()
        ):
            raise ValueError(
                f"a run with {self.n_beads} beads needs a ring polymer batch, the "
                "structures repeated per bead: build it with ring_polymer(batch, "
                f"{self.n_beads})"
            )

    def to_normal(self, x: torch.Tensor) -> torch.Tensor:
        """Beads to normal modes of a bead-major tensor; the identity at one bead."""
        if self.n_beads == 1:
            return x
        c = self.constant("normal_modes", self._normal_modes, x)
        return torch.mm(c, x.reshape(self.n_beads, -1)).view(x.shape)

    def to_beads(self, x: torch.Tensor) -> torch.Tensor:
        """Normal modes to beads, the inverse of :meth:`to_normal`."""
        if self.n_beads == 1:
            return x
        c = self.constant("normal_modes", self._normal_modes, x)
        return torch.mm(c.T, x.reshape(self.n_beads, -1)).view(x.shape)

    def constant(
        self, name: str, value: np.ndarray, like: torch.Tensor
    ) -> torch.Tensor:
        """
        ``value`` in the dtype and on the device of ``like``, converted once per run
        and kept under ``name``: on a GPU, copying even a few numbers from the host
        every step costs more than the step's own arithmetic.
        """
        key = (name, like.dtype, like.device)
        if key not in self._constants:
            self._constants[key] = torch.as_tensor(
                value, dtype=like.dtype, device=like.device
            )
        return self._constants[key]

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
        barostat = self.barostat
        batch = self.thermostat_half_step(batch)
        if barostat is None:
            batch = self.drift(self.kick(batch))
            batch = self.kick(self.evaluate(batch))
        else:
            batch = barostat.begin(batch, self)
            batch = barostat.drift(barostat.kick(batch, self), self)
            batch = barostat.kick(self.evaluate(batch), self)
            batch = barostat.end(batch, self)
        batch = self.thermostat_half_step(batch)
        return {**batch, self.step_key: batch[self.step_key] + 1}

    def thermostat_half_step(self, batch: dict[str, Any]) -> dict[str, Any]:
        """The thermostat's half step, on the momenta in normal modes."""
        if self.thermostat is None:
            return batch
        normal = {
            **batch,
            properties.momenta: self.to_normal(batch[properties.momenta]),
        }
        normal = self.thermostat.half_step(normal, self)
        momenta = self.to_beads(normal[properties.momenta])
        return self._hold({**normal, properties.momenta: momenta})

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
        """
        A step of the momenta on the positions, q <- q + dt p/m; for a ring
        polymer the exact flow of the free ring polymer, each normal mode a
        harmonic oscillator of frequency omega_k and the centroid free.
        """
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        if self.n_beads == 1:
            positions = batch[properties.R] + self.dt * momenta / masses[:, None]
            return {**batch, properties.R: positions}
        n = self.n_beads
        q = self.to_normal(batch[properties.R]).view(n, -1, 3)
        p = self.to_normal(momenta).view(n, -1, 3)
        q_new, p_new = self.free_ring_polymer(q, p, masses.view(n, -1)[..., None])
        positions = self.to_beads(q_new.reshape(-1, 3))
        momenta = self.to_beads(p_new.reshape(-1, 3))
        fixed = batch.get(properties.fixed_atoms)
        if fixed is not None:
            positions = torch.where(fixed[:, None], batch[properties.R], positions)
            momenta = momenta.masked_fill(fixed[:, None], 0.0)
        return {**batch, properties.R: positions, properties.momenta: momenta}

    def free_ring_polymer(
        self, q: torch.Tensor, p: torch.Tensor, m: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        A time step of the free ring polymer in normal modes, (n_beads, n, 3)
        positions and momenta with masses (n_beads, n, 1): mode k rotates in
        phase space at omega_k, the centroid moves freely.
        """
        wt = self.omega * self.dt
        cos, sin = np.cos(wt), np.sin(wt)
        sin_over_omega = np.concatenate([[self.dt], sin[1:] / self.omega[1:]])
        coefficients = np.stack([cos, -sin * self.omega, sin_over_omega])
        cos, minus_omega_sin, sin_over_omega = self.constant(
            "free_ring_polymer", coefficients[:, :, None, None], q
        )
        p_new = cos * p + minus_omega_sin * q * m
        q_new = sin_over_omega * p / m + cos * q
        return q_new, p_new

    @staticmethod
    def _hold(batch: dict[str, Any]) -> dict[str, Any]:
        """Zero momenta on fixed atoms, which a thermostat may have moved."""
        fixed = batch.get(properties.fixed_atoms)
        if fixed is None:
            return batch
        momenta = batch[properties.momenta].masked_fill(fixed[:, None], 0.0)
        return {**batch, properties.momenta: momenta}


def normal_modes(n_beads: int) -> np.ndarray:
    """
    The orthogonal matrix C from beads to normal modes, x_normal = C x_beads,
    in float64: row 0 the centroid mode (times sqrt(n_beads)), then cosine
    and sine modes of increasing frequency.
    """
    c = np.zeros((n_beads, n_beads))
    n = np.arange(1, n_beads + 1)
    c[0, :] = 1.0
    for k in range(1, n_beads // 2 + 1):
        c[k, :] = np.sqrt(2) * np.cos(2 * np.pi * k * n / n_beads)
    for k in range(n_beads // 2 + 1, n_beads):
        c[k, :] = np.sqrt(2) * np.sin(2 * np.pi * k * n / n_beads)
    if n_beads % 2 == 0:
        c[n_beads // 2, :] = (-1) ** n
    return c / np.sqrt(n_beads)


def ring_polymer_frequencies(n_beads: int, temperature: float) -> np.ndarray:
    """
    Free ring-polymer frequencies of the normal modes, 2 omega_n sin(k pi / n)
    with omega_n = n kB T / hbar, in 1 / ASE time unit, float64.
    """
    hbar = units._hbar * units.J * units.s
    omega_n = n_beads * units.kB * temperature / hbar
    return 2.0 * omega_n * np.sin(np.arange(n_beads) * np.pi / n_beads)


#: keys :func:`ring_polymer` copies per atom, per structure and per pair
_ATOM_KEYS = (
    properties.Z,
    properties.R,
    properties.masses,
    properties.momenta,
    properties.fixed_atoms,
    properties.R_reference,
)
_STRUCTURE_KEYS = (
    properties.cell,
    properties.pbc,
    properties.n_atoms,
    properties.idx,
    properties.total_charge,
    properties.spin_multiplicity,
)
_PAIR_KEYS = (properties.offsets,)
_PAIR_INDEX_KEYS = (properties.idx_i, properties.idx_j)
#: model outputs ring_polymer drops; the driver computes them
_OUTPUT_KEYS = (properties.energy, properties.forces, properties.stress)


def ring_polymer(batch: Mapping[str, Any], n_beads: int) -> dict[str, Any]:
    """
    The batch of a ring polymer of every structure in ``batch``: the structures
    repeated ``n_beads`` times, bead-major, so ``x.view(n_beads, -1, ...)`` has
    the beads along its first axis.

    Per-atom keys (atomic numbers, positions, masses, momenta, fixed atoms)
    and per-structure keys (cell, pbc, ``n_atoms``, charge, spin) are copied,
    ``idx_m`` and the pair indices ``idx_i``/``idx_j`` are offset per bead, and
    the energy, forces and stress are dropped. Any other key raises: remove
    it, or copy it yourself.

    Args:
        batch: the structures, as from a data loader or ``atoms_to_batch``
        n_beads: beads per atom

    Returns:
        The ring polymer, all beads at the positions of their structure.
    """
    unknown = set(batch) - {
        *_ATOM_KEYS,
        *_STRUCTURE_KEYS,
        *_PAIR_KEYS,
        *_PAIR_INDEX_KEYS,
        *_OUTPUT_KEYS,
        properties.idx_m,
    }
    if unknown:
        raise ValueError(
            f"ring_polymer does not know how to copy {sorted(unknown)} to the beads; "
            "remove them from the batch"
        )
    n_atoms = len(batch[properties.Z])
    n_structures = len(batch[properties.n_atoms])
    beads = {}
    for key, value in batch.items():
        if key in _OUTPUT_KEYS:
            continue
        if key == properties.idx_m:
            offsets = torch.arange(n_beads, device=value.device) * n_structures
        elif key in _PAIR_INDEX_KEYS:
            offsets = torch.arange(n_beads, device=value.device) * n_atoms
        else:
            beads[key] = torch.cat([value] * n_beads)
            continue
        beads[key] = (value[None] + offsets[:, None]).reshape(-1)
    return beads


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
            ``temperature``, after removing translation and rotation; a
            structure left without motion (one atom without its translation,
            only fixed atoms) keeps zero momenta
        remove_translation: remove the center-of-mass motion of each
            structure, mass-weighted
        remove_rotation: remove the rigid rotation of each structure about its
            center of mass
        generator: generator to draw from; torch's default if None

    Returns:
        A new batch; fixed atoms get zero momenta. Each bead of a ring polymer
        is drawn on its own: pass n_beads times the temperature, the beads'
        temperature in equilibrium, to start its centroid at the temperature.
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
        # momenta at rest, or at rounding level (one atom without its
        # translation), or of fixed atoms only, are left as they are
        scale = torch.sqrt(target / current)
        scale = torch.where(current > 1e-8 * target, scale, 1.0)
        momenta = momenta * scale[idx_m, None]
    return {**batch, properties.masses: masses, properties.momenta: momenta}


class RemoveCOMMotion(Hook):
    """
    Remove the center-of-mass motion of every structure from the momenta,
    mass-weighted, every ``every_n_steps`` steps, and with ``remove_rotation``
    its rigid rotation too. Keeps a deterministic thermostat or NVE from
    drifting. On a ring polymer the motion of the centroid is removed, the same
    momentum from every bead of an atom, so the internal modes stay as they are.
    """

    def __init__(self, every_n_steps: int = 100, remove_rotation: bool = False):
        """
        Args:
            every_n_steps: steps between removals
            remove_rotation: also remove the rotation about the center of mass
        """
        self.every_n_steps = every_n_steps
        self.remove_rotation = remove_rotation
        self.n_beads = 1

    def start(self, dynamics, batch):
        self.n_beads = getattr(dynamics, "n_beads", 1)

    def after_step(self, batch, step, n_steps):
        if step % self.every_n_steps:
            return batch
        n = self.n_beads
        momenta = observables.centroid(batch[properties.momenta], n)
        positions = observables.centroid(batch[properties.R], n)
        masses = batch[properties.masses][: len(momenta)]
        idx_m = batch[properties.idx_m][: len(momenta)]
        n_structures = len(batch[properties.n_atoms]) // n
        # the motion of the free atoms; fixed atoms stay at rest
        fixed = batch.get(properties.fixed_atoms)
        if fixed is not None:
            fixed = fixed[: len(momenta), None]
            masses = masses.masked_fill(fixed[:, 0], 0.0)
        removed = observables.remove_translation(momenta, masses, idx_m, n_structures)
        if self.remove_rotation:
            removed = observables.remove_rotation(
                positions, removed, masses, idx_m, n_structures
            )
        change = removed - momenta
        if fixed is not None:
            change = change.masked_fill(fixed, 0.0)
        change = change.repeat(n, 1)
        return {**batch, properties.momenta: batch[properties.momenta] + change}


class TensorBoardLogger(Hook):
    """
    Write the energies, temperature, pressure and volume of every structure to
    TensorBoard every ``every_n_steps`` steps, at the step count of the batch: one
    chart per quantity and structure. A ring polymer is logged by its centroid, and
    its potential energy and stress by the mean over the beads.
    """

    QUANTITIES = ("energy", "temperature", "pressure", "volume")

    def __init__(
        self,
        log_dir: str,
        every_n_steps: int = 100,
        quantities: Sequence[str] = ("energy", "temperature"),
    ):
        """
        Args:
            log_dir: folder of the TensorBoard event files
            every_n_steps: steps between entries
            quantities: any of ``energy`` (kinetic, potential and total, in eV),
                ``temperature`` (K), ``pressure`` (bar, needs the stress) and
                ``volume`` (Angstrom^3)
        """
        unknown = sorted(set(quantities) - set(self.QUANTITIES))
        if unknown:
            raise ValueError(f"unknown quantities {unknown}; known: {self.QUANTITIES}")
        self.log_dir = log_dir
        self.every_n_steps = every_n_steps
        self.quantities = tuple(quantities)
        self.writer = None

    def start(self, dynamics, batch):
        from torch.utils.tensorboard import SummaryWriter

        self.n_beads = getattr(dynamics, "n_beads", 1)
        self.step_key = dynamics.step_key
        self.writer = SummaryWriter(self.log_dir)

    def after_step(self, batch, step, n_steps):
        if step % self.every_n_steps == 0:
            self.log(batch)
        return batch

    def end(self, dynamics, batch):
        self.writer.close()

    def log(self, batch) -> None:
        """Write the quantities of ``batch`` at its step count."""
        n = self.n_beads
        momenta = observables.centroid(batch[properties.momenta], n)
        masses, idx_m, fixed = (
            batch[key][: len(momenta)] if key in batch else None
            for key in (properties.masses, properties.idx_m, properties.fixed_atoms)
        )
        n_atoms = batch[properties.n_atoms][: len(batch[properties.n_atoms]) // n]
        values = {}
        if "energy" in self.quantities:
            kinetic = observables.kinetic_energy(momenta, masses, idx_m, len(n_atoms))
            potential = batch[properties.energy].view(n, -1).mean(0)
            values["kinetic_energy"] = kinetic
            values["potential_energy"] = potential
            values["total_energy"] = kinetic + potential
        if "temperature" in self.quantities:
            values["temperature"] = observables.temperature(
                momenta, masses, idx_m, n_atoms, fixed
            )
        cell = batch[properties.cell].view(n, -1, 3, 3)[0]
        if "pressure" in self.quantities:
            stress = batch[properties.stress].view(n, -1, 3, 3).mean(0)
            kinetic = observables.kinetic_tensor(momenta, masses, idx_m, len(n_atoms))
            values["pressure"] = observables.pressure(stress, cell, kinetic) / units.bar
        if "volume" in self.quantities:
            values["volume"] = observables.volume(cell)
        step = int(batch[self.step_key][0])
        for name, value in values.items():
            for m, v in enumerate(value.tolist()):
                self.writer.add_scalar(f"{name}/structure_{m:02d}", v, step)
