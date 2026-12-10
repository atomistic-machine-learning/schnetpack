"""
Barostats of :class:`~schnetpack.dynamics.md.MolecularDynamics`: constant pressure
by a cell that moves with the structure.

A barostat fills the slots of the velocity Verlet step: ``begin`` after the
thermostat's first half step, ``kick`` and ``drift`` in place of the driver's,
and ``end`` before the thermostat's second half step. Its state (cell
velocities, chain variables) lives in the batch under the keys it lists in
``keys``. A barostat that ``thermostats`` the particles itself (the NHC
barostats) runs without a thermostat; ``ring_polymer`` barostats need beads.

Units are the batch's: Angstrom, eV, amu, ASE time; the target pressure is
given in bar, temperatures in K and time constants in fs. The pressure comes
from the stress the calculator writes, positive under tension, so the
calculator needs a ``stress_key``.
"""

import numpy as np
import torch
from ase import units

from schnetpack import properties
from schnetpack.dynamics.md.observables import (
    centroid,
    kinetic_energy,
    kinetic_tensor,
    per_structure,
    volume,
)
from schnetpack.dynamics.md.thermostats import YOSHIDA_SUZUKI, nhc_chain

__all__ = [
    "Barostat",
    "NHCBarostatIsotropic",
    "NHCBarostatAnisotropic",
    "PILEBarostat",
    "sinh_over_x",
]


def sinh_over_x(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """``sinh(x) / x``, by its Taylor series for ``|x| < eps``."""
    x2 = x * x
    series = 1.0 + x2 / 6.0 * (1.0 + x2 / 20.0 * (1.0 + x2 / 42.0 * (1.0 + x2 / 72.0)))
    small = x.abs() < eps
    return torch.where(small, series, torch.sinh(x) / torch.where(small, 1.0, x))


class Barostat:
    """
    Base class of the barostats: by default every slot leaves the step as the
    driver has it.

    Design: :ref:`design-thermostat-and-barostat`.
    """

    #: batch keys of the barostat's state
    keys: tuple[str, ...] = ()
    #: whether the barostat thermostats the particles itself
    thermostats: bool = False
    #: whether the barostat needs a ring polymer
    ring_polymer: bool = False

    def __init__(
        self, target_pressure: float, temperature_bath: float, time_constant: float
    ):
        """
        Args:
            target_pressure: in bar
            temperature_bath: in K
            time_constant: coupling time of the cell, in fs
        """
        self.target_pressure = target_pressure
        self.temperature_bath = temperature_bath
        self.time_constant = time_constant

    @property
    def pressure(self) -> float:
        """The target pressure in eV/Angstrom^3."""
        return self.target_pressure * units.bar

    @property
    def kt(self) -> float:
        """kB times the bath temperature, in eV."""
        return units.kB * self.temperature_bath

    def init(self, batch: dict, md) -> dict:
        """Add missing state keys."""
        return batch

    def begin(self, batch: dict, md) -> dict:
        """Before the first kick."""
        return batch

    def end(self, batch: dict, md) -> dict:
        """After the second kick."""
        return batch

    def kick(self, batch: dict, md) -> dict:
        """Half a step of the forces on the momenta."""
        return md.kick(batch)

    def drift(self, batch: dict, md) -> dict:
        """A step of the momenta on the positions and the cell."""
        return md.drift(batch)


class NHCBarostatIsotropic(Barostat):
    """
    Isotropic Martyna-Tuckerman-Klein barostat with Nose-Hoover chains: the
    cell of each structure is scaled by a velocity driven by the difference
    between its pressure and the target, and both the particles and the cell
    velocity are thermostatted by chains (``massive`` for one chain per
    degree of freedom). It thermostats itself, so it runs without a
    thermostat.

    Martyna, Tuckerman, Tobias, Klein, Mol. Phys. 87, 1117 (1996); Tuckerman,
    Alejandre, Lopez-Rendon, Jochim, Martyna, J. Phys. A 39, 5629 (2006).
    """

    thermostats = True
    keys = (
        "_baro_velocity",
        "_baro_nhc_velocities",
        "_baro_nhc_forces",
        "_baro_cell_nhc_velocities",
        "_baro_cell_nhc_forces",
    )
    #: degrees of freedom of the cell velocity, coupled to its chain
    cell_dof = 1.0

    def __init__(
        self,
        target_pressure: float,
        temperature_bath: float,
        time_constant: float,
        time_constant_cell: float | None = None,
        time_constant_barostat: float | None = None,
        chain_length: int = 4,
        multi_step: int = 4,
        integration_order: int = 7,
        massive: bool = False,
    ):
        """
        Args:
            target_pressure: in bar
            temperature_bath: in K
            time_constant: coupling time of the particles' chains, in fs
            time_constant_cell: of the cell's chain; ``time_constant`` if None
            time_constant_barostat: of the cell velocity; ``time_constant`` if
                None
            chain_length: thermostats per chain
            multi_step: substep sweeps of the chains per half step
            integration_order: order of the Yoshida-Suzuki scheme
            massive: one particle chain per degree of freedom
        """
        super().__init__(target_pressure, temperature_bath, time_constant)
        if integration_order not in YOSHIDA_SUZUKI:
            raise ValueError(
                f"integration_order must be one of {sorted(YOSHIDA_SUZUKI)}, "
                f"got {integration_order}"
            )
        self.frequency = 1.0 / (time_constant * units.fs)
        self.cell_frequency = 1.0 / ((time_constant_cell or time_constant) * units.fs)
        self.barostat_frequency = 1.0 / (
            (time_constant_barostat or time_constant) * units.fs
        )
        self.chain_length = chain_length
        self.multi_step = multi_step
        self.integration_order = integration_order
        self.massive = massive

    # --- per-structure quantities --------------------------------------------

    @staticmethod
    def _dof(batch) -> torch.Tensor:
        """3 N of every structure."""
        return 3.0 * batch[properties.n_atoms].to(batch[properties.R].dtype)

    def _cell_mass(self, batch) -> torch.Tensor:
        """Mass of the cell velocity, (N_f + 3) kB T / omega_b^2."""
        return (self._dof(batch) + 3.0) * self.kt / self.barostat_frequency**2

    def _cell_velocity_shape(self, n_structures: int) -> tuple[int, ...]:
        return (n_structures,)

    def _particle_chains(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Degrees of freedom and masses of the particle chains."""
        positions = batch[properties.R]
        dof = positions.new_ones(positions.shape) if self.massive else self._dof(batch)
        masses = torch.full(
            (*dof.shape, self.chain_length),
            self.kt / self.frequency**2,
            dtype=dof.dtype,
            device=dof.device,
        )
        masses[..., 0] = dof * self.kt / self.frequency**2
        return dof, masses

    def _cell_chains(self, batch) -> torch.Tensor:
        """Masses of the cell chains."""
        n_structures = len(batch[properties.n_atoms])
        positions = batch[properties.R]
        masses = torch.full(
            (n_structures, self.chain_length),
            self.kt / self.cell_frequency**2,
            dtype=positions.dtype,
            device=positions.device,
        )
        masses[:, 0] = self.cell_dof * self.kt / self.cell_frequency**2
        return masses

    # --- the slots -------------------------------------------------------------

    def init(self, batch, md):
        if all(key in batch for key in self.keys):
            return batch
        positions = batch[properties.R]
        n_structures = len(batch[properties.n_atoms])
        dof, _ = self._particle_chains(batch)
        zeros = positions.new_zeros
        velocity, chains, cell_chains = self.keys[0], self.keys[1:3], self.keys[3:]
        return {
            **batch,
            velocity: zeros(self._cell_velocity_shape(n_structures)),
            chains[0]: zeros((*dof.shape, self.chain_length)),
            chains[1]: zeros((*dof.shape, self.chain_length)),
            cell_chains[0]: zeros((n_structures, self.chain_length)),
            cell_chains[1]: zeros((n_structures, self.chain_length)),
        }

    def begin(self, batch, md):
        return self._update_cell(self._thermostat(batch, md), md)

    def end(self, batch, md):
        return self._thermostat(self._update_cell(batch, md), md)

    def _thermostat(self, batch, md):
        """Half a step of both chains, scaling the momenta and the cell velocity."""
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        idx_m = batch[properties.idx_m]
        n_structures = len(batch[properties.n_atoms])
        velocity = batch[self.keys[0]]
        time_steps = [
            md.dt * w / self.multi_step for w in YOSHIDA_SUZUKI[self.integration_order]
        ]
        dof, chain_masses = self._particle_chains(batch)
        if self.massive:
            kinetic = momenta**2 / masses[:, None]
        else:
            kinetic = 2.0 * kinetic_energy(momenta, masses, idx_m, n_structures)
        scaling, v, f = nhc_chain(
            batch[self.keys[1]],
            batch[self.keys[2]],
            chain_masses,
            kinetic,
            dof * self.kt,
            self.kt,
            time_steps,
            self.multi_step,
        )
        if not self.massive:
            scaling = scaling[idx_m, None]
        cell_kinetic = self._cell_mass(batch) * (
            velocity**2 if velocity.dim() == 1 else (velocity**2).sum((1, 2))
        )
        cell_scaling, cv, cf = nhc_chain(
            batch[self.keys[3]],
            batch[self.keys[4]],
            self._cell_chains(batch),
            cell_kinetic,
            self.cell_dof * self.kt,
            self.kt,
            time_steps,
            self.multi_step,
        )
        if velocity.dim() > 1:
            cell_scaling = cell_scaling[:, None, None]
        return {
            **batch,
            properties.momenta: momenta * scaling,
            self.keys[0]: velocity * cell_scaling,
            self.keys[1]: v,
            self.keys[2]: f,
            self.keys[3]: cv,
            self.keys[4]: cf,
        }

    def _update_cell(self, batch, md):
        """Half a step of the pressure difference on the cell velocity."""
        velocity = batch[self.keys[0]] + 0.5 * md.dt * self._cell_force(batch)
        return {**batch, self.keys[0]: velocity}

    def _cell_force(self, batch) -> torch.Tensor:
        """((1 + 3/N_f) 2K + 3 V (P - P0)) / W, P the virial pressure."""
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        n_structures = len(batch[properties.n_atoms])
        twice_kinetic = 2.0 * kinetic_energy(
            momenta, masses, batch[properties.idx_m], n_structures
        )
        stress = batch[properties.stress].view(-1, 3, 3)
        pressure = -torch.diagonal(stress, dim1=-2, dim2=-1).sum(-1) / 3.0
        v = volume(batch[properties.cell])
        dof = self._dof(batch)
        force = (1.0 + 3.0 / dof) * twice_kinetic + 3.0 * v * (pressure - self.pressure)
        return force / self._cell_mass(batch)

    def kick(self, batch, md):
        idx_m = batch[properties.idx_m]
        x = 0.25 * md.dt * batch[self.keys[0]] * (1.0 + 3.0 / self._dof(batch))
        a = torch.exp(-x)
        b = a * sinh_over_x(x)
        momenta = batch[properties.momenta] * (a**2)[idx_m, None] + (
            batch[properties.forces] * b[idx_m, None] * md.dt * 0.5
        )
        return {**batch, properties.momenta: momenta}

    def drift(self, batch, md):
        idx_m = batch[properties.idx_m]
        x = md.dt * batch[self.keys[0]]
        a = torch.exp(0.5 * x)
        b = a * sinh_over_x(0.5 * x)
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        positions = batch[properties.R] * (a**2)[idx_m, None] + (
            momenta / masses[:, None] * b[idx_m, None] * md.dt
        )
        cell = batch[properties.cell] * torch.exp(x)[:, None, None]
        return {**batch, properties.R: positions, properties.cell: cell}


class NHCBarostatAnisotropic(NHCBarostatIsotropic):
    """
    Fully flexible Martyna-Tuckerman-Klein barostat with Nose-Hoover chains:
    the cell velocity is a 3 x 3 matrix driven by the pressure tensor, so the
    cell changes its shape as well as its volume. It thermostats itself, so it
    runs without a thermostat.

    Martyna, Tobias, Klein, J. Chem. Phys. 101, 4177 (1994); Tuckerman et al.,
    J. Phys. A 39, 5629 (2006).
    """

    cell_dof = 6.0

    def _cell_mass(self, batch) -> torch.Tensor:
        return super()._cell_mass(batch) / 3.0

    def _cell_velocity_shape(self, n_structures: int) -> tuple[int, ...]:
        return (n_structures, 3, 3)

    def _cell_force(self, batch) -> torch.Tensor:
        """(V (P - P0) + 2K / N_f) / W, P the pressure tensor with its kinetic part."""
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        idx_m = batch[properties.idx_m]
        n_structures = len(batch[properties.n_atoms])
        twice_kinetic = 2.0 * kinetic_energy(momenta, masses, idx_m, n_structures)
        v = volume(batch[properties.cell])[:, None, None]
        stress = batch[properties.stress].view(-1, 3, 3)
        pressure = (
            -stress + 2.0 * kinetic_tensor(momenta, masses, idx_m, n_structures) / v
        )
        eye = torch.eye(3, dtype=stress.dtype, device=stress.device)
        dof = self._dof(batch)[:, None, None]
        force = (
            v * (pressure - eye * self.pressure)
            + twice_kinetic[:, None, None] / dof * eye
        )
        return force / self._cell_mass(batch)[:, None, None]

    @staticmethod
    def _operators(velocity, x_scale, kinetic_shift, md):
        """U diag(exp(2 y)) U^T and U diag(exp(y) sinh(y)/y) U^T, y from the eigenvalues."""
        eigenvalues, eigenvectors = torch.linalg.eigh(velocity, UPLO="U")
        if kinetic_shift is not None:
            eigenvalues = (
                eigenvalues + eigenvalues.sum(-1, keepdim=True) / kinetic_shift
            )
        y = x_scale * eigenvalues * md.dt
        a = torch.exp(y)
        b = a * sinh_over_x(y)
        ut = eigenvectors.transpose(-2, -1)
        operator_a = eigenvectors @ (torch.diag_embed(a**2) @ ut)
        operator_b = eigenvectors @ (torch.diag_embed(b) @ ut)
        return operator_a, operator_b

    def kick(self, batch, md):
        idx_m = batch[properties.idx_m]
        dof = self._dof(batch)[:, None]
        operator_a, operator_b = self._operators(batch[self.keys[0]], -0.25, dof, md)
        momenta = (batch[properties.momenta][:, None, :] @ operator_a[idx_m])[:, 0]
        forces = (batch[properties.forces][:, None, :] @ operator_b[idx_m])[:, 0]
        return {**batch, properties.momenta: momenta + 0.5 * md.dt * forces}

    def drift(self, batch, md):
        idx_m = batch[properties.idx_m]
        operator_a, operator_b = self._operators(batch[self.keys[0]], 0.5, None, md)
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        positions = (batch[properties.R][:, None, :] @ operator_a[idx_m])[:, 0]
        velocities = momenta / masses[:, None]
        positions = (
            positions + (velocities[:, None, :] @ operator_b[idx_m])[:, 0] * md.dt
        )
        cell = batch[properties.cell].view(-1, 3, 3) @ operator_a
        return {**batch, properties.R: positions, properties.cell: cell}


class PILEBarostat(Barostat):
    """
    Isotropic barostat for ring polymers: a Langevin cell momentum per
    structure, driven by the centroid pressure, that scales the centroid and
    the cell by the exact flow while the internal modes move freely. Combine it
    with a ring-polymer thermostat, e.g. ``LangevinThermostat(centroid='local')``.

    Kapil, VandeVondele, Ceriotti, J. Chem. Phys. 144, 054111 (2016).
    """

    keys = ("_baro_momentum",)
    ring_polymer = True

    def _mass(self, batch, md) -> torch.Tensor:
        """Mass of the cell momentum, 3 N kB T tau^2, per structure."""
        n_atoms = batch[properties.n_atoms][
            : len(batch[properties.n_atoms]) // md.n_beads
        ]
        tau = self.time_constant * units.fs
        return 3.0 * n_atoms.to(batch[properties.R].dtype) * self.kt * tau**2

    def init(self, batch, md):
        if self.keys[0] in batch:
            return batch
        n_structures = len(batch[properties.n_atoms]) // md.n_beads
        return {**batch, self.keys[0]: batch[properties.R].new_zeros(n_structures)}

    def _langevin(self, batch, md):
        momentum = batch[self.keys[0]]
        c1 = np.exp(-0.5 * md.dt / (self.time_constant * units.fs))
        c2 = torch.sqrt(md.n_beads * self._mass(batch, md) * self.kt * (1.0 - c1**2))
        noise = torch.randn(
            momentum.shape,
            generator=md.generator,
            dtype=momentum.dtype,
            device=momentum.device,
        )
        return {**batch, self.keys[0]: c1 * momentum + c2 * noise}

    def begin(self, batch, md):
        return self._langevin(batch, md)

    def end(self, batch, md):
        return self._langevin(batch, md)

    def kick(self, batch, md):
        n = md.n_beads
        masses = batch[properties.masses]
        rows = len(masses) // n
        n_structures = len(batch[properties.n_atoms]) // n
        idx_m = batch[properties.idx_m][:rows]
        m = masses[:rows, None]
        p0 = md.to_normal(batch[properties.momenta])[:rows]
        f0 = md.to_normal(batch[properties.forces])[:rows]
        v = volume(batch[properties.cell]).view(n, -1).mean(0)
        stress = batch[properties.stress].view(n, -1, 3, 3).mean(0)
        momenta_c = centroid(batch[properties.momenta], n)
        pressure = -torch.diagonal(stress, dim1=-2, dim2=-1).sum(-1) / 3.0
        pressure = (
            pressure
            + 2.0
            * kinetic_energy(momenta_c, masses[:rows], idx_m, n_structures)
            / v
            / 3.0
        )
        half = 0.5 * md.dt
        force_by_mass = f0 / m
        momentum = (
            batch[self.keys[0]]
            + half * 3.0 * n * (v * (pressure - self.pressure) + self.kt)
            + half**2 * per_structure((force_by_mass * p0).sum(-1), idx_m, n_structures)
            + half**3
            * per_structure((force_by_mass * f0 / 3.0).sum(-1), idx_m, n_structures)
        )
        return md.kick({**batch, self.keys[0]: momentum})

    def drift(self, batch, md):
        n = md.n_beads
        masses = batch[properties.masses]
        rows = len(masses) // n
        idx_m = batch[properties.idx_m][:rows]
        q = md.to_normal(batch[properties.R]).view(n, -1, 3)
        p = md.to_normal(batch[properties.momenta]).view(n, -1, 3)
        m = masses.view(n, -1)[..., None]
        q_new, p_new = md.free_ring_polymer(q, p, m)
        x = md.dt * batch[self.keys[0]] / self._mass(batch, md)
        x_atoms = x[idx_m, None]
        p_new[0] = p[0] * torch.exp(-x_atoms)
        q_new[0] = (
            q[0] * torch.exp(x_atoms) + sinh_over_x(x_atoms) * p[0] / m[0] * md.dt
        )
        cell = (
            batch[properties.cell].view(n, -1, 3, 3) * torch.exp(x)[None, :, None, None]
        )
        return {
            **batch,
            properties.R: md.to_beads(q_new.reshape(-1, 3)),
            properties.momenta: md.to_beads(p_new.reshape(-1, 3)),
            properties.cell: cell.view(-1, 3, 3),
        }
