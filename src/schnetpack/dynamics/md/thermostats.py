"""
Thermostats of :class:`~schnetpack.dynamics.md.MolecularDynamics`.

A thermostat acts on the momenta in two half steps, one before the kick of the
velocity Verlet step and one after the second kick, each over half the time
step. Its own state (chain velocities, auxiliary momenta) lives in the batch
under the keys it lists in ``keys``, so a run continues, and is saved, with
the batch. Noise comes from the driver's generator.

Units are the batch's: momenta in amu Angstrom per ASE time unit, masses in
amu, energies in eV. Temperatures are given in K and time constants in fs.
"""

import numpy as np
import scipy.linalg
import torch
from ase import units

from schnetpack import properties
from schnetpack.dynamics.md.observables import kinetic_energy, temperature

__all__ = [
    "Thermostat",
    "BerendsenThermostat",
    "LangevinThermostat",
    "NHCThermostat",
    "GLEThermostat",
    "nhc_chain",
    "read_gle_file",
]

#: Yoshida-Suzuki weights of the NHC integration, by order
YOSHIDA_SUZUKI = {
    1: [1.0],
    3: [1.35120719195966, -1.70241438391932, 1.35120719195966],
    5: [0.41449077179438, 0.41449077179438, -0.65796308717750] + [0.41449077179438] * 2,
    7: [
        0.78451361047756,
        0.23557321335936,
        -1.17767998417887,
        1.31518632068390,
        -1.17767998417887,
        0.23557321335936,
        0.78451361047756,
    ],
}


class Thermostat:
    """
    Base class of the thermostats.

    ``init`` runs once at the start of every run: it reads the driver's time
    step and adds the thermostat's keys to a batch that lacks them.
    ``half_step`` is one thermostat step over half the driver's time step.
    """

    #: batch keys of the thermostat's state
    keys: tuple[str, ...] = ()

    def __init__(self, temperature_bath: float, time_constant: float):
        """
        Args:
            temperature_bath: temperature of the bath, in K
            time_constant: coupling time, in fs
        """
        self.temperature_bath = temperature_bath
        self.time_constant = time_constant

    @property
    def kt(self) -> float:
        """kB times the bath temperature, in eV."""
        return units.kB * self.temperature_bath

    @property
    def tau(self) -> float:
        """The time constant in ASE time units."""
        return self.time_constant * units.fs

    def init(self, batch: dict, md) -> dict:
        """Read the driver's settings and add missing state keys."""
        return batch

    def half_step(self, batch: dict, md) -> dict:
        """Act on the momenta over half the driver's time step."""
        raise NotImplementedError


class BerendsenThermostat(Thermostat):
    """
    Berendsen velocity rescaling: the temperature of each structure relaxes to
    the bath's with the time constant. It does not sample the canonical
    ensemble; use it to equilibrate.

    Berendsen, Postma, van Gunsteren, DiNola, Haak, J. Chem. Phys. 81, 3684 (1984).
    """

    def half_step(self, batch, md):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        idx_m = batch[properties.idx_m]
        current = temperature(
            momenta,
            masses,
            idx_m,
            batch[properties.n_atoms],
            batch.get(properties.fixed_atoms),
        )
        scaling = torch.sqrt(
            1.0 + 0.5 * md.dt / self.tau * (self.temperature_bath / current - 1.0)
        )
        return {**batch, properties.momenta: momenta * scaling[idx_m, None]}


class LangevinThermostat(Thermostat):
    """
    Langevin thermostat: friction 1/tau and the matching noise on every
    degree of freedom, applied exactly over each half step,
    p <- c1 p + sqrt(m kB T (1 - c1^2)) xi with c1 = exp(-dt / (2 tau)).

    Bussi, Parrinello, Phys. Rev. E 75, 056707 (2007).
    """

    def half_step(self, batch, md):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        c1 = np.exp(-0.5 * md.dt / self.tau)
        c2 = np.sqrt(1.0 - c1**2)
        noise = torch.randn(
            momenta.shape,
            generator=md.generator,
            dtype=momenta.dtype,
            device=momenta.device,
        )
        factor = torch.sqrt(masses * self.kt)[:, None]
        return {**batch, properties.momenta: c1 * momenta + factor * c2 * noise}


def nhc_chain(
    velocities: torch.Tensor,
    forces: torch.Tensor,
    masses: torch.Tensor,
    kinetic: torch.Tensor,
    target: torch.Tensor | float,
    kt: float,
    time_steps: list[float],
    multi_step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Propagate Nose-Hoover chains over half a time step, with ``multi_step``
    substeps of Yoshida-Suzuki weights each.

    The last axis of ``velocities``, ``forces`` and ``masses`` runs along the
    chain; the other axes hold independent chains, each coupled to the kinetic
    energy (twice its value, sum of p^2 / m) of its degrees of freedom.

    Martyna, Tuckerman, Tobias, Klein, Mol. Phys. 87, 1117 (1996).

    Args:
        velocities: chain velocities
        forces: chain forces
        masses: chain masses
        kinetic: twice the kinetic energy each chain is coupled to
        target: what that becomes at the bath temperature, n_dof kB T
        kt: kB times the bath temperature
        time_steps: the substep lengths, the time step times each weight over
            ``multi_step``
        multi_step: number of substep sweeps

    Returns:
        The factor to scale the coupled momenta by, and the new chain
        velocities and forces.
    """
    v, f = velocities.clone(), forces.clone()
    length = v.shape[-1]
    f[..., 0] = (kinetic - target) / masses[..., 0]
    scaling = 1.0
    for _ in range(multi_step):
        for dt in time_steps:
            v[..., -1] += 0.25 * f[..., -1] * dt
            for k in range(length - 2, -1, -1):
                coeff = torch.exp(-0.125 * dt * v[..., k + 1])
                v[..., k] = v[..., k] * coeff**2 + 0.25 * f[..., k] * coeff * dt
            scaling = scaling * torch.exp(-0.5 * dt * v[..., 0])
            f[..., 0] = (scaling * scaling * kinetic - target) / masses[..., 0]
            for k in range(length - 1):
                coeff = torch.exp(-0.125 * dt * v[..., k + 1])
                v[..., k] = v[..., k] * coeff**2 + 0.25 * f[..., k] * coeff * dt
                f[..., k + 1] = (masses[..., k] * v[..., k] ** 2 - kt) / masses[
                    ..., k + 1
                ]
            v[..., -1] += 0.25 * f[..., -1] * dt
    return scaling, v, f


class NHCThermostat(Thermostat):
    """
    Nose-Hoover chain thermostat: a deterministic chain of ``chain_length``
    thermostats per structure, or one per degree of freedom with ``massive``.
    The chain masses follow from the time constant, Q = n_dof kB T tau^2 for
    the first and kB T tau^2 for the others.

    Tobias, Martyna, Klein, J. Phys. Chem. 97, 12959 (1993); Martyna, Tuckerman,
    Tobias, Klein, Mol. Phys. 87, 1117 (1996).
    """

    keys = ("_nhc_velocities", "_nhc_forces")

    def __init__(
        self,
        temperature_bath: float,
        time_constant: float,
        chain_length: int = 3,
        massive: bool = False,
        multi_step: int = 2,
        integration_order: int = 3,
    ):
        """
        Args:
            temperature_bath: temperature of the bath, in K
            time_constant: coupling time, in fs
            chain_length: thermostats per chain
            massive: one chain per degree of freedom instead of per structure
            multi_step: substep sweeps per half step
            integration_order: order of the Yoshida-Suzuki scheme, 1, 3, 5 or 7
        """
        super().__init__(temperature_bath, time_constant)
        if integration_order not in YOSHIDA_SUZUKI:
            raise ValueError(
                f"integration_order must be one of {sorted(YOSHIDA_SUZUKI)}, "
                f"got {integration_order}"
            )
        self.chain_length = chain_length
        self.massive = massive
        self.multi_step = multi_step
        self.integration_order = integration_order

    def _degrees_of_freedom(self, batch) -> torch.Tensor:
        """Degrees of freedom each chain is coupled to."""
        positions = batch[properties.R]
        if self.massive:
            return positions.new_ones(positions.shape)
        return 3.0 * batch[properties.n_atoms].to(positions.dtype)

    def _masses(self, dof: torch.Tensor) -> torch.Tensor:
        q = self.kt * self.tau**2
        masses = torch.full((*dof.shape, self.chain_length), q, dtype=dof.dtype)
        masses = masses.to(dof.device)
        masses[..., 0] = dof * q
        return masses

    def init(self, batch, md):
        if all(key in batch for key in self.keys):
            return batch
        dof = self._degrees_of_freedom(batch)
        zeros = dof.new_zeros((*dof.shape, self.chain_length))
        return {**batch, self.keys[0]: zeros, self.keys[1]: zeros.clone()}

    def half_step(self, batch, md):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        idx_m = batch[properties.idx_m]
        dof = self._degrees_of_freedom(batch)
        if self.massive:
            kinetic = momenta**2 / masses[:, None]
        else:
            kinetic = 2.0 * kinetic_energy(momenta, masses, idx_m, len(dof))
        weights = YOSHIDA_SUZUKI[self.integration_order]
        scaling, v, f = nhc_chain(
            batch[self.keys[0]],
            batch[self.keys[1]],
            self._masses(dof),
            kinetic,
            dof * self.kt,
            self.kt,
            [md.dt * w / self.multi_step for w in weights],
            self.multi_step,
        )
        if not self.massive:
            scaling = scaling[idx_m, None]
        return {
            **batch,
            properties.momenta: momenta * scaling,
            self.keys[0]: v,
            self.keys[1]: f,
        }


#: units of the rates and energies in gle4md files, in ASE units
_GLE_UNITS = {
    "atomic time units^-1": 1.0 / (units._aut * units.s),
    "seconds^-1": 1.0 / units.s,
    "femtoseconds^-1": 1.0 / units.fs,
    "picoseconds^-1": 1.0 / (1000.0 * units.fs),
    "eV": 1.0,
    "atomic energy units": units.Ha,
    "K": units.kB,
}


def read_gle_file(path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """
    The GLE matrices of a file as http://gle4md.org writes them (raw format).

    Args:
        path: the file

    Returns:
        The drift matrices A in 1/ASE time unit and the diffusion matrices C in
        eV, or None for C if the file has none; each of shape
        ``(n_modes, s + 1, s + 1)`` with one block per normal mode (one but for
        PIGLET).
    """
    blocks = {"A": [], "C": []}
    factors = {}
    current = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                for name in blocks:
                    if f"{name} MATRIX:" in line:
                        current = name
                        factors[name] = _GLE_UNITS[line.split("(")[-1].rstrip(")")]
                        blocks[name].append([])
                if current is not None and "Matrix for normal mode" in line:
                    if blocks[current][-1]:
                        blocks[current].append([])
                continue
            if current is not None:
                blocks[current][-1].append([float(x) for x in line.split()])
    if not blocks["A"]:
        raise ValueError(f"no A MATRIX found in {path}")
    a, c = (
        np.array([b for b in blocks[name] if b]) * factors[name]
        if blocks[name]
        else None
        for name in ("A", "C")
    )
    return a, c


class GLEThermostat(Thermostat):
    """
    Generalized Langevin (colored noise) thermostat: every degree of freedom
    is coupled to s auxiliary momenta through the drift matrix A and the
    diffusion matrix C, as tuned on http://gle4md.org. Each half step applies
    the exact Ornstein-Uhlenbeck flow of the extended momenta (p, s) as a row,

        (p, s) <- (p, s) c1 + sqrt(m) xi c2,

    with c1 = exp(-A dt/2) and c2 c2^T = C - c1^T C c1, so (p, s) stays
    distributed with covariance m C for any A. Without a C in the file,
    C = kB T.

    Ceriotti, Bussi, Parrinello, J. Chem. Theory Comput. 6, 1170 (2010).
    """

    keys = ("_gle_momenta",)

    def __init__(
        self, temperature_bath: float, gle_file: str, free_particle_limit: bool = True
    ):
        """
        Args:
            temperature_bath: temperature of the bath, in K
            gle_file: file with the matrices
            free_particle_limit: start the auxiliary momenta from their
                stationary distribution for a free particle, covariance m C,
                instead of zero
        """
        super().__init__(temperature_bath, time_constant=0.0)
        self.gle_file = gle_file
        self.free_particle_limit = free_particle_limit

    def _matrices(self, md) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """c1, c2 and C."""
        a, c = read_gle_file(self.gle_file)
        if a.shape[0] > 1:
            raise ValueError(
                f"{self.gle_file} holds {a.shape[0]} matrix sets, one per normal "
                "mode: a PIGLET file needs a ring polymer"
            )
        a = a[0]
        c = np.eye(a.shape[0]) * self.kt if c is None else c[0]
        c1 = scipy.linalg.expm(-0.5 * md.dt * a)
        c2 = scipy.linalg.sqrtm(c - c1.T @ c @ c1).real
        return c1, c2, c

    def init(self, batch, md):
        c1, c2, c = self._matrices(md)
        momenta = batch[properties.momenta]
        self._c1, self._c2 = (
            torch.as_tensor(x, dtype=momenta.dtype, device=momenta.device)
            for x in (c1, c2)
        )
        if self.keys[0] in batch:
            return batch
        shape = (*momenta.shape, c1.shape[0])
        if not self.free_particle_limit:
            return {**batch, self.keys[0]: momenta.new_zeros(shape)}
        root = torch.as_tensor(
            scipy.linalg.sqrtm(c).real, dtype=momenta.dtype, device=momenta.device
        )
        noise = torch.randn(
            shape, generator=md.generator, dtype=momenta.dtype, device=momenta.device
        )
        mass = torch.sqrt(batch[properties.masses])[:, None, None]
        return {**batch, self.keys[0]: noise @ root * mass}

    def half_step(self, batch, md):
        extended = batch[self.keys[0]]
        noise = torch.randn(
            extended.shape,
            generator=md.generator,
            dtype=extended.dtype,
            device=extended.device,
        )
        extended = extended.clone()
        extended[..., 0] = batch[properties.momenta]
        mass = torch.sqrt(batch[properties.masses])[:, None, None]
        extended = extended @ self._c1 + (noise @ self._c2) * mass
        return {
            **batch,
            properties.momenta: extended[..., 0],
            self.keys[0]: extended,
        }
