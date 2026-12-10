"""
Thermostats of :class:`~schnetpack.dynamics.md.MolecularDynamics`.

A thermostat acts on the momenta in two half steps, one before the kick of the
velocity Verlet step and one after the second kick, each over half the time
step. Its own state (chain velocities, auxiliary momenta) lives in the batch
under the keys it lists in ``keys``, so a run continues, and is saved, with
the batch. Noise comes from the driver's generator.

For a ring polymer (``n_beads`` > 1) a thermostat gets the momenta in normal
modes, mode-major as the beads are bead-major, and the bath of the beads, at
n_beads times the temperature: the centroid (mode 0) and the internal modes,
whose free frequencies are the driver's ``omega``, are thermostatted
separately (Ceriotti, Parrinello, Markland, Manolopoulos, J. Chem. Phys. 133,
124104 (2010)).

Units are the batch's: momenta in amu Angstrom per ASE time unit, masses in
amu, energies in eV. Temperatures are given in K and time constants in fs.
"""

import numpy as np
import scipy.linalg
import torch
from ase import units

from schnetpack import properties
from schnetpack.dynamics.md.observables import (
    kinetic_energy,
    per_structure,
    temperature,
)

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

    Design: :ref:`design-thermostat-and-barostat`.

    ``init`` runs once at the start of every run: it reads the driver's time
    step and adds the thermostat's keys to a batch that lacks them.
    ``half_step`` is one thermostat step over half the driver's time step.
    """

    #: batch keys of the thermostat's state
    keys: tuple[str, ...] = ()

    def __init__(self, temperature_bath: float, time_constant: float | None):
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


def _n_free(batch) -> torch.Tensor:
    """Number of atoms of each structure that are not fixed."""
    n_atoms = batch[properties.n_atoms].to(batch[properties.R].dtype)
    fixed = batch.get(properties.fixed_atoms)
    if fixed is None:
        return n_atoms
    idx_m = batch[properties.idx_m]
    return n_atoms - per_structure(fixed.to(n_atoms.dtype), idx_m, len(n_atoms))


class BerendsenThermostat(Thermostat):
    """
    Berendsen velocity rescaling: the temperature of each structure relaxes to
    the bath's with the time constant. It does not sample the canonical
    ensemble; use it to equilibrate. Classical runs only.

    Berendsen, Postma, van Gunsteren, DiNola, Haak, J. Chem. Phys. 81, 3684 (1984).
    """

    def __init__(self, temperature_bath: float, time_constant: float):
        super().__init__(temperature_bath, time_constant)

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
        # a structure at rest (or all fixed) has no temperature to rescale
        ratio = torch.where(current > 0, self.temperature_bath / current, 1.0)
        scaling = torch.sqrt(1.0 + 0.5 * md.dt / self.tau * (ratio - 1.0))
        return {**batch, properties.momenta: momenta * scaling[idx_m, None]}


class LangevinThermostat(Thermostat):
    """
    Langevin thermostat: friction gamma and the matching noise on every degree
    of freedom, applied exactly over each half step,
    p <- c1 p + sqrt(m kB T (1 - c1^2)) xi with c1 = exp(-gamma dt / 2).

    At one bead gamma = 1/tau (Bussi, Parrinello, Phys. Rev. E 75, 056707
    (2007)). On a ring polymer the internal modes get gamma = 2 omega_k, their
    optimal damping, and the centroid

    - ``centroid='local'``: gamma = 1/tau, PILE-L;
    - ``centroid='global'``: a stochastic velocity rescaling of each
      structure's centroid with time constant tau, PILE-G (Bussi, Donadio,
      Parrinello, J. Chem. Phys. 126, 014101 (2007));
    - ``centroid=None``: no thermostat, TRPMD (Rossi, Ceriotti, Manolopoulos,
      J. Chem. Phys. 140, 234116 (2014)), usually with ``damping`` < 1.

    ``damping`` scales every gamma.
    """

    def __init__(
        self,
        temperature_bath: float,
        time_constant: float | None = None,
        centroid: str | None = "local",
        damping: float = 1.0,
    ):
        """
        Args:
            temperature_bath: temperature of the bath, in K
            time_constant: coupling time of the centroid, in fs; unused with
                ``centroid=None``
            centroid: ``'local'``, ``'global'`` or None, see above
            damping: factor on the friction of every mode
        """
        if centroid not in ("local", "global", None):
            raise ValueError(
                f"centroid must be 'local', 'global' or None, got {centroid!r}"
            )
        if centroid is not None and time_constant is None:
            raise ValueError(f"centroid={centroid!r} needs a time_constant")
        super().__init__(temperature_bath, time_constant)
        self.centroid = centroid
        self.damping = damping

    def half_step(self, batch, md):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        n = md.n_beads
        gamma = 2.0 * np.asarray(md.omega, dtype=np.float64)
        gamma[0] = 1.0 / self.tau if self.centroid is not None else 0.0
        c1 = np.exp(-0.5 * md.dt * gamma * self.damping)
        c2 = np.sqrt(1.0 - c1**2)
        c1, c2 = md.constant("langevin", np.stack([c1, c2])[:, :, None, None], momenta)
        noise = torch.randn(
            momenta.shape,
            generator=md.generator,
            dtype=momenta.dtype,
            device=momenta.device,
        )
        p, xi = momenta.view(n, -1, 3), noise.view(n, -1, 3)
        factor = torch.sqrt(masses * self.kt * n).view(n, -1, 1)
        new = c1 * p + factor * c2 * xi
        if self.centroid == "global":
            new[0] = self._rescale(p[0], xi[0], masses.view(n, -1)[0], c1[0], batch, md)
        return {**batch, properties.momenta: new.view(momenta.shape)}

    def _rescale(self, p, xi, masses, c1, batch, md):
        """Stochastic velocity rescaling of each structure's centroid momenta."""
        n_structures = len(batch[properties.n_atoms]) // md.n_beads
        idx_m = batch[properties.idx_m][: len(p)]
        twice_kinetic = per_structure((p**2).sum(-1) / masses, idx_m, n_structures)
        # a centroid at rest stays at rest: there is nothing to rescale
        moving = twice_kinetic > 0
        twice_kinetic = torch.where(moving, twice_kinetic, 1.0)
        factor = (1.0 - c1[0]) * self.kt * md.n_beads / twice_kinetic
        # the noise of the free rows only; R1 is that of each first free row
        fixed = batch.get(properties.fixed_atoms, torch.zeros_like(idx_m, dtype=bool))
        free = ~fixed[: len(p)]
        xi = xi * free[:, None]
        rows = torch.arange(len(p), device=p.device)
        first = rows.new_full((n_structures,), len(p) - 1)
        first = first.scatter_reduce(0, idx_m[free], rows[free], "amin")
        first = xi[first, 0]
        noise = per_structure((xi**2).sum(-1), idx_m, n_structures)
        alpha_sq = c1[0] + noise * factor + 2.0 * first * torch.sqrt(c1[0] * factor)
        sign = torch.sign(first + torch.sqrt(c1[0] / factor))
        alpha = torch.where(moving, torch.sqrt(alpha_sq) * sign, 1.0)
        return alpha[idx_m, None] * p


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

    On a ring polymer every internal mode has its own chain, of masses
    kB T_n / omega_k^2, and the centroid has one per degree of freedom
    (``centroid='local'``) or one per structure (``'global'``), at the
    frequency 1 / (2 tau); ``massive`` is unused there.

    Tobias, Martyna, Klein, J. Phys. Chem. 97, 12959 (1993); Martyna, Tuckerman,
    Tobias, Klein, Mol. Phys. 87, 1117 (1996); Ceriotti, Parrinello, Markland,
    Manolopoulos, J. Chem. Phys. 133, 124104 (2010).
    """

    keys = ("_nhc_velocities", "_nhc_forces")

    def __init__(
        self,
        temperature_bath: float,
        time_constant: float,
        chain_length: int = 3,
        massive: bool = False,
        centroid: str = "local",
        multi_step: int = 2,
        integration_order: int = 3,
    ):
        """
        Args:
            temperature_bath: temperature of the bath, in K
            time_constant: coupling time, in fs
            chain_length: thermostats per chain
            massive: one chain per degree of freedom instead of per structure,
                at one bead
            centroid: ``'local'`` or ``'global'``, the centroid's chains on a
                ring polymer
            multi_step: substep sweeps per half step
            integration_order: order of the Yoshida-Suzuki scheme, 1, 3, 5 or 7
        """
        super().__init__(temperature_bath, time_constant)
        if integration_order not in YOSHIDA_SUZUKI:
            raise ValueError(
                f"integration_order must be one of {sorted(YOSHIDA_SUZUKI)}, "
                f"got {integration_order}"
            )
        if centroid not in ("local", "global"):
            raise ValueError(f"centroid must be 'local' or 'global', got {centroid!r}")
        self.chain_length = chain_length
        self.massive = massive
        self.centroid = centroid
        self.multi_step = multi_step
        self.integration_order = integration_order

    def _chains(self, batch, md) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Degrees of freedom of each chain, the chain masses, and kB T."""
        positions = batch[properties.R]
        dtype, device = positions.dtype, positions.device
        if md.n_beads == 1:
            kt = self.kt
            if self.massive:
                dof = positions.new_ones(positions.shape)
            else:
                dof = 3.0 * _n_free(batch)
            masses = torch.full(
                (*dof.shape, self.chain_length),
                kt * self.tau**2,
                dtype=dtype,
                device=device,
            )
            masses[..., 0] = dof.clamp(min=1.0) * kt * self.tau**2
            return dof, masses, kt
        n = md.n_beads
        kt = self.kt * n
        frequencies = np.array(md.omega, dtype=np.float64)
        frequencies[0] = 0.5 / self.tau
        q = md.constant("nhc_masses", kt / frequencies**2, positions)
        dof = positions.new_ones(positions.shape)
        masses = q.repeat_interleave(len(positions) // n)[:, None, None]
        masses = masses.expand(*dof.shape, self.chain_length).clone()
        if self.centroid == "global":
            factor = self._centroid_dof(batch, md)
            masses[: len(factor), :, 0] *= factor.clamp(min=1.0)
            dof[: len(factor)] *= factor
        return dof, masses, kt

    @staticmethod
    def _centroid_dof(batch, md) -> torch.Tensor:
        """3 N_free of its structure for every centroid degree of freedom."""
        rows = len(batch[properties.R]) // md.n_beads
        idx_m = batch[properties.idx_m][:rows]
        return 3.0 * _n_free(batch)[idx_m][:, None]

    def init(self, batch, md):
        if all(key in batch for key in self.keys):
            return batch
        dof, _, _ = self._chains(batch, md)
        zeros = dof.new_zeros((*dof.shape, self.chain_length))
        return {**batch, self.keys[0]: zeros, self.keys[1]: zeros.clone()}

    def half_step(self, batch, md):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        idx_m = batch[properties.idx_m]
        dof, chain_masses, kt = self._chains(batch, md)
        if md.n_beads == 1 and not self.massive:
            kinetic = 2.0 * kinetic_energy(momenta, masses, idx_m, len(dof))
        else:
            kinetic = momenta**2 / masses[:, None]
        if md.n_beads > 1 and self.centroid == "global":
            rows = len(momenta) // md.n_beads
            n_structures = len(batch[properties.n_atoms]) // md.n_beads
            total = per_structure(kinetic[:rows].sum(-1), idx_m[:rows], n_structures)
            kinetic = kinetic.clone()
            kinetic[:rows] = total[idx_m[:rows], None]
        weights = YOSHIDA_SUZUKI[self.integration_order]
        scaling, v, f = nhc_chain(
            batch[self.keys[0]],
            batch[self.keys[1]],
            chain_masses,
            kinetic,
            dof * kt,
            kt,
            [md.dt * w / self.multi_step for w in weights],
            self.multi_step,
        )
        if md.n_beads == 1 and not self.massive:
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
    the exact Ornstein-Uhlenbeck flow of d(p, s)/dt = -A (p, s) + noise, the
    column form of gle4md and i-PI. With T = exp(-A dt/2), the extended momenta
    are a row,

        (p, s) <- (p, s) T^T + sqrt(m) xi c2,

    with c2^T c2 = C - T C T^T, so (p, s) stays distributed with covariance
    m C for every valid pair (A, C). A pair for which C - T C T^T is not
    positive semidefinite is refused. Without a C in the file, C = kB T
    (kB T_n for a ring polymer).

    A file with one matrix set thermostats every normal mode of a ring polymer
    with it (PI-GLE); a file with one set per normal mode gives PIGLET
    (Uhl, Marx, Ceriotti, J. Chem. Phys. 145, 054101 (2016)).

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
        super().__init__(temperature_bath, time_constant=None)
        self.gle_file = gle_file
        self.free_particle_limit = free_particle_limit

    def _matrices(self, md) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """c1, c2 and sqrtm(C), each (n_sets, s + 1, s + 1)."""
        a, c = read_gle_file(self.gle_file)
        if a.shape[0] not in (1, md.n_beads):
            raise ValueError(
                f"{self.gle_file} holds {a.shape[0]} matrix sets: one, or one per "
                f"normal mode of the ring polymer ({md.n_beads} beads)"
            )
        if c is None:
            c = np.eye(a.shape[-1])[None] * self.kt * md.n_beads
        c = np.broadcast_to(c, a.shape)
        t = np.stack([scipy.linalg.expm(-0.5 * md.dt * ak) for ak in a])
        c2 = []
        for k, (ck, tk) in enumerate(zip(c, t)):
            values, vectors = np.linalg.eigh(ck - tk @ ck @ tk.T)
            if values.min() < -1e-8 * np.abs(values).max():
                raise ValueError(
                    f"{self.gle_file}, normal mode {k}: the matrices A and C give "
                    "noise of negative variance (is A transposed?)"
                )
            c2.append(vectors * np.sqrt(values.clip(min=0)) @ vectors.T)
        root = np.stack([scipy.linalg.sqrtm(ck).real for ck in c])
        return t.transpose(0, 2, 1), np.stack(c2), root

    @staticmethod
    def _apply(x: torch.Tensor, matrices: torch.Tensor, md) -> torch.Tensor:
        """Rows of ``x`` times their mode's matrix."""
        if len(matrices) == 1:
            return x @ matrices[0]
        rows = x.view(md.n_beads, -1, *x.shape[1:])
        return (rows @ matrices[:, None]).view(x.shape)

    def init(self, batch, md):
        momenta = batch[properties.momenta]
        c1, c2, root = (
            torch.as_tensor(x, dtype=momenta.dtype, device=momenta.device)
            for x in self._matrices(md)
        )
        self._c1, self._c2 = c1, c2
        if self.keys[0] in batch:
            return batch
        shape = (*momenta.shape, c1.shape[-1])
        if not self.free_particle_limit:
            return {**batch, self.keys[0]: momenta.new_zeros(shape)}
        noise = torch.randn(
            shape, generator=md.generator, dtype=momenta.dtype, device=momenta.device
        )
        mass = torch.sqrt(batch[properties.masses])[:, None, None]
        return {**batch, self.keys[0]: self._apply(noise, root, md) * mass}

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
        extended = self._apply(extended, self._c1, md) + (
            self._apply(noise, self._c2, md) * mass
        )
        return {
            **batch,
            properties.momenta: extended[..., 0],
            self.keys[0]: extended,
        }
