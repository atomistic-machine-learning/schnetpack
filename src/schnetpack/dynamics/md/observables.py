"""
Observables of a molecular dynamics batch: tensor in, one value per structure out.

Momenta are in amu Angstrom per ASE time unit, masses in amu, energies in eV,
stresses in eV/Angstrom^3 and cells in Angstrom, as in the batch of a
:class:`~schnetpack.dynamics.md.MolecularDynamics` run. ``idx_m`` maps each atom
to its structure. For a ring polymer, pass the :func:`centroid` momenta and
positions with the rows of one bead (the first ``n_atoms / n_beads`` entries of
``idx_m``) to get the centroid's observables.
"""

import torch
from ase import units

__all__ = [
    "centroid",
    "kinetic_energy",
    "kinetic_tensor",
    "temperature",
    "volume",
    "pressure",
    "remove_translation",
    "remove_rotation",
]


def per_structure(x: torch.Tensor, idx_m: torch.Tensor, n_structures: int):
    """Sum of the rows of ``x`` per structure."""
    return x.new_zeros(n_structures, *x.shape[1:]).index_add_(0, idx_m, x)


def first_atoms(n_atoms: torch.Tensor) -> torch.Tensor:
    """Index of the first atom of each structure."""
    return torch.cumsum(n_atoms, 0) - n_atoms


def centroid(x: torch.Tensor, n_beads: int) -> torch.Tensor:
    """
    The mean over the beads of a ring polymer, whose batch holds the beads as
    bead-major copies of the structures: positions or momenta of the centroid,
    the rows of one bead. The identity at one bead.
    """
    return x.view(n_beads, -1, *x.shape[1:]).mean(0)


def kinetic_energy(
    momenta: torch.Tensor, masses: torch.Tensor, idx_m: torch.Tensor, n_structures: int
) -> torch.Tensor:
    """Kinetic energy per structure ``(n_structures,)``, in eV."""
    per_atom = 0.5 * (momenta**2).sum(-1) / masses
    return per_structure(per_atom, idx_m, n_structures)


def kinetic_tensor(
    momenta: torch.Tensor, masses: torch.Tensor, idx_m: torch.Tensor, n_structures: int
) -> torch.Tensor:
    """
    Kinetic energy tensor per structure, sum of p p^T / 2m ``(n_structures, 3, 3)``,
    in eV; its trace is the kinetic energy.
    """
    per_atom = 0.5 * momenta[:, :, None] * momenta[:, None, :] / masses[:, None, None]
    return per_structure(per_atom, idx_m, n_structures)


def temperature(
    momenta: torch.Tensor,
    masses: torch.Tensor,
    idx_m: torch.Tensor,
    n_atoms: torch.Tensor,
    fixed: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Instantaneous temperature per structure ``(n_structures,)`` in K, 2 E_kin over
    kB times the degrees of freedom: three per atom, none for a fixed atom
    (``fixed``, a boolean mask per atom).
    """
    n_free = n_atoms.to(momenta.dtype)
    if fixed is not None:
        n_free = n_free - per_structure(fixed.to(momenta.dtype), idx_m, len(n_atoms))
    energy = kinetic_energy(momenta, masses, idx_m, len(n_atoms))
    return 2.0 / (3.0 * n_free * units.kB) * energy


def volume(cell: torch.Tensor) -> torch.Tensor:
    """Volume of each cell ``(n_structures,)``, in Angstrom^3."""
    cell = cell.view(-1, 3, 3)
    return torch.linalg.det(cell).abs()


def pressure(
    stress: torch.Tensor,
    cell: torch.Tensor,
    kinetic_tensor: torch.Tensor | None = None,
    tensor: bool = False,
) -> torch.Tensor:
    """
    Pressure per structure in eV/Angstrom^3: minus the stress, plus twice the
    kinetic energy tensor over the volume when it is given. Divide by
    ``ase.units.bar`` for bar.

    Args:
        stress: stress per structure ``(n_structures, 3, 3)``, positive under
            tension
        cell: cells ``(n_structures, 3, 3)``
        kinetic_tensor: kinetic energy tensor per structure, see
            :func:`kinetic_tensor`; without it, the virial part alone
        tensor: return the pressure tensor ``(n_structures, 3, 3)`` instead of
            a third of its trace ``(n_structures,)``

    Raises:
        ValueError: for a cell of zero volume
    """
    v = volume(cell)
    if bool((v == 0).any()):
        raise ValueError("the pressure needs cells of non-zero volume")
    p = -stress.view(-1, 3, 3)
    if kinetic_tensor is not None:
        p = p + 2.0 * kinetic_tensor / v[:, None, None]
    if tensor:
        return p
    return torch.diagonal(p, dim1=-2, dim2=-1).sum(-1) / 3.0


def remove_translation(
    momenta: torch.Tensor, masses: torch.Tensor, idx_m: torch.Tensor, n_structures: int
) -> torch.Tensor:
    """
    The momenta without the center-of-mass motion of each structure: each atom
    gives up m_i P / M, which removes the least kinetic energy.
    """
    total = per_structure(momenta, idx_m, n_structures)
    mass = per_structure(masses, idx_m, n_structures)
    return momenta - masses[:, None] * (total / mass[:, None])[idx_m]


def remove_rotation(
    positions: torch.Tensor,
    momenta: torch.Tensor,
    masses: torch.Tensor,
    idx_m: torch.Tensor,
    n_structures: int,
) -> torch.Tensor:
    """
    The momenta without the rigid rotation of each structure about its center
    of mass: the angular velocity w = I^+ L, with the pseudo-inverse of the
    inertia tensor I, so linear molecules and single atoms keep their momenta
    along the axes they cannot rotate about; each atom gives up m_i w x r_i.
    """
    mass = per_structure(masses, idx_m, n_structures)
    center = per_structure(masses[:, None] * positions, idx_m, n_structures)
    r = positions - (center / mass[:, None])[idx_m]
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    inertia = per_structure(
        masses[:, None, None]
        * ((r**2).sum(-1)[:, None, None] * eye - r[:, :, None] * r[:, None, :]),
        idx_m,
        n_structures,
    )
    angular_momentum = per_structure(
        torch.linalg.cross(r, momenta), idx_m, n_structures
    )
    omega = (torch.linalg.pinv(inertia) @ angular_momentum[:, :, None])[..., 0]
    return momenta - masses[:, None] * torch.linalg.cross(omega[idx_m], r)
