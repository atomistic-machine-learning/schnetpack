import torch
from ase.build import bulk

from schnetpack import properties
from schnetpack.interfaces import AtomsConverter
from schnetpack.transform import BatchCutoffNeighborList, MatScipyNeighborList

CUTOFF = 5.0


def batch():
    """Two rattled crystals (no two neighbors of an atom at the same distance)."""
    copper = bulk("Cu", "fcc", a=3.6).repeat(2)
    silicon = bulk("Si", "diamond", a=5.43, cubic=True)
    for seed, atoms in enumerate((copper, silicon)):
        atoms.rattle(0.05, seed=seed)
    converter = AtomsConverter(MatScipyNeighborList(cutoff=CUTOFF), dtype=torch.float64)
    return converter([copper, silicon])


def distances_by_atom(inputs, **options):
    """The sorted neighbor distances of every atom."""
    out = BatchCutoffNeighborList(CUTOFF, **options)(dict(inputs))
    idx_i, idx_j = out[properties.idx_i], out[properties.idx_j]
    R = out[properties.R]
    d = (R[idx_j] - R[idx_i] + out[properties.offsets]).norm(dim=1)
    return [d[idx_i == atom].sort().values for atom in range(R.shape[0])]


def test_max_neighbors_keeps_the_nearest_of_every_atom():
    inputs = batch()
    every = distances_by_atom(inputs)
    nearest = distances_by_atom(inputs, max_neighbors=6)
    assert min(len(d) for d in every) > 6
    for all_of_atom, kept in zip(every, nearest):
        torch.testing.assert_close(kept, all_of_atom[:6])


def test_a_limit_above_every_count_changes_nothing():
    inputs = batch()
    every = distances_by_atom(inputs)
    limited = distances_by_atom(inputs, max_neighbors=max(len(d) for d in every))
    for all_of_atom, kept in zip(every, limited):
        torch.testing.assert_close(kept, all_of_atom)


def test_a_molecule_beside_a_crystal_gives_a_finite_cell_gradient():
    # the wrap into the cell divides by the volume, zero for the molecule
    from ase.build import molecule

    water, silicon = molecule("H2O"), bulk("Si", "diamond", a=5.43)
    silicon.positions[1] += 2 * silicon.cell[0]  # an atom two cells away
    inputs = AtomsConverter(MatScipyNeighborList(CUTOFF), dtype=torch.float64)(
        [water, silicon]
    )
    inputs[properties.cell].requires_grad_()
    out = BatchCutoffNeighborList(CUTOFF)(dict(inputs))
    R, i, j = out[properties.R], out[properties.idx_i], out[properties.idx_j]
    (R[j] - R[i] + out[properties.offsets]).norm(dim=1).sum().backward()
    assert torch.isfinite(inputs[properties.cell].grad).all()
    # the pairs of the crystal are those MatScipy finds, the moved atom included
    assert len(i) == len(inputs[properties.idx_i])
