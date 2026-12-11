import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import fcc111, molecule
from ase.data import atomic_masses

import schnetpack.properties as structure
from schnetpack.transform import *


def assert_consistent(orig, transformed):
    for k, v in orig.items():
        assert (v == transformed[k]).all(), f"Changed value: {k}"


@pytest.fixture(params=[0, 1, 2, 3])
def neighbor_list(request):
    neighbor_lists = [
        ASENeighborList,
        TorchNeighborList,
        MatScipyNeighborList,
        VesinNeighborList,
    ]
    return neighbor_lists[request.param]


@pytest.fixture
def triplet_transform():
    return CollectAtomTriples()


def pair_vectors(neighbor_list, inputs):
    """idx_i, idx_j and the pair vectors of a neighbor list, in one order for
    every implementation."""
    out = neighbor_list(inputs)
    R = out[structure.R]
    i, j = out[structure.idx_i], out[structure.idx_j]
    rij = R[j] - R[i] + out[structure.offsets]
    return sorted_by_pair(i, j, rij)


def sorted_by_pair(i, j, rij):
    order = np.lexsort([*rij.numpy().round(4).T[::-1], j.numpy(), i.numpy()])
    return i[order], j[order], rij[order]


def test_neighbor_list(neighbor_list, environment):
    cutoff, props, ref = environment
    torch.testing.assert_close(
        pair_vectors(neighbor_list(cutoff), props),
        sorted_by_pair(ref[structure.idx_i], ref[structure.idx_j], ref[structure.Rij]),
    )


def test_atoms_outside_cell(neighbor_list, environment_periodic):
    """Moving atoms by lattice vectors leaves the periodic system unchanged, so the
    pair vectors must be the same as for the atoms inside the cell."""
    cutoff, props, _ = environment_periodic
    cell = props[structure.cell].view(3, 3)
    lattice_shifts = torch.tensor(
        [[1, 0, 0], [-2, 1, 0], [0, 0, 0], [1, -1, 3], [0, 2, -1]],
        dtype=cell.dtype,
    )
    moved = {k: v.clone() for k, v in props.items()}
    moved[structure.R] = props[structure.R] + lattice_shifts @ cell
    torch.testing.assert_close(
        pair_vectors(neighbor_list(cutoff), moved),
        pair_vectors(neighbor_list(cutoff), props),
    )


def test_collect_atom_triples_non_consecutive_atom_ids(triplet_transform):
    """
    Ensure correct triple construction when idx_i contains non-consecutive atom IDs,
    e.g. [0, 1, 1, 3, 3, 3] (note the missing "2").
    """

    # idx_i encodes which central atom each neighbor belongs to
    idx_i = torch.tensor([0, 1, 1, 3, 3, 3], dtype=torch.long)

    inputs = {structure.idx_i: idx_i.clone()}

    out = triplet_transform.forward(inputs)

    # ----- Expected groups -----
    # Atom 0: only one neighbor → no triples
    # Atom 1: two neighbors → 1 triple
    # Atom 3: three neighbors → 3 triples

    # Expected idx_i_triples:
    expected_idx_i_triples = torch.tensor([1, 3, 3, 3], dtype=torch.long)

    # Expected neighbor pair indices
    expected_j = torch.tensor([1, 3, 3, 4], dtype=torch.long)
    expected_k = torch.tensor([2, 4, 5, 5], dtype=torch.long)

    # ----- Assertions -----
    assert torch.equal(out[structure.idx_i_triples], expected_idx_i_triples)
    assert torch.equal(out[structure.idx_j_triples], expected_j)
    assert torch.equal(out[structure.idx_k_triples], expected_k)


def _triples(out):
    """The triples as (i, {(j, offset_j), (k, offset_k)}), independent of pair order."""
    offsets = (out[structure.offsets].round(decimals=6) + 0.0).tolist()
    pairs = list(zip(out[structure.idx_j].tolist(), map(tuple, offsets)))
    return sorted(
        (i, tuple(sorted([pairs[a], pairs[b]])))
        for i, a, b in zip(
            out[structure.idx_i_triples].tolist(),
            out[structure.idx_j_triples].tolist(),
            out[structure.idx_k_triples].tolist(),
        )
    )


def test_triples_and_neighbor_counts_do_not_need_grouped_pairs():
    from ase.build import bulk

    si = bulk("Si", "diamond", a=5.43)
    grouped = MatScipyNeighborList(5.0)(_inputs(si))
    # the same pairs in a random order, as some neighbor lists give them
    order = torch.randperm(
        len(grouped[structure.idx_i]), generator=torch.Generator().manual_seed(0)
    )
    keys = (structure.idx_i, structure.idx_j, structure.offsets)
    shuffled = {**grouped, **{key: grouped[key][order] for key in keys}}
    assert not (shuffled[structure.idx_i].diff() >= 0).all()

    reference = _triples(CollectAtomTriples()(grouped))
    assert len(reference) == 756
    assert _triples(CollectAtomTriples()(shuffled)) == reference
    torch.testing.assert_close(
        CountNeighbors()(shuffled)[structure.n_nbh], torch.tensor([28, 28])
    )


def test_triples_and_neighbor_counts_of_atoms_without_neighbors():
    atoms = Atoms("H3", positions=[[0, 0, 0], [0.7, 0, 0], [9, 0, 0]])
    out = CountNeighbors()(MatScipyNeighborList(1.0)(_inputs(atoms)))
    torch.testing.assert_close(out[structure.n_nbh], torch.tensor([1, 1, 0]))
    out = CollectAtomTriples()(MatScipyNeighborList(0.5)(_inputs(atoms)))
    assert out[structure.idx_i_triples].shape == (0,)
    assert out[structure.idx_j_triples].shape == (0,)


def test_single_atom(single_atom, neighbor_list):
    neighbor_list = neighbor_list(5.0)
    props_after = neighbor_list(single_atom)
    R = props_after[structure.R]
    props_after[structure.Rij] = (
        R[props_after[structure.idx_j]]
        - R[props_after[structure.idx_i]]
        + props_after[structure.offsets]
    )

    assert_consistent(single_atom, props_after)
    assert len(props_after[structure.offsets]) == 0
    assert len(props_after[structure.idx_i]) == 0
    assert len(props_after[structure.idx_j]) == 0


def test_cast(single_atom):
    allf64 = [k for k, v in single_atom.items() if v.dtype is torch.float64]
    other_types = {
        k: v.dtype for k, v in single_atom.items() if v.dtype is not torch.float64
    }

    assert len(allf64) > 0, single_atom
    props_after = CastTo32()(single_atom)

    for k in props_after:
        if k in allf64:
            assert props_after[k].dtype is torch.float32
        else:
            assert props_after[k].dtype is other_types[k]


def test_remove_com(four_atoms):
    positions_trans = SubtractCenterOfMass()(four_atoms)

    com = torch.tensor([0.0, 0.0, 0.0])
    for r_i, m_i in zip(
        positions_trans[structure.position], atomic_masses[four_atoms[structure.Z]]
    ):
        com += r_i * m_i

    torch.testing.assert_close(com, torch.tensor([0.0, 0.0, 0.0]))


def test_remove_cog(four_atoms):
    positions_trans = SubtractCenterOfGeometry()(four_atoms)

    cog = torch.tensor([0.0, 0.0, 0.0])
    for r_i in positions_trans[structure.position]:
        cog += r_i

    torch.testing.assert_close(cog, torch.tensor([0.0, 0.0, 0.0]))


def _inputs(atoms):
    return {
        structure.idx: torch.tensor([0]),
        structure.Z: torch.tensor(atoms.numbers),
        structure.R: torch.tensor(atoms.positions),
        structure.cell: torch.tensor(np.array(atoms.cell)),
        structure.pbc: torch.tensor(atoms.pbc),
        structure.n_atoms: torch.tensor([len(atoms)]),
    }


def _matscipy_cases():
    molecule_outside_box = molecule("CH3CH2OH")
    molecule_outside_box.set_cell([6.0, 6.0, 6.0])
    molecule_outside_box.positions += 50.0

    slab_outside_box = fcc111("Cu", size=(2, 2, 3), vacuum=5.0)
    slab_outside_box.positions[:, 2] += 30.0

    wire = Atoms(
        "C4", positions=[[0, 0, 0], [1.4, 0.1, 9], [2.8, -0.1, 0], [4.2, 0, -7]]
    )
    wire.set_cell([5.6, 4.0, 4.0])
    wire.pbc = [True, False, False]

    cases = {
        "one_pair": molecule("H2"),
        "molecule_without_cell": molecule("CH3CH2OH"),
        "molecule_outside_box": molecule_outside_box,
        "slab_outside_box": slab_outside_box,
        "wire_outside_box": wire,
    }
    rng = np.random.default_rng(0)
    for k in range(30):
        n_atoms = int(rng.integers(2, 9))
        cell = np.diag(rng.uniform(3.0, 8.0, size=3)) + rng.uniform(-1.0, 1.0, (3, 3))
        scaled = rng.uniform(-0.5, 1.5, size=(n_atoms, 3))
        cases[f"random_{k}"] = Atoms(
            numbers=rng.integers(1, 10, size=n_atoms),
            scaled_positions=scaled,
            cell=cell,
            pbc=rng.integers(0, 2, size=3).astype(bool),
        )
    return cases


MATSCIPY_CASES = _matscipy_cases()
NEIGHBOR_LISTS = [
    MatScipyNeighborList,
    VesinNeighborList,
    TorchNeighborList,
    BatchCutoffNeighborList,
]


@pytest.mark.parametrize("neighbor_list", NEIGHBOR_LISTS)
@pytest.mark.parametrize("name", MATSCIPY_CASES)
def test_neighbor_lists_match_ase(name, neighbor_list):
    """Mixed periodicity, atoms outside the cell (no offsets along non-periodic
    directions) and a single pair."""
    atoms = MATSCIPY_CASES[name]
    torch.testing.assert_close(
        pair_vectors(neighbor_list(3.0), _inputs(atoms)),
        pair_vectors(ASENeighborList(3.0), _inputs(atoms)),
    )


@pytest.mark.parametrize("neighbor_list", NEIGHBOR_LISTS)
def test_neighbor_lists_take_a_batch_shaped_pbc(neighbor_list):
    # split_batch hands one structure's pbc on as (1, 3)
    atoms = MATSCIPY_CASES["random_0"]
    inputs = _inputs(atoms)
    inputs[structure.pbc] = inputs[structure.pbc][None]
    out = neighbor_list(3.0)(inputs)
    assert out[structure.idx_i].shape[0] == len(
        ASENeighborList(3.0)(_inputs(atoms))[structure.idx_i]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_torch_neighbor_list_on_the_gpu():
    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=5.0)
    inputs = {k: v.cuda() for k, v in _inputs(atoms).items()}
    out = TorchNeighborList(3.0)(inputs)
    assert out[structure.idx_i].shape[0] == len(
        ASENeighborList(3.0)(_inputs(atoms))[structure.idx_i]
    )


def test_batch_cutoff_neighbor_list_rejects_a_periodic_cell_without_volume():
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=None)  # pbc=TTF, zero c-vector
    with pytest.raises(ValueError, match="non-zero volume"):
        BatchCutoffNeighborList(3.0)(_inputs(slab))


def test_matscipy_neighbor_list_rejects_periodic_cell_without_volume():
    """Replacing the cell of a partially periodic system would discard its lattice."""
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=None)  # pbc=TTF, zero c-vector
    with pytest.raises(ValueError, match="non-zero volume"):
        MatScipyNeighborList(3.0)(_inputs(slab))
