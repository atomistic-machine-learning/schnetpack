import numpy as np
import pytest
import torch
from ase import Atoms

import schnetpack as spk
from schnetpack import properties
from schnetpack.interfaces import AtomsConverter
from schnetpack.transform import MatScipyNeighborList

MADELUNG_ROCKSALT = 1.747564594633


@pytest.mark.parametrize("cell", ["cubic", "primitive"])
def test_ewald_gives_the_madelung_constant_of_rocksalt(cell):
    # unit charges at nearest-neighbour distance 1: -M per ion pair, in Hartree
    if cell == "cubic":
        na = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
        cl = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
        atoms = Atoms("Na4Cl4", positions=np.array(na + cl, float), cell=2 * np.eye(3))
    else:  # the 60-degree cell of the fcc lattice
        atoms = Atoms(
            "NaCl",
            positions=[(0, 0, 0), (1, 0, 0)],
            cell=[(0, 1, 1), (1, 0, 1), (1, 1, 0)],
        )
    atoms.pbc = True
    batch = AtomsConverter(MatScipyNeighborList(cutoff=6.0), dtype=torch.float64)(atoms)
    batch = spk.model.PairwiseDistances()(batch)
    n_pairs = len(atoms) // 2
    batch[properties.partial_charges] = torch.tensor(
        [1.0] * n_pairs + [-1.0] * n_pairs, dtype=torch.float64
    )
    ewald = spk.model.EnergyEwald(
        alpha=1.0,
        k_max=6,
        energy_unit="Ha",
        position_unit="Bohr",
        output_key="e",
        use_neighbors_lr=False,
    ).double()
    energy = ewald(batch)["e"].item() / n_pairs
    assert energy == pytest.approx(-MADELUNG_ROCKSALT, abs=1e-6)
