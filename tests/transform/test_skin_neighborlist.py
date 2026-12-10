import numpy as np
import torch
from ase import Atoms

from schnetpack import properties
from schnetpack.transform import MatScipyNeighborList, SkinNeighborList


def test_a_move_in_place_rebuilds_the_list():
    # integrators move the atoms in place: the list must compare with a copy
    rng = np.random.default_rng(0)
    atoms = Atoms("C20", positions=rng.uniform(0, 8.0, size=(20, 3)))
    inputs = {
        properties.idx: torch.tensor([0]),
        properties.Z: torch.tensor(atoms.numbers),
        properties.R: torch.tensor(atoms.positions),
        properties.cell: torch.zeros(1, 3, 3, dtype=torch.float64),
        properties.pbc: torch.tensor([False, False, False]),
    }
    skin = SkinNeighborList(MatScipyNeighborList(3.0), cutoff_skin=0.5)
    skin(dict(inputs))
    inputs[properties.R].mul_(0.6)  # the atoms move by up to 3.2 Angstrom

    reused = skin(dict(inputs))
    fresh = MatScipyNeighborList(3.0)({k: v.clone() for k, v in inputs.items()})
    assert len(reused[properties.idx_i]) == len(fresh[properties.idx_i])
