import numpy as np
import pytest
import torch
from ase.build import bulk
from scipy.spatial.transform import Rotation

import schnetpack.nn as snn
from schnetpack import properties
from schnetpack.generative import CellParameters
from schnetpack.interfaces import AtomsConverter
from schnetpack.model import CellDeformation, PaiNN, PairwiseDistances, PairwiseTensor
from schnetpack.transform import MatScipyNeighborList

CUTOFF = 5.0
VIEW = CellParameters(length=2.94, angle=99.7, var_length=2.52, var_angle=297.0)
STRAIN = np.eye(3) + [[0.05, 0.03, 0.0], [0.03, -0.04, 0.02], [0.0, 0.02, 0.01]]


def strained(atoms):
    atoms.set_cell(atoms.cell @ STRAIN, scale_atoms=True)
    return atoms


def features(atoms, seed=0):
    """A batch with the scalar and vector features of an untrained PaiNN."""
    torch.manual_seed(seed)
    painn = PaiNN(
        n_atom_basis=16,
        n_interactions=2,
        radial_basis=snn.GaussianRBF(n_rbf=10, cutoff=CUTOFF),
        cutoff_fn=snn.CosineCutoff(CUTOFF),
    ).double()
    converter = AtomsConverter(MatScipyNeighborList(cutoff=CUTOFF), dtype=torch.float64)
    return painn(PairwiseDistances()(converter(atoms)))


def head(trained=True, seed=0):
    """A pairwise strain head and the cell deformation that reads it."""
    torch.manual_seed(seed)
    strain = PairwiseTensor(
        n_in=16,
        radial_basis=snn.GaussianRBF(n_rbf=10, cutoff=CUTOFF),
        cutoff_fn=snn.CosineCutoff(CUTOFF),
        output_key="strain_hat",
    ).double()
    if trained:  # away from the zero start
        torch.nn.init.normal_(strain.center_net.weight, std=0.1)
    return torch.nn.Sequential(strain, CellDeformation(VIEW, strain_key="strain_hat"))


def test_an_untrained_head_returns_the_cell_it_was_given():
    batch = features(
        [strained(bulk("Si", "diamond", a=5.43)), bulk("Cu", "fcc", a=3.6)]
    )
    out = head(trained=False)(batch)
    assert out["strain_hat"].abs().max() == 0
    torch.testing.assert_close(out["cell_x0"], VIEW.read(batch))


def test_the_output_reads_the_cell_deformed_by_the_strain():
    batch = features(
        [strained(bulk("Si", "diamond", a=5.43)), bulk("Cu", "fcc", a=3.6)]
    )
    out = head()(batch)
    strain = out["strain_hat"]
    assert strain.abs().max() > 1e-3
    # each lattice vector l becomes (1 - S) l
    cell = batch[properties.cell].view(-1, 3, 3)
    deformed = cell - torch.einsum("sab,svb->sva", strain, cell)
    expected = VIEW.read({**batch, properties.cell: deformed})
    torch.testing.assert_close(out["cell_x0"], expected)
    assert (expected - VIEW.read(batch)).abs().max() > 1e-2


def test_the_output_does_not_depend_on_the_orientation():
    atoms = strained(bulk("ZnS", "zincblende", a=5.41))
    q = Rotation.random(random_state=1).as_matrix()
    turned = atoms.copy()
    turned.set_cell(atoms.cell @ q.T, scale_atoms=True)
    module = head()
    out, out_q = module(features(atoms)), module(features(turned))
    assert (out["cell_x0"] - VIEW.read(out)).abs().max() > 1e-2
    torch.testing.assert_close(out_q["cell_x0"], out["cell_x0"], atol=1e-8, rtol=1e-8)


def test_an_empty_structure_of_a_padded_batch_keeps_its_cell():
    batch = features(bulk("Si", "diamond", a=5.43))
    # a free slot as the cache pads it: no atoms, a unit cell
    batch[properties.n_atoms] = torch.cat(
        [batch[properties.n_atoms], torch.tensor([0])]
    )
    batch[properties.cell] = torch.cat(
        [batch[properties.cell].view(-1, 3, 3), torch.eye(3, dtype=torch.float64)[None]]
    )
    out = head()(batch)["cell_x0"]
    assert out.shape == (2, 6) and torch.isfinite(out).all()
    torch.testing.assert_close(out[1:], VIEW.read(batch)[1:])


@pytest.mark.parametrize("flow", [False, True])
def test_with_a_schedule_the_strain_counts_in_units_of_the_noise(flow):
    from schnetpack.generative import FlowMatching, VPCosine

    batch = features(
        [strained(bulk("Si", "diamond", a=5.43)), bulk("Cu", "fcc", a=3.6)]
    )
    # b(t): sigma(t) of the diffusion schedule, t of flow matching
    schedule = FlowMatching() if flow else VPCosine(kappa=0.008, t_min=1e-3)
    t = torch.tensor([0.2, 0.7], dtype=torch.float64)
    batch[properties.t] = t[batch[properties.idx_m]]
    deform = CellDeformation(VIEW, strain_key="strain_hat", schedule=schedule)
    out = deform(head()[0](batch))
    strain = out["strain_hat"] * schedule.b(t)[:, None, None]
    cell = batch[properties.cell].view(-1, 3, 3)
    deformed = cell - torch.einsum("sab,svb->sva", strain, cell)
    expected = VIEW.read({**batch, properties.cell: deformed})
    torch.testing.assert_close(out["cell_x0"], expected)
    assert (expected - VIEW.read(batch)).abs().max() > 1e-3
