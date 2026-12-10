import pytest
import torch

import schnetpack as spk
import schnetpack.properties as properties
from schnetpack.nn import message_sum, pair_product, scatter_add


def pairs(n_atoms, n_pairs, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx_i = torch.randint(0, n_atoms, (n_pairs,), generator=g).sort().values
    idx_j = torch.randint(0, n_atoms, (n_pairs,), generator=g)
    return idx_i, idx_j


@pytest.mark.parametrize("trailing", [(16,), (3, 8)])
def test_message_sum_and_pair_product(trailing):
    idx_i, idx_j = pairs(7, 30)
    x = torch.randn(7, *trailing)
    w = torch.randn(30, *trailing)
    expected = scatter_add(x[idx_j] * w, idx_i, dim_size=7)
    torch.testing.assert_close(message_sum(x, w, idx_i, idx_j, 7), expected)
    torch.testing.assert_close(pair_product(x, x, idx_i, idx_j), x[idx_i] * x[idx_j])


def schnet_potential():
    cutoff = 5.0
    return spk.model.NeuralNetworkPotential(
        representation=spk.model.SchNet(
            n_atom_basis=16,
            n_interactions=2,
            radial_basis=spk.nn.GaussianRBF(n_rbf=10, cutoff=cutoff),
            cutoff_fn=spk.nn.CosineCutoff(cutoff),
        ),
        input_modules=[spk.model.PairwiseDistances()],
        output_modules=[
            spk.model.Atomwise(n_in=16, output_key=properties.energy),
            spk.model.Forces(),
        ],
    )


def molecules(n_atoms=(5, 7)):
    """All pairs within each molecule of a batch, random positions."""
    torch.manual_seed(0)
    idx_i, idx_j, idx_m, start = [], [], [], 0
    for m, n in enumerate(n_atoms):
        i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        keep = i != j
        idx_i.append(i[keep] + start)
        idx_j.append(j[keep] + start)
        idx_m.append(torch.full((n,), m))
        start += n
    idx_i = torch.cat(idx_i)
    batch = {
        properties.Z: torch.randint(1, 10, (start,)),
        properties.R: torch.rand(start, 3) * 3,
        properties.idx_i: idx_i,
        properties.idx_j: torch.cat(idx_j),
        properties.offsets: torch.zeros(len(idx_i), 3),
        properties.idx_m: torch.cat(idx_m),
        properties.n_atoms: torch.tensor(n_atoms),
    }
    return batch


def test_schnet_potential_scripts():
    model = schnet_potential()
    batch = molecules()
    forces = model(dict(batch))[properties.forces]
    scripted = torch.jit.script(model)
    torch.testing.assert_close(scripted(dict(batch))[properties.forces], forces)
