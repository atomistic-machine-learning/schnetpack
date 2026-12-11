"""The layer norm of SchNet, PaiNN and SO3net (SO3LayerNorm in tests/nn/test_so3.py)."""

import copy

import pytest
import torch
from ase.build import bulk
from scipy.spatial.transform import Rotation

import schnetpack.nn as snn
from schnetpack.interfaces import AtomsConverter
from schnetpack.model import PaiNN, PairwiseDistances, SchNet, SO3net
from schnetpack.transform import MatScipyNeighborList

KINDS = {"schnet": SchNet, "painn": PaiNN, "so3net": SO3net}


def representation_on(kind, atoms, **options):
    """An untrained representation (float64) and its outputs for atoms."""
    torch.manual_seed(0)
    if kind == "so3net":
        options.update(lmax=2, return_vector_representation=True)
    net = KINDS[kind](
        n_atom_basis=16,
        n_interactions=3,
        radial_basis=snn.GaussianRBF(n_rbf=10, cutoff=5.0),
        cutoff_fn=snn.CosineCutoff(5.0),
        **options,
    ).double()
    converter = AtomsConverter(MatScipyNeighborList(cutoff=5.0), dtype=torch.float64)
    return net, net(PairwiseDistances()(converter(atoms)))


@pytest.mark.parametrize("kind", KINDS)
def test_with_layer_norm_the_features_turn_with_the_structure(kind):
    atoms = bulk("ZnS", "zincblende", a=5.41)
    atoms.rattle(0.1, seed=0)
    q = Rotation.random(random_state=1).as_matrix()
    turned = atoms.copy()
    turned.set_cell(atoms.cell @ q.T, scale_atoms=True)
    net, out = representation_on(kind, atoms, layer_norm=True)
    _, out_q = representation_on(kind, turned, layer_norm=True)

    # SO3net's float64 model holds single-precision constants (spherical harmonics)
    atol = 1e-6 if kind == "so3net" else 1e-9
    scalars = out["scalar_representation"]
    torch.testing.assert_close(
        out_q["scalar_representation"], scalars, atol=atol, rtol=0
    )
    # the last block's norm: unit scale per atom
    one = torch.ones(len(atoms), dtype=torch.float64)
    torch.testing.assert_close(scalars.std(1, unbiased=False), one, rtol=1e-4, atol=0)
    if kind != "schnet":
        vectors = out["vector_representation"]
        assert vectors.abs().max() > 1e-3
        torch.testing.assert_close(
            out_q["vector_representation"],
            torch.einsum("ab,nbf->naf", torch.tensor(q), vectors),
            atol=atol,
            rtol=0,
        )
    if kind == "painn":
        torch.testing.assert_close(vectors.pow(2).mean((1, 2)), one, rtol=1e-4, atol=0)
    torch.jit.script(net)


@pytest.mark.parametrize("kind", KINDS)
def test_without_layer_norm_it_is_the_model_it_was(kind):
    atoms = bulk("Si", "diamond", a=5.43)
    net, out = representation_on(kind, atoms)
    assert not any("norms" in key for key in net.state_dict())
    # a model pickled before the option has neither `norms` nor the switch
    del net._modules["norms"]
    net.__dict__.pop("layer_norm", None)
    old = copy.deepcopy(net)
    assert len(old.norms) == 3
    converter = AtomsConverter(MatScipyNeighborList(cutoff=5.0), dtype=torch.float64)
    again = old(PairwiseDistances()(converter(atoms)))
    torch.testing.assert_close(
        again["scalar_representation"], out["scalar_representation"]
    )
