import torch

import schnetpack as spk
import schnetpack.nn as snn


def test_so3_index_tensors_are_buffers():
    """The index tensors move with the module (.to()), so a GPU model holds no CPU
    tensors, and stay out of the state dict."""
    modules = [
        snn.RealSphericalHarmonics(lmax=2),
        snn.SO3ParametricGatedNonlinearity(n_in=8, lmax=2),
        snn.SO3GatedNonlinearity(lmax=2),
    ]
    for m in modules:
        names = dict(m.named_buffers())
        assert "lidx" in names
        assert not any(k.endswith("lidx") or k.endswith("midx") for k in m.state_dict())
    assert "midx" in dict(modules[0].named_buffers())


def test_so3net_tensors_follow_the_model():
    model = spk.model.SO3net(
        n_atom_basis=8,
        n_interactions=1,
        lmax=2,
        radial_basis=spk.nn.GaussianRBF(n_rbf=5, cutoff=5.0),
        cutoff_fn=spk.nn.CosineCutoff(5.0),
    )
    meta = torch.device("meta")
    model.to(meta)
    for m in model.modules():
        for v in vars(m).values():
            if isinstance(v, torch.Tensor):
                assert v.device == meta, (
                    f"{type(m).__name__} holds a tensor .to() missed"
                )


def test_l2_harmonics_of_a_direction_give_its_traceless_outer_product():
    from schnetpack.nn.so3 import RealSphericalHarmonics, rsh_l2_to_matrix

    torch.manual_seed(0)
    r = torch.nn.functional.normalize(torch.randn(50, 3, dtype=torch.float64), dim=1)
    x = RealSphericalHarmonics(2, "float64")(r)[:, 4:9]
    matrix = rsh_l2_to_matrix(x)
    expected = r[:, :, None] * r[:, None, :] - torch.eye(3, dtype=r.dtype) / 3
    scale = matrix[0, 0, 0] / expected[0, 0, 0]
    torch.testing.assert_close(matrix, scale * expected)
    torch.testing.assert_close(matrix.flatten(1).norm(dim=1), x.norm(dim=1))


def test_so3_layer_norm_gives_unit_scale_whatever_the_input():
    torch.manual_seed(0)
    norm = snn.SO3LayerNorm(n_atom_basis=16, lmax=2).double()
    x = torch.randn(5, 9, 16, dtype=torch.float64)
    one = torch.ones(5, dtype=torch.float64)
    for scale in (1.0, 1e4):
        y = norm(scale * x)
        torch.testing.assert_close(y[:, 0].mean(1), 0 * one, atol=1e-12, rtol=0)
        torch.testing.assert_close(
            y[:, 0].std(1, unbiased=False), one, rtol=1e-4, atol=0
        )
        for block in (y[:, 1:4], y[:, 4:9]):
            torch.testing.assert_close(
                block.pow(2).mean((1, 2)), one, rtol=1e-4, atol=0
            )


def so3net_on(atoms, **options):
    """An untrained SO3net (lmax 2, float64) and its outputs for atoms."""
    from schnetpack.interfaces import AtomsConverter
    from schnetpack.model import PairwiseDistances, SO3net
    from schnetpack.transform import MatScipyNeighborList

    torch.manual_seed(0)
    net = SO3net(
        n_atom_basis=16,
        n_interactions=3,
        lmax=2,
        radial_basis=snn.GaussianRBF(n_rbf=10, cutoff=5.0),
        cutoff_fn=snn.CosineCutoff(5.0),
        return_vector_representation=True,
        **options,
    ).double()
    converter = AtomsConverter(MatScipyNeighborList(cutoff=5.0), dtype=torch.float64)
    return net, net(PairwiseDistances()(converter(atoms)))


def test_so3net_with_layer_norm_turns_with_the_structure():
    from ase.build import bulk
    from scipy.spatial.transform import Rotation

    atoms = bulk("ZnS", "zincblende", a=5.41)
    atoms.rattle(0.1, seed=0)
    q = Rotation.random(random_state=1).as_matrix()
    turned = atoms.copy()
    turned.set_cell(atoms.cell @ q.T, scale_atoms=True)
    net, out = so3net_on(atoms, layer_norm=True)
    _, out_q = so3net_on(turned, layer_norm=True)

    scalars, vectors = out["scalar_representation"], out["vector_representation"]
    assert vectors.abs().max() > 1e-3
    # the float64 model holds single-precision constants (spherical harmonics)
    torch.testing.assert_close(
        out_q["scalar_representation"], scalars, atol=1e-6, rtol=0
    )
    turned_vectors = torch.einsum("ab,nbf->naf", torch.tensor(q), vectors)
    torch.testing.assert_close(
        out_q["vector_representation"], turned_vectors, atol=1e-6, rtol=0
    )
    # the last block's norm: unit scale per atom
    one = torch.ones(len(atoms), dtype=torch.float64)
    torch.testing.assert_close(scalars.std(1, unbiased=False), one, rtol=1e-4, atol=0)
    torch.jit.script(net)


def test_so3net_without_layer_norm_is_the_model_it_was():
    import copy

    from ase.build import bulk

    atoms = bulk("Si", "diamond", a=5.43)
    net, out = so3net_on(atoms)
    assert not any("norms" in key for key in net.state_dict())
    # a model pickled before the option has no `norms`
    del net._modules["norms"]
    old = copy.deepcopy(net)
    assert len(old.norms) == 3
    _, again = so3net_on(atoms)
    torch.testing.assert_close(
        again["scalar_representation"], out["scalar_representation"]
    )
