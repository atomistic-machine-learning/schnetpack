import torch

import schnetpack as spk
import schnetpack.nn as snn


def test_so3_index_tensors_are_buffers():
    """The index tensors move with the module (.to()), so a GPU model holds no CPU
    tensors, and stay out of the state dict."""
    modules = [
        snn.RealSphericalHarmonics(lmax=2),
        snn.SO3ParametricGatedNonlinearity(n_in=8, lmax=2),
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
