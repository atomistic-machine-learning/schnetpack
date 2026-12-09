import pytest
import torch

from schnetpack import properties
from schnetpack.generative import (
    BatchOTCoupling,
    Diffuse,
    FlowMatching,
    Interpolant,
    OTCoupling,
    PermutationCoupling,
    Variable,
    VelocityParametrization,
)
from schnetpack.utils.alignment import kabsch_align


def rotation(seed):
    g = torch.Generator().manual_seed(seed)
    r = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))[0]
    return r * torch.linalg.det(r)


def cloud(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=g, dtype=torch.float64)
    return x - x.mean(0)


def sq_distance(x0, x1):
    return ((x0 - x1) ** 2).sum().item()


def sorted_distances(x):
    return torch.pdist(x).sort().values


def test_ot_shortens_the_path_and_only_rotates_and_reorders_the_draw():
    x0, x1 = cloud(12, 0), cloud(12, 1)
    z = torch.tensor([1, 6, 6, 1, 8, 1, 6, 1, 1, 8, 6, 1])
    _, permuted = PermutationCoupling().pair(x0, x1, z)
    _, aligned = OTCoupling().pair(x0, x1, z)
    assert sq_distance(x0, aligned) < sq_distance(x0, permuted) < sq_distance(x0, x1)
    assert torch.allclose(sorted_distances(aligned), sorted_distances(x1))


def test_ot_is_equivariant_in_the_data():
    x0, x1 = cloud(9, 2), cloud(9, 3)
    r = rotation(4)
    _, aligned = OTCoupling(n_iter=2).pair(x0, x1)
    _, aligned_rotated = OTCoupling(n_iter=2).pair(x0 @ r, x1)
    assert torch.allclose(aligned_rotated, aligned @ r, atol=1e-10)


def test_ot_reorders_only_within_groups():
    # one block per atom: nothing may be exchanged, so only the rotation is left
    x0, x1 = cloud(8, 5), cloud(8, 6)
    _, aligned = OTCoupling().pair(x0, x1, torch.arange(8))
    assert torch.allclose(aligned, kabsch_align(x1, x0), atol=1e-10)


def batch_groups(sizes):
    idx_m = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes))
    z = torch.randint(1, 4, (len(idx_m),), generator=torch.Generator().manual_seed(7))
    return torch.stack([idx_m, z], dim=-1)


def test_batch_ot_aligns_each_molecule_on_its_own():
    sizes = (5, 7, 4)
    groups = batch_groups(sizes)
    x0 = torch.cat([cloud(n, 10 + i) for i, n in enumerate(sizes)])
    x1 = torch.cat([cloud(n, 20 + i) for i, n in enumerate(sizes)])
    _, aligned = BatchOTCoupling().pair(x0, x1, groups)
    start = 0
    for n in sizes:
        rows = slice(start, start + n)
        _, expected = OTCoupling().pair(x0[rows], x1[rows], groups[rows, 1])
        assert torch.allclose(aligned[rows], expected, atol=1e-10)
        start += n


def test_minibatch_hands_each_molecule_the_draw_that_fits_it():
    # molecule 0's draw is molecule 1 rotated and vice versa: exchanging the
    # draws aligns both exactly, keeping them cannot
    a, b = cloud(6, 30), cloud(6, 31)
    x0 = torch.cat([a, b])
    x1 = torch.cat([b @ rotation(32), a @ rotation(33)])
    groups = torch.stack([torch.arange(2).repeat_interleave(6), torch.arange(12)], -1)
    _, kept = BatchOTCoupling().pair(x0, x1, groups)
    _, exchanged = BatchOTCoupling(minibatch=True).pair(x0, x1, groups)
    assert sq_distance(x0, exchanged) < 1e-12 < sq_distance(x0, kept)


def test_batch_ot_with_the_molecule_index_alone_reorders_across_elements():
    sizes = (5, 7)
    groups = batch_groups(sizes)
    x0 = torch.cat([cloud(n, 50 + i) for i, n in enumerate(sizes)])
    x1 = torch.cat([cloud(n, 60 + i) for i, n in enumerate(sizes)])
    _, by_element = BatchOTCoupling().pair(x0, x1, groups)
    _, whole = BatchOTCoupling().pair(x0, x1, groups[:, :1])
    _, whole_minibatch = BatchOTCoupling(minibatch=True).pair(x0, x1, groups[:, :1])
    assert sq_distance(x0, whole) < sq_distance(x0, by_element)
    assert torch.allclose(whole_minibatch, whole)  # no two molecules of equal size


def test_ot_couplings_refuse_the_wrong_layout():
    x = torch.randn(6, 3)
    with pytest.raises(ValueError, match="BatchOTCoupling"):
        OTCoupling().pair(x, x, batch_groups((3, 3)))
    with pytest.raises(ValueError, match="molecule index"):
        BatchOTCoupling().pair(x, x, torch.arange(6))
    with pytest.raises(ValueError, match="positions"):
        OTCoupling().pair(torch.randn(6, 4), torch.randn(6, 4))


def positions(coupling):
    return Variable(
        name="positions",
        view=properties.R,
        per="atom",
        noising=Interpolant(FlowMatching(), coupling=coupling),
        parametrization=VelocityParametrization(),
        output_key="prediction",
    )


def test_diffuse_runs_one_structure_and_a_collated_batch():
    one = {
        properties.Z: torch.tensor([1, 6, 1, 8, 1]),
        properties.R: cloud(5, 40).float(),
        properties.n_atoms: torch.tensor([5]),
    }
    out = Diffuse([positions(OTCoupling())])(one)
    assert torch.isfinite(out["label_positions"]).all()

    sizes = torch.tensor([3, 5, 5])
    batch = {
        properties.Z: torch.randint(1, 4, (13,)),
        properties.R: torch.randn(13, 3),
        properties.idx_m: torch.arange(3).repeat_interleave(sizes),
        properties.n_atoms: sizes,
    }
    out = Diffuse([positions(BatchOTCoupling(minibatch=True))])(batch)
    assert torch.isfinite(out["label_positions"]).all()
