import pytest
import torch

from schnetpack import properties
from schnetpack.generative import (
    BatchOTCoupling,
    Coupling,
    Diffuse,
    FlowMatching,
    IdentityCoupling,
    Interpolant,
    OTCoupling,
    PCVarianceCoupling,
    PermutationCoupling,
    Variable,
    VelocityParametrization,
)
from schnetpack.utils.alignment import kabsch_align
from tests.utils.test_alignment import rotation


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


# --- couplings: who declares what ---------------------------------------- #


def test_couplings_declare_whether_they_keep_the_marginal():
    # Re-ordering leaves x1's *marginal* untouched (gates the derived sampling
    # prior); reshaping the values does not.
    assert IdentityCoupling.preserves_marginal
    assert PermutationCoupling.preserves_marginal
    assert OTCoupling.preserves_marginal
    assert BatchOTCoupling.preserves_marginal
    assert not PCVarianceCoupling.preserves_marginal


def test_permutation_coupling_stays_inside_its_groups():
    # Atoms may only trade endpoints with atoms of the same element in the same
    # molecule: two molecules of C2H2, laid out as one collated batch.
    torch.manual_seed(0)
    idx_m = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    Z = torch.tensor([6, 6, 1, 1, 6, 6, 1, 1])
    groups = torch.stack([idx_m, Z], dim=-1)
    x0 = torch.randn(8, 3)
    x1 = torch.randn(8, 3)

    _, paired = PermutationCoupling().pair(x0, x1, groups)

    # every endpoint landed on a row it was interchangeable with
    src = torch.tensor([int((x1 == row).all(-1).nonzero()[0]) for row in paired])
    assert torch.equal(idx_m[src], idx_m), "endpoint crossed a molecule boundary"
    assert torch.equal(Z[src], Z), "endpoint crossed an element boundary"
    assert sorted(src.tolist()) == list(range(8)), "not a permutation"


def test_permutation_groups_can_only_lengthen_transport():
    # Restricting the assignment cannot beat the unrestricted optimum.
    torch.manual_seed(1)
    x0, x1 = torch.randn(12, 3), torch.randn(12, 3)
    groups = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    _, free = PermutationCoupling().pair(x0, x1)
    _, blocked = PermutationCoupling().pair(x0, x1, groups)
    assert (x0 - blocked).norm(dim=-1).sum() >= (x0 - free).norm(dim=-1).sum() - 1e-6


def test_single_row_groups_are_the_identity():
    # A block of one has nothing to trade with.
    x0, x1 = torch.randn(5, 3), torch.randn(5, 3)
    _, paired = PermutationCoupling().pair(x0, x1, torch.arange(5))
    assert torch.equal(paired, x1)


def test_groups_must_cover_every_row():
    with pytest.raises(ValueError, match="covers 3 rows but the batch has 5"):
        PermutationCoupling().pair(torch.randn(5, 3), torch.randn(5, 3), torch.zeros(3))


def test_identity_coupling_accepts_groups():
    x0, x1 = torch.randn(4, 3), torch.randn(4, 3)
    out0, out1 = IdentityCoupling().pair(x0, x1, torch.tensor([0, 0, 1, 1]))
    assert torch.equal(out0, x0) and torch.equal(out1, x1)


def test_pc_variance_coupling_refuses_groups():
    # It rescales one cloud's ellipsoid; per-element blocks are the wrong unit.
    with pytest.raises(NotImplementedError, match="no grouped form"):
        PCVarianceCoupling().pair(
            torch.randn(4, 3), torch.randn(4, 3), torch.tensor([0, 0, 1, 1])
        )


def test_couplings_never_draw():
    # A custom coupling must opt in to preserving the marginal explicitly.
    class Undeclared(Coupling):
        def pair(self, x0, x1):
            return x0, x1

    assert not Undeclared.preserves_marginal


def test_coupling_is_abstract():
    with pytest.raises(TypeError):
        Coupling()
