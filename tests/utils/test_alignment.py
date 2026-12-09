import torch

from schnetpack.utils.alignment import kabsch_align


def rotation(seed):
    g = torch.Generator().manual_seed(seed)
    r = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))[0]
    return r * torch.linalg.det(r)  # flip a reflection into a rotation


def centered(x):
    return x - x.mean(0)


def test_a_rotated_copy_aligns_back_and_keeps_its_centroid():
    q = torch.randn(10, 3, dtype=torch.float64)
    p = q @ rotation(0) + 5.0
    aligned = kabsch_align(p, q)
    assert torch.allclose(centered(aligned), centered(q), atol=1e-10)
    assert torch.allclose(aligned.mean(0), p.mean(0), atol=1e-10)


def test_a_mirror_image_is_not_reflected_back():
    q = torch.randn(10, 3, dtype=torch.float64)
    mirror = q * torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)
    aligned = kabsch_align(mirror, q)
    assert (centered(aligned) - centered(q)).norm() > 0.1
    # only rotated: distances within the cloud are unchanged
    assert torch.allclose(torch.cdist(aligned, aligned), torch.cdist(mirror, mirror))


def test_segments_are_rotated_independently():
    q = torch.randn(10, 3, dtype=torch.float64)
    segments = torch.tensor([0] * 4 + [1] * 6)
    p = torch.cat([q[:4] @ rotation(1), q[4:] @ rotation(2)])
    aligned = kabsch_align(p, q, segments)
    for rows in (slice(0, 4), slice(4, 10)):
        assert torch.allclose(centered(aligned[rows]), centered(q[rows]), atol=1e-10)
