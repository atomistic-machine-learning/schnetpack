"""Rigid alignment of point clouds."""

import torch

__all__ = ["kabsch_align"]


def kabsch_align(
    p: torch.Tensor, q: torch.Tensor, segments: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Rotate each segment of p about its centroid to best match q (Kabsch).

    Row i of p is matched to row i of q. The rotation is proper (det +1) and
    minimizes the squared distance between the centered clouds.

    Args:
        p: points to rotate, shape (n, 3)
        q: target points, shape (n, 3)
        segments: segment id per row, 0 to n_segments - 1, shape (n,);
            None aligns p as one cloud

    Returns:
        p rotated, shape (n, 3); each segment keeps its centroid.
    """
    if segments is None:
        segments = torch.zeros(p.shape[0], dtype=torch.long, device=p.device)
    n_segments = int(segments.max()) + 1 if segments.numel() else 0

    def segment_sum(x):
        out = torch.zeros(n_segments, *x.shape[1:], dtype=x.dtype, device=x.device)
        return out.index_add_(0, segments, x)

    counts = segment_sum(torch.ones_like(p[:, :1]))
    p_mean = (segment_sum(p) / counts)[segments]
    pc = p - p_mean
    qc = q - (segment_sum(q) / counts)[segments]

    # minimize |pc R - qc|^2 over rotations: with H = pc^T qc = U S V^T,
    # R = U diag(1, 1, d) V^T and d = -1 where U V^T would be a reflection
    u, _, vh = torch.linalg.svd(segment_sum(pc[:, :, None] * qc[:, None, :]))
    d = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0).to(p.dtype)
    u = torch.cat([u[..., :2], u[..., 2:] * d[:, None, None]], dim=-1)
    rotation = u @ vh
    return torch.einsum("ni,nij->nj", pc, rotation[segments]) + p_mean
