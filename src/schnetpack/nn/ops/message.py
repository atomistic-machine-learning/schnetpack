"""Message passing over atom pairs.

``message_sum(x, w, idx_i, idx_j, dim_size)``
    ``out[i] = sum over pairs p with idx_i[p] == i of x[idx_j[p]] * w[p]``: gather the
    neighbor features, weight them per pair and sum them on the center atom (SchNet's
    continuous-filter convolution).
``pair_product(a, b, idx_a, idx_b)``
    ``out[p] = a[idx_a[p]] * b[idx_b[p]]``: per-pair product of two atom features.

Both are plain PyTorch, which ``torch.compile`` fuses with the surrounding ops.
"""

import torch

__all__ = ["message_sum", "pair_product"]


def message_sum(
    x: torch.Tensor,
    w: torch.Tensor,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
    dim_size: int,
) -> torch.Tensor:
    """
    Sum pair-weighted neighbor features on the center atoms.

    ``out[i] = sum over pairs p with idx_i[p] == i of x[idx_j[p]] * w[p]``, the same
    as ``scatter_add(x[idx_j] * w, idx_i, dim_size)``.

    Args:
        x: atom features of the neighbors, shape ``(n_atoms, ...)``
        w: pair weights, shape ``(n_pairs, ...)`` with the same trailing shape as x
        idx_i: index of the center atom of each pair
        idx_j: index of the neighbor of each pair
        dim_size: number of center atoms

    Returns:
        summed messages, shape ``(dim_size, ...)``
    """
    shape = list(w.shape)
    shape[0] = dim_size
    # in place on a fresh tensor: out-of-place index_add would clone the zeros first
    return w.new_zeros(shape).index_add_(0, idx_i, x[idx_j] * w)


def pair_product(
    a: torch.Tensor, b: torch.Tensor, idx_a: torch.Tensor, idx_b: torch.Tensor
) -> torch.Tensor:
    """
    Per-pair product of two atom features, ``out[p] = a[idx_a[p]] * b[idx_b[p]]``.

    Args:
        a: atom features, shape ``(n_atoms_a, ...)``
        b: atom features, shape ``(n_atoms_b, ...)`` with the same trailing shape as a
        idx_a: row of a for each pair
        idx_b: row of b for each pair

    Returns:
        pair features, shape ``(n_pairs, ...)``
    """
    return a[idx_a] * b[idx_b]
