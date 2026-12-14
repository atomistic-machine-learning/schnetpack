"""
Priors: the distribution of the x1 endpoint.

One object serves both sides of a generative model: training draws x1 for
each data batch, and sampling starts from the same distribution. A prior
maps a batch to a copy with its :attr:`Prior.keys` redrawn, the endpoint
under :attr:`Prior.key`; :meth:`Prior.draw` returns the endpoint alone, for
a variable to write into the structure through its view. The structures
themselves (atom counts, types) come from a
:class:`~schnetpack.dynamics.structures.StructureProvider`, unless the types
are generated: then :class:`MaskPrior` draws them. Periodic positions
start from :class:`UniformCellPrior`. A prior declares
whether its draws are isotropic Gaussian (:attr:`Prior.gaussian`) and their
scale (:attr:`Prior.std`);
:class:`~schnetpack.generative.noising.GaussianInterpolant` checks both, and
only it takes a score or noise head. A draw may read the batch's layout and atom types, never the data
values of the keys it draws.
"""

import abc
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch

from schnetpack import properties
from schnetpack.utils.cell import atom_cells, to_cart

__all__ = [
    "MASK",
    "Prior",
    "GaussianPrior",
    "MaskPrior",
    "CategoricalPrior",
    "HarmonicPrior",
    "UniformCellPrior",
    "uniform_base",
    "noise_like",
]

MASK = 0
"""Class of a masked atom type: no element has Z = 0."""


class Prior(abc.ABC):
    """Distribution of the x1 endpoint: training draws and sampling starts.

    Design: :ref:`design-prior`.
    """

    keys: tuple[str, ...] = (properties.R,)
    """Batch keys a draw overwrites."""

    key: str = properties.R
    """Batch key holding the endpoint x1 an interpolant reads back."""

    gaussian: bool = False
    """Whether draws are independent isotropic Gaussian of scale :attr:`std`.

    :class:`~schnetpack.generative.noising.GaussianInterpolant` requires it,
    and only a Gaussian interpolant takes a score or noise head. Defaults to
    False: a wrong True trains to garbage silently, a wrong False merely
    raises.
    """

    std: float | None = None
    """Scale of the endpoint, or None when it is not a single number.

    A :class:`~schnetpack.generative.noising.GaussianInterpolant` requires
    std equal to its schedule's sigma_max, so that the noising's noise level
    sigma(t) is b(t) * std.
    """

    @abc.abstractmethod
    def __call__(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """
        Draw x1 for a batch.

        Args:
            batch: the structures to draw for. Values under :attr:`keys`,
                when present, give shape, dtype and device but are never
                read; the layout (``idx_m``) and atom types may be read.

        Returns:
            A copy of ``batch`` with :attr:`keys` redrawn.
        """
        raise NotImplementedError

    def draw(
        self, batch: Mapping[str, Any], like: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Draw x1 for a batch and return it, without writing it.

        Args:
            batch: the structures to draw for, as in :meth:`__call__`
            like: stands in for ``batch[key]``: the draw takes its shape,
                dtype and device. Without it, they come from ``batch[key]``
                if present, else from the layout.
        """
        batch = batch if like is None else {**batch, self.key: like}
        return self(batch)[self.key]


class GaussianPrior(Prior):
    """
    Isotropic zero-mean Gaussian N(0, std^2 I) on one block of the batch,
    centered per molecule.

    The endpoint of plain diffusion and flow matching: std = 1 for the
    variance-preserving family, sigma_max for VE. With ``centered=True``
    (default) each segment's mean is subtracted, so x1 lives in the same
    zero-center-of-geometry subspace as data preprocessed with
    :class:`~schnetpack.transform.SubtractCenterOfGeometry`; a
    translation-invariant network cannot learn anything else. Centering
    keeps the draw Gaussian on that subspace, so :attr:`gaussian` stays True,
    but x0 must be centered too. Segments come from ``batch[segment_key]``;
    without it the batch is one group.

    The block is ``batch[key]``, one row per atom or per structure with
    ``dim`` columns; the defaults are the positions. The prior also draws the
    unit noise of a reverse step (:meth:`noise_like`), so a centered variable
    stays centered while it is sampled.

    With ``fixed_key``, rows marked in ``batch[fixed_key]`` (a pocket held by
    :class:`~schnetpack.dynamics.FreezeScaffold`) get neither a draw nor noise,
    and the centering runs over the other rows: the generated atoms keep their
    centre where a model trained with ``Diffuse(context_key=...)`` expects it,
    at the origin.
    """

    gaussian = True

    def __init__(
        self,
        std: float = 1.0,
        centered: bool = True,
        segment_key: str = properties.idx_m,
        key: str = properties.R,
        per: Literal["atom", "structure"] = "atom",
        dim: int = 3,
        fixed_key: str | None = None,
    ):
        """
        Args:
            std: standard deviation of the endpoint, before centering
            centered: draw in the zero-mean subspace of each segment; set
                False for data without translation symmetry, or when the
                leading axis is independent samples rather than atoms
            segment_key: batch key holding the segment ids (default: the
                molecule index)
            key: batch key the draw is written to; for a state that is not
                a batch entry, such as the cell's parameters, a key the
                batch does not hold, so that :meth:`draw` takes the shape
                from the layout
            per: one row per atom or one row per structure; read only when
                the batch does not hold ``key`` yet
            dim: number of columns of a row; read only when the batch does
                not hold ``key`` yet
            fixed_key: batch key of a boolean per row marking rows held fixed
                (e.g. ``properties.fixed_atoms`` at sampling); absent from the
                batch, every row is drawn
        """
        if per not in ("atom", "structure"):
            raise ValueError(f"per must be 'atom' or 'structure', got {per!r}")
        self.std = std
        self.centered = centered
        self.segment_key = segment_key
        self.fixed_key = fixed_key
        self.key = key
        self.keys = (key,)
        self.per = per
        self.dim = dim

    def __call__(self, batch):
        shape, dtype, device = self._like(batch)
        x = self.std * torch.randn(*shape, dtype=dtype, device=device)
        return {**batch, self.key: self._center(x, batch)}

    def noise_like(self, x: torch.Tensor, batch: Mapping[str, Any]) -> torch.Tensor:
        """
        Unit noise for a reverse step of ``x``, in the prior's subspace.

        Args:
            x: current value of the block, shape (n_rows, ...)
            batch: the batch x belongs to, for the segment ids

        Returns:
            N(0, I) noise shaped like x, centered per segment if the prior is.
        """
        return self._center(torch.randn_like(x), batch)

    def _center(self, x: torch.Tensor, batch: Mapping[str, Any]) -> torch.Tensor:
        fixed = batch.get(self.fixed_key) if self.fixed_key is not None else None
        if fixed is None:
            return self.center(x, batch.get(self.segment_key)) if self.centered else x
        free = ~fixed.bool().reshape(-1, *(1,) * (x.ndim - 1))
        x = torch.where(free, x, 0.0)
        if not self.centered:
            return x
        # the mean of the free rows only: the fixed rows count as their own group
        segments = batch.get(self.segment_key)
        segments = (
            torch.zeros_like(fixed, dtype=torch.long) if segments is None else segments
        )
        groups = 2 * segments + fixed.long()
        return torch.where(free, self.center(x, groups), 0.0)

    def _like(self, batch: Mapping[str, Any]):
        """Shape, dtype and device: from ``batch[key]`` if present, else the layout."""
        if self.key in batch:
            x = batch[self.key]
            return x.shape, x.dtype, x.device
        if properties.n_atoms in batch:
            n_atoms = batch[properties.n_atoms]
            rows = int(n_atoms.sum()) if self.per == "atom" else n_atoms.shape[0]
            return (rows, self.dim), None, n_atoms.device
        if self.per == "atom" and properties.Z in batch:
            z = batch[properties.Z]
            return (z.shape[0], self.dim), None, z.device
        raise KeyError(
            f"cannot infer the shape of {self.key!r}: the batch holds neither "
            f"it, {properties.n_atoms!r} nor {properties.Z!r}"
        )

    @staticmethod
    def center(x: torch.Tensor, segments: torch.Tensor | None) -> torch.Tensor:
        """
        Subtract each segment's mean along the leading axis.

        Args:
            x: batch to center, shape (n, ...)
            segments: segment id per row, shape (n,); None centers x as one
                group
        """
        if segments is None:
            return x - x.mean(0, keepdim=True)
        if segments.shape[0] != x.shape[0]:
            raise ValueError(
                f"segment ids must be one per row: got {segments.shape[0]} "
                f"for {x.shape[0]} rows."
            )
        n_segments = int(segments.max()) + 1 if segments.numel() else 0
        index = segments.reshape(-1, *(1,) * (x.ndim - 1)).expand_as(x)
        totals = torch.zeros(
            n_segments, *x.shape[1:], dtype=x.dtype, device=x.device
        ).scatter_add_(0, index, x)
        counts = torch.zeros(n_segments, dtype=x.dtype, device=x.device).scatter_add_(
            0, segments, torch.ones_like(segments, dtype=x.dtype)
        )
        means = totals / counts.reshape(-1, *(1,) * (x.ndim - 1))
        return x - means[segments]


class MaskPrior(Prior):
    """
    Every atom type masked: the prior of absorbing-state type diffusion.

    Writes :data:`MASK` for every atom, shaped like ``batch[Z]`` if present,
    else one per atom of ``batch[n_atoms]``.
    """

    keys = (properties.Z,)
    key = properties.Z

    def __call__(self, batch):
        if properties.Z in batch:
            z = batch[properties.Z]
            return {**batch, properties.Z: torch.full_like(z, MASK)}
        if properties.n_atoms not in batch:
            raise KeyError(
                f"cannot infer the number of atoms: the batch holds neither "
                f"{properties.Z!r} nor {properties.n_atoms!r}"
            )
        n_atoms = batch[properties.n_atoms]
        z = torch.full(
            (int(n_atoms.sum()),), MASK, dtype=torch.long, device=n_atoms.device
        )
        return {**batch, properties.Z: z}


def uniform_base(n_classes: int = 101, exclude: Sequence[int] = (MASK,)) -> list[float]:
    """
    A uniform type distribution over ``n_classes`` with ``exclude`` at zero.

    The plain-numbers base of a uniform :class:`CategoricalPrior` or
    :class:`~schnetpack.generative.noising.CategoricalNoising`: every class
    equally likely except the masked/absent ones (:data:`MASK` by default, as
    no element has Z = 0). A data-matched (marginal) base is instead the
    training types' frequencies, as plain numbers.
    """
    keep = [c for c in range(n_classes) if c not in set(exclude)]
    p = 1.0 / len(keep)
    return [p if c in set(keep) else 0.0 for c in range(n_classes)]


class CategoricalPrior(Prior):
    """
    Atom types drawn from a fixed distribution ``base`` over the classes: the
    prior of non-absorbing categorical type diffusion (D3PM with a uniform or
    a data-marginal base), the t = 1 endpoint of
    :class:`~schnetpack.generative.noising.CategoricalNoising`.

    Unlike :class:`MaskPrior`, every atom gets a real type, so the whole
    structure is noised and counts in the loss. Pass ``base`` as plain numbers
    (one probability per class, summing to one): :func:`uniform_base` for a
    uniform start, or the training types' frequencies for the data's
    marginal.
    """

    keys = (properties.Z,)
    key = properties.Z

    def __init__(self, base: Sequence[float]):
        """
        Args:
            base: probability per class, length n_classes, summing to one;
                class :data:`MASK` is usually zero
        """
        total = float(sum(base))
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"base must sum to one, got {total}")
        self.base = torch.tensor(base, dtype=torch.double)

    def __call__(self, batch):
        if properties.Z in batch:
            n, device = batch[properties.Z].shape[0], batch[properties.Z].device
        elif properties.n_atoms in batch:
            n_atoms = batch[properties.n_atoms]
            n, device = int(n_atoms.sum()), n_atoms.device
        else:
            raise KeyError(
                f"cannot infer the number of atoms: the batch holds neither "
                f"{properties.Z!r} nor {properties.n_atoms!r}"
            )
        probs = self.base.to(device=device).expand(n, -1)
        z = torch.multinomial(probs, 1).squeeze(-1).to(torch.long)
        return {**batch, properties.Z: z}


class HarmonicPrior(Prior):
    """
    Positions drawn from the harmonic (graph-Laplacian) prior of ET-Flow:
    each structure is a Gaussian that pulls connected atoms together,

        p(x) proportional to exp(-1/2 x^T (alpha I + L) x),  L = D - A,

    with A the adjacency of the structure's graph and D its degree. The graph
    comes from the batch's neighbor list (``edge_keys``, default
    ``idx_i``/``idx_j``), so a connectivity must be built before the prior
    reads it -- for molecules without bonds, a cutoff neighbor list on the
    clean structure, or an all-to-all list placed among the dataset
    transforms. ``alpha`` regularizes the Laplacian (its zero translation mode)
    so the covariance (alpha I + L)^{-1} is finite; a larger alpha loosens the
    pull toward a plain Gaussian.

    Draws are Gaussian but not isotropic, so :attr:`gaussian` is False: use it
    with a plain :class:`~schnetpack.generative.noising.Interpolant`, a
    velocity head and an ODE step, as ET-Flow does. The draw is centered per
    structure, so x0 must be centered too.
    """

    keys = (properties.R,)
    key = properties.R

    def __init__(
        self,
        alpha: float = 1.0,
        edge_keys: tuple[str, str] = (properties.idx_i, properties.idx_j),
        dim: int = 3,
    ):
        """
        Args:
            alpha: ridge added to the Laplacian diagonal; sets the overall
                scale and keeps the covariance finite
            edge_keys: batch keys of the edge endpoints (center, neighbor)
            dim: number of position components
        """
        if alpha <= 0.0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        self.alpha = alpha
        self.edge_keys = edge_keys
        self.dim = dim

    def __call__(self, batch):
        key_i, key_j = self.edge_keys
        if key_i not in batch or key_j not in batch:
            raise KeyError(
                f"HarmonicPrior reads the graph from {key_i!r}/{key_j!r}; build "
                "a neighbor list before it (e.g. an all-to-all list among the "
                "dataset transforms, or a cutoff list on the clean structure)"
            )
        idx_i, idx_j = batch[key_i].long(), batch[key_j].long()
        n = (
            int(batch[properties.n_atoms].sum())
            if properties.n_atoms in batch
            else (
                batch[properties.Z].shape[0]
                if properties.Z in batch
                else int(idx_i.max()) + 1
            )
        )
        idx_m = batch.get(properties.idx_m)
        if idx_m is None:
            idx_m = torch.zeros(n, dtype=torch.long, device=idx_i.device)
        device = idx_i.device
        x = torch.zeros(n, self.dim, dtype=torch.double, device=device)
        for m in range(int(idx_m.max()) + 1 if n else 0):
            rows = (idx_m == m).nonzero(as_tuple=True)[0]
            k = rows.shape[0]
            local = torch.full((n,), -1, dtype=torch.long, device=device)
            local[rows] = torch.arange(k, device=device)
            edge = idx_m[idx_i] == m
            li, lj = local[idx_i[edge]], local[idx_j[edge]]
            adj = torch.zeros(k, k, dtype=torch.double, device=device)
            adj[li, lj] = 1.0
            adj = ((adj + adj.T) > 0).to(adj)  # one undirected edge per pair
            lap = torch.diag(adj.sum(1)) - adj  # L = D - A
            prec = self.alpha * torch.eye(k, dtype=torch.double, device=device) + lap
            # x ~ N(0, prec^{-1}): solve L_prec^T x = z with the Cholesky factor
            chol = torch.linalg.cholesky(prec)
            z = torch.randn(k, self.dim, dtype=torch.double, device=device)
            x[rows] = torch.linalg.solve_triangular(chol.T, z, upper=True)
        x = GaussianPrior.center(x, idx_m)
        like = batch.get(self.key)
        return {
            **batch,
            self.key: x.to(
                like.dtype if like is not None else torch.get_default_dtype()
            ),
        }


class UniformCellPrior(Prior):
    """
    Positions uniform in each structure's cell: the start of periodic
    positions, whose wrapped Gaussian is flat once sigma exceeds the cell.

    Reads the cell, so the cell has to be drawn first.
    """

    keys = (properties.R,)
    key = properties.R

    def __call__(self, batch):
        cells = atom_cells(batch)
        frac = torch.rand(cells.shape[0], 3, dtype=cells.dtype, device=cells.device)
        return {**batch, properties.R: to_cart(frac, cells)}


def noise_like(prior: Prior, x: torch.Tensor, batch: Mapping[str, Any]) -> torch.Tensor:
    """
    Unit noise for a reverse step of ``x``: the prior's own
    (:meth:`GaussianPrior.noise_like`) if it draws one, else
    ``torch.randn_like``.
    """
    draw = getattr(prior, "noise_like", None)
    return draw(x, batch) if draw is not None else torch.randn_like(x)
