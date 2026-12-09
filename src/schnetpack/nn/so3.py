import math

import torch
import torch.nn as nn

import schnetpack.nn as snn
from schnetpack.model_format import register
from schnetpack.utils import as_dtype

from .ops.math import binom
from .ops.so3 import (
    clebsch_gordan_by_l,
    generate_clebsch_gordan_rsh,
    sh_indices,
    sparsify_clebsch_gordon,
)
from .ops.so3_message import so3_message, so3_message_pairs, so3_message_supported

__all__ = [
    "RealSphericalHarmonics",
    "rsh_l2_to_matrix",
    "SO3TensorProduct",
    "SO3Convolution",
    "SO3GatedNonlinearity",
    "SO3ParametricGatedNonlinearity",
    "SO3LayerNorm",
]


@register
class RealSphericalHarmonics(nn.Module):
    """
    Generates the real spherical harmonics for a batch of vectors.

    Note:
        The vectors passed to this layer are assumed to be normalized to unit length.

    Spherical harmonics are generated up to angular momentum `lmax` in dimension 1,
    according to the following order:
    - l=0, m=0
    - l=1, m=-1
    - l=1, m=0
    - l=1, m=1
    - l=2, m=-2
    - l=2, m=-1
    - etc.
    """

    def __init__(self, lmax: int, dtype_str: str = "float32"):
        """
        Args:
            lmax: maximum angular momentum
            dtype_str: dtype for spherical harmonics coefficients
        """
        super().__init__()
        self.lmax = lmax

        (
            powers,
            zpow,
            cAm,
            cBm,
            cPi,
        ) = self._generate_Ylm_coefficients(lmax)

        dtype = as_dtype(dtype_str)
        self.register_buffer("powers", powers.to(dtype=dtype), False)
        self.register_buffer("zpow", zpow.to(dtype=dtype), False)
        self.register_buffer("cAm", cAm.to(dtype=dtype), False)
        self.register_buffer("cBm", cBm.to(dtype=dtype), False)
        self.register_buffer("cPi", cPi.to(dtype=dtype), False)

        ls = torch.arange(0, lmax + 1)
        nls = 2 * ls + 1
        # buffers, so that .to() moves them with the model: on the CPU, compiled
        # graphs would hold CPU ops and eager calls copy them to the GPU every time
        self.register_buffer("lidx", torch.repeat_interleave(ls, nls), False)
        self.register_buffer(
            "midx", torch.cat([torch.arange(-l, l + 1) for l in ls]), False
        )

        self.register_buffer("flidx", self.lidx.to(dtype=dtype), False)

    def _generate_Ylm_coefficients(self, lmax: int):
        # see: https://en.wikipedia.org/wiki/Spherical_harmonics#Real_forms

        # calculate Am/Bm coefficients
        m = torch.arange(1, lmax + 1, dtype=torch.float64)[:, None]
        p = torch.arange(0, lmax + 1, dtype=torch.float64)[None, :]
        mask = p <= m
        mCp = binom(m, p)
        cAm = mCp * torch.cos(0.5 * math.pi * (m - p))
        cBm = mCp * torch.sin(0.5 * math.pi * (m - p))
        cAm *= mask
        cBm *= mask
        powers = torch.stack([torch.broadcast_to(p, cAm.shape), m - p], dim=-1)
        powers *= mask[:, :, None]

        # calculate Pi coefficients
        l = torch.arange(0, lmax + 1, dtype=torch.float64)[:, None, None]
        m = torch.arange(0, lmax + 1, dtype=torch.float64)[None, :, None]
        k = torch.arange(0, lmax // 2 + 1, dtype=torch.float64)[None, None, :]
        cPi = torch.sqrt(torch.exp(torch.lgamma(l - m + 1) - torch.lgamma(l + m + 1)))
        cPi = cPi * (-1) ** k * 2 ** (-l) * binom(l, k) * binom(2 * l - 2 * k, l)
        cPi *= torch.exp(torch.lgamma(l - 2 * k + 1) - torch.lgamma(l - 2 * k - m + 1))
        zpow = l - 2 * k - m

        # masking of invalid entries
        cPi = torch.nan_to_num(cPi, 100.0)
        mask1 = k <= torch.floor((l - m) / 2)
        mask2 = l >= m
        mask = mask1 * mask2
        cPi *= mask
        zpow *= mask

        return powers, zpow, cAm, cBm, cPi

    def forward(self, directions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            directions: batch of unit-length 3D vectors (Nx3)

        Returns:
            real spherical harmonics up ton angular momentum `lmax`
        """
        target_shape = [
            directions.shape[0],
            self.powers.shape[0],
            self.powers.shape[1],
            2,
        ]
        Rs = torch.broadcast_to(directions[:, None, None, :2], target_shape)
        pows = torch.broadcast_to(self.powers[None], target_shape)

        Rs = torch.where(pows == 0, torch.ones_like(Rs), Rs)

        temp = Rs**self.powers
        monomials_xy = torch.prod(temp, dim=-1)

        Am = torch.sum(monomials_xy * self.cAm[None], 2)
        Bm = torch.sum(monomials_xy * self.cBm[None], 2)
        ABm = torch.cat(
            [
                torch.flip(Bm, (1,)),
                math.sqrt(0.5)
                * torch.ones(
                    (Am.shape[0], 1), device=directions.device, dtype=directions.dtype
                ),
                Am,
            ],
            dim=1,
        )
        ABm = ABm[:, self.midx + self.lmax]

        target_shape = [
            directions.shape[0],
            self.zpow.shape[0],
            self.zpow.shape[1],
            self.zpow.shape[2],
        ]
        z = torch.broadcast_to(directions[:, 2, None, None, None], target_shape)
        zpows = torch.broadcast_to(self.zpow[None], target_shape)
        z = torch.where(zpows == 0, torch.ones_like(z), z)
        zk = z**zpows

        Pi = torch.sum(zk * self.cPi, dim=-1)  # batch x L x M
        Pi_lm = Pi[:, self.lidx, abs(self.midx)]
        sphharm = torch.sqrt((2 * self.flidx + 1) / (2 * math.pi)) * Pi_lm * ABm
        return sphharm


def scalar2rsh(x: torch.Tensor, lmax: int) -> torch.Tensor:
    """
    Expand scalar tensor to spherical harmonics shape with angular momentum up to `lmax`

    Args:
        x: tensor of shape [N, *]
        lmax: maximum angular momentum

    Returns:
        zero-padded tensor to shape [N, (lmax+1)^2, *]
    """
    y = torch.cat(
        [
            x,
            torch.zeros(
                (x.shape[0], int((lmax + 1) ** 2 - 1), x.shape[2]),
                device=x.device,
                dtype=x.dtype,
            ),
        ],
        dim=1,
    )
    return y


def rsh_l2_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """
    The symmetric traceless 3x3 matrices of l=2 real spherical harmonics components.

    Rotating the components rotates the matrix T as R T R^T, and the Frobenius norm
    of T is the norm of the components. For the harmonics of a unit vector r,
    T is proportional to r r^T - 1/3.

    Args:
        x: components in the order of :class:`RealSphericalHarmonics`,
            m = -2 ... 2 (xy, yz, 3z^2 - r^2, xz, x^2 - y^2), shape ``[*, 5]``

    Returns:
        matrices of shape ``[*, 3, 3]``
    """
    xy, yz, zz, xz, xx_yy = (x * math.sqrt(0.5)).unbind(-1)
    zz = zz / math.sqrt(3.0)
    return torch.stack(
        [
            torch.stack([xx_yy - zz, xy, xz], dim=-1),
            torch.stack([xy, -xx_yy - zz, yz], dim=-1),
            torch.stack([xz, yz, 2.0 * zz], dim=-1),
        ],
        dim=-2,
    )


@register
class SO3TensorProduct(nn.Module):
    r"""
    SO3-equivariant Clebsch-Gordon tensor product.

    With combined indexing s=(l,m), this can be written as:

    .. math::

        y_{s,f} = \sum_{s_1,s_2} x_{2,s_2,f} x_{1,s_2,f}  C_{s_1,s_2}^{s}

    """

    def __init__(self, lmax: int):
        super().__init__()
        self.lmax = lmax

        cg = generate_clebsch_gordan_rsh(lmax).to(torch.float32)
        cg, idx_in_1, idx_in_2, idx_out = sparsify_clebsch_gordon(cg)
        self.register_buffer("idx_in_1", idx_in_1, persistent=False)
        self.register_buffer("idx_in_2", idx_in_2, persistent=False)
        self.register_buffer("idx_out", idx_out, persistent=False)
        self.register_buffer("clebsch_gordan", cg, persistent=False)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x1: atom-wise SO3 features, shape: [n_atoms, (l_max+1)^2, n_features]
            x2: atom-wise SO3 features, shape: [n_atoms, (l_max+1)^2, n_features]

        Returns:
            y: product of SO3 features

        """
        x1 = x1[:, self.idx_in_1, :]
        x2 = x2[:, self.idx_in_2, :]
        y = x1 * x2 * self.clebsch_gordan[None, :, None]
        y = snn.scatter_add(y, self.idx_out, dim_size=int((self.lmax + 1) ** 2), dim=1)
        return y


@register
class SO3Convolution(nn.Module):
    r"""
    SO3-equivariant convolution using Clebsch-Gordon tensor product.

    With combined indexing s=(l,m), this can be written as:

    .. math::

        y_{i,s,f} = \sum_{j,s_1,s_2} x_{j,s_2,f} W_{s_1,f}(r_{ij}) Y_{s_1}(r_{ij}) C_{s_1,s_2}^{s}

    """

    # a class default, so that models pickled before the option load
    fused_kernel: bool = False

    def __init__(
        self,
        lmax: int,
        n_atom_basis: int,
        n_radial: int,
        fused_kernel: bool = False,
    ):
        """
        Args:
            lmax: maximum angular momentum
            n_atom_basis: number of features per atom and angular momentum
            n_radial: number of radial basis functions
            fused_kernel: on CUDA with Triton, sum the messages in one kernel
                (:func:`schnetpack.nn.ops.so3_message.so3_message`): the same result,
                2-4x faster to train energies from lmax 2 and forces from lmax 3, about
                even for forces at lmax 2, no gain at lmax 1. Pairs must be sorted by
                center. The sparse sum runs on CPU and under TorchScript.
        """
        super().__init__()
        self.lmax = lmax
        self.n_atom_basis = n_atom_basis
        self.n_radial = n_radial
        self.fused_kernel = fused_kernel

        cg = generate_clebsch_gordan_rsh(lmax).to(torch.float32)
        cg, idx_in_1, idx_in_2, idx_out = sparsify_clebsch_gordon(cg)
        self.register_buffer("idx_in_1", idx_in_1, persistent=False)
        self.register_buffer("idx_in_2", idx_in_2, persistent=False)
        self.register_buffer("idx_out", idx_out, persistent=False)
        self.register_buffer("clebsch_gordan", cg, persistent=False)

        self.filternet = snn.Dense(
            n_radial, n_atom_basis * (self.lmax + 1), activation=None
        )

        lidx, _ = sh_indices(lmax)
        self.register_buffer("Widx", lidx[self.idx_in_1])
        if fused_kernel:
            self.register_buffer("cg_by_l", clebsch_gordan_by_l(lmax), persistent=False)

    @torch.jit.unused
    def _use_kernel(self, x: torch.Tensor) -> bool:
        return self.fused_kernel and so3_message_supported(x)

    @torch.jit.unused
    def _fused_message(
        self,
        x: torch.Tensor,
        radial_ij: torch.Tensor,
        dir_ij: torch.Tensor,
        cutoff_ij: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        pairs: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        n_l = self.lmax + 1
        Wij = self.filternet(radial_ij) * cutoff_ij
        Wij = torch.reshape(Wij, (-1, n_l, self.n_atom_basis))
        G = torch.reshape(dir_ij @ self.cg_by_l, (-1, n_l, n_l**2, n_l**2))
        if pairs is None:
            pairs = so3_message_pairs(idx_i, idx_j, cutoff_ij, x.shape[0])
        return so3_message(x, Wij, G, pairs)

    def _compute_radial_filter(
        self, radial_ij: torch.Tensor, cutoff_ij: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute radial (rotationally-invariant) filter

        Args:
            radial_ij: radial basis functions with shape [n_neighbors, n_radial_basis]
            cutoff_ij: cutoff function with shape [n_neighbors, 1]

        Returns:
            Wij: radial filters with shape [n_neighbors, n_clebsch_gordon, n_features]
        """
        Wij = self.filternet(radial_ij) * cutoff_ij
        Wij = torch.reshape(Wij, (-1, self.lmax + 1, self.n_atom_basis))
        Wij = Wij[:, self.Widx]
        return Wij

    def forward(
        self,
        x: torch.Tensor,
        radial_ij: torch.Tensor,
        dir_ij: torch.Tensor,
        cutoff_ij: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        pairs: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: atom-wise SO3 features, shape: [n_atoms, (l_max+1)^2, n_atom_basis]
            radial_ij: radial basis functions with shape [n_neighbors, n_radial_basis]
            dir_ij: direction from atom i to atom j, scaled to unit length
                [n_neighbors, 3]
            cutoff_ij: cutoff function with shape [n_neighbors, 1]
            idx_i: indices for atom i
            idx_j: indices for atom j
            pairs: for ``fused_kernel``,
                :func:`~schnetpack.nn.ops.so3_message.so3_message_pairs`, to share one
                sort between convolutions; computed here if None

        Returns:
            y: convolved SO3 features

        """
        if not torch.jit.is_scripting() and self._use_kernel(x):
            return self._fused_message(
                x, radial_ij, dir_ij, cutoff_ij, idx_i, idx_j, pairs
            )

        xj = x[idx_j[:, None], self.idx_in_2[None, :], :]
        Wij = self._compute_radial_filter(radial_ij, cutoff_ij)

        v = (
            Wij
            * dir_ij[:, self.idx_in_1, None]
            * self.clebsch_gordan[None, :, None]
            * xj
        )
        yij = snn.scatter_add(
            v, self.idx_out, dim_size=int((self.lmax + 1) ** 2), dim=1
        )
        y = snn.scatter_add(yij, idx_i, dim_size=x.shape[0])
        return y


@register
class SO3ParametricGatedNonlinearity(nn.Module):
    r"""
    SO3-equivariant parametric gated nonlinearity.

    With combined indexing s=(l,m), this can be written as:

    .. math::

        y_{i,s,f} = x_{j,s,f} * \sigma(f(x_{j,0,\cdot}))

    """

    def __init__(self, n_in: int, lmax: int):
        super().__init__()
        self.lmax = lmax
        self.n_in = n_in
        self.register_buffer("lidx", sh_indices(lmax)[0], False)
        self.scaling = nn.Linear(n_in, n_in * (lmax + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = x[:, 0, :]
        h = self.scaling(s0).reshape(-1, self.lmax + 1, self.n_in)
        h = h[:, self.lidx]
        y = x * torch.sigmoid(h)
        return y


@register
class SO3GatedNonlinearity(nn.Module):
    r"""
    SO3-equivariant gated nonlinearity.

    With combined indexing s=(l,m), this can be written as:

    .. math::

        y_{i,s,f} = x_{j,s,f} * \sigma(x_{j,0,\cdot})

    """

    def __init__(self, lmax: int):
        super().__init__()
        self.lmax = lmax
        self.register_buffer("lidx", sh_indices(lmax)[0], False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = x[:, 0, :]
        y = x * torch.sigmoid(s0[:, None, :])
        return y


@register
class SO3LayerNorm(nn.Module):
    r"""
    Layer normalization of SO3 features, per atom.

    The scalars (l=0) pass through :class:`torch.nn.LayerNorm`. For each
    l >= 1, the features are divided by their root mean square over m and the
    features, and multiplied by a learned weight per feature:

    .. math::

        y_{i,(l,m),f} = w_{l,f} \, x_{i,(l,m),f} \Big/
            \sqrt{\mathrm{mean}_{m,f} \, x_{i,(l,m),f}^2 + \epsilon}

    The root mean square of an l block does not change when the structure
    turns, so the layer is equivariant. Whatever the size of its input, the
    output is of the size of the weights.
    """

    def __init__(self, n_atom_basis: int, lmax: int, eps: float = 1e-5):
        """
        Args:
            n_atom_basis: number of features per atom and angular momentum
            lmax: maximum angular momentum
            eps: added to the mean square, for features that vanish
        """
        super().__init__()
        self.lmax = lmax
        self.eps = eps
        self.scalar = nn.LayerNorm(n_atom_basis, eps=eps)
        self.weight = nn.Parameter(torch.ones(lmax, n_atom_basis))  # row l - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: atom-wise SO3 features, shape: [n_atoms, (l_max+1)^2, n_features]
        """
        blocks = [self.scalar(x[:, 0]).unsqueeze(1)]
        for l in range(1, self.lmax + 1):  # noqa: E741
            block = x[:, l * l : (l + 1) * (l + 1)]
            mean_square = block.pow(2).mean(dim=[1, 2], keepdim=True)
            blocks.append(
                block / torch.sqrt(mean_square + self.eps) * self.weight[l - 1]
            )
        return torch.cat(blocks, dim=1)
