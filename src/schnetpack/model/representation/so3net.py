from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

import schnetpack.nn as snn
import schnetpack.nn.so3 as so3
import schnetpack.properties as properties
from schnetpack.model_format import register
from schnetpack.nn.ops.so3_message import so3_message_pairs, so3_message_supported

__all__ = ["SO3net"]


@register
class SO3net(nn.Module):
    """
    A simple SO3-equivariant representation using spherical harmonics and
    Clebsch-Gordon tensor products.

    """

    # a class default, so that models pickled before the option load
    fused_kernel: bool = False

    def __init__(
        self,
        n_atom_basis: int,
        n_interactions: int,
        lmax: int,
        radial_basis: nn.Module,
        cutoff_fn: Callable | None = None,
        shared_interactions: bool = False,
        return_vector_representation: bool = False,
        activation: Callable | None = F.silu,
        nuclear_embedding: nn.Module | None = None,
        electronic_embeddings: list | None = None,
        fused_kernel: bool = False,
        layer_norm: bool = False,
    ):
        """
        Args:
            n_atom_basis: number of features to describe atomic environments.
                This determines the size of each embedding vector; i.e. embeddings_dim.
            n_interactions: number of interaction blocks.
            lmax: maximum angular momentum of spherical harmonics basis
            radial_basis: layer for expanding interatomic distances in a basis set
            cutoff_fn: cutoff function
            shared_interactions:
            return_vector_representation: return l=1 features in Cartesian XYZ order
                (e.g. for DipoleMoment output module)
            nuclear_embedding: custom nuclear embedding (e.g. spk.nn.embeddings.NuclearEmbedding)
            electronic_embeddings: list of electronic embeddings. E.g. for spin and
                charge (see spk.nn.embeddings.ElectronicEmbedding)
            fused_kernel: on CUDA with Triton, sum the messages of each convolution in
                one kernel (:class:`schnetpack.nn.SO3Convolution`): the same results,
                2-4x faster to train energies from lmax 2 and forces from lmax 3, about
                even for forces at lmax 2, no gain at lmax 1.
            layer_norm: normalize the features of every atom after each interaction
                block (:class:`schnetpack.nn.SO3LayerNorm`). Without it nothing
                bounds them: the messages are sums over the neighbors and each block
                multiplies features with features, so on structures far from the
                training data (many neighbors, the noisy structures of a generative
                model) they can grow from block to block without limit.
        """
        super().__init__()

        self.n_atom_basis = n_atom_basis
        self.n_interactions = n_interactions
        self.lmax = lmax
        self.fused_kernel = fused_kernel
        self.cutoff_fn = cutoff_fn
        # a buffer, so that .to() moves it (deploy reads it); not in the state dict
        self.register_buffer("cutoff", cutoff_fn.cutoff.clone(), persistent=False)
        self.radial_basis = radial_basis
        self.return_vector_representation = return_vector_representation
        self.activation = activation

        # initialize embeddings
        if nuclear_embedding is None:
            nuclear_embedding = nn.Embedding(100, n_atom_basis)
        self.embedding = nuclear_embedding
        if electronic_embeddings is None:
            electronic_embeddings = []
        electronic_embeddings = nn.ModuleList(electronic_embeddings)
        self.electronic_embeddings = electronic_embeddings

        # initialize shperical harmonics
        self.sphharm = so3.RealSphericalHarmonics(lmax=lmax)

        # initialize filters
        self.so3convs = snn.replicate_module(
            lambda: so3.SO3Convolution(
                lmax, n_atom_basis, self.radial_basis.n_rbf, fused_kernel=fused_kernel
            ),
            self.n_interactions,
            shared_interactions,
        )

        # initialize interaction blocks
        self.mixings1 = snn.replicate_module(
            lambda: nn.Linear(n_atom_basis, n_atom_basis, bias=False),
            self.n_interactions,
            shared_interactions,
        )
        self.mixings2 = snn.replicate_module(
            lambda: nn.Linear(n_atom_basis, n_atom_basis, bias=False),
            self.n_interactions,
            shared_interactions,
        )
        self.mixings3 = snn.replicate_module(
            lambda: nn.Linear(n_atom_basis, n_atom_basis, bias=False),
            self.n_interactions,
            shared_interactions,
        )
        self.gatings = snn.replicate_module(
            lambda: so3.SO3ParametricGatedNonlinearity(n_atom_basis, lmax),
            self.n_interactions,
            shared_interactions,
        )
        self.so3product = so3.SO3TensorProduct(lmax)
        self.norms = snn.replicate_module(
            lambda: (
                so3.SO3LayerNorm(n_atom_basis, lmax) if layer_norm else nn.Identity()
            ),
            self.n_interactions,
            shared_interactions,
        )

    def __setstate__(self, state):
        super().__setstate__(state)
        if "norms" not in self._modules:  # a model pickled before the option
            self.norms = nn.ModuleList(
                [nn.Identity() for _ in range(self.n_interactions)]
            )

    @torch.jit.unused
    def _kernel_pairs(
        self,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        cutoff_ij: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[torch.Tensor] | None:
        if not so3_message_supported(cutoff_ij):
            return None
        return so3_message_pairs(idx_i, idx_j, cutoff_ij, atomic_numbers.shape[0])

    def forward(self, inputs: dict[str, torch.Tensor]):
        """
        Compute atomic representations/embeddings.

        Args:
            inputs (dict of torch.Tensor): SchNetPack dictionary of input tensors.

        Returns:
            torch.Tensor: atom-wise representation.
            list of torch.Tensor: intermediate atom-wise representations, if
            return_intermediate=True was used.
        """
        # get tensors from input dictionary
        atomic_numbers = inputs[properties.Z]
        r_ij = inputs[properties.Rij]
        idx_i = inputs[properties.idx_i]
        idx_j = inputs[properties.idx_j]

        if self.fused_kernel and not torch.jit.is_scripting():
            # the kernel needs the pairs by center, and not every neighbor list sorts them
            order = torch.argsort(idx_i.to(torch.int32), stable=True)
            r_ij, idx_i, idx_j = r_ij[order], idx_i[order], idx_j[order]

        # compute atom and pair features
        d_ij = torch.norm(r_ij, dim=1, keepdim=True)
        dir_ij = r_ij / d_ij

        Yij = self.sphharm(dir_ij)
        radial_ij = self.radial_basis(d_ij)
        cutoff_ij = self.cutoff_fn(d_ij)[..., None]

        pairs: list[torch.Tensor] | None = None
        if self.fused_kernel and not torch.jit.is_scripting():
            pairs = self._kernel_pairs(idx_i, idx_j, cutoff_ij, atomic_numbers)

        # compute initial embeddings
        x0 = self.embedding(atomic_numbers)
        for embedding in self.electronic_embeddings:
            x0 = x0 + embedding(x0, inputs)
        x0 = x0.unsqueeze(1)

        # compute interaction blocks and update atomic embeddings
        x = so3.scalar2rsh(x0, int(self.lmax))
        for so3conv, mixing1, mixing2, gating, mixing3, norm in zip(
            self.so3convs,
            self.mixings1,
            self.mixings2,
            self.gatings,
            self.mixings3,
            self.norms,
        ):
            dx = so3conv(x, radial_ij, Yij, cutoff_ij, idx_i, idx_j, pairs)
            ddx = mixing1(dx)
            dx = dx + self.so3product(dx, ddx)
            dx = mixing2(dx)
            dx = gating(dx)
            dx = mixing3(dx)
            x = norm(x + dx)

        # collect results
        inputs["scalar_representation"] = x[:, 0]
        inputs["multipole_representation"] = x
        # extract cartesian vector from multipoles: [y, z, x] -> [x, y, z]
        if self.return_vector_representation:
            inputs["vector_representation"] = torch.roll(x[:, 1:4], 1, 1)

        return inputs
