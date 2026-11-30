from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

import schnetpack.nn as snn
import schnetpack.properties as properties
from schnetpack.model_format import register
from schnetpack.nn.ops.radial_filter import gaussian_band, gaussian_rbf_linear

__all__ = ["PaiNN", "PaiNNInteraction", "PaiNNMixing"]


@register
class PaiNNInteraction(nn.Module):
    r"""PaiNN interaction block for modeling equivariant interactions of atomistic systems."""

    def __init__(self, n_atom_basis: int, activation: Callable):
        """
        Args:
            n_atom_basis: number of features to describe atomic environments.
            activation: if None, no activation function is used.
        """
        super().__init__()
        self.n_atom_basis = n_atom_basis

        self.interatomic_context_net = nn.Sequential(
            snn.Dense(n_atom_basis, n_atom_basis, activation=activation),
            snn.Dense(n_atom_basis, 3 * n_atom_basis, activation=None),
        )

    def forward(
        self,
        q: torch.Tensor,
        mu: torch.Tensor,
        Wij: torch.Tensor,
        dir_ij: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        n_atoms: int,
    ):
        """Compute interaction output.

        Args:
            q: scalar input values
            mu: vector input values
            Wij: filter
            idx_i: index of center atom i
            idx_j: index of neighbors j

        Returns:
            atom features after interaction
        """
        # inter-atomic
        x = self.interatomic_context_net(q)
        xj = x[idx_j]
        muj = mu[idx_j]
        x = Wij * xj

        dq, dmuR, dmumu = torch.split(x, self.n_atom_basis, dim=-1)
        dq = snn.scatter_add(dq, idx_i, dim_size=n_atoms)
        dmu = dmuR * dir_ij[..., None] + dmumu * muj
        dmu = snn.scatter_add(dmu, idx_i, dim_size=n_atoms)

        q = q + dq
        mu = mu + dmu

        return q, mu


@register
class PaiNNMixing(nn.Module):
    r"""PaiNN interaction block for mixing on atom features."""

    def __init__(self, n_atom_basis: int, activation: Callable, epsilon: float = 1e-8):
        """
        Args:
            n_atom_basis: number of features to describe atomic environments.
            activation: if None, no activation function is used.
            epsilon: stability constant added in norm to prevent numerical instabilities
        """
        super().__init__()
        self.n_atom_basis = n_atom_basis

        self.intraatomic_context_net = nn.Sequential(
            snn.Dense(2 * n_atom_basis, n_atom_basis, activation=activation),
            snn.Dense(n_atom_basis, 3 * n_atom_basis, activation=None),
        )
        self.mu_channel_mix = snn.Dense(
            n_atom_basis, 2 * n_atom_basis, activation=None, bias=False
        )
        self.epsilon = epsilon

    def forward(self, q: torch.Tensor, mu: torch.Tensor):
        """Compute intraatomic mixing.

        Args:
            q: scalar input values
            mu: vector input values

        Returns:
            atom features after interaction
        """
        ## intra-atomic
        mu_mix = self.mu_channel_mix(mu)
        mu_V, mu_W = torch.split(mu_mix, self.n_atom_basis, dim=-1)
        mu_Vn = torch.sqrt(torch.sum(mu_V**2, dim=-2, keepdim=True) + self.epsilon)

        ctx = torch.cat([q, mu_Vn], dim=-1)
        x = self.intraatomic_context_net(ctx)

        dq_intra, dmu_intra, dqmu_intra = torch.split(x, self.n_atom_basis, dim=-1)
        dmu_intra = dmu_intra * mu_W

        dqmu_intra = dqmu_intra * torch.sum(mu_V * mu_W, dim=1, keepdim=True)

        q = q + dq_intra + dqmu_intra
        mu = mu + dmu_intra
        return q, mu


@register
class PaiNN(nn.Module):
    """Equivariant message-passing network for the prediction of tensorial properties
    and molecular spectra.

    Introduced in [#painn1]_.

    References:

    .. [#painn1] Schütt, Unke, Gastegger:
       Equivariant message passing for the prediction of tensorial properties and molecular spectra.
       ICML 2021, http://proceedings.mlr.press/v139/schutt21a.html

    """

    # (start, spacing, half_band) of the banded filter, or None for the dense one; a
    # class default, so that models pickled before the option load
    filter_band: tuple[float, float, int] | None = None

    def __init__(
        self,
        n_atom_basis: int,
        n_interactions: int,
        radial_basis: nn.Module,
        cutoff_fn: Callable | None = None,
        activation: Callable | None = F.silu,
        shared_interactions: bool = False,
        shared_filters: bool = False,
        epsilon: float = 1e-8,
        norm_epsilon: float = 0.0,
        nuclear_embedding: nn.Module | None = None,
        electronic_embeddings: list | None = None,
        banded_filter: bool = False,
        layer_norm: bool = False,
    ):
        """
        Args:
            n_atom_basis: number of features to describe atomic environments.
                This determines the size of each embedding vector; i.e. embeddings_dim.
            n_interactions: number of interaction blocks.
            radial_basis: layer for expanding interatomic distances in a basis set
            cutoff_fn: cutoff function
            activation: activation function
            shared_interactions: if True, share the weights across
                interaction blocks.
            shared_interactions: if True, share the weights across
                filter-generating networks.
            epsilon: numerical stability parameter
            norm_epsilon: offset added to the distance when normalizing pair
                directions, ``dir_ij = r_ij / (d_ij + norm_epsilon)``. The
                default 0 gives unit vectors; a positive value keeps messages
                bounded as atoms overlap, e.g. on heavily noised structures in
                generative models (GPFF trains with 1).
            nuclear_embedding: custom nuclear embedding (e.g. spk.nn.embeddings.NuclearEmbedding)
            electronic_embeddings: list of electronic embeddings. E.g. for spin and
                charge (see spk.nn.embeddings.ElectronicEmbedding)
            banded_filter: evaluate the filter network on each pair's band of
                Gaussians (:func:`schnetpack.nn.ops.radial_filter.gaussian_rbf_linear`):
                the same filters (dropped terms below 1e-9 of their weight), and a
                large saving with many narrow Gaussians, e.g. 600 on 150 A. Needs an
                evenly spaced, non-trainable ``GaussianRBF``; runs on CUDA with
                Triton, and densely where the distances need a gradient (forces),
                on CPU and under TorchScript.
            layer_norm: normalize the features of every atom after each interaction
                block (:class:`schnetpack.nn.SO3LayerNorm` with the scalars as l = 0
                and the vectors as l = 1). Without it nothing bounds them: the
                messages are sums over the neighbors, so on structures far from the
                training data (many neighbors, the noisy structures of a generative
                model) they can grow from block to block.
        """
        super().__init__()

        self.n_atom_basis = n_atom_basis
        self.n_interactions = n_interactions
        self.cutoff_fn = cutoff_fn
        # a buffer, so that .to() moves it (deploy reads it); not in the state dict
        self.register_buffer("cutoff", cutoff_fn.cutoff.clone(), persistent=False)
        self.radial_basis = radial_basis
        self.norm_epsilon = norm_epsilon

        # initialize embeddings
        if nuclear_embedding is None:
            nuclear_embedding = nn.Embedding(100, n_atom_basis)
        self.embedding = nuclear_embedding
        if electronic_embeddings is None:
            electronic_embeddings = []
        electronic_embeddings = nn.ModuleList(electronic_embeddings)
        self.electronic_embeddings = electronic_embeddings

        if banded_filter:
            band = None
            if isinstance(radial_basis, snn.GaussianRBF) and not isinstance(
                radial_basis.offsets, nn.Parameter
            ):
                band = gaussian_band(radial_basis.offsets, radial_basis.widths)
            if band is None:
                raise ValueError(
                    "banded_filter needs a non-trainable GaussianRBF with evenly "
                    f"spaced Gaussians of one width, got {radial_basis}"
                )
            self.filter_band = band

        # initialize filter layers
        self.share_filters = shared_filters
        if shared_filters:
            self.filter_net = snn.Dense(
                self.radial_basis.n_rbf, 3 * n_atom_basis, activation=None
            )
        else:
            self.filter_net = snn.Dense(
                self.radial_basis.n_rbf,
                self.n_interactions * n_atom_basis * 3,
                activation=None,
            )

        # initialize interaction blocks
        self.interactions = snn.replicate_module(
            lambda: PaiNNInteraction(
                n_atom_basis=self.n_atom_basis, activation=activation
            ),
            self.n_interactions,
            shared_interactions,
        )
        self.mixing = snn.replicate_module(
            lambda: PaiNNMixing(
                n_atom_basis=self.n_atom_basis, activation=activation, epsilon=epsilon
            ),
            self.n_interactions,
            shared_interactions,
        )
        self.layer_norm = layer_norm
        self.norms = snn.replicate_module(
            lambda: snn.SO3LayerNorm(n_atom_basis, 1) if layer_norm else nn.Identity(),
            self.n_interactions,
            shared_interactions,
        )

    def __setstate__(self, state):
        super().__setstate__(state)
        if "norms" not in self._modules:  # a model pickled before the option
            self.layer_norm = False
            self.norms = nn.ModuleList([nn.Identity() for _ in self.interactions])

    @torch.jit.unused
    def _filters(self, d_ij: torch.Tensor) -> torch.Tensor:
        # not in TorchScript, which does not see the class default of filter_band
        if self.filter_band is None:
            return self.filter_net(self.radial_basis(d_ij))
        return gaussian_rbf_linear(
            d_ij,
            self.radial_basis.offsets,
            self.radial_basis.widths,
            self.filter_net.weight,
            self.filter_net.bias,
            self.filter_band,
        )

    def forward(self, inputs: dict[str, torch.Tensor]):
        """
        Compute atomic representations/embeddings.

        Args:
            inputs: SchNetPack dictionary of input tensors.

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
        n_atoms = atomic_numbers.shape[0]

        # compute atom and pair features
        d_ij = torch.norm(r_ij, dim=1, keepdim=True)
        dir_ij = r_ij / (d_ij + self.norm_epsilon)
        fcut = self.cutoff_fn(d_ij)

        if torch.jit.is_scripting():  # the dense filter
            filters = self.filter_net(self.radial_basis(d_ij)) * fcut[..., None]
        else:
            filters = self._filters(d_ij) * fcut[..., None]
        if self.share_filters:
            filter_list = [filters] * self.n_interactions
        else:
            filter_list = torch.split(filters, 3 * self.n_atom_basis, dim=-1)

        # compute initial embeddings
        q = self.embedding(atomic_numbers)
        for embedding in self.electronic_embeddings:
            q = q + embedding(q, inputs)
        q = q.unsqueeze(1)

        # compute interaction blocks and update atomic embeddings
        qs = q.shape
        mu = torch.zeros((qs[0], 3, qs[2]), device=q.device, dtype=q.dtype)
        for i, (interaction, mixing, norm) in enumerate(
            zip(self.interactions, self.mixing, self.norms)
        ):
            q, mu = interaction(q, mu, filter_list[i], dir_ij, idx_i, idx_j, n_atoms)
            q, mu = mixing(q, mu)
            if self.layer_norm:
                x = norm(torch.cat([q, mu], dim=1))
                q, mu = x[:, :1], x[:, 1:]
        q = q.squeeze(1)

        # collect results
        inputs["scalar_representation"] = q
        inputs["vector_representation"] = mu

        return inputs
