from collections.abc import Callable

import torch
from torch import nn

import schnetpack.nn as snn
import schnetpack.properties as properties
from schnetpack.model_format import register
from schnetpack.nn import Dense
from schnetpack.nn.activations import shifted_softplus

__all__ = ["SchNet", "SchNetInteraction"]


@register
class SchNetInteraction(nn.Module):
    r"""SchNet interaction block for modeling interactions of atomistic systems."""

    def __init__(
        self,
        n_atom_basis: int,
        n_rbf: int,
        n_filters: int,
        activation: Callable = shifted_softplus,
    ):
        """
        Args:
            n_atom_basis: number of features to describe atomic environments.
            n_rbf (int): number of radial basis functions.
            n_filters: number of filters used in continuous-filter convolution.
            activation: if None, no activation function is used.
        """
        super().__init__()
        self.in2f = Dense(n_atom_basis, n_filters, bias=False, activation=None)
        self.f2out = nn.Sequential(
            Dense(n_filters, n_atom_basis, activation=activation),
            Dense(n_atom_basis, n_atom_basis, activation=None),
        )
        self.filter_network = nn.Sequential(
            Dense(n_rbf, n_filters, activation=activation), Dense(n_filters, n_filters)
        )

    def forward(
        self,
        x: torch.Tensor,
        f_ij: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        rcut_ij: torch.Tensor,
    ):
        """Compute interaction output.

        Args:
            x: input values
            Wij: filter
            idx_i: index of center atom i
            idx_j: index of neighbors j

        Returns:
            atom features after interaction
        """
        x = self.in2f(x)
        Wij = self.filter_network(f_ij)
        Wij = Wij * rcut_ij[:, None]

        # continuous-filter convolution
        x = snn.message_sum(x, Wij, idx_i, idx_j, dim_size=x.shape[0])

        x = self.f2out(x)
        return x


@register
class SchNet(nn.Module):
    """Continuous-filter convolutional network for learning representations of
    atomistic systems.

    Introduced in [#schnet1]_ [#schnet_transfer]_ [#schnet3]_.

    References:

    .. [#schnet1] Schütt, Arbabzadah, Chmiela, Müller, Tkatchenko:
       Quantum-chemical insights from deep tensor neural networks.
       Nature Communications, 8, 13890. 2017.
    .. [#schnet_transfer] Schütt, Kindermans, Sauceda, Chmiela, Tkatchenko, Müller:
       SchNet: A continuous-filter convolutional neural network for modeling quantum
       interactions.
       In Advances in Neural Information Processing Systems, pp. 992-1002. 2017.
    .. [#schnet3] Schütt, Sauceda, Kindermans, Tkatchenko, Müller:
       SchNet - a deep learning architecture for molceules and materials.
       The Journal of Chemical Physics 148 (24), 241722. 2018.

    """

    def __init__(
        self,
        n_atom_basis: int,
        n_interactions: int,
        radial_basis: nn.Module,
        cutoff_fn: Callable,
        n_filters: int | None = None,
        shared_interactions: bool = False,
        activation: Callable | nn.Module = shifted_softplus,
        nuclear_embedding: nn.Module | None = None,
        electronic_embeddings: list | None = None,
        layer_norm: bool = False,
    ):
        """
        Args:
            n_atom_basis: number of features to describe atomic environments.
                This determines the size of each embedding vector; i.e. embeddings_dim.
            n_interactions: number of interaction blocks.
            radial_basis: layer for expanding interatomic distances in a basis set
            cutoff_fn: cutoff function
            n_filters: number of filters used in continuous-filter convolution
            shared_interactions: if True, share the weights across
                interaction blocks and filter-generating networks.
            activation: activation function
            nuclear_embedding: custom nuclear embedding (e.g. spk.nn.embeddings.NuclearEmbedding)
            electronic_embeddings: list of electronic embeddings. E.g. for spin and
                charge (see spk.nn.embeddings.ElectronicEmbedding)
            layer_norm: normalize the features of every atom after each interaction
                block (:class:`torch.nn.LayerNorm`). Without it nothing bounds them:
                the messages are sums over the neighbors, so on structures far from
                the training data (many neighbors, the noisy structures of a
                generative model) they can grow from block to block.
        """
        super().__init__()
        self.n_atom_basis = n_atom_basis
        self.n_filters = n_filters or self.n_atom_basis
        self.radial_basis = radial_basis
        self.cutoff_fn = cutoff_fn
        # a buffer, so that .to() moves it (deploy reads it); not in the state dict
        self.register_buffer("cutoff", cutoff_fn.cutoff.clone(), persistent=False)

        # initialize embeddings
        if nuclear_embedding is None:
            nuclear_embedding = nn.Embedding(100, n_atom_basis)
        self.embedding = nuclear_embedding
        if electronic_embeddings is None:
            electronic_embeddings = []
        electronic_embeddings = nn.ModuleList(electronic_embeddings)

        self.electronic_embeddings = electronic_embeddings

        # initialize interaction blocks
        self.interactions = snn.replicate_module(
            lambda: SchNetInteraction(
                n_atom_basis=self.n_atom_basis,
                n_rbf=self.radial_basis.n_rbf,
                n_filters=self.n_filters,
                activation=activation,
            ),
            n_interactions,
            shared_interactions,
        )
        self.norms = snn.replicate_module(
            lambda: nn.LayerNorm(n_atom_basis) if layer_norm else nn.Identity(),
            n_interactions,
            shared_interactions,
        )

    def __setstate__(self, state):
        super().__setstate__(state)
        if "norms" not in self._modules:  # a model pickled before the option
            self.norms = nn.ModuleList([nn.Identity() for _ in self.interactions])

    def forward(self, inputs: dict[str, torch.Tensor]):
        # get tensors from input dictionary
        atomic_numbers = inputs[properties.Z]
        r_ij = inputs[properties.Rij]
        idx_i = inputs[properties.idx_i]
        idx_j = inputs[properties.idx_j]

        # compute pair features
        d_ij = torch.norm(r_ij, dim=1)
        f_ij = self.radial_basis(d_ij)
        rcut_ij = self.cutoff_fn(d_ij)

        # compute initial embeddings
        x = self.embedding(atomic_numbers)
        for embedding in self.electronic_embeddings:
            x = x + embedding(x, inputs)

        # compute interaction blocks and update atomic embeddings
        for interaction, norm in zip(self.interactions, self.norms):
            v = interaction(x, f_ij, idx_i, idx_j, rcut_ij)
            x = norm(x + v)

        # collect results
        inputs["scalar_representation"] = x

        return inputs
