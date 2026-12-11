schnetpack.nn
=============
.. module:: schnetpack.nn

The layers and functions the representations and heads of :mod:`schnetpack.model`
are built from. :doc:`/design/data_models_training` shows how to write a module of your
own from them.

Basic layers
------------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Dense


Embeddings
----------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    NuclearEmbedding
    ElectronicEmbedding
    ConditionEmbedding
    TimeEmbedding


Equivariant layers
------------------

Cartesian:

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    GatedEquivariantBlock

Irreps:

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    RealSphericalHarmonics
    SO3TensorProduct
    SO3Convolution
    SO3GatedNonlinearity
    SO3ParametricGatedNonlinearity
    SO3LayerNorm

.. autosummary::
    :toctree: generated
    :nosignatures:

    rsh_l2_to_matrix


Radial basis
------------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    GaussianRBF
    GaussianRBFCentered
    BesselRBF

.. autosummary::
    :toctree: generated
    :nosignatures:

    gaussian_rbf


Cutoff
------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    CosineCutoff
    MollifierCutoff
    SwitchFunction

.. autosummary::
    :toctree: generated
    :nosignatures:

    cosine_cutoff
    mollifier_cutoff


Activations
-----------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    ShiftedSoftplus

.. autosummary::
    :toctree: generated
    :nosignatures:

    shifted_softplus
    softplus_inverse


Ops
---

Sums over atoms and pairs, and derivatives. :func:`message_sum` and
:func:`pair_product` are custom ops with Triton kernels on the GPU, which are off by
default; the environment variable ``SCHNETPACK_KERNELS=1`` switches them on.

.. autosummary::
    :toctree: generated
    :nosignatures:

    scatter_add
    message_sum
    pair_product
    derivative_from_atomic
    derivative_from_molecular


Factory functions
-----------------

.. autosummary::
    :toctree: generated
    :nosignatures:

    build_mlp
    build_gated_equivariant_mlp
    replicate_module
