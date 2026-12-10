schnetpack.model
================
.. module:: schnetpack.model

Everything that maps a batch of atoms to predictions. A model is a
:class:`NeuralNetworkPotential` wrapping one *representation*, which turns a
geometry into per-atom features, and a list of *input* and *output modules*,
which read those features. :doc:`/design/data_models_training` explains how they fit together
and how to write modules of your own, :doc:`/reference/training` lists the
representations and heads, and :doc:`/examples/response_distillation` covers response
properties.

Every name below is re-exported at ``schnetpack.model``, so ``spk.model.PaiNN``
and ``spk.model.representation.PaiNN`` are the same class.

Models
------
.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    AtomisticModel
    NeuralNetworkPotential
    NNEnsemble
    MaceModel

.. rubric:: Compiling a model

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    CompiledPotential

.. autosummary::
    :toctree: generated
    :nosignatures:

    compile_supported

.. rubric:: Loading MACE models

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    ExportedMace

.. autosummary::
    :toctree: generated
    :nosignatures:

    load_mace
    mace_atomrefs

.. rubric:: Reference potential

A Lennard-Jones potential with a smooth cutoff, for testing dynamics without a
trained model (``calculator=lj`` of ``spk md``).

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    LJModel
    CustomCutoff

Representations
---------------
.. rubric:: Message-passing neural networks

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    SchNet
    PaiNN
    SO3net
    FieldSchNet

.. rubric:: Building blocks

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    SchNetInteraction
    PaiNNInteraction
    PaiNNMixing
    NuclearMagneticMomentEmbedding

Input modules
-------------
.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    PairwiseDistances
    FilterShortRange
    StaticExternalFields

Output modules
--------------
.. rubric:: Atom-wise layers

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Atomwise
    AtomwiseVector
    AtomwiseTensor
    PairwiseTensor
    DipoleMoment
    Polarizability
    Aggregation

.. rubric:: Response layers

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Forces
    Strain
    Response

.. rubric:: Physical terms

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    ZBLRepulsionEnergy
    CoulombPotential
    DampedCoulombPotential
    EnergyCoulomb
    EnergyEwald

.. rubric:: Generative models

Modules of generative models: :class:`TimeConditioning` adds the diffusion time to
the features before the heads, :class:`CellDeformation` deforms the cell by a
predicted strain. See :doc:`/examples/generative_model` and
:doc:`/examples/conditional_generation`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    TimeConditioning
    CellDeformation

Model state
-----------
.. autosummary::
    :toctree: generated
    :nosignatures:

    train_mode
    activate_model_stress
