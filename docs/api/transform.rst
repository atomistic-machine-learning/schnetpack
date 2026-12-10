schnetpack.transform
====================
.. module:: schnetpack.transform

Transforms edit the batch dict before the model (neighbor lists, casting, offsets,
centering) and after it (adding back the offsets). Where each kind runs, in a dataset,
in a loader's ``batch_transforms`` or among a model's postprocessors, and which
neighbor list fits molecules or crystals, is explained in :doc:`/design/data_models_training`.

Base class
----------

A transform that moves atoms sets ``moves_atoms = True``: a neighbor list must be
built after it, and an :class:`~schnetpack.data.AtomsCache` refuses it among a
dataset's transforms.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Transform
    TransformException

Atomistic
---------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    AddOffsets
    RemoveOffsets
    ScaleProperty
    SubtractCenterOfMass
    SubtractCenterOfGeometry
    NiggliReduce
    WrapPositions
    SplitShielding

Casting
-------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    CastMap
    CastTo32
    CastTo64

Neighbor lists
--------------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    NeighborListTransform
    MatScipyNeighborList
    ASENeighborList
    VesinNeighborList
    TorchNeighborList
    AllToAllNeighborList
    BatchCutoffNeighborList
    DistillationNeighborList
    CountNeighbors
    FilterNeighbors
    CollectAtomTriples

.. rubric:: Wrappers

A wrapper decides when its neighbor list is rebuilt: :class:`CachedNeighborList`
stores it on disk per dataset entry, :class:`SkinNeighborList` builds it with a larger
cutoff and reuses it until an atom has moved more than half the skin, for MD and
relaxations, not for training.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    NeighborListWrapper
    CachedNeighborList
    SkinNeighborList
