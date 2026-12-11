schnetpack.data
===============
.. module:: schnetpack.data

Datasets, loaders, splits, samplers and statistics. :doc:`/examples/database` builds a
dataset; :doc:`/design/data_models_training` says how the pieces fit together and
covers splits, samplers, statistics and the cache. ``AtomsDataModule`` lives in :mod:`schnetpack.lightning`.

Datasets and loaders
--------------------

:class:`ASEAtomsData` reads a dataset from an ASE database, structure by structure,
with its transforms; :class:`AtomsLoader` collates the structures into batches, with
workers. :class:`AtomsCache` holds every structure of a dataset once read, as flat
tensors; :class:`AtomsLoader` with ``cache=`` then slices whole padded batches from
it. On both routes the loader moves each batch to ``device`` and applies its
``batch_transforms``. ``AtomsDataModule(cache=True)`` uses the cache; for a training
loop of your own see :doc:`/design/data_models_training`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :recursive:
    :template: classtemplate

    ASEAtomsData
    DownloadableASEAtomsData
    AtomsDataError
    AtomsLoader
    AtomsCache

.. autosummary::
    :toctree: generated
    :nosignatures:

    prune_neighbors

Splits
------

How a dataset is partitioned into train, validation and test indices.
``AtomsDataModule`` uses :class:`RandomSplit` unless ``splitting=`` names another
strategy.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    SplittingStrategy
    RandomSplit
    SubsamplePartitions
    GroupSplit

Samplers and batching
---------------------

The order of the training structures and how they are grouped into batches.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    BudgetBatches
    OrderedBatches
    StratifiedSampler
    ChunkedRandomSampler
    NumberOfAtomsCriterion
    PropertyCriterion

Statistics
----------

Means, standard deviations and atom references of the training split, for the
standardization and atom references of a model.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    StatsAtomrefProvider
    ArrayStats

.. autosummary::
    :toctree: generated
    :nosignatures:

    calculate_stats
    estimate_atomrefs
    structure_stats
    fit_atomrefs
    train_partition_fingerprint
