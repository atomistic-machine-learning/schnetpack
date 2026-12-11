schnetpack.lightning
====================
.. module:: schnetpack.lightning

PyTorch Lightning integration used by ``spk train``. Custom PyTorch training
loops do not need this module; see :mod:`schnetpack.objectives` and
:doc:`/design/data_models_training` instead. :doc:`/reference/training` lists the
task's options and the callbacks and how ``spk train`` configures them.

Task
----

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    AtomisticTask

Data modules
------------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    AtomsDataModule

Callbacks
---------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    ModelCheckpoint
    PredictionWriter
    ExponentialMovingAverage

.. rubric:: Generative models

:class:`LossPerTime` logs the validation loss per noise level,
:class:`AdaptTimes` sets the density of an
:class:`~schnetpack.generative.AdaptiveTimes` from it, and :class:`SampleValidity`
samples molecules during training and logs their validity and uniqueness. See
:doc:`/reference/generation`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    LossPerTime
    AdaptTimes
    SampleValidity
