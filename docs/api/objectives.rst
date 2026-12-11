schnetpack.objectives
=====================
.. module:: schnetpack.objectives

The loss of a model in plain PyTorch: a :class:`ModelOutput` maps one output to its
loss function, weight and metrics, and the functions below assemble the total loss of
a batch. :class:`~schnetpack.lightning.AtomisticTask` uses the same functions.
:doc:`/design/data_models_training` describes the outputs and masks and a training
loop of your own.

Outputs and masks
-----------------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    ModelOutput
    UnsupervisedModelOutput
    LossMask
    AtomMask

Loss
----

:func:`calculate_padded_loss` and :func:`padded_loss_terms` take the padded batches of
an :class:`~schnetpack.data.AtomsCache` and leave the padding rows out.

.. autosummary::
    :toctree: generated
    :nosignatures:

    extract_targets
    predict_without_postprocessing
    calculate_loss
    calculate_padded_loss
    padded_loss_terms
    padding_mask
