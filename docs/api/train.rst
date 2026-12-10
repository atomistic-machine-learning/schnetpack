schnetpack.train
================
.. module:: schnetpack.train

Training pieces that work without Lightning: the training step as a CUDA graph, the
parameter average, a learning-rate scheduler, and knowledge distillation.
:doc:`/design/data_models_training` uses them in a plain loop,
:doc:`/reference/training` describes the speed switches and
:doc:`/examples/response_distillation` the teachers.

Fast training steps
-------------------

The training step as one CUDA graph and the parameter average, for a training loop of
your own; :class:`~schnetpack.lightning.AtomisticTask` (``cuda_graph``) and
:class:`~schnetpack.lightning.ExponentialMovingAverage` use them.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    GraphStep
    EMA

Scheduler
---------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    ReduceLROnPlateau

Distillation
------------

A frozen teacher's energies, forces and curvatures (energy Hessian-vector products),
distilled into a student. :class:`~schnetpack.lightning.AtomisticTask` takes the teacher as
``teacher``; a hand-written loop uses a :class:`Distillation` and
:func:`~schnetpack.objectives.calculate_loss`. The teacher's targets are
``properties.teacher_energy``, ``teacher_forces`` and ``teacher_curvature``.

.. rubric:: Teachers

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    TeacherWrapper
    SchNetPackTeacher
    MaceTeacher

.. rubric:: Distilling

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Distillation

Metrics
-------

.. currentmodule:: schnetpack.train.metrics

A metric of tensor outputs: the error on the diagonal or off the diagonal. ``experiment=response``
uses it for the shielding tensors (see :doc:`/examples/response_distillation`). Import it from
``schnetpack.train.metrics``.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    TensorDiagonalMeanAbsoluteError
