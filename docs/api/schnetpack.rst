schnetpack
==========
.. module:: schnetpack

The top-level package re-exports the functions of the model format, the unit
conversion and the output specifications of :mod:`schnetpack.objectives`
(:class:`~schnetpack.objectives.ModelOutput`,
:class:`~schnetpack.objectives.UnsupervisedModelOutput`,
:class:`~schnetpack.objectives.LossMask`, :class:`~schnetpack.objectives.AtomMask`).
The names that moved in 3.0 (``schnetpack.AtomisticTask``, ``schnetpack.task``) are
listed in :doc:`/migrating/from_2x`.

Saving and loading models
-------------------------

A model folder holds ``hyperparameters.json`` and ``model.safetensors``; see
:doc:`/design/data_models_training`.

.. autosummary::
    :toctree: generated
    :nosignatures:

    save_model
    load_model
    load_hyperparameters
    register

Units
-----

Unit strings and the conventions of the stored data are listed in
:doc:`/reference/batch_keys`.

.. autosummary::
    :toctree: generated
    :nosignatures:

    units.convert_units

Batch keys
----------

The keys of the batch dict, as module constants of ``schnetpack.properties``: use
``properties.energy`` rather than the string. :doc:`/reference/batch_keys` explains
each key with its shape and unit.

.. module:: schnetpack.properties

.. rubric:: Structure, neighbors and dynamics

.. autodata:: Z
.. autodata:: position
.. autodata:: R
.. autodata:: cell
.. autodata:: pbc
.. autodata:: seg_m
.. autodata:: idx_m
.. autodata:: idx_i
.. autodata:: idx_j
.. autodata:: idx_i_lr
.. autodata:: idx_j_lr
.. autodata:: lidx_i
.. autodata:: Rij
.. autodata:: n_atoms
.. autodata:: atom_mask
.. autodata:: structure_mask
.. autodata:: offsets
.. autodata:: offsets_lr
.. autodata:: R_strained
.. autodata:: n_nbh
.. autodata:: idx_i_triples
.. autodata:: idx_j_triples
.. autodata:: idx_k_triples
.. autodata:: t
.. autodata:: fixed_atoms
.. autodata:: R_reference
.. autodata:: momenta

Further structure keys: ``idx``, ``strain``, ``lidx_j``, ``Rij_lr`` and
``cell_strained``, the cell with strain dependence.

.. rubric:: Properties

.. autodata:: curvature

The other property keys are named after the property: ``energy``, ``forces``,
``stress``, ``masses``, ``dipole_moment``, ``polarizability``, ``hessian``,
``dipole_derivatives``, ``polarizability_derivatives``, ``total_charge``,
``partial_charges``, ``spin_multiplicity``, ``electric_field``, ``magnetic_field``,
``nuclear_magnetic_moments``, ``shielding``, ``nuclear_spin_coupling``, and the
distillation targets ``teacher_energy``, ``teacher_forces`` and
``teacher_curvature``. ``required_external_fields`` maps each response property to the
external fields a model needs as input to compute it (:doc:`/examples/response_distillation`).
