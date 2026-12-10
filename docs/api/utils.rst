schnetpack.utils
================
.. module:: schnetpack.utils

Helpers on tensors, dtypes and configs, and the loader of pickled models.

Loading pickled models
----------------------

Model files pickled by SchNetPack 2.x or an earlier 3.0 version; see
:doc:`/migrating/from_2x` for loading them and saving them again as model folders. A
model folder loads with :func:`schnetpack.load_model`.

.. autosummary::
    :toctree: generated
    :nosignatures:

    load_model

Unit cells
----------

Functions on unit cells and periodic positions. They take tensors and return
tensors or plain numbers. :doc:`/examples/conditional_generation` uses them for the
cell of a generative model.

.. currentmodule:: schnetpack.utils.cell

.. autosummary::
    :toctree: generated
    :nosignatures:

    cell_to_params
    params_to_cell
    valid_params
    cell_statistics
    niggli_reduce
    structure_index
    atom_cells
    with_cell
    to_frac
    to_cart
    wrap
    minimum_image

Alignment
---------

Rigid alignment of point clouds, used by the optimal-transport couplings.

.. currentmodule:: schnetpack.utils.alignment

.. autosummary::
    :toctree: generated
    :nosignatures:

    kabsch_align

Helpers
-------

.. currentmodule:: schnetpack.utils

.. autosummary::
    :toctree: generated
    :nosignatures:

    as_dtype
    int2precision
    str2class
    required_fields_from_properties

Scripts
-------

Used by the ``spk`` commands; importable for scripts of your own.

.. currentmodule:: schnetpack.utils.script

.. autosummary::
    :toctree: generated
    :nosignatures:

    seed_everything
    print_config
