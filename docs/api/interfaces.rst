schnetpack.interfaces
=====================
.. module:: schnetpack.interfaces

Connections to other programs: ASE, ORCA, MACE and LAMMPS. ``schnetpack.interfaces``
re-exports the ASE interface; the others are imported from their modules.

ASE
---

Use SchNetPack models as ASE calculators and convert between ASE atoms and
SchNetPack batches. See :doc:`/examples/trained_model`.

.. module:: schnetpack.interfaces.ase_interface

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    SpkCalculator
    SpkEnsembleCalculator
    AtomsConverter
    AseModel

.. autosummary::
    :toctree: generated
    :nosignatures:

    atoms_to_batch
    batch_to_atoms

ORCA
----

Read ORCA output files, e.g. to build a database of reference calculations
(:doc:`/examples/response_distillation`). To run ORCA as the model of a simulation, use ASE's ORCA
calculator in :class:`~schnetpack.interfaces.ase_interface.AseModel`
(``calculator=orca`` of ``spk md``).

.. module:: schnetpack.interfaces.orca

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    OrcaParser
    OrcaOutputParser
    OrcaFormatter
    OrcaPropertyParser
    OrcaMainFileParser
    OrcaHessianFileParser
    OrcaParserException

.. autosummary::
    :toctree: generated
    :nosignatures:

    format_dipole_derivatives
    format_polarizability_derivatives

.. data:: ppm2au

    Conversion factor from ppm to atomic units, 2 / (alpha^2 10^6) with the
    fine-structure constant alpha; applied to the shieldings ORCA writes.

MACE
----

Export MACE models to archives that :func:`~schnetpack.model.load_mace` reads
without ``mace-torch``, and build MACE models to train from scratch. Needs the ``mace``
extra (``pip install "schnetpack[mace]"``). A MACE teacher for distillation is in
:doc:`/examples/response_distillation`.

.. module:: schnetpack.interfaces.mace_interface

.. autosummary::
    :toctree: generated
    :nosignatures:

    build_mace
    export_mace
    export_mace_off
    export_mace_mp

.. autodata:: CACHE_DIR
    :no-value:

.. data:: MACE_OFF_SIZES
    :value: ('small', 'medium', 'large')

    The model sizes :func:`export_mace_off` accepts.

LAMMPS
------

Compile a trained potential with AOTInductor for the ``pair_style schnetpack`` of
LAMMPS; ``spk deploy`` calls
:func:`~schnetpack.interfaces.lammps_interface.deploy_lammps`. See :doc:`/examples/trained_model`.

.. module:: schnetpack.interfaces.lammps_interface

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    LammpsPotential

.. autosummary::
    :toctree: generated
    :nosignatures:

    deploy_lammps

.. autodata:: LAMMPS_INPUTS
.. autodata:: LAMMPS_OUTPUTS
