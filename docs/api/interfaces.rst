schnetpack.interfaces
=====================

ASE
---

Use SchNetPack models as ASE calculators and convert between ASE atoms and
SchNetPack batches.

.. currentmodule:: schnetpack.interfaces.ase_interface

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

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

Read ORCA output files, e.g. to build a database of reference calculations. To run
ORCA as the model of a simulation, use ASE's ORCA calculator in
:class:`~schnetpack.interfaces.ase_interface.AseModel`.

.. currentmodule:: schnetpack.interfaces.orca

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    OrcaParser
    OrcaOutputParser
    OrcaFormatter
    OrcaPropertyParser
    OrcaMainFileParser
    OrcaHessianFileParser

MACE
----

Build, export and fine-tune MACE models. Needs the ``mace`` extra
(``pip install "schnetpack[mace]"``).

.. currentmodule:: schnetpack.interfaces.mace_interface

.. autosummary::
    :toctree: generated
    :nosignatures:

    build_mace
    export_mace
    export_mace_off
    export_mace_mp
