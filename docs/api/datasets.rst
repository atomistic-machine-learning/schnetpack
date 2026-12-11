schnetpack.datasets
===================
.. module:: schnetpack.datasets

The benchmark datasets. Each is a :class:`~schnetpack.data.DownloadableASEAtomsData` that
builds its database when the file at ``datapath`` does not exist yet (Materials Project
needs an API key, OMDB a downloaded archive). :class:`rMD17Split` is the splitting
strategy for the predefined rMD17 splits. :doc:`/reference/datasets` lists their properties,
units, sizes and ``data=`` configs. ``schnetpack.datasets`` also re-exports every name
of :mod:`schnetpack.data`, so older imports such as
``schnetpack.datasets.ASEAtomsData`` keep working.

Molecules
---------
.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    QM9
    MD17
    rMD17
    rMD17Split
    ANI1
    ISO17
    MD22
    QM7X
    GEOMDrugs

Materials
---------
.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    MaterialsProject
    MPTraj
    MP20
    OrganicMaterialsDatabase
