schnetpack.uncertainty
======================
.. module:: schnetpack.uncertainty

How far the models of an ensemble disagree, one value per structure. The predictions
of :class:`~schnetpack.model.NNEnsemble` are handed over with the model axis first,
keyed by the names of :mod:`schnetpack.properties`. The same classes report the
uncertainty of :class:`~schnetpack.dynamics.EnsembleCalculator` and
:class:`~schnetpack.interfaces.ase_interface.SpkEnsembleCalculator`. See
:doc:`/examples/ensembles`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Uncertainty
    AbsoluteUncertainty
    RelativeUncertainty
