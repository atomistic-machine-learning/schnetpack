schnetpack.generative
=====================
.. module:: schnetpack.generative

Diffusion and flow matching as composable building blocks, in pure PyTorch. A model is
a configuration of independent pieces: the noising, with its schedule, prior and
coupling, what the network predicts, and the times training draws. Every name below is
re-exported at ``schnetpack.generative``. Running a trained model lives in
:mod:`schnetpack.dynamics`; training and sampling must share the same variables.
:doc:`/design/generative` maps the concepts to these classes,
:doc:`/examples/generative_model` assembles a model from them; the theory pages
(:doc:`/generative/theory/noising`, :doc:`/generative/theory/schedules`,
:doc:`/generative/theory/parametrizations`, :doc:`/generative/theory/time`,
:doc:`/generative/theory/variables`) give the math.


Noising
-------

How every noisy sample is paired with a clean structure, each level a special case of
the one before.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    ForwardNoising
    Interpolant
    GaussianInterpolant
    PeriodicInterpolant
    PeriodicGaussianInterpolant
    MaskNoising
    CategoricalNoising

.. autosummary::
    :toctree: generated
    :nosignatures:

    expand_t


Schedules
---------

How fast a structure moves from the data at t = 0 to the prior: a(t) and b(t) for any
prior, or a(t) and sigma(t) for a Gaussian one.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Schedule
    GaussianSchedule
    FlowMatching
    VP
    VE
    VELinear
    VPCosine
    VPFlowMatching

.. rubric:: SNR schedules

A Gaussian schedule given by its signal-to-noise ratio and the total variance of x_t,
for variables of different sizes.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    SNRSchedule
    GeometricSNR
    InverseSigmoidSNR
    LinearNoiseSNR


Priors
------

The distribution of the x1 endpoint: what training draws and where sampling starts.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Prior
    GaussianPrior
    MaskPrior
    CategoricalPrior
    HarmonicPrior
    UniformCellPrior

.. autosummary::
    :toctree: generated
    :nosignatures:

    noise_like
    uniform_base

.. data:: MASK
    :value: 0

    The type index of a masked atom: types are atomic numbers, and 0 marks an atom
    whose type is not revealed yet (:class:`MaskPrior`, :class:`MaskNoising`).


Couplings
---------

How already-drawn endpoint batches are paired. :class:`OTCoupling` and
:class:`BatchOTCoupling` rotate and reassign the prior draw of positions onto the data,
one structure or a collated batch at a time.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Coupling
    IdentityCoupling
    PermutationCoupling
    PCVarianceCoupling
    OTCoupling
    BatchOTCoupling


Parametrizations
----------------

What the network predicts, its training target, and the conversions between the
fields; and the loss weights along the path.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Parametrization
    ScoreParametrization
    EpsParametrization
    X0Parametrization
    VelocityParametrization
    PseudoForceParametrization
    LogitsParametrization
    CategoricalParametrization
    MaskedTypeWeight
    SNRWeight


Differential equations
----------------------

The (f, g) SDE chart of a Gaussian schedule and its reversal.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    SDE
    ReverseSDE


Time samplers
-------------

Where along the path training draws its times; :doc:`/reference/generation`
lists them.

The density of the times weights the noise levels against each other.
:class:`UniformTimes`, :class:`NormalTimes` and :class:`LogNormalTimes` are fixed before
training. :class:`AdaptiveTimes` holds a density over bins of the noise axis
ln(b / a), which the :class:`~schnetpack.lightning.AdaptTimes` callback sets from the
validation loss after every validation pass (``callbacks=adapt_times``). It starts
uniform on that axis, or normal with ``mean`` and ``std``.

A sampler may also draw one time per variable: :class:`IndependentTimes` draws them
independently, :class:`PathTimes` scales one drawn time by a factor per variable. The network then
reads each variable's time under its own key, and sampling takes one time grid per
variable (``sample.grids``).

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    TimeSampler
    UniformTimes
    NormalTimes
    LogNormalTimes
    AdaptiveTimes
    IndependentTimes
    PathTimes


Variables and views
-------------------

A generated quantity (positions, types, a cell) with its noising, parametrization, head
and loss, and the view of where it lives in the structure. By default all variables of
a structure share one time (:class:`Diffuse` writes it under ``STRUCTURE_TIME_KEY``);
:class:`IndependentTimes` and :class:`PathTimes` give each its own.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Variable
    View
    KeyView
    PeriodicPositions
    CellParameters

.. autosummary::
    :toctree: generated
    :nosignatures:

    weighted_squared_error

.. data:: STRUCTURE_TIME_KEY
    :value: 't_structure'

    Batch key of the shared time, once per structure.


Training
--------

The training step, as a data-pipeline transform over a list of variables, the
transform that drops the condition of a share of the structures for classifier-free
guidance (:doc:`/examples/conditional_generation`), and a variable's head as a
:class:`~schnetpack.objectives.ModelOutput`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Diffuse
    DropCondition
    VariableOutput


Evaluation metrics
------------------

.. module:: schnetpack.generative.validation
.. currentmodule:: schnetpack.generative

Metrics of generated structures, from :mod:`schnetpack.generative.validation`.
:doc:`/reference/generation` says which of them ``spk evaluate`` computes. The
molecule metrics need RDKit (``pip install "schnetpack[rdkit]"``),
:func:`posebusters_valid` also PoseBusters (``pip install posebusters``), the crystal metrics
pymatgen and SMACT (``pip install "schnetpack[crystals]"``).

.. rubric:: Molecules

.. autosummary::
    :toctree: generated
    :nosignatures:

    molecule_smiles
    posebusters_valid
    elongation
    uniqueness
    novelty
    mean_tanimoto_similarity
    js_divergence

.. rubric:: Crystals

.. autosummary::
    :toctree: generated
    :nosignatures:

    structure_valid
    composition_valid
    unique_crystals
    novel_crystals
    hull_reference
    energy_above_hull
    relaxation_rmsd
    match_rms

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    DisorderedMatcher
