schnetpack.dynamics
===================
.. currentmodule:: schnetpack.dynamics

Loops that move structures with a model: sampling a generative model down its reverse
process, relaxing structures on a force field, and molecular dynamics. Every driver
shares the calculators and the hooks below, and the calculators carry the guidance; the
step rules of sampling and relaxation are subclasses of the two families' bases. See
:doc:`/tutorials/molecular_dynamics` for molecular dynamics and
:doc:`/migrating_md` for what replaced SchNetPack 2's ``schnetpack.md``.

Drivers
-------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Dynamics


Optimizers
----------

The time-free loop that steps structures along a force until they are relaxed, and its
step rules. A batch-wise relaxation with one inverse Hessian approximation per structure
is :class:`LBFGS`; steepest descent is :class:`GradientDescent`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Optimizer
    GradientDescent
    LBFGS
    LBFGSState
    DirectDenoising


Samplers
--------

The time-indexed loop and its step rules on the reverse process's drift and
diffusion, the correctors that take extra Langevin steps at a fixed time, and the
grids its steps land on.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Sampler
    Update
    SDEUpdate
    ODEUpdate
    AncestralUpdate
    LangevinCorrector
    Euler
    Heun
    TimeGrid
    UniformGrid
    KarrasGrid
    ListGrid


Molecular dynamics
------------------

Velocity Verlet steps on a batch, classical or as a ring polymer (``n_beads`` > 1), at
constant energy, temperature or pressure. The state (masses, momenta, step count,
thermostat and generator state) is kept in the batch, so a run continues where the batch
left off. Units are Å, eV and amu; time steps and time constants are given in fs,
temperatures in K and pressures in bar.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    MolecularDynamics

.. autosummary::
    :toctree: generated
    :nosignatures:

    maxwell_boltzmann
    ring_polymer
    normal_modes
    ring_polymer_frequencies

Thermostats act on the momenta before and after every step; on a ring polymer they act
on its normal modes. :class:`LangevinThermostat` is PILE-L, PILE-G or TRPMD there
(``centroid=``), :class:`NHCThermostat` the local or global ring-polymer chains, and
:class:`GLEThermostat` PI-GLE or PIGLET.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Thermostat
    BerendsenThermostat
    LangevinThermostat
    NHCThermostat
    GLEThermostat

Barostats hold the pressure and need a calculator with a ``stress_key``. The NHC
barostats run classical dynamics and thermostat the particles themselves; the PILE
barostat runs ring polymers next to a thermostat.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Barostat
    NHCBarostatIsotropic
    NHCBarostatAnisotropic
    PILEBarostat

Observables of a batch, per structure.

.. autosummary::
    :toctree: generated
    :nosignatures:

    kinetic_energy
    temperature
    volume
    pressure
    centroid
    remove_translation
    remove_rotation


Trajectories and spectra
------------------------

:class:`TrajectoryWriter` is a hook that writes a run to an HDF5 file in Å, eV and fs;
:class:`HDF5Loader` reads it back, and files of SchNetPack 2 as well. The spectra are
computed from a loaded trajectory.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    TrajectoryWriter
    HDF5Loader
    PowerSpectrum
    IRSpectrum
    RamanSpectrum


Calculators
-----------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Calculator
    ForceCalculator
    FieldCalculator
    EnsembleCalculator
    BatchNeighborList


Hooks
-----

Edits of the batch before and/or after every step of a driver, e.g. to hold a part of
every structure fixed (:doc:`/guides/guided_sampling`).

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Hook
    FreezeScaffold
    WrapPositions
    Checkpoint
    RemoveCOMMotion
    TensorBoardLogger

.. autosummary::
    :toctree: generated
    :nosignatures:

    load_checkpoint


Guidance
--------

Terms added to the field a driver steps on: a
:class:`ForceCalculator` adds them to the model's forces, an :class:`Update` of a
:class:`Sampler` to its score, velocity or denoised structure. Classifier-free guidance
is not a term but an argument of the :class:`FieldCalculator` (``cfg_scale``). See
:doc:`/guides/guidance` and :doc:`/guides/guided_sampling`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Guidance
    HarmonicRestraint
    ClassifierGuidance


Uncertainty
-----------

.. currentmodule:: schnetpack.uncertainty

How far the models of an ensemble disagree, one value per structure. Shared with
:class:`~schnetpack.interfaces.ase_interface.SpkEnsembleCalculator`. The predictions of
:class:`~schnetpack.model.NNEnsemble` are handed over keyed by the names of
:mod:`schnetpack.properties`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate.rst

    Uncertainty
    AbsoluteUncertainty
    RelativeUncertainty
