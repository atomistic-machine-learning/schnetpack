schnetpack.dynamics
===================
.. module:: schnetpack.dynamics

Loops that move structures with a model: sampling a generative model down its reverse
process, relaxing structures on a force field, and molecular dynamics. Each driver is a
:class:`Dynamics` with its own step loop; all reach the model through a calculator and
run the hooks below around every step. Relaxation step rules subclass
:class:`Optimizer`; a :class:`Sampler` steps each variable with an :class:`Update`.
Guidance terms go to a :class:`ForceCalculator` or to a sampler's updates.
:doc:`/design/dynamics` explains the shared engine, :doc:`/examples/molecular_dynamics`
runs molecular dynamics and relaxations, and :doc:`/reference/dynamics` and
:doc:`/reference/generation` list the settings. :doc:`/migrating/md` lists what replaced
SchNetPack 2's ``schnetpack.md``.

Drivers
-------

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Dynamics


Initial structures
------------------

Where a driver's starting structures come from: a dataset, or atom counts and types
drawn from statistics of a dataset (for sampling). A provider is called with the
number of structures and returns a batch.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    StructureProvider
    DatasetStructures
    StatisticsStructures


Optimizers
----------

The time-free loop that steps structures along a force until they are relaxed, and its
step rules. A batch-wise relaxation with one inverse Hessian approximation per structure
is :class:`LBFGS`; steepest descent is :class:`GradientDescent`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Optimizer
    GradientDescent
    LBFGS
    LBFGSState
    DirectDenoising


Samplers
--------

The time-indexed loop, the updates that step each variable (along a drift and
diffusion, or by the reverse transition of the noising), the correctors that take
extra Langevin steps at a fixed time, the integrators of the drift updates, and the
time grids the steps land on.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Sampler
    Update
    DriftUpdate
    SDEUpdate
    ODEUpdate
    AncestralUpdate
    RedrawUpdate
    LangevinCorrector
    Integrator
    Euler
    Heun
    TimeGrid
    UniformGrid
    KarrasGrid
    ListGrid

.. autosummary::
    :toctree: generated
    :nosignatures:

    gaussian_posterior

``spk sample`` builds its sampler from a model folder's ``generative:`` and ``sample:``
blocks with these two functions, which can be called from Python too:

.. currentmodule:: schnetpack.cli.sample

.. autosummary::
    :toctree: generated
    :nosignatures:

    build_sampler
    sample_settings

.. currentmodule:: schnetpack.dynamics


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
    :template: classtemplate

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
    :template: classtemplate

    Thermostat
    BerendsenThermostat
    LangevinThermostat
    NHCThermostat
    GLEThermostat

.. autosummary::
    :toctree: generated
    :nosignatures:

    nhc_chain
    read_gle_file

Barostats hold the pressure and need a calculator with a ``stress_key``. The NHC
barostats run classical dynamics and thermostat the particles themselves; the PILE
barostat runs ring polymers next to a thermostat.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Barostat
    NHCBarostatIsotropic
    NHCBarostatAnisotropic
    PILEBarostat

.. autosummary::
    :toctree: generated
    :nosignatures:

    sinh_over_x

Observables of a batch, per structure.

.. autosummary::
    :toctree: generated
    :nosignatures:

    kinetic_energy
    kinetic_tensor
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
computed from a loaded trajectory. See :doc:`/reference/dynamics`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    TrajectoryWriter
    HDF5Loader
    VibrationalSpectrum
    PowerSpectrum
    IRSpectrum
    RamanSpectrum


Calculators
-----------

The model behind a driver. An :class:`EnsembleCalculator` also reports the
disagreement of its models (:doc:`uncertainty`). A Lennard-Jones reference potential
is :class:`~schnetpack.model.LJModel`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Calculator
    ForceCalculator
    FieldCalculator
    EnsembleCalculator
    BatchNeighborList


Hooks
-----

Edits of the batch before and/or after every step of a driver, e.g. to hold a part of
every structure fixed. See :doc:`/design/dynamics`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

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
:doc:`/design/dynamics` and :doc:`/examples/conditional_generation`.

.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: classtemplate

    Guidance
    HarmonicRestraint
    ClassifierGuidance
