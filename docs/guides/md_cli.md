# Running MD simulations with the CLI

Molecular dynamics (MD) simulations can be set up from the command line with `spk md`,
which combines the [Hydra](https://hydra.cc/) command line interface with predefined
config files. They live in `src/schnetpack/configs/md`. `spk md` builds the same
{class}`~schnetpack.dynamics.MolecularDynamics` run that the
[MD tutorial](../tutorials/molecular_dynamics.py) sets up in Python. This guide shows how
to start a run, change it from the command line, continue it, and run it from a config
file. Coming from SchNetPack 2's `spkmd`: the config groups and overrides are the same,
and the [migration page](../migrating_md.md) lists what was renamed.

## Basic command line input

Every `spk md` run needs:

- the folder of the run (`out`),
- the starting structures in a format ASE can read (`system.molecule_file`; every
  structure of the file is simulated, all in one batch),
- a trained model (`model_dir`): a model folder, the run folder `spk train` wrote, or a
  model file.

The neighbor-list cutoff is taken from the model; `calculator.neighbor_list.cutoff=`
sets another one.

```{warning}
Model files written by older SchNetPack versions are pickled PyTorch objects. Loading
them executes code contained in the file, so only use files from sources you trust.
Checkpoints of `spk md` hold tensors only and load with `weights_only=True`.
```

With the model and structure in the current directory, the call is:

```bash
spk md out=mdtut_cli system.molecule_file=md_ethanol.xyz model_dir=md_ethanol.model
```

This runs a classical NVE simulation into the folder `mdtut_cli`: 1000000 steps of
0.5 fs, starting from momenta drawn at 300 K, on the GPU when there is one (`device=cpu`
forces the CPU). It writes a checkpoint, the trajectory as an HDF5 file and TensorBoard
logs, and the config it ran with, its seed included, to `mdtut_cli/.hydra/config.yaml`:

```text
mdtut_cli/
├── .hydra/config.yaml   the config of the run, with its seed
├── checkpoint.chk       every 10 steps and at the end
├── simulation.hdf5      the trajectory, in Å, eV and fs
├── logs/                TensorBoard
└── md.log               the log
```

Adding `--cfg job` prints the full config instead of running it. For the run below
with a Langevin thermostat it is:

```yaml
model_dir: md_ethanol.model
out: mdtut_cli
device: null
precision: 32
seed: null
restart: null
load_config: null
calculator:
  neighbor_list:
    transform: schnetpack.transform.MatScipyNeighborList
    cutoff: null
    cutoff_skin: 2.0
    transforms: []
  _target_: schnetpack.dynamics.ForceCalculator
  model: ${model_dir}
  energy_unit: kcal/mol
  position_unit: Angstrom
  energy_key: energy
  force_key: forces
  stress_key: null
  compile: true
system:
  initializer:
    _target_: schnetpack.dynamics.maxwell_boltzmann
    _partial_: true
    temperature: 300.0
    exact: true
    remove_translation: true
    remove_rotation: true
  molecule_file: md_ethanol.xyz
  load_system_state: null
  n_replicas: 1
dynamics:
  integrator:
    _target_: schnetpack.dynamics.MolecularDynamics
    time_step: 0.5
    thermostat: ${dynamics.thermostat}
    barostat: ${dynamics.barostat}
    n_beads: 1
  n_steps: 20000
  thermostat:
    _target_: schnetpack.dynamics.LangevinThermostat
    temperature_bath: 300.0
    time_constant: 100.0
  barostat: null
  progress: true
  outputs: []
  simulation_hooks: []
callbacks:
  checkpoint:
    _target_: schnetpack.dynamics.Checkpoint
    path: ${out}/checkpoint.chk
    every_n_steps: 10
  hdf5:
    _target_: schnetpack.dynamics.TrajectoryWriter
    path: ${out}/simulation.hdf5
    every_n_steps: 1
    properties:
    - energy
    velocities: true
    buffer_size: 100
    precision: ${precision}
  tensorboard:
    _target_: schnetpack.dynamics.TensorBoardLogger
    log_dir: ${out}/logs
    every_n_steps: 10
    quantities:
    - energy
    - temperature
```

The config has four blocks: `calculator` (the model, its units and the neighbor list),
`system` (the structures and their starting momenta), `dynamics` (the driver, the
number of steps, thermostat and barostat) and `callbacks` (the files the run writes).
`energy_unit` is the unit the model was trained in; the example model predicts
kcal/mol. The model is compiled by default, which needs torch 2.14 or newer;
`calculator.compile=false` runs it as it is.

## Customizing the simulation

Any entry is changed with `key=value`. As an example, we run 20000 steps with a
Langevin thermostat. The number of steps is `n_steps` in the `dynamics` block, so we
add `dynamics.n_steps=20000`.

Thermostats are preconfigured in `src/schnetpack/configs/md/dynamics/thermostat`. To
load the Langevin thermostat (`langevin`), we add `+dynamics/thermostat=langevin`:

```bash
spk md out=mdtut_cli system.molecule_file=md_ethanol.xyz model_dir=md_ethanol.model dynamics.n_steps=20000 +dynamics/thermostat=langevin
```

The `thermostat` entry of the `dynamics` block now holds the thermostat, as printed
above. Its bath temperature is 300 K; `dynamics.thermostat.temperature_bath=500` would
change it to 500 K. The starting momenta are drawn at `system.initializer.temperature`.

The other thermostats are `berendsen`, `nhc` (Nosé–Hoover chains) and `gle`, and for
ring polymers `pile_local`, `pile_global`, `trpmd`, `pi_nhc_local`, `pi_nhc_global`,
`pi_gle` and `piglet`. A barostat keeps the pressure constant and needs the model's
stress: `calculator.stress_key=stress +dynamics/barostat=nhc_iso` runs with an isotropic
Nosé–Hoover barostat at 1000 bar (`dynamics.barostat.target_pressure=` sets another
pressure, and `nhc_aniso` lets the cell change its shape). The NHC
barostats thermostat the particles themselves, so they run without
`+dynamics/thermostat`. The neighbor list is chosen the same way, e.g.
`calculator/neighbor_list=torch`.

Some overrides start with a `+` and others do not: the `+` adds an entry that is not in
the config yet or is empty, such as `thermostat: null` above. A group name with a typo,
such as `+dynamic/thermostat=langevin`, is refused with an error that names the right
form.

A ring polymer molecular dynamics (RPMD) run needs a few more changes:

- the ring-polymer integrator (`dynamics/integrator=rpmd`),
- the number of beads (`system.n_replicas=4`),
- a ring-polymer thermostat (`+dynamics/thermostat=pile_local`),
- here also more steps (`dynamics.n_steps=50000`) and another folder:

```bash
spk md out=mdtut_cli_rpmd system.molecule_file=md_ethanol.xyz model_dir=md_ethanol.model dynamics/integrator=rpmd system.n_replicas=4 +dynamics/thermostat=pile_local dynamics.n_steps=50000
```

The `dynamics.integrator` block now has a shorter time step and the temperature that
sets the springs between the beads. When the thermostat runs at another temperature,
set `dynamics.integrator.bead_temperature` to the same value.

```yaml
  integrator:
    _target_: schnetpack.dynamics.MolecularDynamics
    time_step: 0.2
    thermostat: ${dynamics.thermostat}
    barostat: ${dynamics.barostat}
    n_beads: ${system.n_replicas}
    bead_temperature: 300.0
```

## Continuing a run

`restart=` continues the run of a checkpoint: the structures, momenta, step count,
thermostat state and random generator are all in it, so the continued run is the same
as one long run. `load_config=` takes the config of the earlier run, so only what
changes goes on the command line. 20000 more steps into a new folder:

```bash
spk md out=mdtut_cli_2 load_config=mdtut_cli/.hydra/config.yaml restart=mdtut_cli/checkpoint.chk dynamics.n_steps=20000
```

`system.load_system_state=<checkpoint>` instead starts a new run from the structures,
masses and momenta of a checkpoint, e.g. a production run with another thermostat
after an equilibration.

## Running simulations from config files

A config can also be written once and run as it is. Write the config of a run to a
file with `--cfg job`, or copy the `.hydra/config.yaml` of a run folder, and edit it:

```bash
spk md out=mdtut_cli system.molecule_file=md_ethanol.xyz model_dir=md_ethanol.model dynamics.n_steps=20000 +dynamics/thermostat=langevin --cfg job > md_input_langevin.yaml
```

To raise the temperature to 500 K, for example, change `temperature_bath` in its
`thermostat` block to 500. The file then runs with:

```bash
spk md out=md_from_config load_config=md_input_langevin.yaml
```

`out` is still required on the command line; an `out` in the file is replaced by it.

Since Hydra builds every object from its `_target_` class, a config can also name
classes of your own, e.g. a thermostat in `dynamics.thermostat` or a hook in
`dynamics.simulation_hooks`.
