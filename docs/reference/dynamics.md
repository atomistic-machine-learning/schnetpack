# Dynamics reference: MD, relaxation and the keys of spk md and spk deploy

This page lists what ships in `schnetpack.dynamics`, called the dynamics engine in
these docs, and the keys of its two commands: `spk md` runs molecular dynamics and
`spk deploy` compiles a model for LAMMPS. Relaxation has no command; it runs in Python.

A driver is the object that owns a step loop: {class}`~schnetpack.dynamics.MolecularDynamics`,
the optimizers, and the sampler of generative models. Drivers take time steps and time
constants in fs, temperatures in K and pressures in bar, and keep their state, a batch,
in Å, eV and amu. Where the units of a model are converted is the table in
[Batch keys and units](batch_keys.md#units).

A run from start to end is on [Molecular dynamics and relaxation](../examples/molecular_dynamics.py).
How the engine is built, and the contracts for classes of your own, are on
[Dynamics](../design/dynamics.py). Classes named without a module are in
`schnetpack.dynamics`.

## ASE, the dynamics engine or LAMMPS

A trained model runs in three places.

| | ASE with `SpkCalculator` | Dynamics engine | LAMMPS with `pair_style schnetpack` |
|---|---|---|---|
| Structures per model call | one | many, of any size, in one batch | one system, split over the MPI ranks |
| Methods | everything in ASE: optimizers, filters, constraints, NEB, normal modes, any integrator | L-BFGS and gradient descent, MD with thermostats and barostats, ring-polymer MD, sampling of generative models | everything in LAMMPS that runs on energies, forces and the virial |
| Steering and output | ASE's observers and trajectory files | hooks and guidance, HDF5 trajectories | LAMMPS fixes, computes and dumps |
| Models | any model; ensembles with `SpkEnsembleCalculator` | any model or callable; ensembles with `EnsembleCalculator` | the potentials `spk deploy` accepts ([below](#spk-deploy-and-the-lammps-pair-style)); no ensembles |
| Units | energy, forces and stress converted to eV and Å; positions passed on in Å | positions and outputs converted | none converted |
| Python at run time | yes | yes | no |
| Command | none | `spk md` for MD | `spk deploy`, then LAMMPS |

ASE is the short route for one structure and for methods only ASE has. The engine is
the one for GPUs, many structures at once and ring polymers. LAMMPS is the one for
large systems on many MPI ranks. The ASE and LAMMPS routes are shown on
[Use a trained model](../examples/trained_model.md).

## spk md

```bash
spk md model_dir=<model folder or run folder> system.molecule_file=<structures> out=<folder>
```

Runs {class}`~schnetpack.dynamics.MolecularDynamics` on all structures of the file, in
one batch. The config is `schnetpack/configs/md/md.yaml`; `spk md --cfg job` with the
keys of a run prints its full config without running it, and `spk md --help` lists the
groups.

| Key | Default | Meaning |
|---|---|---|
| `model_dir` | `???` | A model folder or a run folder of `spk train`; a folder of run folders for `calculator=spk_ensemble` |
| `out` | `???` | The run folder |
| `device` | `null` | Default: `cuda` when available |
| `precision` | `32` | `32` or `64`: the dtype of the model and of the state |
| `seed` | `null` | Seeds the starting momenta and the thermostat noise. Default: drawn at random and written to `out/.hydra/config.yaml` |
| `restart` | `null` | A checkpoint: continue its run, with its state and step count |
| `load_config` | `null` | A config file, such as the `.hydra/config.yaml` of an earlier run. Keys given on the command line replace its values; `out` is always given on the command line |

**Writes** the folder `out`: `.hydra/` (`config.yaml` is the config of the run, its
seed included), `md.log`, `checkpoint.chk`, `simulation.hdf5` (the trajectory) and
`logs/` (TensorBoard). The last three come from the default callbacks.

The config has four blocks: `calculator` (the model, its units and the neighbor list),
`system` (the structures and their starting momenta), `dynamics` (the driver, the number
of steps, thermostat and barostat) and `callbacks` (the files the run writes). Their
options are config groups:

| Group | Options (default first) | Set with |
|---|---|---|
| `calculator` | `spk`, `spk_ensemble`, `lj`, `orca` | `calculator=lj` |
| `calculator/neighbor_list` | `matscipy`, `ase`, `torch` | `calculator/neighbor_list=torch` |
| `system/initializer` | `uniform`, `maxwell_boltzmann` | `system/initializer=maxwell_boltzmann` |
| `dynamics/integrator` | `md`, `rpmd` | `dynamics/integrator=rpmd` |
| `dynamics/thermostat` | none; the eleven options are [below](#thermostats) | `+dynamics/thermostat=langevin` |
| `dynamics/barostat` | none; `nhc_iso`, `nhc_aniso`, `pile_rpmd` | `+dynamics/barostat=nhc_iso` |
| `callbacks` | `checkpoint`, `hdf5`, `tensorboard` (all three) | `'callbacks=[checkpoint,hdf5]'`, or `~callbacks.tensorboard` to remove one |

The three ensembles as commands:

```bash
# NVT
spk md out=nvt model_dir=<model> system.molecule_file=<structures> \
    +dynamics/thermostat=langevin

# NPT of a periodic system: the NHC barostat thermostats the particles itself
spk md out=npt model_dir=<model> system.molecule_file=<crystals> \
    calculator.stress_key=stress +dynamics/barostat=nhc_iso \
    dynamics.barostat.target_pressure=1.0

# ring-polymer MD with 4 beads
spk md out=rpmd model_dir=<model> system.molecule_file=<structures> \
    dynamics/integrator=rpmd system.n_replicas=4 +dynamics/thermostat=pile_local
```

The forms `key=value`, `group=option` and `+group=option` are explained in
[Reading a command line](../examples/spk_command.md#reading-a-command-line); the
thermostat and the barostat have no default, so they take the `+`. A group path with a
typo, such as `+dynamic/thermostat=langevin`, stops the run with `unknown keys
['dynamic/thermostat']`. Once a group is set, its settings are keys, e.g.
`dynamics.thermostat.temperature_bath=500`.

## Starting state and momenta

A run starts from a batch. All structures of a batch run together, with one model call
per step, and they need not have the same size.

| Start | Python | `spk md` |
|---|---|---|
| structures from a file | `atoms_to_batch(ase.io.read(path, index=":"))` | `system.molecule_file=<path>`, all frames |
| `n` copies of every structure | `ring_polymer(batch, n)`, run with `n_beads=1` | `system.n_replicas=<n>` |
| the structures, masses and momenta of a checkpoint | `load_checkpoint(path, extended=False)` | `system.load_system_state=<path>` |
| continuing the run of a checkpoint | `load_checkpoint(path)` | `restart=<path>` |
| structures drawn from a dataset | `structures=DatasetStructures(dataset)` and `md.sample(n_samples, n_steps)` | none |

When the run starts, the driver moves the batch to the device and dtype of its
calculator. Masses default to the standard masses of the elements and momenta to zero.

Three functions of `schnetpack.interfaces` convert between ASE `Atoms` and batches:

| Function | Gives | Use |
|---|---|---|
| {func}`~schnetpack.interfaces.ase_interface.atoms_to_batch` | structures with masses, and momenta if any structure has them; no neighbor list | the starting batch of a driver, whose calculator builds the neighbor list |
| {func}`~schnetpack.interfaces.ase_interface.batch_to_atoms` | a list of `Atoms`, with masses and momenta if the batch has them | writing the result of a driver with `ase.io.write` |
| {class}`~schnetpack.interfaces.ase_interface.AtomsConverter` | a complete model input, neighbor list included | calling a model directly on structures |

### Momenta

{func}`~schnetpack.dynamics.maxwell_boltzmann` returns the batch with momenta drawn from
the Maxwell-Boltzmann distribution at `temperature`, in K, one value or one per
structure. `exact=True` rescales the momenta of each structure to exactly the
temperature. With `spk md` it is the `system/initializer` group:

| Key | Default | Meaning |
|---|---|---|
| `system.molecule_file` | `???` | The structures, any file `ase.io.read` reads |
| `system.load_system_state` | `null` | A checkpoint: start a new run from its structures, masses and momenta |
| `system.n_replicas` | `1` | Copies of every structure: the beads with `dynamics/integrator=rpmd` |
| `system.initializer` | `uniform` | `uniform` sets `exact: true`, `maxwell_boltzmann` sets `exact: false`; both set `temperature: 300.0`, `remove_translation: true` and `remove_rotation: true`. `null` draws none: the momenta are those of the file, or zero |

`system.n_replicas` and `system.initializer` apply to structures read from
`system.molecule_file` only, not to a checkpoint.

`maxwell_boltzmann` draws every bead of a ring polymer on its own. In equilibrium the
beads are at `n_beads` times the temperature, so draw them there to start the centroid
at the temperature: `maxwell_boltzmann(beads, n_beads * 300.0)`, or with `spk md`
`system.initializer.temperature` set to that product.

### Fixed atoms

Atoms flagged in `batch[properties.fixed_atoms]`, one boolean per atom, feel no force
and keep zero momenta in MD, and do not move or count towards `fmax` in an optimizer.
`maxwell_boltzmann` gives them zero momenta, {func}`~schnetpack.dynamics.temperature`
counts three degrees of freedom per free atom, `ring_polymer` copies the mask to every
bead, and a checkpoint keeps it. Fixed atoms cannot be combined with a barostat.
`atoms_to_batch` sets the mask from ASE's `FixAtoms` constraints, and `batch_to_atoms`
writes it back as one. `spk md` therefore holds the atoms that `system.molecule_file`
fixes, if its format keeps constraints (an ASE trajectory or database; extended XYZ
does not). Other ASE constraints are not read. To set the mask in Python:

```python
slab.set_constraint(FixAtoms(mask=slab.positions[:, 2] < 8.0))  # bottom layers
batch = atoms_to_batch(slab, dtype=torch.float64)
# or directly on the batch
batch = atoms_to_batch(molecule, dtype=torch.float64)
batch[properties.fixed_atoms] = batch[properties.Z] != 1  # hold all but hydrogen
batch = maxwell_boltzmann(batch, 300.0)
```

### Further model outputs

`MolecularDynamics` writes the energy and forces of every step to the batch, and the
stress when the calculator has a `stress_key`. `outputs` lists further model outputs to
write, in the units of the model. A `TrajectoryWriter` records them when they are among
its `properties`:

```python
md = MolecularDynamics(
    calculator,
    time_step=0.5,  # fs
    outputs=["dipole_moment"],
    hooks=[TrajectoryWriter("md.hdf5", properties=["energy", "dipole_moment"])],
)
```

With `spk md` these are `'dynamics.outputs=[dipole_moment]'` and
`'callbacks.hdf5.properties=[energy,dipole_moment]'`.

## Calculators and neighbor lists

A calculator runs a model on a batch. `energy_unit` and `position_unit` name the units
the model was trained in; their defaults are in [Units](batch_keys.md#units).

| Class | Runs | `spk md` preset |
|---|---|---|
| {class}`~schnetpack.dynamics.ForceCalculator` | a model that returns a force, for MD and the optimizers; `kind="physical"` (default) for the gradient of an energy, `kind="pseudo"` for the displacement of a generative model, in Å | `spk`, `lj`, `orca` |
| {class}`~schnetpack.dynamics.EnsembleCalculator` | several models as one {class}`~schnetpack.model.NNEnsemble`: their mean, and an uncertainty per structure | `spk_ensemble` |
| {class}`~schnetpack.dynamics.FieldCalculator` | the raw outputs of a generative model at time $t$, for the sampler ([Generation](generation.md)); it converts no units | none |
| {class}`~schnetpack.interfaces.ase_interface.SpkCalculator` | one model on one ASE structure | none |
| {class}`~schnetpack.interfaces.ase_interface.SpkEnsembleCalculator` | several models on one ASE structure: their mean, and each uncertainty as a number in `results` | none |

`ForceCalculator` converts the positions and the cell to the model's `position_unit`
and the energy, forces and stress back to eV and Å. Its methods `forces`, `energy` and
`stress` return the force with the guidance terms added, the energy, and the stress,
`(n_structures, 3, 3)` in the sign convention of [Batch keys](batch_keys.md#properties). `SpkCalculator` converts the energy,
forces and stress only: the positions reach the model as ASE holds them, in Å, so a
model trained on positions in another unit needs `ForceCalculator`. Both switch on the
stress output of a SchNetPack model when given a `stress_key`. Geometry optimization and
normal modes in ASE need `dtype=torch.float64`.

The keys of the `calculator` group:

| Key | `spk` | `spk_ensemble` | `lj` | `orca` |
|---|---|---|---|---|
| `_target_` | `ForceCalculator` | `EnsembleCalculator` | `ForceCalculator` | `ForceCalculator` |
| `model` / `models` | `${model_dir}` | `${model_dir}` | `LJModel`, argon | `AseModel` around ASE's `ORCA` |
| `energy_unit` | `kcal/mol` | `kcal/mol` | `kJ/mol` | not set |
| `position_unit` | `Angstrom` | `Angstrom` | `Angstrom` | not set |
| `energy_key`, `force_key` | `energy`, `forces` | `energy`, `forces` | `energy`, `forces` | not set |
| `stress_key` | `null` | `null` | `stress` | not set |
| `compile` | `true` | `false` | `false` | not set |
| `enable_grad` | not set | not set | not set | `false` |
| `neighbor_list` | `matscipy` | `matscipy` | `matscipy`, `cutoff: ???` | none |

- `spk`: set `calculator.energy_unit` to the unit of the model, and
  `calculator.stress_key` to its stress output to run a barostat.
- `spk_ensemble`: `model_dir` is a folder of `spk train` runs, each with its
  `best_model`; or give `'calculator.models=[<model>, ...]'`.
- `lj`: needs `calculator.neighbor_list.cutoff=` and no `model_dir`. Its parameters are
  `model.r_equilibrium: 3.405`, `model.well_depth: 3.984264` and
  `model.healing_length: 4.0`.
- `orca`: one ORCA run per structure and step, in the folder
  `calculator.model.calculator.directory` (`qm_calculations`). Required are
  `calculator.model.calculator.profile.command` (the executable) and
  `calculator.model.calculator.orcasimpleinput`, e.g. `"PBE def2-SVP EnGrad"`; forces
  need `EnGrad`. `charge: 0` and `mult: 1` are defaults. No `model_dir`.

### Models that are not trained

A calculator runs any callable that maps a batch to a dictionary with the energy and
forces, and the stress if asked for. Two ship:

| Model | What it is | `spk md` |
|---|---|---|
| {class}`~schnetpack.model.LJModel` | a Lennard-Jones potential with a smooth cutoff and a stress, for tests | `calculator=lj` |
| {class}`~schnetpack.interfaces.ase_interface.AseModel` | an ASE calculator run on every structure of the batch, in eV and Å; `stress=True` also returns the stress; use it with `enable_grad=False` | `calculator=orca` |

### Uncertainty measures

`EnsembleCalculator` and `SpkEnsembleCalculator` take `uncertainty=`: one measure,
reported under the key `"uncertainty"`, or a mapping from keys to measures. A measure
returns one number per structure.

| Measure | Each term is |
|---|---|
| {class}`~schnetpack.uncertainty.AbsoluteUncertainty` (default) | the spread over the models: for the energy its standard deviation, for the forces the length of the standard deviation per component, averaged over the atoms, for the stress the same per row of the tensor, averaged over the three rows |
| {class}`~schnetpack.uncertainty.RelativeUncertainty` | that spread divided by the length of the mean prediction, so it has no unit; it grows where the mean goes to zero, as for the forces of a relaxed structure |

Both take `energy_weight` (0), `force_weight` (1) and `stress_weight` (0). The weights
are normalized to sum to one, and a term with weight zero is not computed. The two
calculators compute the measures on the converted predictions, so an absolute
uncertainty of the forces is in eV/Å. To record it with `spk md`, add
`'dynamics.outputs=[uncertainty]'` and `'callbacks.hdf5.properties=[energy,uncertainty]'`.
A worked ensemble is on [Ensembles and uncertainty](../examples/ensembles.py).

### Neighbor lists

{class}`~schnetpack.dynamics.BatchNeighborList` wraps a neighbor list transform and is
the `neighbor_list` of a calculator. It builds the list of every structure out to the
cutoff plus `cutoff_skin` (default 0.3, in the unit of the cutoff), reuses it until an
atom of the structure has moved half the skin or its cell has changed, and restricts it
to the pairs within the cutoff on every call. The cutoff of the transform is widened in
place, so give each `BatchNeighborList` a transform of its own. The lists are built on
the CPU, whatever the device of the batch.

The three options of `calculator/neighbor_list` have the same keys and differ in
`transform`: `schnetpack.transform.MatScipyNeighborList`, `ASENeighborList` or
`TorchNeighborList`.

| Key | Default | Meaning |
|---|---|---|
| `cutoff` | `null` | In the length unit of the model. Default: the cutoff of the model's representation |
| `cutoff_skin` | `2.0` | The skin of `BatchNeighborList` |
| `transforms` | `[]` | Run on each structure after its list is built, e.g. `[{_target_: schnetpack.transform.CollectAtomTriples}]` |

### Compiling for inference

A model can run as one compiled graph that includes its derivatives (forces and stress),
through {class}`~schnetpack.model.CompiledPotential`. The graph computes the derivatives
itself, so no autograd runs. The first call traces and compiles the graph, which takes
time; batches of other sizes reuse it, while a batch with a dimension of size 0 or 1,
such as a single structure, gets a graph of its own. It needs torch 2.14 or newer
(`pip install "schnetpack[compile]"`) and a single
{class}`~schnetpack.model.AtomisticModel`, so it does not apply to an ensemble,
`LJModel` or `AseModel`.

| Where | Switch | Default |
|---|---|---|
| a calculator of `schnetpack.dynamics` | `ForceCalculator(..., compile=True)` | off |
| `spk md` | `calculator.compile` | on in the `spk` preset |
| ASE's `SpkCalculator` | `SpkCalculator(..., compile_model=True)` | off |
| `spk predict` | `compile=true` | off |
| `spk sample` | `sample.compile=true` | off |

Compiling a model for training is a separate switch, listed under speed in
[Training](training.md).

## Integrators, thermostats, barostats and ring polymers

The keys of the `dynamics` block:

| Key | Default | Meaning |
|---|---|---|
| `dynamics.n_steps` | `1000000` | Steps to run |
| `dynamics.thermostat` | `null` | Set by `+dynamics/thermostat=<option>` |
| `dynamics.barostat` | `null` | Set by `+dynamics/barostat=<option>` |
| `dynamics.progress` | `true` | Progress bar |
| `dynamics.outputs` | `[]` | Further model outputs written to the batch |
| `dynamics.simulation_hooks` | `[]` | Further hooks, as Hydra targets (a list key, not a group) |

Both integrators build `MolecularDynamics`, which takes velocity Verlet steps.

| Option | Keys and defaults | What it does |
|---|---|---|
| `md` (default) | `time_step: 0.5` (fs), `n_beads: 1` | classical MD; `system.n_replicas` above 1 runs that many independent copies |
| `rpmd` | `time_step: 0.2` (fs), `n_beads: ${system.n_replicas}`, `bead_temperature: 300.0` (K) | ring-polymer MD with `system.n_replicas` beads |

### Thermostats

A thermostat is the `thermostat` argument of `MolecularDynamics`; without one the run
keeps the total energy ($NVE$). Every option sets `temperature_bath: 300.0` (K), and
`time_constant` is in fs.

| Option | Class | Further keys and defaults | What it does |
|---|---|---|---|
| `berendsen` | {class}`~schnetpack.dynamics.BerendsenThermostat` | `time_constant: 100.0` | rescales the momenta so that the temperature of each structure relaxes to the bath's; does not sample the canonical ensemble, so use it to equilibrate; classical runs only |
| `langevin` | {class}`~schnetpack.dynamics.LangevinThermostat` | `time_constant: 100.0` | friction $1/\tau$ and matching noise on every degree of freedom |
| `nhc` | {class}`~schnetpack.dynamics.NHCThermostat` | `time_constant: 100.0`, `chain_length: 3`, `massive: false`, `multi_step: 2`, `integration_order: 3` | a deterministic Nosé-Hoover chain per structure, or per degree of freedom with `massive: true` |
| `gle` | {class}`~schnetpack.dynamics.GLEThermostat` | `gle_file: ???`, `free_particle_limit: true` | generalized Langevin equation (coloured noise) with the matrices of a file from [GLE4MD](http://gle4md.org) |
| `pile_local` | `LangevinThermostat` | `time_constant: 100.0`, `centroid: local` | ring polymer, PILE-L: Langevin with friction $1/\tau$ on the centroid, Langevin at their optimal damping on the internal modes. Builds the same object as `langevin` |
| `pile_global` | `LangevinThermostat` | `time_constant: 100.0`, `centroid: global` | ring polymer, PILE-G: stochastic velocity rescaling of the centroid of each structure; internal modes as PILE-L |
| `trpmd` | `LangevinThermostat` | `centroid: null`, `damping: 0.8` | ring polymer, TRPMD: no thermostat on the centroid; the friction of the internal modes is multiplied by `damping` |
| `pi_nhc_local` | `NHCThermostat` | as `nhc` without `massive`, `centroid: local` | ring polymer: a chain per internal mode and one per degree of freedom of the centroid |
| `pi_nhc_global` | `NHCThermostat` | as `pi_nhc_local`, `centroid: global` | ring polymer: a chain per internal mode and one per structure on the centroid |
| `pi_gle` | `GLEThermostat` | as `gle` | ring polymer, PI+GLE: a file with one matrix set, used for every normal mode |
| `piglet` | `GLEThermostat` | as `gle` | ring polymer, PIGLET: a file with one matrix set per normal mode |

On a ring polymer the thermostats act on the normal modes of the ring: the centroid,
which is the mean of the beads, and the internal modes. In Python the defaults are
`centroid="local"` for both classes and `damping=1.0`, and `integration_order` is 1, 3,
5 or 7. The stochastic thermostats draw their noise from the generator of the driver,
seeded with `seed`. The state of a thermostat, such as the chain velocities, lives in
the batch, so a checkpoint holds it.

### Barostats

A barostat holds the pressure by moving the cell with the structure ($NPT$). It is the
`barostat` argument of `MolecularDynamics`. Every option sets `target_pressure: 1000.0`
(bar) and `temperature_bath: 300.0` (K).

| Option | Class | Further keys and defaults | What it does |
|---|---|---|---|
| `nhc_iso` | {class}`~schnetpack.dynamics.NHCBarostatIsotropic` | `time_constant: 100.0`, `time_constant_cell: 1000.0`, `time_constant_barostat: 500.0` (fs: of the particle chains, the cell chain, the cell velocity), `chain_length: 4`, `multi_step: 4`, `integration_order: 7`, `massive: true` | scales the cell isotropically; Nosé-Hoover chains thermostat the particles and the cell |
| `nhc_aniso` | {class}`~schnetpack.dynamics.NHCBarostatAnisotropic` | as `nhc_iso` | a fully flexible cell that changes shape as well as volume; chains as `nhc_iso` |
| `pile_rpmd` | {class}`~schnetpack.dynamics.PILEBarostat` | `time_constant: 500.0` | isotropic, for ring polymers: a Langevin cell momentum driven by the pressure of the centroid |

In Python `time_constant_cell` and `time_constant_barostat` default to `time_constant`,
and `massive` to `False`. The driver refuses a combination that breaks one of these
rules:

- A barostat needs the stress: the calculator needs a `stress_key`
  (`spk md`: `calculator.stress_key=stress`).
- The NHC barostats thermostat the particles themselves and run without a thermostat.
- `PILEBarostat` runs ring polymers only, the NHC barostats one bead only. Combine
  `PILEBarostat` with a ring-polymer thermostat, e.g. `pile_local`.
- `BerendsenThermostat` runs one bead only.
- Fixed atoms cannot be held under a barostat.
- A ring polymer without a thermostat needs a `bead_temperature`.

Atoms are not moved back into the cell unless a `WrapPositions` hook does it. An $NPT$
run on a batch of periodic structures:

```python
npt = MolecularDynamics(
    calculator,  # a ForceCalculator with a stress_key
    time_step=2.0,  # fs
    barostat=NHCBarostatIsotropic(1.0, 50.0, time_constant=100.0),  # bar, K, fs
    hooks=[WrapPositions(every_n_steps=10)],
)
batch = npt.run(maxwell_boltzmann(batch, 50.0), 500)
```

### Ring polymers

Ring-polymer MD replaces every atom by `n_beads` beads joined by harmonic springs.
{func}`~schnetpack.dynamics.ring_polymer` copies the batch into beads, one copy of all
structures after another, and the driver gets `n_beads`. The springs are set by
`bead_temperature`, in K, which defaults to the bath temperature of the thermostat.

```python
beads = ring_polymer(batch, 8)
beads = maxwell_boltzmann(beads, 8 * 300.0)  # every bead at n_beads times 300 K
rpmd = MolecularDynamics(
    calculator,
    time_step=0.2,  # fs
    thermostat=LangevinThermostat(300.0, time_constant=100.0),  # PILE-L
    n_beads=8,
)
beads = rpmd.run(beads, 1000)
```

With `spk md` the `rpmd` integrator fixes `bead_temperature: 300.0`: set
`dynamics.integrator.bead_temperature` together with the temperature of the thermostat.
The hooks `WrapPositions` and `RemoveCOMMotion` act on the centroids, and `HDF5Loader`
returns the centroid unless `replica_idx` selects a bead.

## Optimizers and structure providers

An optimizer steps a batch along the force of a `ForceCalculator` until every structure
is relaxed, or for `n_steps` steps: `LBFGS(calculator, fmax=0.05).run(batch, n_steps)`.
Each structure stops moving once it is relaxed.

| Class | Step | Settings |
|---|---|---|
| {class}`~schnetpack.dynamics.LBFGS` | limited-memory BFGS with one history per structure | `fmax` (0.05), `maxstep` (0.2 Å, at most 1.0: the largest move of an atom in one step), `memory` (100 steps), `damping` (1.0), `alpha` (starting curvature: 70 eV/Å² for a physical force, 2 for a pseudo force), `device` (`"cpu"`: where the recursion runs, whatever the device of the model) |
| {class}`~schnetpack.dynamics.GradientDescent` | `step_size` times the force | `step_size` (Å²/eV for a physical force), `fmax` (`None`) |
| {class}`~schnetpack.dynamics.DirectDenoising` | half the pseudo force of a generative model | `fmax` (`None`, in Å); see [Generation](generation.md) |

- `fmax` is the stop criterion on the largest force on a free atom, in eV/Å for a
  physical force. `None` runs all steps.
- `relax_cell=True` (`LBFGS` and `GradientDescent`) relaxes the cell of every structure
  with its positions, from the stress, as ASE's `FrechetCellFilter` does for one
  structure. The calculator needs a `stress_key`. `fmax` then bounds the force on the
  three cell rows of a structure as well, and fixed atoms keep their fractional
  coordinates.
- Guidance terms of the calculator are part of the force, so a restraint drives the
  step and counts towards `fmax`. They have no stress.
- A `TrajectoryWriter` among the `hooks` records the path of a relaxation.

One calculator serves several drivers in turn, here a relaxation and then MD:

```python
relaxed = LBFGS(calculator, fmax=0.05).run(batch, 500)
md = MolecularDynamics(
    calculator, time_step=0.5, thermostat=LangevinThermostat(300.0, time_constant=100.0)
)
batch = md.run(maxwell_boltzmann(relaxed, 300.0), 1000)
```

### Structure providers

`run` takes the structures it is given. `sample(n_samples, n_steps)` and
`sample_batches(n_samples, n_steps, batch_size)` draw them from the `structures`
argument of the driver, a provider:

| Provider | Draws |
|---|---|
| {class}`~schnetpack.dynamics.DatasetStructures` | structures of a dataset, collated as a data loader would. `shuffle` (default `True`) walks the dataset in random order without repeating a structure until all were drawn; `transforms` run on each collated batch |
| {class}`~schnetpack.dynamics.StatisticsStructures` | compositions only: an atom count from a histogram, then a type per atom; no positions. `StatisticsStructures.from_dataset(dataset)` counts both; `pbc=True` draws periodic structures |

The `prior` argument of the driver, a function from batch to batch, then runs on the
drawn structures, e.g. `partial(maxwell_boltzmann, temperature=300.0)` to give them
momenta. Relaxing a dataset in batches:

```python
relaxer = LBFGS(calculator, fmax=0.05, structures=DatasetStructures(dataset))
for relaxed in relaxer.sample_batches(10000, 500, batch_size=256):
    ...  # relaxed holds up to 256 relaxed structures of the dataset
```

## Hooks and guidance terms

A hook runs around every step of a driver. `spk md` builds the hooks of
`dynamics.simulation_hooks` first, then those of `callbacks`.

| Hook | What it does | Drivers | `spk md` |
|---|---|---|---|
| {class}`~schnetpack.dynamics.Checkpoint` | saves the batch every `every_n_steps` steps (1000) and at the end | any | `callbacks.checkpoint`: `path: ${out}/checkpoint.chk`, `every_n_steps: 10` |
| {class}`~schnetpack.dynamics.TrajectoryWriter` | writes the structures to an HDF5 file | any | `callbacks.hdf5`: `path: ${out}/simulation.hdf5`, `every_n_steps: 1`, `properties: [energy]`, `velocities: true`, `buffer_size: 100`, `precision: ${precision}` |
| {class}`~schnetpack.dynamics.TensorBoardLogger` | logs per structure any of `energy` (kinetic, potential and total, eV), `temperature` (K), `pressure` (bar, needs the stress) and `volume` (Å³) | MD only | `callbacks.tensorboard`: `log_dir: ${out}/logs`, `every_n_steps: 10`, `quantities: [energy, temperature]` |
| {class}`~schnetpack.dynamics.RemoveCOMMotion` | removes the centre-of-mass motion from the momenta every `every_n_steps` steps (100), and with `remove_rotation=True` the rigid rotation | MD only | an entry of `dynamics.simulation_hooks` |
| {class}`~schnetpack.dynamics.WrapPositions` | moves atoms back into their cell along its periodic directions every `every_n_steps` steps (1) | any | an entry of `dynamics.simulation_hooks` |
| {class}`~schnetpack.dynamics.FreezeScaffold` | overwrites the atoms marked in `batch[properties.fixed_atoms]` with `batch[properties.R_reference]` before and after every step; for samplers, since MD and the optimizers hold fixed atoms themselves | any | none |

An entry of `dynamics.simulation_hooks` names its class with `_target_`:

```bash
spk md out=nvt model_dir=<model> system.molecule_file=<structures> \
    +dynamics/thermostat=langevin \
    'dynamics.simulation_hooks=[{_target_: schnetpack.dynamics.RemoveCOMMotion, every_n_steps: 100}]'
```

A guidance term changes the force or field itself. It is an argument of the calculator,
`ForceCalculator(guidance=[...])`, or of an update of a sampler, and a driver refuses
one among its hooks. Two ship:

| Term | Adds | Reads |
|---|---|---|
| {class}`~schnetpack.dynamics.HarmonicRestraint` | harmonic restraints on the distances of atom pairs, $E = \frac{1}{2} k (d - d_0)^2$, with $d_0$ in Å and $k$ in eV/Å² | four batch keys, listed in [Batch keys and units](batch_keys.md#dynamics-and-generative-models) |
| {class}`~schnetpack.dynamics.ClassifierGuidance` | the gradient of a second model's prediction towards a requested property, on a sampler | `output_key` of that model and `target_key` of the batch; see [Generation](generation.md) |

Which field each holder adds a term to, the unit of its `weight`, and the contracts of
`Hook` and `Guidance` are on [Dynamics](../design/dynamics.py). `spk md` has no key for
the batch keys of a restraint; `spk sample` takes guidance terms under
`sample.updates.<variable>.guidance`.

## Files

### Trajectory file

`TrajectoryWriter(path, every_n_steps=1, properties=("energy",), velocities=True,
buffer_size=100, precision=32)` writes an HDF5 file; the folder of `path` must exist.
An entry holds, for every structure, the energy, the positions, the velocities in Å/fs
if the batch has momenta, and the cell and stress (zeros without a `stress_key`) if all
structures have a cell, followed by the listed `properties`. The writer records after a step, so the starting
structures are not an entry. `buffer_size` entries are held in memory between writes,
each write is flushed to disk, and `precision` is the float precision of the file: 16, 32 or 64.

| Driver | Energy, forces and stress | Other `properties` |
|---|---|---|
| `MolecularDynamics` | read from the batch, in eV and Å | the `outputs` of the driver, in the units of the model |
| optimizers | asked from the calculator of the driver; put the writer last among the hooks, then the call is served from the calculator's cache | outputs of the model |
| `Sampler` | no energy: the column holds zeros | pass `properties=[]`, or outputs of the sampled model |

A run that starts at step 0 refuses to overwrite an existing file. A `MolecularDynamics`
run on a batch with a step count above zero appends to it, so a continued run continues
its file; it refuses a file whose entries do not end at the batch's step, which a
restart from an older checkpoint would duplicate. A file holds one set of atom types: the writer refuses a run whose atom types
change, such as a sampler that generates them. A relaxation that is converged before
its first step writes no file.

### Checkpoints

`Checkpoint(path, every_n_steps=1000)` saves the batch with `torch.save`, together with
the state of the driver's random generator, and creates the folder of `path`.
{func}`~schnetpack.dynamics.load_checkpoint` reads it back:

```python
batch = load_checkpoint("run/md.chk")  # everything: the same driver continues the run
start = load_checkpoint("run/md.chk", extended=False)  # a new run from its structures
```

| `extended` | The batch keeps | `spk md` |
|---|---|---|
| `True` (default) | everything: step count, thermostat and barostat state, generator state, last outputs | `restart=<checkpoint>` |
| `False` | structures, masses, momenta and fixed atoms | `system.load_system_state=<checkpoint>` |

`spk md` ends on SIGTERM, which SLURM sends at the time limit, before the next step and
with exit code 143: the hooks' `end` writes the trajectory's buffer and the checkpoint at
the same step, and `restart=<checkpoint>` with the same `out` continues both.

### Reading a trajectory

`HDF5Loader(path, skip_initial=0, load_properties=True, property_units=None)` reads a
trajectory file into NumPy arrays over the entries. `skip_initial` drops entries at the
start, e.g. the equilibration, and a file written with `properties=[]` needs
`load_properties=False`.

| Attribute or method | Returns |
|---|---|
| `entries`, `time_step` | the number of entries after the skipped ones; the fs between two entries, `nan` for optimizers and samplers |
| `properties` | a dict of all arrays: atom types, masses, `energy_system` (the energy stored with the positions), positions, `velocities`, cells and `stress_system` if stored, and the listed properties |
| `get_property(name, atomistic)` | any stored property; `atomistic=True` for one row per atom (forces), `False` for one per structure (energy, dipole moment) |
| `get_positions()`, `get_velocities()` | `(entries, n_atoms, 3)`, Å and Å/fs |
| `get_potential_energy()`, `get_kinetic_energy()` | `(entries,)`, eV |
| `get_temperature()` | `(entries,)`, K, with three degrees of freedom per atom, fixed atoms included |
| `get_volume()`, `get_stress()`, `get_pressure()` | `(entries,)` Å³, `(entries, 3, 3)` eV/Å³, `(entries,)` bar with the kinetic part |
| `convert_to_atoms()` | a list of ASE `Atoms`, one per entry, wrapped into the cell |

All methods take `mol_idx` (default 0), the structure, and `replica_idx`, the bead of a
ring polymer. With `replica_idx=None`, the default, they return the mean over the beads.

Files written by SchNetPack 2 are read by the same class with `property_units=`; see
[Porting MD from 2.x](../migrating/md.md).

### Observables of a batch

These functions take tensors of a batch, e.g. in a hook or on a checkpoint, and return
one value per structure:

| Function | Returns |
|---|---|
| {func}`~schnetpack.dynamics.kinetic_energy` (momenta, masses, idx_m, n_structures) | kinetic energy, eV |
| {func}`~schnetpack.dynamics.kinetic_tensor` (momenta, masses, idx_m, n_structures) | kinetic energy tensor, `(n_structures, 3, 3)`, eV |
| {func}`~schnetpack.dynamics.temperature` (momenta, masses, idx_m, n_atoms, fixed=None) | temperature, K; fixed atoms have no degrees of freedom |
| {func}`~schnetpack.dynamics.volume` (cell) | cell volume, Å³ |
| {func}`~schnetpack.dynamics.pressure` (stress, cell, kinetic_tensor=None, tensor=False) | pressure, eV/Å³; divide by `ase.units.bar` for bar |
| {func}`~schnetpack.dynamics.centroid` (x, n_beads) | positions or momenta of the centroid of a ring polymer, the rows of one bead |
| {func}`~schnetpack.dynamics.remove_translation`, {func}`~schnetpack.dynamics.remove_rotation` | momenta without the centre-of-mass motion or the rigid rotation |

```python
T = temperature(
    batch[properties.momenta],
    batch[properties.masses],
    batch[properties.idx_m],
    batch[properties.n_atoms],
)
```

Momenta are in amu Å per ASE time unit (10.18 fs). For the observables of the centroid
of a ring polymer, pass the `centroid` of the momenta with the masses and `idx_m` of the
first bead.

### Vibrational spectra

Three classes compute spectra of one structure from a trajectory read with `HDF5Loader`:

| Class | Computed from | The trajectory needs |
|---|---|---|
| {class}`~schnetpack.dynamics.PowerSpectrum` | the autocorrelation of the velocities: the vibrational density of states | velocities (the default of the writer) |
| {class}`~schnetpack.dynamics.IRSpectrum` | the autocorrelation of the time derivative of the dipole moment | `dipole_moment` among the `outputs` of the driver and the `properties` of the writer |
| {class}`~schnetpack.dynamics.RamanSpectrum` | the autocorrelation of the time derivative of the polarizability | `polarizability` among both |

```python
data = HDF5Loader("simulation.hdf5", skip_initial=500)
for spectrum in (PowerSpectrum(data), IRSpectrum(data)):
    spectrum.compute_spectrum(molecule_idx=0)
    frequencies, intensities = spectrum.get_spectrum()  # cm^-1, arbitrary units

raman = RamanSpectrum(data, incident_frequency=19455.25, temperature=300.0, averaged=True)
raman.compute_spectrum(molecule_idx=0)
(frequencies, parallel), (_, orthogonal) = raman.get_spectrum()
```

`resolution` (default 4096) is the number of time lags of the autocorrelation: more
lags give sharper peaks and need a longer trajectory. For entries $\Delta t$ apart the
spectrum reaches up to $1 / (2\,\Delta t\,c)$, which is 33,356 cm⁻¹ for 0.5 fs, in
steps of that range divided by `4 * resolution`. `RamanSpectrum` takes the laser
frequency in cm⁻¹ (19455.25 cm⁻¹ is 514 nm) and the temperature in K, and returns two
spectra: with `averaged=True` the rotationally averaged parallel and orthogonal
spectra, with `averaged=False` those of the xx and the xy component of the
polarizability. `IRSpectrum` and `RamanSpectrum` read the property named by
`dipole_moment_handle` and `polarizability_handle`. For a ring polymer all three use
the centroid. The components' autocorrelations are combined unscaled and the result
is scaled once so that it starts at 1 (for Raman the larger of the two), so weak
components give weak peaks; spectra therefore differ from SchNetPack 2's, which scaled
every component to unit variance. A model with these outputs is trained on
[Response properties and distillation](../examples/response_distillation.md).

## spk deploy and the LAMMPS pair style

```bash
spk deploy model_dir=<model folder or run folder> out=<file>.pt2
```

Compiles the potential with PyTorch's AOTInductor into a package for the LAMMPS pair
style `schnetpack`; in Python it is
{func}`~schnetpack.interfaces.lammps_interface.deploy_lammps`. The package holds the
energy, the energies per atom, the forces and the virial, and is checked against the
model before it is written. It runs only with the torch version and on the kind of
device it was compiled for, so run the command on the machine that runs LAMMPS. The
config is `schnetpack/configs/deploy.yaml`.

| Key | Default | Meaning |
|---|---|---|
| `model_dir` | `???` | A model folder, or a run folder of `spk train` |
| `out` | `???` | The package written; the name ends in `.pt2` |
| `device` | `cpu` | The device LAMMPS runs the model on: `cpu` or `cuda` |
| `dtype` | `float32` | `float32` or `float64` |

**Writes** the package `out` and nothing else.

**Supported models.** A `NeuralNetworkPotential` with a SchNet, PaiNN or SO3net
representation, one `Atomwise` energy head that sums one output per atom, one `Forces`
module, and `AddOffsets` postprocessing. Rejected with an error are models whose energy
has other terms (electrostatics, ZBL), that embed a total charge or spin, or that
postprocess the energy otherwise, and ensembles.

**Pair style.**

```
pair_style  schnetpack [no_domain_decomposition]
pair_coeff  * * <file>.pt2 <Z of type 1> ... <Z of type n>
```

`pair_coeff` takes the package and the atomic number of every LAMMPS atom type, in the
order of the types. The atoms need IDs.

- Units: the pair style converts none; the LAMMPS `units` style has to match the
  model, see [Units](batch_keys.md#units).
- Parallel runs: by default the pair style runs on any number of MPI ranks. It raises
  the ghost cutoff to the receptive field of the model (`n_interactions` cutoffs) plus
  the neighbor skin, and needs `newton pair on`, the LAMMPS default.
- `no_domain_decomposition` runs on one MPI rank with the atoms of the box and periodic
  shifts only, which is cheaper for small periodic boxes, where the ghost shell would
  be larger than the box.
- GPU: a package compiled with `device=cuda` needs a visible GPU; the ranks of a node
  are spread over its GPUs in turn.
- CPU: the pair style sets no thread count. Each rank runs with the threads of torch
  (`OMP_NUM_THREADS`), so choose them such that the ranks do not oversubscribe the
  cores.
- Output: energies per atom through `compute pe/atom`, and the virial, so pressure and
  `fix npt` work. Virials per atom (`compute stress/atom`) are not supported.

The pair style is built as a LAMMPS plugin, as shown on
[Use a trained model](../examples/trained_model.md). The other way is
`interfaces/lammps/patch_lammps.sh <path/to/lammps>`, which copies the sources into
LAMMPS itself, e.g. for static builds; configure LAMMPS with `-D CMAKE_CXX_STANDARD=20`
and the `CMAKE_PREFIX_PATH` of torch. After an update of torch, build the pair style
and deploy the models again.
