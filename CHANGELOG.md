# Changelog

All notable changes to SchNetPack are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [3.0.0] - Unreleased

3.0 reorganizes the package, so code, configs and saved run directories written
for 2.x need updating. The steps are listed under
[Migrating from 2.x](#migrating-from-2x) below.

### Highlights

- **One model package.** `schnetpack.atomistic` and `schnetpack.representation`
  are merged into `schnetpack.model`.
- **Training without Lightning.** Loss assembly is in `schnetpack.objectives`
  and depends only on PyTorch, so a model can be trained in a plain PyTorch loop.
  Everything that uses PyTorch Lightning is in `schnetpack.lightning`, and
  `import schnetpack` no longer imports Lightning.
- **New data API.** Datasets such as `QM9` are now datasets
  (`ASEAtomsData` subclasses) and no longer data modules. They are passed to
  `schnetpack.lightning.AtomsDataModule`, which owns splitting, statistics and
  loaders.
- **`schnetpack.dynamics`** (new): batched optimizers, samplers, calculators,
  hooks and guidance. These loops move many structures with one model at once.
- **Molecular dynamics in `schnetpack.dynamics`.** `schnetpack.md` is merged
  into it: one `MolecularDynamics` runs classical, ring-polymer and
  constant-pressure MD on the batch, calculators and hooks that relaxation and
  sampling use, in Å, eV and fs. `spk md` replaces `spkmd`.
- **`schnetpack.generative`** (new): building blocks for diffusion and flow
  matching on atomistic systems, in pure PyTorch.
- **Distillation and MACE.** A model can be trained from a frozen teacher, and
  MACE models can be used as the teacher or fine-tuned directly.

### Migrating from 2.x

**Imports.** Every class from `schnetpack.atomistic` and
`schnetpack.representation` is now available from `schnetpack.model`:

| 2.x                                          | 3.0                                       |
| -------------------------------------------- | ----------------------------------------- |
| `schnetpack.representation.PaiNN` (and `SchNet`, `SO3net`, `FieldSchNet`, …) | `schnetpack.model.PaiNN`, … |
| `schnetpack.atomistic.Atomwise` (and `Forces`, `PairwiseDistances`, `DipoleMoment`, …) | `schnetpack.model.Atomwise`, … |
| `schnetpack.task.ModelOutput`                | `schnetpack.ModelOutput`                  |
| `schnetpack.task.ConsiderOnlySelectedAtoms(selection_name)` | `schnetpack.AtomMask(key)`  |
| `ModelOutput(..., constraints=[...])`        | `ModelOutput(..., masks=[...])`           |
| `schnetpack.AtomisticTask`                   | `schnetpack.lightning.AtomisticTask`      |
| `schnetpack.data.AtomsDataModule`            | `schnetpack.lightning.AtomsDataModule`    |
| `schnetpack.train.ModelCheckpoint`, `ExponentialMovingAverage`, `PredictionWriter` | `schnetpack.lightning.…` |
| `schnetpack.datasets.GDMLDataModule`         | `schnetpack.datasets.md17.GDMLDataset`    |
| `schnetpack.data.create_dataset(...)`        | `schnetpack.data.ASEAtomsData.create(...)` |
| `schnetpack.data.load_dataset(...)`          | `schnetpack.data.ASEAtomsData(...)`       |

The old import paths of `AtomisticTask`, `AtomsDataModule` and the callbacks
still work but emit a `DeprecationWarning`. `schnetpack.task.ModelOutput` and
`UnsupervisedModelOutput` still import, without a warning;
`schnetpack.task.ConsiderOnlySelectedAtoms` is removed. The old `atomistic` and
`representation` paths raise an `ImportError`.

**Datasets and the data module.** Settings for splitting and loading move from
the dataset to the data module:

```python
# 2.x
qm9 = QM9("qm9.db", batch_size=100, num_train=110000, num_val=10000,
          transforms=[...])

# 3.0
from schnetpack.lightning import AtomsDataModule

qm9 = AtomsDataModule(
    dataset=QM9("qm9.db", transforms=[...]),
    batch_size=100, num_train=110000, num_val=10000,
)
```

The dataset classes `QM9`, `MD17`, `MD22`, `rMD17`, `QM7X`, `ANI1`, `ISO17`,
`MaterialsProject` and `OrganicMaterialsDatabase` therefore no longer accept
`batch_size`, `num_train`, `num_val`, `num_test`, `split_file`, the
`*_batch_size` and `*_workers` arguments, or `format`. `data_workdir` is removed.
`AtomsDataModule(num_workers=...)` now defaults to `0` (it was `8`).
`calculate_stats` and `estimate_atomrefs` take a dataset instead of a
dataloader.

**Hydra configs.** The data config now nests the dataset under `data.dataset`.
This changes command-line overrides:

```bash
# 2.x
spktrain experiment=qm9_atomwise data.datapath=/data/qm9.db
# 3.0
spk train experiment=qm9_atomwise data.dataset.datapath=/data/qm9.db
```

**Commands.** One `spk` command replaces the console scripts: `spktrain` →
`spk train`, `spkpredict` → `spk predict`, `spkdeploy` → `spk deploy`,
`spkconvert` → `spk convert`, `spkmd` → `spk md`. Arguments are `key=value`, paths
too: `spk deploy model_dir=best_model out=model.pt2`,
`spk convert db=data.db distunit=Ang`, `spk predict model_dir=<run> db=<db> out=<folder>`
(`modeldir=` and `cutoff=` are gone; the cutoff comes from the model).

Custom configs and the `config.yaml` saved in existing run directories still
refer to the old `_target_` paths. Update them using the table above,
e.g. `schnetpack.representation.PaiNN` → `schnetpack.model.PaiNN`, and
`schnetpack.data.AtomsDataModule` → `schnetpack.lightning.AtomsDataModule`.

<!-- docs: the page Coming from 2.x includes the text above; marker from-2x-end -->

**Saved models.** A model pickled by 2.x loads with `schnetpack.load_model(path)`,
which maps the old module paths onto the new ones; a plain `torch.load` fails
with `ModuleNotFoundError`. To save it as a model folder (see Added), build the
same model in Python and load its `state_dict`. A model deployed for LAMMPS with
`spkdeploy` has to be deployed again with `spk deploy`: the pair style of 3.0
loads only the AOTInductor packages that `spk deploy` writes.

**Molecular dynamics.** `schnetpack.md` is gone; its parts are in
`schnetpack.dynamics`. The [molecular dynamics migration
page](https://schnetpack.readthedocs.io/en/latest/migrating/md.html) shows each 2.x
run next to its 3.0 form, in Python and on the command line.

<!-- docs: the page Porting MD from 2.x includes the text below; marker md-port-start -->

| 2.x (`schnetpack.md`)                         | 3.0 (`schnetpack.dynamics`)                    |
| --------------------------------------------- | ---------------------------------------------- |
| `System`, `Simulator`, `VelocityVerlet`, `RingPolymer`, `NPTVelocityVerlet`, `NPTRingPolymer` | `MolecularDynamics(calculator, time_step, thermostat=, barostat=, n_beads=)` on a batch |
| `System.load_molecules(atoms, n_replicas)`    | `atoms_to_batch(atoms)`, `ring_polymer(batch, n_beads)` |
| `UniformInit`, `MaxwellBoltzmannInit`         | `maxwell_boltzmann(batch, T, exact=True / False)` |
| `PILELocalThermostat`, `PILEGlobalThermostat`, `TRPMDThermostat` | `LangevinThermostat(centroid="local" / "global" / None)` with `n_beads` > 1 |
| `NHCRingPolymerThermostat(local=True / False)` | `NHCThermostat(centroid="local" / "global")` |
| `RPMDGLEThermostat`, `PIGLETThermostat`       | `GLEThermostat` (one matrix set, or one per normal mode) |
| `BerendsenThermostat`, `LangevinThermostat`, `NHCThermostat`, `GLEThermostat`, `NHCBarostatIsotropic`, `NHCBarostatAnisotropic`, `PILEBarostat`, `RemoveCOMMotion`, `WrapPositions`, `TensorBoardLogger` | the same names |
| `SchNetPackCalculator`, `SchNetPackEnsembleCalculator` | `ForceCalculator`, `EnsembleCalculator` |
| `LJCalculator`, `OrcaCalculator`              | `ForceCalculator(LJModel(...))`, `ForceCalculator(AseModel(ase.calculators.orca.ORCA(...)), enable_grad=False)` |
| `NeighborListMD(cutoff, cutoff_shell, base_nbl)` | `BatchNeighborList(transform(cutoff=...), cutoff_skin=)` |
| `FileLogger` with `MoleculeStream`, `PropertyStream` | `TrajectoryWriter(path, properties=, velocities=)` |
| `Checkpoint(checkpoint_file)`, `Simulator.restart_simulation` | `Checkpoint(path)`, `load_checkpoint(path)` and `run` again |
| `schnetpack.md.data.HDF5Loader`, `PowerSpectrum`, `IRSpectrum`, `RamanSpectrum` | `schnetpack.dynamics.…` |
| `schnetpack.md.parsers.OrcaParser` (and the other parsers) | `schnetpack.interfaces.orca.…` |
| `schnetpack.units.kB`, `unit2internal`, `setup_md_units` | `ase.units`; `schnetpack.units.convert_units` stays |
| `schnetpack.interfaces.AseInterface`          | `SpkCalculator` with ASE's optimizers, `Vibrations` and MD |

What else changes for an MD run:

- Units: the state is in Å, eV and amu; time steps and time constants are in
  fs, temperatures in K, pressures in bar. 2.x worked in nm, kJ/mol and ps.
- Energies keep the model's postprocessing, so they include the
  `AddOffsets` mean and match `spk predict` and ASE. 2.x switched it off, so
  its energies were shifted by a constant. Forces are unchanged.
- Starting momenta: `maxwell_boltzmann` removes the centre-of-mass motion
  weighted by mass, and `exact=True` (the `spk md` default) starts every
  structure at the target temperature. 2.x subtracted the same momentum
  from every atom and started above the target. Positions are no longer
  moved to the centre of mass.
- Trajectory files record their units. `HDF5Loader` returns Å, eV and fs and
  reads 2.x files too (`property_units=` for the properties a 2.x file stored
  in the model's unit). Classical copies (`n_replicas` > 1 without ring
  polymers) are written as separate molecules.
- On a ring polymer (`n_beads` > 1), `LangevinThermostat`, `NHCThermostat`
  and `GLEThermostat` act on the normal modes: they are PILE-L, the local
  ring-polymer NHC and PI-GLE. In 2.x these classes acted on each bead alone.
- An ensemble reports one `Uncertainty` value per structure; the
  per-component `<property>_var` keys are gone.
- 2.x checkpoints cannot be read. A 3.0 checkpoint is a batch: it loads with
  `weights_only=True` and carries the random generator, so a restarted run
  continues as one long run would.
- `spk md` keeps `spkmd`'s config groups and override syntax. Renamed keys:
  `simulation_dir` → `out`; `calculator.model_file` → `model_dir` (a model
  file, model folder or run folder; for `calculator=spk_ensemble` a folder of
  runs); the neighbor list's `cutoff_shell` → `cutoff_skin` and `base_nbl` →
  `transform`, its cutoff now from the model by default; the rpmd
  integrator's `temperature` → `bead_temperature`; `callbacks.checkpoint.checkpoint_file`
  → `path`; `callbacks.hdf5.filename` → `path`, `data_streams` →
  `properties` and `velocities`; `callbacks.tensorboard.log_file` →
  `log_dir`, `properties` → `quantities`. Removed: `overwrite`,
  `system.position_unit_input`, `system.mass_unit_input`, the initializer's
  `remove_center_of_mass` and `wrap_positions`, and the ORCA calculator's
  `qm_executable`, `orca_template`, `compdir` and `adaptive` (ASE's ORCA
  calculator takes its own keys under `calculator.model.calculator`).
  `device` defaults to CUDA only when it is available, and the model is
  compiled by default (`calculator.compile=false` before torch 2.14).

### Added

- `schnetpack.objectives`: `ModelOutput`, `UnsupervisedModelOutput`, the loss
  masks `LossMask` and `AtomMask`, and the functions `extract_targets` and
  `calculate_loss`. `predict_without_postprocessing` runs a model with its
  postprocessing switched off.
- `schnetpack.lightning`: `AtomisticTask`, `AtomsDataModule` and the callbacks.
- A model format without pickle. `schnetpack.save_model(model, path)` writes a
  folder with `hyperparameters.json` (the classes and constructor arguments of
  the model, plain JSON) and `model.safetensors` (the weights);
  `schnetpack.load_model(path)` builds the model from it with its own table of
  classes, runs no code from the files and needs no Hydra;
  `schnetpack.load_hyperparameters(path)` reads the JSON. `@schnetpack.register`
  makes a class of one's own savable. `spk train` stores `best_model/` this way,
  with a generative model's `generative:` and `sample:` settings. See the docs page
  "Data, models and training".
- `schnetpack.dynamics`:
  - Optimizers: `LBFGS` (one inverse-Hessian approximation per structure, so
    structures of different size relax in one batch), `GradientDescent` and
    GPFF's `DirectDenoising`. With `relax_cell=True`, `LBFGS` and
    `GradientDescent` relax the cell together with the positions, from the
    stress of a `ForceCalculator(stress_key=...)`, as ASE's
    `FrechetCellFilter` does for one structure.
  - `Sampler`, with SDE, ODE and ancestral updates on a time grid.
  - Force, score, velocity, noise and x0 calculators.
  - Hooks such as `FreezeScaffold`, and guidance terms such as
    `HarmonicRestraint` and `ClassifierGuidance` (the gradient of a property
    model trained on noised structures), added by a `ForceCalculator` to its
    forces and by a sampler's update to its field.
  - Classifier-free guidance: `FieldCalculator(cfg_scale=, condition_keys=)`
    mixes the conditional and the unconditional head of a model trained with
    `schnetpack.nn.ConditionEmbedding` and `schnetpack.generative.DropCondition`.
    `spk sample` takes `sample.condition`, `sample.cfg_scale` and the guidance
    terms of an update. See the docs page "Conditional generation, atom types
    and crystals".
  - Structure providers, and `BatchNeighborList`.
- `schnetpack.generative`:
  - Noise schedules (VE, VP, flow matching).
  - Forward noising, including a periodic interpolant for positions in a cell.
  - Couplings (permutation, PC-variance, and equivariant OT: `OTCoupling` and
    `BatchOTCoupling` rotate the prior draw onto the data with
    `schnetpack.utils.alignment.kabsch_align` and reassign its atoms, with
    optional minibatch OT across molecules of equal size).
  - Parametrizations (eps, x0, score, velocity, pseudo-force) and `MatchingLoss`.
  - Priors, and the `Diffuse` transform, which noises inside the dataloader.
  - Metrics of generated structures (`schnetpack.generative.validation`).
    Molecules: validity, uniqueness, novelty and similarity from RDKit SMILES,
    and the PoseBusters checks. Crystals, after MatterGen: structural and
    compositional validity, uniqueness, novelty, the energy above the convex
    hull and the RMSD of a relaxation; and the match of a predicted crystal
    with its true one (`match_rms`, crystal structure prediction after DiffCSP).
  - `spk evaluate dbs=<db>` scores a db of samples with them: validity and
    uniqueness of molecules; validity, uniqueness and novelty (`known=`) of
    crystals. With `calculator=` the crystals are relaxed first, cell and
    positions, with the batched `LBFGS`, which adds the energy gap, the mean
    force before the relaxation and the share near a minimum; `hull=` adds
    their stability, and `truth=` the match rate and RMSE of crystal structure
    prediction.
- `schnetpack.uncertainty`: ensemble disagreement per structure
  (`AbsoluteUncertainty`, `RelativeUncertainty`), shared by the ASE and dynamics
  ensembles. `schnetpack.model.NNEnsemble` evaluates several models together.
- Knowledge distillation:
  - `AtomisticTask(teacher=...)` and `schnetpack.train.Distillation`.
  - The teachers `SchNetPackTeacher` and `MaceTeacher`.
  - `DistillationNeighborList`.
  - The experiment config `experiment=distillation`.
- MACE:
  - `schnetpack.model.MaceModel`, which runs MACE on SchNetPack batches.
  - `load_mace`, and `ExportedMace` for models compiled with `torch.export`.
  - `MaceModel(stress_key=...)` also returns the stress, so MACE can relax the
    cell of a crystal, e.g. through `SpkCalculator(stress_key=...)`.
  - `export_mace`, `export_mace_off` and `export_mace_mp` in
    `schnetpack.interfaces.mace_interface` compile a MACE model; the latter two
    download MACE-OFF23 and MACE-MP first and cache the compiled model.
  - Fine-tuning via `experiment=mace_finetune`.
  - Compiling MACE models needs the new `mace` extra
    (`pip install schnetpack[mace]`). Loading a compiled model does not.
- Model and transforms:
  - `AtomwiseVector` (per-atom vector outputs).
  - `TimeConditioning`.
  - `PaiNN(norm_epsilon=...)`.
  - The transforms `AllToAllNeighborList` and `NiggliReduce`.
- Data:
  - `ChunkedRandomSampler`, which splits a pass over a large dataset into
    shorter epochs.
  - `StatsAtomrefProvider`, which caches training-set statistics and atom
    references next to the split file.
  - `prune_neighbors` and `DownloadableASEAtomsData`.
  - The `GEOMDrugs` dataset (GEOM-Drugs): the CREST conformers of 304,466
    drug-like molecules with their GFN2-xTB energies, optionally only the
    `num_conformers` lowest of each molecule, and the data config
    `data=geom_drugs`, which keeps 30 and splits by molecule. Building it needs
    `msgpack`.
  - The `MPTraj` dataset (MPtrj): 1.58 M DFT relaxation frames of bulk crystals
    with energies, forces, stresses and magnetic moments, and the data config
    `data=mptraj`, which splits by material.
  - The `MP20` dataset (MP-20 of CDVAE and DiffCSP): 45,229 crystals with at
    most 20 atoms per cell, with the published split, and the data config
    `data=mp20`.
- Configs: a progress bar callback, and a wandb logger setup (#787).
- `experiment=forcefield`: energies and forces on a database of one's own
  (`data=custom`).
- `experiment=forcefield_stress`: the same with the stress of periodic structures
  as a third target.
- `py.typed`. SchNetPack now ships its type annotations.
- Molecular dynamics in `schnetpack.dynamics`: `MolecularDynamics`
  (classical, ring-polymer and constant-pressure), the Berendsen, Langevin,
  Nosé–Hoover chain and GLE thermostats, the NHC and PILE barostats,
  `maxwell_boltzmann`, `ring_polymer`, `TrajectoryWriter`, `HDF5Loader`,
  `Checkpoint`, `TensorBoardLogger` and the vibrational spectra. A run is
  `md.run(batch, n_steps)` and continues where the batch left off.
- `spk md`: molecular dynamics from the command line, with `spkmd`'s config
  groups. It writes the config it ran with, its seed included, to
  `out/.hydra/config.yaml`.
- `AseModel`: any ASE calculator as a model on SchNetPack batches, e.g. ORCA
  for on-the-fly MD.
- `Transform.random`, a class flag for transforms that draw random numbers (`Diffuse`,
  `DropCondition`). `AtomsCache.from_dataset` refuses such a transform among the dataset
  transforms, where its draw would be made once and frozen for every epoch; it goes into
  the loader's `batch_transforms`.

### Changed

- One `spk` command with subcommands replaces the `spk*` console scripts:
  `spk train`, `spk test`, `spk predict`, `spk sample`, `spk evaluate`,
  `spk convert`, `spk deploy` and `spk md`. Every subcommand is a
  Hydra app with `key=value` arguments; all but `spk train` write no Hydra
  output folder. `model_dir=` takes a model folder or the run folder `spk train`
  wrote. `spk test`, `spk sample` and `spk evaluate` are new.
- `spk deploy model_dir=<model> out=package.pt2 [device=cuda] [dtype=float64]` compiles a
  potential with AOTInductor (`schnetpack.interfaces.lammps_interface`) instead
  of writing TorchScript. The package holds energy, per-atom energies, forces
  and the virial, and runs only with the torch version and on the device it was
  built for, so it is built on the machine LAMMPS runs on. The LAMMPS pair
  style in `interfaces/lammps` loads it.
- `spk train` writes the best model as the folder `best_model/`, no longer as
  the pickled files `best_model` and `best_model.task`. Lightning checkpoints
  hold the weights and the training state, no pickled model, outputs or
  optimizer class, and load with `weights_only=True`; runs written before
  cannot be resumed or tested.
- `spk train` resolves a relative `data.dataset.datapath` against the folder it
  was started in.
- `AddOffsets` and `RemoveOffsets` keep the size of the atom reference table
  they were built with (`zmax`, 100 by default): atom references from the data
  are padded with zeros, and non-zero entries beyond it raise an error.
- New dependency: `safetensors`.
- Optional dependency extras: `test`, `dev`, `doc`, `mace`, `compile`, `rdkit`
  (metrics of generated molecules), `crystals` (metrics of generated crystals:
  pymatgen and smact 4) and `all`. `black`,
  `pytest`, `pre-commit`, `protobuf` and `progressbar` are no longer installed
  as runtime dependencies.
- Raised minimum versions: `ase>=3.23`, `hydra-core>=1.3,<2`,
  `pytorch_lightning>=2.6.1,<3` and, in the `test` extra,
  `pytest-benchmark>=5.3.1`. Before Lightning 2.6.1, random transforms in
  DataLoader workers replayed the same random stream every epoch under
  `seed_everything(workers=True)`, as `spk train` uses it.
- The TensorBoard logger config writes to a fixed `version: 0`, so a resumed run
  stays one TensorBoard run.
- `schnetpack.datasets` passes on the data API again (e.g.
  `schnetpack.datasets.ASEAtomsData`), as in 2.x.
- New documentation: a Markdown (MyST) site in the look of the Flax and JAX docs
  (`sphinx_book_theme`, light and dark mode), in five parts. The two example
  parts, "Examples: the basic path" (from installation to a trained model, MD and
  generated molecules) and "More examples", show one job per page with what ships,
  the `spk` command first and then the same objects in Python. Design and theory explains how data, models, training,
  dynamics and generative models are built and how to replace a class, next to the
  theory of generative models. Reference holds the settings and command keys of
  training, dynamics and generation, the benchmark datasets, the batch keys, a
  glossary and the API. From 2.x and project holds the migration pages, this
  changelog, citing and contributing. The tutorials moved from `examples/` into
  `docs/` as jupytext `.py` notebooks; Read the Docs executes them on every build,
  so the pages show their outputs. No `.ipynb` is committed.
- Ensemble uncertainty calculations for ASE and dynamics are refactored onto
  `schnetpack.uncertainty`.
- `ASEAtomsData.add_systems` writes all systems over one database connection
  instead of one per system, 20x faster (2.6 to 0.13 ms per periodic system).
- `VPCosine` and `VPFlowMatching` default to `t_max = 1 - 1e-3`, as `FlowMatching` does.
  At `t = 1` the signal coefficient `a` is 0, and an SDE step there gave NaN
  (`VPFlowMatching`) or noise of std about 4e9 (`VPCosine`). Pass `t_max=1.0` for the
  old range.
- `spk train` writes `config.yaml` on every start: after a continuation it holds the
  config that ran last (a new seed or `trainer.max_epochs` included), and
  `config.old.<n>.yaml` keeps the earlier one. Before, `config.yaml` kept the first
  start and its copy was identical.
- `export_mace_off` and `export_mace_mp` write to `$XDG_CACHE_HOME/schnetpack` (usually
  `~/.cache/schnetpack`) by default instead of a folder inside the installed package,
  which failed on read-only installs such as containers. Archives exported before stay
  in `schnetpack/interfaces/cache/` until moved.
- `Diffuse(context_key=...)` draws and pairs only the generated atoms and, with a
  centered prior, shifts the structure so that their clean centre is the origin. Before,
  every atom got a prior draw, a re-pairing coupling also paired against the context
  rows (an `OTCoupling` pulled the ligand's x1 0.65 Å towards it in a probe), and on VP
  and flow-matching paths the generated atoms drifted to the centre of the whole
  complex. `GaussianPrior(fixed_key=...)` gives the sampler the same restriction
  together with `FreezeScaffold`. Models trained with a context mask before need
  retraining.

### Fixed

- `SO3net` and `PaiNN` in float64 created some tensors in float32, so
  `SO3net` used `sqrt(0.5)` rounded to float32 (a relative error of about 2e-8).
- `spk train` raises an error if the early-stopping metric becomes NaN or
  infinite. Before, it reported the run as finished (#802).
- `Atomwise` with `aggregation_mode="avg"` failed for multiple outputs (#801).
- Resumed training restores the callback and training state (#788).
- Hydra config search paths no longer depend on `${oc.env:PWD}` (#794).
- Neighbor-list cache errors are logged instead of being swallowed, and
  unreadable cache files are rebuilt. All neighbor lists convert torch inputs
  to numpy the same way.
- Molecular dynamics, compared with 2.x's `schnetpack.md`: the Berendsen
  thermostat relaxes with the time constant it is given (2.x applied the full
  time step in each half step, so it relaxed twice as fast); the GLE thermostat
  draws the right noise for drift matrices that are not normal, and starts its
  auxiliary momenta from their stationary distribution; the PILE barostat
  drifts the centroid by the exact flow; the barostats' sinh(x)/x is right for
  negative x; PILE-G rescales every structure with its own noise; the Raman
  spectrum's Boltzmann factor uses the right constant; an NHC barostat next to a
  thermostat raises an error instead of dropping the thermostat; a misspelt
  config group such as `+dynamic/thermostat=langevin` is refused instead of
  ignored.
- Vibrational spectra no longer scale every component's autocorrelation to unit
  variance; one normalization is applied after the components are combined. A
  fixed atom no longer turns the power spectrum into NaN, and IR and Raman peaks
  keep the relative strengths of the dipole and polarizability components.
  Spectra therefore differ from SchNetPack 2's.
- The MD neighbor list runs on `BatchNeighborList`, which it shares with
  batch-wise relaxation. This fixes its skin handling and the collection of
  atom triples.
- Invalid escape sequences in the source, a future `SyntaxError`.
- Mutable default arguments (`[]`, `{}`) in `StaticExternalFields` are
  replaced by `None`.
- `schnetpack.utils.load_model(path, weights_only=...)` raised a `TypeError`.
  `weights_only` still defaults to `False`.
- `Forces` and `Response` divided the stress by the signed cell volume, which
  flipped its sign for left-handed cells.
- `Response(map_properties=...)` listed the original names as model outputs,
  while the results are stored under the mapped names, and changed the
  caller's dict.
- `MatScipyNeighborList` gave atoms outside the cell offsets along non-periodic
  directions, to images that do not exist. A periodic system whose cell has no
  volume now raises an error instead of losing its lattice vectors.
- `QM7X.FPBE0` had the name of `FMBD`, so the PBE0 forces were never stored and
  loading `FPBE0` returned the MBD forces. Databases built before hold no PBE0
  forces and have to be rebuilt. An interrupted extraction no longer leaves a
  partial file that later runs reuse.
- With Lightning >= 2.6, `last.ckpt` stayed at the best epoch once the
  monitored metric stopped improving, so a resumed run repeated the epochs since
  then.
- A resumed run trains like an uninterrupted one: checkpoints hold the RNG
  states and, with `cache=True`, the state of the training order.
- `ExponentialMovingAverage` continued training from the weights of the last
  validation when validation ran less than once per epoch, and from the EMA
  average when it ran within an epoch.
- `PredictionWriter` with `write_interval="epoch"`, the default of
  `spk predict`, failed.
- `spk train` crashed with two loggers; the config is now logged to every
  logger. A resumed run keeps its seed unless a new one is given.
  `trainer=debug_trainer` no longer passes the removed `gpus` argument, and the
  `aim` logger config no longer doubles its repo path.
- Atom references of an intensive property (`is_extensive=False`, e.g. an energy per
  atom): `estimate_atomrefs` fitted them on the atom-type counts and the statistics
  subtracted the summed reference, while `RemoveOffsets` subtracts the mean reference
  `sum ref / n`. With given references and `remove_mean`, the model's target was off
  by the whole energy per atom (mean -1788 eV instead of 0, eight small molecules).
  The fit now uses the type fractions and the statistics subtract the mean
  reference. Statistics that a run folder stored before keep their old values.

### Removed

- `schnetpack.atomistic` and `schnetpack.representation`, merged into
  `schnetpack.model`.
- `lightning.utils.load_task_from_checkpoint` and
  `trainer_fit_kwargs_for_checkpoint`: a checkpoint no longer holds the model.
  Build the task from the run's config and load the checkpoint's `state_dict`,
  as `spk test` does.
- `BaseAtomsData`, `AtomsDataFormat`, `resolve_format`, `create_dataset`,
  `load_dataset` and `AtomsDataModuleError`. `ASEAtomsData` is the only
  dataset backend.
- The `TMQM` dataset.
- `schnetpack.md` and `spkmd`, replaced by molecular dynamics in
  `schnetpack.dynamics` and `spk md` (see Migrating from 2.x). The ORCA output
  parsers moved to `schnetpack.interfaces.orca`.
- `schnetpack.interfaces.AseInterface`. Attach `SpkCalculator` to the atoms
  and use ASE's optimizers, `Vibrations` and MD directly.
- The MD unit system of `schnetpack.units` (`setup_md_units`,
  `unit2internal` and constants such as `kB` and `hbar` in nm, kJ/mol and
  ps). `convert_units` stays; constants are in `ase.units`.
- TorchScript support: models are no longer tested or kept scriptable with
  `torch.jit.script`, which torch 2.14 deprecates. Use `torch.compile` for
  speed, and `torch.export` / AOTInductor (`spk deploy`) for deployment.
- `tox.ini` and the `black` workflow. Linting and formatting use `ruff` via
  pre-commit, and CI runs in a single `ci.yml`.
- `Variable.loss` and `weighted_squared_error`: they summed over the components of a row
  and averaged over padding rows too, so they disagreed with the loss training uses. Use
  `VariableOutput(variable).calculate_loss(pred, batch)`.

## [2.2.0] - 2025-12-19

See the [GitHub release](https://github.com/atomistic-machine-learning/schnetpack/releases/tag/v2.2.0).
