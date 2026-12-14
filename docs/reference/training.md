# Training reference: settings and the keys of spk train, spk test, spk predict and spk convert

This page lists the settings of a training run and the keys of four commands:
`spk train`, `spk test`, `spk predict` and `spk convert`. The keys and defaults are
those of the config files in `schnetpack/configs`; `???` marks a key without a
default, which an experiment or the command line has to set. How arguments are
written (`key=value`, `group=option`, `+`, `~`) is on
[The spk command](../examples/spk_command.md); how config files are combined and
where your own go is on [Your own configs](../examples/own_configs.md). Each command
section starts with its synopsis, its config file and the example page that teaches
it.

## spk train

```bash
spk train experiment=<name> key=value ...
```

Config file: `train.yaml` with the config groups listed below. Example:
[Train a model on your data](../examples/train.py).

`spk train` builds the data module, the model and the task from the config and
trains. Then it loads the best checkpoint into a task built again from the config,
tests it on the test split and saves it as the model folder `best_model`. When the
metric that early stopping monitors is not finite at the end of training, the
command stops with an error and skips the test. What a run writes is listed under
[Files of a run folder and of a model folder](#files-of-a-run-folder-and-of-a-model-folder).

### Settings that are often changed

| Setting | Key |
|---|---|
| Learning rate, cutoff | `globals.lr`, `globals.cutoff` |
| Target property of `qm9_atomwise` | `globals.property`, e.g. `globals.property=enthalpy_H` |
| Batch size, split sizes | `data.batch_size`, `data.num_train`, `data.num_val`, `data.num_test` |
| Representation and its size | `model/representation=schnet` (or `painn`, `so3net`), `model.representation.n_atom_basis`, `model.representation.n_interactions` |
| Radial basis | `model/representation/radial_basis=bessel` (or `gaussian`) |
| Optimizer | `task/optimizer=sgd` (or `adam`, `adabelief`), `task.optimizer_args.weight_decay` |
| Learning rate schedule | `task.scheduler_args.patience`, `task.scheduler_args.factor`, `task.warmup_steps` |
| Loss weights | `task.outputs.<n>.loss_weight`, with the loss terms numbered from 0 |
| Length of training | `trainer.max_epochs`, `callbacks.early_stopping.patience` |
| Devices | `trainer.accelerator=cpu`, `trainer=ddp_trainer`, `trainer=debug_trainer` |
| Run folder | `run.id`, `run.path` |
| Speed | `data.cache`, `task.compile`, `task.cuda_graph`, `task.optimizer_args.fused`, see [Speed](#speed) |

`spk train experiment=<name> --cfg job` prints the complete config and stops.

### Seed and resuming

- **Seed.** `seed=<n>` seeds torch, numpy and Python's `random`. Without it a seed is
  drawn and saved in `config.yaml`.
- **Several processes.** All processes of one multi-process launch use the same
  `run.id` and seed: those not given derive from torchrun's run id (`--rdzv-id`, which
  torchrun draws itself on a single node) or from the SLURM job and step id of an
  `srun` with more than one task; the ranks Lightning starts itself take rank 0's. Only rank 0 decides
  whether the run continues and writes `config.yaml`; the other ranks read it.
- **Resuming.** A run continues when its run folder already holds a `config.yaml`,
  that is when `spk train` is started again with the same `run.id` and `run.path`.
  It continues from `run.ckpt_path` if that is set, otherwise from
  `checkpoints/last.ckpt`, with the seed of the first start unless `seed=` is given.
- **Config of a continued run.** The keys of the new command apply to the continued
  run. `config.yaml` holds the config of the latest start; each continuation first
  moves the previous one to `config.old.<n>.yaml`.
- **Random numbers.** A checkpoint holds the state of the random number generators
  of torch, numpy and Python, and with a cache the order of the training batches, so
  a continued run draws the same batches as one that was not interrupted.
  {class}`~schnetpack.data.ChunkedRandomSampler` is the exception: it starts a new
  permutation.

### Config groups

A config group is a folder of config files, its options, of which a run uses one
(for `callbacks` and `logger`: a list). `train.yaml` sets the default of each group;
an experiment overrides groups, and the command line overrides the experiment.

<!-- checked by tests/test_docs_reference.py: groups -->

| Group | Default | Shipped options | How to switch |
|---|---|---|---|
| `experiment` | none | `forcefield`, `forcefield_stress`, `qm9_atomwise`, `qm9_dipole`, `md17`, `rmd17`, `response`, `distillation`, `qm9_diffusion` | `experiment=md17` |
| `data` | `custom` | `custom`, and one per benchmark dataset: `qm9`, `md17`, `rmd17`, `md22`, `iso17`, `ani1`, `qm7x`, `geom_drugs`, `materials_project`, `mptraj`, `mp20`, `omdb` | `data=qm9` |
| `data/sampler` | none | `chunked_random`, `stratified_property` | `+data/sampler=chunked_random` |
| `model` | none | `nnp` | `model=nnp` |
| `model/representation` | `painn` | `painn`, `schnet`, `so3net`, `field_schnet` | `model/representation=schnet` |
| `model/representation/radial_basis` | `gaussian` | `gaussian`, `bessel` | `model/representation/radial_basis=bessel` |
| `task` | `default_task` | `default_task` | |
| `task/optimizer` | `adam` | `adam`, `sgd`, `adabelief` | `task/optimizer=sgd` |
| `task/scheduler` | `reduce_on_plateau` | `reduce_on_plateau` | `task.scheduler_cls=null` trains without a schedule |
| `task/teacher` | none | `schnetpack`, `mace` | `task/teacher=mace` with `experiment=distillation`, which selects `schnetpack` |
| `trainer` | `default_trainer` | `default_trainer`, `debug_trainer`, `ddp_trainer`, `ddp_debug` | `trainer=debug_trainer` |
| `callbacks` | `checkpoint`, `earlystopping`, `lrmonitor`, `ema`, `progress_bar` | `checkpoint`, `earlystopping`, `lrmonitor`, `ema`, `progress_bar`, `loss_per_time`, `adapt_times`, `sample_validity` | `+callbacks=loss_per_time` adds one, `~callbacks.early_stopping` removes one |
| `logger` | `tensorboard` | `tensorboard`, `csv`, `wandb`, `aim` | `logger=csv`, or `'logger=[tensorboard,csv]'` for both |
| `run` | `default_run` | `default_run` | |
| `globals` | `default_globals` | `default_globals` | |

`model` has no default and `data=custom` asks for a database, so a run needs an
experiment, or a model and data given on the command line. The groups `data`,
`model`, `task` and `trainer` and every entry of `callbacks` and `logger` describe
one object each: `_target_` names the class, and the other keys are the arguments of
its constructor. The `data` options other than `custom` are described on
[Benchmark datasets](datasets.md).

### Shipped experiments

An experiment is a config file that sets the groups and keys of the whole config for
one kind of training. The experiments below use `model=nnp`.

<!-- checked by tests/test_docs_reference.py: experiments -->

| Option | Trains | Data | Required keys |
|---|---|---|---|
| `forcefield` | PaiNN on energies and forces (loss weights 0.01 and 0.99), in the units of the database | a database of your own with the properties `energy` and `forces` | `data.dataset.datapath`, `data.num_train`, `data.num_val` |
| `forcefield_stress` | `forcefield` with the stress as a third loss term (weight 100, meant for eV/Å³): {class}`~schnetpack.model.Strain` is the first input module and `Forces` has `calc_stress: True` | a database of periodic structures of your own with `energy`, `forces` and `stress` | `data.dataset.datapath`, `data.num_train`, `data.num_val` |
| `qm9_atomwise` | PaiNN on one property as a sum of atom contributions: `globals.property` (default `energy_U0`), with `globals.aggregation` (default `sum`) | QM9, downloaded | |
| `qm9_dipole` | PaiNN on the magnitude of the dipole moment, with a {class}`~schnetpack.model.DipoleMoment` head | QM9, downloaded | |
| `md17` | PaiNN on the energies and forces of one molecule (`data.molecule`, default `aspirin`), in kcal/mol and kcal/mol/Å | MD17, downloaded | |
| `rmd17` | the same on revised MD17; `data.splitting.split_id` (0 to 4) picks a published split | rMD17, downloaded | |
| `response` | FieldSchNet on energy, forces, dipole moment, polarizability and nuclear shielding, all as derivatives of the energy | a database of your own in atomic units | `data.dataset.datapath`, `data.num_train`, `data.num_val` |
| `distillation` | a PaiNN student on the energy, the forces and the curvature of a frozen teacher model | a database of your own; only its structures are read | `data.dataset.datapath`, `data.num_train`, `data.num_val`, `task.teacher.model_path` |
| `qm9_diffusion` | a diffusion model of the atom positions of QM9 molecules; its settings are on [Generation](generation.md) | QM9, downloaded | |

**One property on a database of your own.** `qm9_atomwise` also trains on other data:
`spk train experiment=qm9_atomwise data=custom globals.property=<key>` with the three
keys that `forcefield` requires. The experiment subtracts atom references (see
[Statistics and atom references](#statistics-and-atom-references)). For a database
that stores none, add `data.batch_transforms.0.remove_atomrefs=false` and
`model.postprocessors.1.add_atomrefs=false`; without them the run stops with
`The dataset provides no atomrefs for property '<key>'`.

`response` and `distillation` set further keys that their groups share:

| Experiment | Key | Value | Meaning |
|---|---|---|---|
| `response` | `globals.response_properties` | `[forces, dipole_moment, polarizability, shielding]` | The properties that `FieldSchNet`, `StaticExternalFields` and `Response` share |
| `response` | `globals.cutoff` | `9.448` | 5 Å in Bohr: the positions are used as stored (`data.dataset.distance_unit: 1.0`), and the experiment expects them in Bohr |
| `response` | `globals.shielding_elements` | `[1, 6, 8]` | The elements whose shieldings get a loss term each (`shielding_1`, `shielding_6`, `shielding_8`) |
| `response` | `globals.lr`, `data.batch_size` | `1e-4`, `10` | |
| `distillation` | `globals.cutoff` | `5.` | The student's cutoff, in `globals.distance_unit` |
| `distillation` | `globals.distance_unit`, `globals.energy_unit` | `Ang`, `eV` | The student's units: those of the data and of the logged metrics |
| `distillation` | `globals.teacher_cutoff`, `globals.teacher_distance_unit` | `5.`, `Ang` | The teacher's cutoff and its length unit; set by the `task/teacher` option |
| `distillation` | `globals.lr` | `5e-4` | |
| `distillation` | `data.dataset.load_properties` | `[]` | No labels are read: every target comes from the teacher |

### Published recipes

The source repository holds training configs with fixed settings for benchmark
runs in `benchmarks/configs/experiment/`. They are not installed with the package;
run one from a clone of the repository with
`spk train --config-dir=benchmarks/configs experiment=<recipe> run.data_dir=<data folder>`.

| Recipe | Trains |
|---|---|
| `painn_qm9_U0` | PaiNN on QM9 `energy_U0`, the run of the SchNetPack 2.0 paper |
| `painn_rmd17_aspirin`, `painn_rmd17_paracetamol` | PaiNN on rMD17 energies and forces, split 0, the runs of the SchNetPack 2.0 paper |
| `painn_mp_formation_energy` | PaiNN on the formation energy per atom of the Materials Project |
| `dm_qm9` | A time-aware diffusion model of QM9 positions |
| `gpff_qm9` | A generative pseudo-force field without a time input, on QM9 positions |

The header of each file names the source of its settings, the data it needs and the
command. `dm_qm9` and `gpff_qm9` need a filtered QM9 database and a split file, both
named in their headers. All recipes fix the seed and train with the four switches of
[Speed](#speed).

## Top-level keys, run and globals

<!-- checked by tests/test_docs_reference.py: train model=nnp -->

| Key | Default | Meaning |
|---|---|---|
| `seed` | `null` | Seed of torch, numpy and Python's `random`; `null` draws one |
| `print_config` | `true` | Print the config at the start |
| `project` | `default` | Project name of the `wandb` logger |
| `matmul_precision` | not set | Add `+matmul_precision=high` (or `medium`, `highest`) to call `torch.set_float32_matmul_precision`, see [Speed](#speed) |
| `generative`, `sample` | not set | Set by generative experiments and saved with the model, see [Generation](generation.md) |
| `hydra.run.dir` | `${run.path}/${run.id}` | The run folder; training runs inside it |
| `hydra.searchpath` | `[file://., file://./configs]` | Further config folders, read from the folder `spk train` is started in |
| `run.work_dir` | `${hydra:runtime.cwd}` | The folder `spk train` is started in |
| `run.data_dir` | `${run.work_dir}/data` | Where the benchmark datasets are downloaded to and read from |
| `run.path` | `${run.work_dir}/runs` | The folder that holds the run folders |
| `run.id` | `${uuid:1}` | The name of the run folder; a new unique id by default |
| `run.experiment` | `default` | A name that each experiment sets; the `aim` logger uses it |
| `run.ckpt_path` | `null` | A checkpoint to continue from, see [Seed and resuming](#seed-and-resuming) |
| `globals.model_path` | `best_model` | The model folder of the best model, inside the run folder |

`globals` holds values that several groups share; a group refers to one as
`${globals.<key>}`. Only `globals.model_path` has a default. The experiments set
the others:

| Key | Read by |
|---|---|
| `globals.model_path` | `callbacks/checkpoint` and the final save of `spk train` |
| `globals.lr` | Every `task/optimizer` option |
| `globals.cutoff` | Every `model/representation` option and its radial basis |
| `globals.property` | `data/sampler/stratified_property`; `qm9_atomwise` and `qm9_dipole` |
| `globals.response_properties` | `model/representation/field_schnet` |
| `globals.teacher_cutoff`, `globals.teacher_distance_unit`, `globals.energy_unit`, `globals.distance_unit` | Both `task/teacher` options |
| `globals.energy_key`, `globals.forces_key`, `globals.aggregation` | The experiments themselves, in their model and task sections |

`${resolver:argument}` in a value calls a function when the config is built:

| Resolver | Value |
|---|---|
| `${hydra:runtime.cwd}` | The folder the command is started in |
| `${uuid:<key>}` | A unique id, the same for every use of the same `<key>` in one config |
| `${petname:}` | A random readable name |
| `${tmpdir:}` | A new temporary folder, the same for every use in one config |
| `${oc.env:<VAR>}` | An environment variable |

`config.yaml` in the run folder keeps `${...}` expressions as they are written.

## data

An {class}`~schnetpack.lightning.AtomsDataModule` around an
{class}`~schnetpack.data.ASEAtomsData`. `data/custom.yaml` holds every key; the
benchmark options build on it.

<!-- checked by tests/test_docs_reference.py: train model=nnp -->

| Key | Default | Meaning |
|---|---|---|
| `data.dataset.datapath` | `???` | The ASE database. A relative path is read from the folder `spk train` is started in |
| `data.dataset.load_properties` | `null` | The properties to load; `null` loads all |
| `data.dataset.distance_unit` | `null` | Convert positions and cells to this unit on loading; `null` keeps the stored unit |
| `data.dataset.property_units` | `null` | Convert properties to these units on loading, e.g. `{energy: eV}` |
| `data.dataset.transforms` | `null` | Transforms of one structure, for every split |
| `data.dataset.train_transforms`, `data.dataset.val_transforms`, `data.dataset.test_transforms` | `null` | Transforms of one structure for one split, in place of `transforms` |
| `data.batch_transforms` | `null` | Transforms of every collated batch (offsets, casts, noise), on the trainer's device |
| `data.batch_size` | `10` | Structures per training batch |
| `data.num_train`, `data.num_val` | `???` | Sizes of the training and validation split |
| `data.num_test` | `null` | Size of the test split; `null` takes the rest |
| `data.split_file` | `${run.path}/${run.id}/split.npz` | The file the split is written to; an existing file is read |
| `data.splitting` | `null` | A [splitting strategy](#splitting-strategies); `null` is a random split |
| `data.num_workers` | `8` | Worker processes that read and transform structures |
| `data.train_sampler_cls` | `null` | A training [sampler](#samplers) |
| `data.train_sampler_args` | `{}` | Its arguments |
| `data.pin_memory` | `false` | Pin the batches in host memory |
| `data.cache` | `false` | Read every structure once into a cache and slice padded batches from it, see [Speed](#speed) |
| `data.cache_dir` | `null` | With a cache: the folder that keeps it between runs; `null` builds it in memory in every run. A relative path lies inside the run folder |
| `data.drop_last` | `true` | With a cache: drop the last training batch of each pass |

Arguments of `AtomsDataModule` that `custom.yaml` does not list are added with `+`,
e.g. `+data.val_batch_size=500`:

| Key | Default of the class | Meaning |
|---|---|---|
| `data.val_batch_size`, `data.test_batch_size` | `batch_size` | Batch size of validation and testing; if one of the two is set, both use it |
| `data.stats_file` | `<split file>_stats.npz` | Where the training statistics are kept, see [Statistics and atom references](#statistics-and-atom-references) |
| `data.val_seed` | `0` | Seed of random batch transforms (the noise of generative training) in validation and testing: the same draws in every pass. `null` draws anew |

### Split sizes and the split file

- An integer is a number of structures; a float up to `1.0` is a fraction of the
  dataset, e.g. `data.num_train=0.8`.
- `data.num_test=null` puts all remaining structures into the test split.
- If `data.split_file` exists, the split is read from it and the sizes given must
  match it; `data.num_train=null data.num_val=null` takes the file's sizes.
- A split file is a numpy `.npz` with the arrays `train_idx`, `val_idx` and
  `test_idx`, the positions of the structures in the dataset counted from 0:

```python
np.savez("my_split.npz", train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
```

Several processes that share a split file draw the split once: it is written under
a lock, the file `splitting.lock` next to it.

### Splitting strategies

`data.splitting` chooses how a new split is drawn. The metadata are those of the
database (`dataset.metadata`).

| Class | Draws | Reads from the metadata |
|---|---|---|
| {class}`~schnetpack.data.RandomSplit` (default) | Structures at random | Nothing |
| {class}`~schnetpack.data.GroupSplit` | Whole groups at random, so the structures of a group stay in one split; the split sizes count groups | `groups_ids[splitting_key]`: one group label per structure |
| {class}`~schnetpack.data.SubsamplePartitions` | Each split from a predefined partition, e.g. a published split; a partition that is named for two splits is divided at random | `splits[<partition>][split_id]`: a list of indices |
| {class}`~schnetpack.datasets.rMD17Split` | The published rMD17 splits (`split_id` 0 to 4), or a random split for `split_id=null` | `splits` of the rMD17 database |

```yaml
data:
  splitting:
    _target_: schnetpack.data.GroupSplit
    splitting_key: molecule_id
```

### Statistics and atom references

An atom reference is one value per element, for the energy usually the energy of
the isolated atom. {class}`~schnetpack.transform.RemoveOffsets` subtracts their sum
over the atoms of a structure (`remove_atomrefs`) and the mean of the training split
(`remove_mean`); {class}`~schnetpack.transform.AddOffsets` adds both back in the
saved model.

- **Stored atom references** are read from the database, in the unit the property is
  loaded in.
- **Fitted atom references.** `RemoveOffsets(..., remove_atomrefs=True,
  estimate_atomref=True)` fits one value per element to the training split by least
  squares when the database stores none. Leave `remove_mean` off in that case: the
  mean is taken after the stored atom references only, not after the fitted ones.
- **`stats_file`.** Without a cache, the statistics are computed on the stored
  values and saved together with a fingerprint of the training split, by default to
  `split_stats.npz` next to `split.npz`. A later run with the same training split
  reads them; another split computes them again. `+data.stats_file=null` saves nothing.
  With a cache they are computed from the cache and not saved.

### Samplers

Without a sampler the training loader shuffles the training split once per epoch.
A sampler changes which structures an epoch holds. Samplers cannot be combined with
`data.cache=true`.

| Class | spk option | What it does |
|---|---|---|
| {class}`~schnetpack.data.ChunkedRandomSampler` | `+data/sampler=chunked_random data.train_sampler_args.num_samples=<n>` | Cuts each pass over the shuffled training split into epochs of `num_samples` structures. Validation, checkpoints and the learning rate schedule then run once per short epoch, and `patience` and `max_epochs` count short epochs |
| {class}`~schnetpack.data.StratifiedSampler` | `+data/sampler=stratified_property` | Draws structures with weights that make every bin of a histogram of one property equally likely: `globals.property` in `num_bins: 10` bins, with `replacement: true`. An experiment without `globals.property` needs `+globals.property=<key>` |

In Python, {class}`~schnetpack.data.NumberOfAtomsCriterion` stratifies by size
instead of by a property:

```python
datamodule = AtomsDataModule(
    dataset, batch_size=100, num_train=0.9, num_val=0.05,
    train_sampler_cls=StratifiedSampler,
    train_sampler_args={"partition_criterion": NumberOfAtomsCriterion()},
)
```

## Transforms and neighbor lists

All classes are in {mod}`schnetpack.transform`. Where each kind of transform runs
and the rules for their order are on
[Data, models and training](../design/data_models_training.md).

A neighbor list adds `_idx_i` and `_idx_j`, the two atoms of every pair within the
cutoff (each pair in both directions), and `_offsets`, the lattice vector that takes
atom j to its periodic image in the pair.

| Class | Acts on | Device | Periodic | Use |
|---|---|---|---|---|
| {class}`~schnetpack.transform.MatScipyNeighborList` | One structure | CPU | Yes | The neighbor list of the shipped experiments, for molecules and crystals. A periodic structure needs a cell of nonzero volume |
| {class}`~schnetpack.transform.ASENeighborList` | One structure | CPU | Yes, also in some directions only | ASE's implementation |
| {class}`~schnetpack.transform.VesinNeighborList` | One structure | CPU | In all directions or in none | Vesin's implementation |
| {class}`~schnetpack.transform.TorchNeighborList` | One structure | That of the structure | Yes | In torch: all atom pairs over the cell shifts within the cutoff |
| {class}`~schnetpack.transform.AllToAllNeighborList` | One structure or a batch | That of the batch | No | All pairs, without a cutoff: molecules in generative training |
| {class}`~schnetpack.transform.BatchCutoffNeighborList` | A batch or one structure | That of the batch | Yes | Built again on every batch, after a transform that moves atoms. Brute force over all atom pairs and lattice shifts: for molecules and small cells. `max_candidates` (default 200,000,000) bounds the candidate pairs of a batch; `max_neighbors` keeps only the nearest neighbors of every atom |

Wrappers take another neighbor list and decide when it is built:

| Class | What it does |
|---|---|
| {class}`~schnetpack.transform.SkinNeighborList` | Builds with the cutoff plus `cutoff_skin` (default 0.3) and keeps the list until an atom has moved more than half the skin. For simulations of one structure, not for training |
| {class}`~schnetpack.transform.CachedNeighborList` | Stores the list of every structure on disk under `cache_path` and reads it in later epochs. With `data.cache=true` the cache keeps the pairs instead |
| {class}`~schnetpack.transform.DistillationNeighborList` | One list for a student and its teacher, at the larger of the two cutoffs |

Three helpers act on an existing list:
{class}`~schnetpack.transform.FilterNeighbors` drops the pairs between the atoms
listed under a batch key, {class}`~schnetpack.transform.CollectAtomTriples` adds
atom triples, and {class}`~schnetpack.transform.CountNeighbors` stores the number of
neighbors of every atom. The neighbor lists of simulations are on
[Dynamics](dynamics.md).

| Class | Acts on | What it does |
|---|---|---|
| {class}`~schnetpack.transform.SubtractCenterOfMass` | One structure or a batch | Moves the center of mass to the origin |
| {class}`~schnetpack.transform.SubtractCenterOfGeometry` | One structure or a batch | Moves the mean position to the origin |
| {class}`~schnetpack.transform.NiggliReduce` | One structure | Replaces the cell by its Niggli-reduced cell; the atoms keep their positions |
| {class}`~schnetpack.transform.WrapPositions` | One structure or a batch | Wraps positions into the cell along the periodic directions |
| {class}`~schnetpack.transform.RemoveOffsets` | One structure or a batch | Subtracts the training mean (`remove_mean`, per atom for an extensive property) and the atom references (`remove_atomrefs`) |
| {class}`~schnetpack.transform.AddOffsets` | A batch | Adds them back (`add_mean`, `add_atomrefs`); a postprocessor of the model |
| {class}`~schnetpack.transform.ScaleProperty` | One structure or a batch | Multiplies an entry by the standard deviation per atom of a training property (the mean with `scale_by_mean`), or by a given `scale` |
| {class}`~schnetpack.transform.CastTo32`, {class}`~schnetpack.transform.CastTo64`, {class}`~schnetpack.transform.CastMap` | One structure or a batch | Cast float64 to float32, float32 to float64, or by a map of dtype names |
| {class}`~schnetpack.transform.SplitShielding` | One structure or a batch | Splits shielding tensors by element into the entries `<key>_<Z>` |

`RemoveOffsets` and `AddOffsets` also take the values themselves (`atomrefs`,
`property_mean`) and then need no statistics. For an intensive property pass
`is_extensive=False` to both: they then subtract and add the mean reference of the
atoms, $\sum_i r_{Z_i}/n$, and estimated references are fitted on the type
fractions $n_Z/n$, the counts of an element divided by the atom count.

## model

`model=nnp` is a {class}`~schnetpack.model.NeuralNetworkPotential`: input modules, a
representation, output modules and postprocessors, run in this order.

<!-- checked by tests/test_docs_reference.py: train model=nnp -->

| Key | Default | Meaning |
|---|---|---|
| `model.input_modules` | `[{_target_: schnetpack.model.PairwiseDistances}]` | Run first, on the batch; here the pair vectors from positions and offsets |
| `model.representation` | PaiNN | Computes the features of every atom; the group [`model/representation`](#representations) |
| `model.output_modules` | `???` | The heads; set by the experiment |
| `model.postprocessors` | not set | Transforms of the predictions; set by the experiment |
| `model.representation.radial_basis.n_rbf` | `20` | Number of radial basis functions: {class}`~schnetpack.nn.GaussianRBF` (`gaussian`) or {class}`~schnetpack.nn.BesselRBF` (`bessel`) |
| `model.representation.radial_basis.cutoff`, `model.representation.cutoff_fn.cutoff` | `${globals.cutoff}` | The cutoff of the radial basis and of the cosine cutoff function ({class}`~schnetpack.nn.CosineCutoff`) |

### Representations

<!-- checked by tests/test_docs_reference.py: model/representation -->

| Class | spk option | Defaults | Features | Use it for |
|---|---|---|---|---|
| {class}`~schnetpack.model.PaiNN` | `painn` (default) | `n_atom_basis: 128`, `n_interactions: 3`, `shared_interactions: false`, `shared_filters: false` | Scalars and vectors | Energies and forces, and heads that read vectors (dipole moments, polarizabilities) |
| {class}`~schnetpack.model.SchNet` | `schnet` | `n_atom_basis: 128`, `n_interactions: 6` | Scalars, from distances only | Energies and scalar properties; the cheapest of the four |
| {class}`~schnetpack.model.SO3net` | `so3net` | `n_atom_basis: 128`, `n_interactions: 3`, `lmax: 2`, `shared_interactions: false`, `return_vector_representation: false`, `fused_kernel: false` | Spherical harmonics up to `lmax` | Higher angular resolution; `lmax` of 2 or more for {class}`~schnetpack.model.AtomwiseTensor`. It returns vector features only with `return_vector_representation: true` |
| {class}`~schnetpack.model.FieldSchNet` | `field_schnet` | `n_atom_basis: 128`, `n_interactions: 5`, `external_fields: []`, `response_properties: ${globals.response_properties}`, `shared_interactions: false` | Scalars, coupled to external fields | Properties that are responses to an electric or magnetic field |

The scalar features are written to the batch as `scalar_representation`, the vector
features as `vector_representation`.

**Charge and spin.** SchNet, PaiNN and SO3net take a list `electronic_embeddings` of
{class}`~schnetpack.nn.ElectronicEmbedding`, e.g.
`ElectronicEmbedding("total_charge", n_atom_basis, is_charged=True)`. Each one adds a
property of the whole structure to the atom features, so one model can tell apart
structures that differ only in charge or spin. `is_charged=True` uses separate
weights for positive and negative values. The batch then has to hold the property,
one value per structure.

### Output heads

| Module | Predicts | Notes |
|---|---|---|
| {class}`~schnetpack.model.Atomwise` | A scalar per structure from atom contributions | `aggregation_mode="sum"` for an extensive property such as the energy, `"avg"` for an intensive one; `per_atom_output_key` also returns the contributions |
| {class}`~schnetpack.model.DipoleMoment` | The dipole moment $\sum_i q_i \mathbf{R}_i$ from latent partial charges $q_i$ | `predict_magnitude=True` for datasets that store the norm (QM9); `return_charges=True` returns the charges; `use_vector_representation=True` adds atomic dipoles |
| {class}`~schnetpack.model.Polarizability` | The polarizability tensor, 3×3 per structure | Needs vector features |
| {class}`~schnetpack.model.AtomwiseVector` | A vector per atom | Needs vector features; e.g. forces predicted directly, or the output of a generative model |
| {class}`~schnetpack.model.AtomwiseTensor` | A symmetric 3×3 tensor per structure | Needs features with l = 2: SO3net with `lmax` of 2 or more |
| {class}`~schnetpack.model.PairwiseTensor` | A symmetric 3×3 tensor per structure, from pair directions | Reads scalar features only, so it works with every representation |
| {class}`~schnetpack.model.Forces` | Forces, and with `calc_stress=True` the stress | Derivatives of the energy; the stress needs the input module {class}`~schnetpack.model.Strain` before `PairwiseDistances` |
| {class}`~schnetpack.model.Response` | Derivatives of the energy by positions, strain and fields | See the next table |
| {class}`~schnetpack.model.Aggregation` | The sum of several outputs | Adds energy terms up before `Forces` |

{class}`~schnetpack.model.TimeConditioning`, the time input of generative models, is
on [Generation](generation.md).

### Outputs of Response

{class}`~schnetpack.model.Response` computes the properties named in
`response_properties`; any other name raises an error. The field properties need a
{class}`~schnetpack.model.FieldSchNet` representation and the input module
{class}`~schnetpack.model.StaticExternalFields`. `forces`, `stress` and `hessian`
work with every representation.

| Key | Derivative | Field | Shape |
|---|---|---|---|
| `forces` | $-\partial E/\partial \mathbf{R}$ | None | (atoms, 3) |
| `stress` | $\partial E/\partial \varepsilon$ divided by the cell volume | None | (structures, 3, 3) |
| `hessian` | $\partial^2 E/\partial \mathbf{R}^2$ | None | (sum over structures of atoms², 3, 3) |
| `dipole_moment` | $-\partial E/\partial \mathbf{F}$ | Electric | (structures, 3) |
| `polarizability` | $-\partial^2 E/\partial \mathbf{F}^2$ | Electric | (structures, 3, 3) |
| `dipole_derivatives` | $-\partial^2 E/\partial \mathbf{F}\,\partial \mathbf{R}$ | Electric | (atoms, 3, 3) |
| `partial_charges` | A third of the trace of the dipole derivatives | Electric | (atoms,) |
| `polarizability_derivatives` | $-\partial^3 E/\partial \mathbf{F}^2\,\partial \mathbf{R}$ | Electric | (atoms, 3, 3, 3) |
| `shielding` | $\partial^2 E/\partial \mathbf{B}\,\partial \mathbf{I}$ | Magnetic | (atoms, 3, 3) |
| `nuclear_spin_coupling` | $\partial^2 E/\partial \mathbf{I}^2$ | Magnetic | (sum over structures of atoms², 3, 3) |

$\mathbf{F}$ is the electric field, $\mathbf{B}$ the magnetic field and $\mathbf{I}$
the nuclear magnetic moments.

### Physics terms

Physical energy terms are output modules. They take the units of the training data
as `energy_unit` and `position_unit`.

| Module | Energy | Needs |
|---|---|---|
| {class}`~schnetpack.model.ZBLRepulsionEnergy` | Ziegler-Biersack-Littmark repulsion of the nuclei at short distances | Nothing beyond the neighbor list |
| {class}`~schnetpack.model.EnergyCoulomb` | Coulomb energy of partial charges by direct summation, with {class}`~schnetpack.model.CoulombPotential` or {class}`~schnetpack.model.DampedCoulombPotential` | Partial charges under `partial_charges`, e.g. from `DipoleMoment(return_charges=True)`; a neighbor list at the long-range cutoff and the input module {class}`~schnetpack.model.FilterShortRange`, which gives the representation the pairs within its own cutoff |
| {class}`~schnetpack.model.EnergyEwald` | Coulomb energy in a periodic box by Ewald summation | The same, and an orthorhombic cell that is periodic in all three directions |

## task

An {class}`~schnetpack.lightning.AtomisticTask` (`task/default_task.yaml`): the
model, the loss terms and the optimizer. Each key is the constructor argument of the
same name.

<!-- checked by tests/test_docs_reference.py: train model=nnp -->

| Key | Default | Meaning |
|---|---|---|
| `task.outputs` | `???` | The loss terms; set by the experiment |
| `task.optimizer_cls` | `torch.optim.AdamW` | The optimizer class, from the `task/optimizer` option; its arguments are `task.optimizer_args` |
| `task.scheduler_cls` | `schnetpack.train.ReduceLROnPlateau` | The learning rate schedule, with the arguments `task.scheduler_args`; `null` trains at a fixed rate |
| `task.scheduler_monitor` | `val_loss` | The metric the schedule watches |
| `task.scheduler_args.smoothing_factor` | `0.0` | Above 0, the schedule watches an exponential moving average of the metric with this factor. The other arguments are those of torch's `ReduceLROnPlateau` |
| `task.warmup_steps` | `0` | Raise the learning rate linearly from zero over this many steps |
| `task.grad_clip` | `null` | Clip the norm of the gradients to this value |
| `task.skip_loss_above` | `null` | Skip the optimizer step, and the update of the weight average, of a batch whose loss is above this value or not finite |
| `task.compile` | `false` | Run the model as one compiled graph, see [Speed](#speed) |
| `task.cuda_graph` | `false` | Run the training step as one CUDA graph, see [Speed](#speed) |

`task.optimizer_args` and `task.scheduler_args` come from the files of the two groups:

::::{tab-set}
:::{tab-item} task/optimizer: adam
```{literalinclude} ../../src/schnetpack/configs/task/optimizer/adam.yaml
:language: yaml
```
:::
:::{tab-item} sgd
```{literalinclude} ../../src/schnetpack/configs/task/optimizer/sgd.yaml
:language: yaml
```
:::
:::{tab-item} adabelief
```{literalinclude} ../../src/schnetpack/configs/task/optimizer/adabelief.yaml
:language: yaml
```
:::
:::{tab-item} task/scheduler: reduce_on_plateau
```{literalinclude} ../../src/schnetpack/configs/task/scheduler/reduce_on_plateau.yaml
:language: yaml
```
:::
::::

`adabelief` needs the package `adabelief-pytorch`, which SchNetPack does not install.
In Python the defaults differ: `AtomisticTask` uses `torch.optim.Adam` and no
schedule unless they are passed, and {class}`~schnetpack.train.ReduceLROnPlateau`
without arguments has the defaults of torch's scheduler of the same name.

### Loss terms

Each entry of `task.outputs` is a {class}`~schnetpack.objectives.ModelOutput`:

| Argument | Meaning |
|---|---|
| `name` | Key of the model output |
| `target_property` | Key of the target in the batch; default: `name` |
| `loss_fn` | A loss module, e.g. `torch.nn.MSELoss`; without one the term only logs metrics |
| `loss_weight` | Weight of the term in the loss (default 1.0); 0 leaves it out |
| `metrics` | A dict of torchmetrics, computed for training, validation and test |
| `masks` | Loss masks: only the entries that every mask marks enter the loss and the metrics |

- **Logged names.** A metric is logged as `<split>_<target_property>_<metric name>`,
  e.g. `val_forces_mae`; the losses as `train_loss`, `val_loss` and `test_loss`.
  Validation and test metrics are averages over the epoch. Training metrics are
  computed only in the steps the logger writes (`trainer.log_every_n_steps`).
- **Shipped mask.** {class}`~schnetpack.objectives.AtomMask` reads one flag per atom
  from the batch key it is given, true for atoms that count.
- **Shipped metric.** `schnetpack.train.metrics.TensorDiagonalMeanAbsoluteError`
  measures the error on the diagonal of a tensor, or with `diagonal: false` on the
  other entries; `experiment=response` uses it for shieldings.
- **Generative models** use {class}`~schnetpack.generative.VariableOutput`, see
  [Generation](generation.md).

### Teachers

A teacher is the frozen model that `experiment=distillation` trains a student on.
`task.teacher` is not set otherwise.

| spk option | Class | `task.teacher.model_path` |
|---|---|---|
| `task/teacher=schnetpack` (default of the experiment) | {class}`~schnetpack.train.SchNetPackTeacher` | A SchNetPack model folder, e.g. the `best_model` of a run, or a pickled model file |
| `task/teacher=mace` | {class}`~schnetpack.train.MaceTeacher` | A MACE archive (`.pt2`). `globals.teacher_cutoff` must not be below the `r_max` of the MACE model |

<!-- checked by tests/test_docs_reference.py: train experiment=distillation task/teacher=mace -->

| Key | Default | Meaning |
|---|---|---|
| `task.teacher.teacher_energy_unit` | `eV` | The teacher's energy unit |
| `task.teacher.teacher_distance_unit` | `${globals.teacher_distance_unit}` | The teacher's length unit |
| `task.teacher.student_energy_unit`, `task.teacher.student_distance_unit` | `${globals.energy_unit}`, `${globals.distance_unit}` | The student's units |
| `task.teacher.cutoff` | `${globals.teacher_cutoff}` | The teacher's cutoff, in its own length unit |
| `task.teacher.dtype` | `float32` | The precision the teacher runs in (a key of the `mace` option; add it with `+` for `schnetpack`) |

The teacher writes three targets into the batch, in the student's units. A loss term
names one as its `target_property`:

| Target | Content | Loss weight in the experiment |
|---|---|---|
| `teacher_energy` | The teacher's energy | 0.01 |
| `teacher_forces` | The teacher's forces | 0.99 |
| `teacher_curvature` | The teacher's Hessian times a random vector, drawn anew in every training step; the student's counterpart is its output `curvature` | 0.1 |

## trainer

A `pytorch_lightning.Trainer`. Any argument of it that the file does not list is
added with `+trainer.<argument>=<value>`.

:::{dropdown} trainer/default_trainer.yaml
```{literalinclude} ../../src/schnetpack/configs/trainer/default_trainer.yaml
:language: yaml
```
:::

`inference_mode: False` keeps autograd available in validation and testing, which
forces and other derivatives need.

| Option | Differs from `default_trainer` in |
|---|---|
| `debug_trainer` | `min_epochs: 1`, `max_epochs: 3`, `detect_anomaly: True`, `profiler: simple` |
| `ddp_trainer` | `devices: 2`, `strategy: ddp` |
| `ddp_debug` | `debug_trainer` with `devices: 2`, `accelerator: cpu`, `strategy: ddp` |

## callbacks

Each option adds one entry under `callbacks`; the entry name is what
`~callbacks.<entry>` removes and `callbacks.<entry>.<key>=<value>` changes.
`'callbacks=[checkpoint,earlystopping]'` gives the whole list.

| Option | Entry | What it does |
|---|---|---|
| `checkpoint` | `model_checkpoint` | {class}`~schnetpack.lightning.ModelCheckpoint`: after every validation, keeps the checkpoint with the lowest `val_loss` and `last.ckpt` in `checkpoints/`, and writes the model folder `model_path` at every new best |
| `earlystopping` | `early_stopping` | Lightning's `EarlyStopping`: stops when `val_loss` has not improved for `patience` epochs |
| `lrmonitor` | `lr_monitor` | Lightning's `LearningRateMonitor`: logs the learning rate |
| `ema` | `ema` | {class}`~schnetpack.lightning.ExponentialMovingAverage`: keeps an average of the weights. Training continues on the raw weights; validation, the checkpoints and the saved model use the average |
| `progress_bar` | `progress_bar` | Lightning's `TQDMProgressBar` |
| `loss_per_time`, `adapt_times`, `sample_validity` | the same names | For generative models; not in the default list, see [Generation](generation.md) |

`callbacks.ema.decay` (default `0.995`) is the decay $d$ of the weight average; how
the average is updated is on
[How a training step works](../design/data_models_training.md#how-a-training-step-works).

:::{dropdown} The files of the five default callbacks
```{literalinclude} ../../src/schnetpack/configs/callbacks/checkpoint.yaml
:language: yaml
```
```{literalinclude} ../../src/schnetpack/configs/callbacks/earlystopping.yaml
:language: yaml
```
```{literalinclude} ../../src/schnetpack/configs/callbacks/lrmonitor.yaml
:language: yaml
```
```{literalinclude} ../../src/schnetpack/configs/callbacks/ema.yaml
:language: yaml
```
```{literalinclude} ../../src/schnetpack/configs/callbacks/progress_bar.yaml
:language: yaml
```
:::

## logger

| Option | Logger | Needs | Writes |
|---|---|---|---|
| `tensorboard` (default) | Lightning's `TensorBoardLogger` | Nothing: TensorBoard is installed with SchNetPack | `tensorboard/default/version_0/` in the run folder; a continued run logs to the same folder |
| `csv` | Lightning's `CSVLogger` | Nothing | `csv/` in the run folder |
| `wandb` | Lightning's `WandbLogger` | `pip install wandb` | A Weights & Biases run named `run.id` in the project `project` |
| `aim` | `aim.pytorch_lightning.AimLogger` | `pip install aim` | An Aim run in the repository `run.path` |

:::{dropdown} The files of the four loggers
```{literalinclude} ../../src/schnetpack/configs/logger/tensorboard.yaml
:language: yaml
```
```{literalinclude} ../../src/schnetpack/configs/logger/csv.yaml
:language: yaml
```
```{literalinclude} ../../src/schnetpack/configs/logger/wandb.yaml
:language: yaml
```
```{literalinclude} ../../src/schnetpack/configs/logger/aim.yaml
:language: yaml
```
:::

## Speed

With the default settings a training step waits for the worker processes that read
and collate the next batch, and for Python to launch the kernels of the step one by
one. Four switches remove both waits on a GPU:

```bash
spk train experiment=qm9_atomwise data.cache=true data.cache_dir=<folder> \
    task.compile=true task.cuda_graph=true task.optimizer_args.fused=true
```

### Switches

| Switch | spk key / Python | What it does |
|---|---|---|
| Cache | `data.cache=true`<br>`AtomsDataModule(cache=True)` | Reads every structure once, with the dataset's transforms, into an {class}`~schnetpack.data.AtomsCache` in host memory and slices whole padded batches from it in the main process: no workers and no reads per structure. The batch transforms run on whole batches on the trainer's device. `data.cache_dir` keeps the cache between runs |
| Compile | `task.compile=true`<br>`AtomisticTask(compile=True)` | Runs the model and its derivatives (forces, stress) as one compiled graph ({class}`~schnetpack.model.CompiledPotential`), so training on forces needs a single backward pass |
| CUDA graph | `task.cuda_graph=true`<br>`AtomisticTask(cuda_graph=True)` | With a cache: records the training step (model, loss, backward pass) once as a CUDA graph and replays it on every padded batch. Compiles the model as well |
| Fused optimizer | `task.optimizer_args.fused=true`<br>`optimizer_args={"fused": True}` | Updates all parameters in one kernel, on CUDA. The options `adam` (AdamW) and `sgd` have the key; `adabelief` has no fused kernel |
| Workers | `data.num_workers=8`<br>`AtomsDataModule(num_workers=8)` | Without a cache: the number of processes that read and transform structures |
| Fused kernel of SO3net | `model.representation.fused_kernel=true`<br>`SO3net(fused_kernel=True)` | Sums the messages of each convolution in one Triton kernel; it pays off from `lmax=2` |
| Banded filter of PaiNN | `+model.representation.banded_filter=true`<br>`PaiNN(banded_filter=True)` | Evaluates the filter network only on the Gaussians near each pair distance: for many narrow Gaussians. Needs an evenly spaced, non-trainable `GaussianRBF`; no gain when the distances need a gradient (forces) |
| Matmul precision | `+matmul_precision=high`<br>`torch.set_float32_matmul_precision("high")` | Lets float32 matrix multiplications run at a lower internal precision on GPUs that support it. It changes the numbers and is not a default. `trainer.precision` is separate: it sets the floating-point precision of the whole training |

`task.grad_clip` and `task.skip_loss_above` work with every switch.

### Which settings for which case

- **Every case on one GPU:** the cache, the CUDA graph and a fused optimizer. The
  gain is largest for small models and small batches.
- **A loss or callback that the CUDA graph does not take:** the cache with
  `task.compile=true`.
- **Without a cache:** `task.compile=true` helps where the model itself is slow
  (SO3net, forces); otherwise the workers set the step time.
- **SO3net with `lmax` of 2 or more:** add the fused kernel.
- **Crystals:** the dataset's neighbor list runs once, when the cache is made; the
  periodic images are kept as cell shifts.
- **Generative training:** `Diffuse` among the batch transforms, see
  [Generation](generation.md#parametrizations-time-input-and-loss-weights).

:::{dropdown} Measured step times
Training step in ms, measured with four short epochs on one NVIDIA H200 NVL with 16
CPU cores. "Default" is the default route with 8 workers; "fastest" is the cache, the
CUDA graph and a fused optimizer.

| Case | Default | Fastest | Gain |
|---|---|---|---|
| QM9 energy, PaiNN 3 x 128, batch 100 | 10.8 | 1.9 | 5.7× |
| QM9 energy, PaiNN 3 x 64 | 9.8 | 1.3 | 7.6× |
| QM9 energy, PaiNN 3 x 512 | 17.7 | 7.4 | 2.4× |
| QM9 energy, SO3net 3 x 128, lmax 2 | | 7.5 | |
| MD17 aspirin, energy and forces, batch 100 | 22.5 | 4.2 | 5.3× |
| MD17 aspirin, energy and forces, batch 10 | 10.7 | 1.6 | 6.5× |
| Materials Project, formation energy, PaiNN 3 x 128, batch 32 | 7.7 | 2.0 | 3.8× |
| QM9 position denoising (`Diffuse`), PaiNN 3 x 128 | 12.9 | 2.4 | 5.5× |
| MP-20 position denoising (`Diffuse`, pairs rebuilt per batch), batch 100 | | 5.5 | |

From the same measurements: the QM9 cache with its pairs within 5 Å takes 0.3 GB;
the first epoch pays 10 to 40 s for compiling and recording the graph; the fused
kernel of SO3net gave 1.9× on energies at `lmax=2`.
:::

### Requirements and limits

- **Batch size with a cache.** Training batches are packed to a budget of atoms and
  of neighbor pairs, which are what `data.batch_size` structures hold on average. The
  number of structures therefore varies from batch to batch; it is at most 1.3 times
  `data.batch_size`, rounded up. Every pass has the same number of batches, and `data.drop_last`
  drops the last batch of each packing. Validation and testing take the structures
  in order, a fixed number per batch.
- **Memory.** The cache is held as a whole in host memory.
- **Making the cache** reads every structure again in every run unless
  `data.cache_dir` keeps it: about a minute for QM9 on 16 CPU cores.
- **The CPU must keep up on very short steps.** One CPU thread gathers each batch and
  hands it to the GPU. On a node whose CPU cores were all busy, MD17 at batch 10 took
  3.7 ms per step against 1.6 ms on a free node. Give such runs CPU cores of their own.
- **Dataset transforms run once.** They must act on one structure and give the same
  result every time. Making the cache refuses a transform that moves atoms or needs
  statistics: those belong among the batch transforms. Transform lists per split and
  samplers are not supported.
- **Batch transforms** must work on collated batches.
- **A cache in `data.cache_dir` is used as it is.** After changing the dataset or
  its transforms, delete the folder.
- **Loss terms on padded batches** need an elementwise loss with mean reduction
  (`MSELoss`, `L1Loss`, `HuberLoss`) or a `VariableOutput`; loss masks work.
  `experiment=distillation` takes neither a cache nor the CUDA graph, and runs the
  model without compiling it.
- **One GPU.** Training on several GPUs with a cache is not supported.
- **Compiling** has the requirements in
  [Compiling for inference](dynamics.md#compiling-for-inference). The first training and validation step
  take longer, and so does the first batch that holds a single structure. The saved
  model is the plain model, not the compiled one.
- **The CUDA graph** needs a CUDA device and a cache.

## spk test

```bash
spk test run_dir=<run folder>
```

Config file: `test.yaml`. Example: [Train a model on your data](../examples/train.py).

Tests the best checkpoint of a finished `spk train` run on the test split of the
run, as `spk train` does after training, and replaces `<run folder>/test_metrics.json`.
Model, data, split and metrics come from the `config.yaml` of the run. The best
checkpoint is the one file in `checkpoints/` besides `last.ckpt`.

<!-- checked by tests/test_docs_reference.py: test -->

| Key | Default | Meaning |
|---|---|---|
| `run_dir` | `???` | The run folder that `spk train` wrote |
| `data_dir` | `null` | The folder of the run's data, if it moved since training; replaces `run.data_dir` |
| `device` | `null` | The trainer's accelerator: `null` keeps the run's own, or `auto`, `cpu`, `cuda` |

| Field of `test_metrics.json` | Content |
|---|---|
| `checkpoint` | The tested checkpoint, relative to the run folder |
| `epoch` | Its epoch, counted from 0 |
| `n_test` | Number of test structures |
| `metrics` | One entry per metric, e.g. `test_forces_mae`, and `test_loss`: each with its `value` and the `unit` of its property in the dataset (`null` for the loss) |

## spk predict

```bash
spk predict model_dir=<model folder or run folder> db=<ASE database> out=<folder>
```

Config file: `predict.yaml`. Example:
[Use a trained model: predict, ASE, LAMMPS](../examples/trained_model.md).

Runs the model on every structure of the database. Each structure is centered,
gets a `MatScipyNeighborList` at the cutoff of the model's representation and is
cast to float32. The database is read in its own units, so its length unit has to be
the one the model was trained in.

<!-- checked by tests/test_docs_reference.py: predict -->

| Key | Default | Meaning |
|---|---|---|
| `model_dir` | `???` | A model folder, or a run folder of `spk train` |
| `db` | `???` | The ASE database of structures; labels in it are not used |
| `out` | `???` | The folder the predictions are written to |
| `ckpt_path` | `null` | A training checkpoint whose weights replace those of the model |
| `batch_size` | `100` | Structures per batch |
| `write_interval` | `epoch` | `epoch`: one file at the end; `batch`: one file per batch; `batch_and_epoch`: both |
| `enable_grad` | `null` | Run with autograd. `null` turns it on for a model whose outputs are derivatives, such as forces or stress |
| `compile` | `false` | Run the model as a `CompiledPotential`, which computes the derivatives itself, so `enable_grad` is not needed; see [Compiling for inference](dynamics.md#compiling-for-inference) |
| `write_idx_m` | `false` | Also write `_idx_m`: for every atom, the position of its structure in the database, counted from 0 |

The Lightning trainer comes from the group `trainer`, so its keys apply here too,
e.g. `trainer.accelerator=cpu`.

- **`<out>/predictions.pt`** is a dict from output key to one tensor over all
  structures, in the order of the database, loaded with `torch.load`. Outputs per
  structure have one row per structure, outputs per atom one row per atom. The
  values have passed the postprocessors of the model, e.g. the cast to float64 and
  the offsets added back.
- **With `write_interval=batch`** every batch goes to `<out>/0/<batch number>.pt`, a
  dict of the tensors of that batch, `_idx_m` included.

## Files of a run folder and of a model folder

`spk train` writes the run folder `<run.path>/<run.id>`, by default `runs/<run.id>`
below the folder it is started in:

| File | Content |
|---|---|
| `config.yaml` | The config of the latest start, its seed included |
| `config.old.<n>.yaml` | The config of an earlier start, one per continuation |
| `train.log` | The log of the run |
| `split.npz` | The indices of the training, validation and test split |
| `split_stats.npz` | The statistics of the training split (mean, fitted atom references) |
| `splitting.lock` | The lock file of the split |
| `checkpoints/` | `last.ckpt` and the checkpoint of the best epoch, e.g. `epoch=41.ckpt`: weights and training state |
| `best_model/` | The model with the lowest validation loss, as a model folder |
| `test_metrics.json` | The errors of the best checkpoint on the test split |
| `tensorboard/` | The files of the logger |

A model folder holds two files:

| File | Content |
|---|---|
| `hyperparameters.json` | The class and the constructor arguments of every module, in the layout of the `model:` block of the config; the format number and the SchNetPack version; for a generative model the `generative:` and `sample:` blocks of its run |
| `model.safetensors` | The weights and the statistics (atom references, means, scales), each in the dtype it was trained with |

## spk convert

```bash
spk convert db=<ASE database> distunit=Ang 'propunit={energy:kcal/mol,forces:kcal/mol/Ang}'
```

Config file: `convert.yaml`. Example: [Coming from 2.x](../migrating/from_2x.md).

Updates the metadata of an ASE database in place, e.g. of a dataset written by
SchNetPack 1.0; back the database up first. Atom references in the old layout (one array with `atref_labels`)
are converted to one entry per property in any case.

<!-- checked by tests/test_docs_reference.py: convert -->

| Key | Default | Meaning |
|---|---|---|
| `db` | `???` | The ASE database, changed in place |
| `distunit` | `null` | The distance unit as ASE names it, e.g. `Ang`; `A` is rejected, since it is the ampere |
| `propunit` | `null` | The unit of each property as ASE names it, e.g. `{energy: eV}` |
| `expand_property_dims` | `[]` | Properties that get a leading dimension in every row, as old FieldSchNet datasets need |
