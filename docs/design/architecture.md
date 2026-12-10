# How SchNetPack fits together

This page is for readers who write Python against SchNetPack or want to know where a
part lives; nothing on it is needed to run `spk`. It names the parts, shows how they
pass data to each other, and lists the classes you can replace by one of your own,
each with the section that states its contract.

SchNetPack is a PyTorch library. Its models, data pipeline, losses, generative
building blocks and simulation loops are plain PyTorch. PyTorch Lightning is one way
to train, in `schnetpack.lightning`, and is loaded only when used. The `spk`
command puts the same pieces together from [Hydra](https://hydra.cc/) config files.

```mermaid
flowchart LR
    db[(ASE database)] --> ds[dataset and its transforms]
    ds --> loader[loader and batch transforms]
    loader --> model[model]
    model --> loss[training: objectives or AtomisticTask]
    loss --> folder[model folder]
    folder --> calc[calculator]
    calc --> dyn[dynamics: MD, relaxation, sampling]
    folder --> ase[ASE, LAMMPS]
```

## The batch dictionary

Every part of SchNetPack reads and writes one data structure: a dictionary from
string keys to tensors, for one structure and for a batch. Transforms add keys,
models add their predictions, and simulation loops move the positions. Three rules
cover the keys:

- Keys with a leading underscore describe the structure: the atomic numbers, the
  positions, the cell, the neighbor pairs. They are constants in
  `schnetpack.properties`, e.g. `properties.Z` (`"_atomic_numbers"`) and
  `properties.R` (`"_positions"`).
- Plain names such as `energy` and `forces` are properties: reference values in the
  data, predictions in a model's output.
- A batch concatenates its structures along the atom dimension, and collating adds
  `properties.idx_m` (`"_idx_m"`), the structure index of every atom. A batch
  of a water and a methane molecule has positions of shape `(8, 3)` and
  `_idx_m = [0, 0, 0, 1, 1, 1, 1, 1]`.

[Batch keys and units](../reference/batch_keys.md) lists every key with its shape and
unit.

## The subsystems

Each subsystem has a design page of the same name.

### Data, models and training

A dataset ({class}`~schnetpack.data.ASEAtomsData`) and a loader turn an ASE database
into batches; a model ({class}`~schnetpack.model.NeuralNetworkPotential`) maps a batch
to predictions; a list of {class}`~schnetpack.objectives.ModelOutput` gives the loss
for a plain PyTorch loop or for {class}`~schnetpack.lightning.AtomisticTask`, which
`spk train` uses. Design page: [Data, models and training](data_models_training.md).

### Dynamics

Molecular dynamics, relaxation and the sampling of generative models are one loop
with different step rules, on many structures at once in one batch. Every driver is
a {class}`~schnetpack.dynamics.Dynamics` built from a calculator that runs the model,
the structures to start from and hooks that run around every step. Design page:
[Dynamics](dynamics.py).

### Generative models

A {class}`~schnetpack.generative.Variable` is one generated quantity: positions, atom
types or cell. The batch transform {class}`~schnetpack.generative.Diffuse` noises a
batch for training, and a {class}`~schnetpack.dynamics.Sampler` steps every variable
from its prior to a clean structure. Design page: [Generative models](generative.md).

## The model folder

The model folder is what training hands to every later step.
{func}`schnetpack.save_model` writes a model to a folder with two files:
`hyperparameters.json`, the classes and constructor arguments of every module, and
`model.safetensors`, the weights. {func}`schnetpack.load_model` rebuilds the model
from them without running code from the files. Classes are found because every
SchNetPack module is decorated with {func}`schnetpack.register`; a module of your own
needs the same.

`spk train` writes the best model as `best_model/` in the run folder. `spk predict`,
`spk sample`, `spk md` and `spk deploy` read a model folder, or a run folder, under
`model_dir=`; the calculators of `schnetpack.dynamics` and the ASE calculator
{class}`~schnetpack.interfaces.ase_interface.SpkCalculator` take its path in place
of a model. The two files are described in the
[Training reference](../reference/training.md#files-of-a-run-folder-and-of-a-model-folder),
and what `save_model` accepts in
[Data, models and training](data_models_training.md#what-save_model-records-and-accepts).

## Replaceable parts

Each row is a part you can replace by a class of your own. The third column links
the design section with its contract, the last column the reference section that
lists what ships. A part without a base class is named in words.

| Part | Who calls it | Contract | What ships |
|---|---|---|---|
| {class}`~schnetpack.transform.Transform` | the dataset on each structure, the loader on each batch, the model as a postprocessor | [Transform](data_models_training.md#transform) | [Transforms and neighbor lists](../reference/training.md#transforms-and-neighbor-lists) |
| {class}`~schnetpack.data.SplittingStrategy` | `AtomsDataModule`, when it finds no split file | [SplittingStrategy](data_models_training.md#splittingstrategy) | [Splitting strategies](../reference/training.md#splitting-strategies) |
| training sampler, a torch `Sampler` class | `AtomsDataModule`, for the training loader without a cache | [Training sampler](data_models_training.md#training-sampler) | [Samplers](../reference/training.md#samplers) |
| statistics source, an object with `get_stats` and `get_atomrefs` | the `initialize` of each transform and postprocessor | [Statistics source](data_models_training.md#statistics-source) | [Statistics and atom references](../reference/training.md#statistics-and-atom-references) |
| representation, an `nn.Module` | `NeuralNetworkPotential`, after the input modules | [Representation](data_models_training.md#representation) | [Representations](../reference/training.md#representations) |
| output module, an `nn.Module` | `NeuralNetworkPotential`, in list order after the representation | [Output module](data_models_training.md#output-module) | [Output heads](../reference/training.md#output-heads) |
| {class}`~schnetpack.objectives.ModelOutput` | the loss functions of `schnetpack.objectives` and `AtomisticTask` | [ModelOutput](data_models_training.md#modeloutput) | [Loss terms](../reference/training.md#loss-terms) |
| loss function and metric | `ModelOutput` | [ModelOutput](data_models_training.md#modeloutput) | [Loss terms](../reference/training.md#loss-terms) |
| {class}`~schnetpack.objectives.LossMask` | `ModelOutput`, for its loss and its metrics | [LossMask](data_models_training.md#lossmask) | [Loss terms](../reference/training.md#loss-terms) |
| {class}`~schnetpack.train.TeacherWrapper` | {class}`~schnetpack.train.Distillation`, for the targets of each batch | [TeacherWrapper](data_models_training.md#teacherwrapper) | [Teachers](../reference/training.md#teachers) |
| {class}`~schnetpack.dynamics.Calculator` | every driver, for each model call | [Calculator](dynamics.py#calculator) | [Calculators and neighbor lists](../reference/dynamics.md#calculators-and-neighbor-lists) |
| {class}`~schnetpack.uncertainty.Uncertainty` | `EnsembleCalculator` and the ASE `SpkEnsembleCalculator` | [Uncertainty](dynamics.py#uncertainty) | [Uncertainty measures](../reference/dynamics.md#uncertainty-measures) |
| {class}`~schnetpack.dynamics.Hook` | every driver, at the start and end of a run and around each step | [Hook](dynamics.py#hook) | [Hooks and guidance terms](../reference/dynamics.md#hooks-and-guidance-terms) |
| {class}`~schnetpack.dynamics.Guidance` | `ForceCalculator`, which adds it to the force, or a sampler's update, which adds it to its field | [Guidance](dynamics.py#guidance) | [Hooks and guidance terms](../reference/dynamics.md#hooks-and-guidance-terms) |
| {class}`~schnetpack.dynamics.Thermostat` | `MolecularDynamics`, half a step at the start and at the end of each step | [Thermostat and Barostat](dynamics.py#thermostat-and-barostat) | [Thermostats](../reference/dynamics.md#thermostats) |
| {class}`~schnetpack.dynamics.Barostat` | `MolecularDynamics`, between its two thermostat half steps, in place of its kicks and drift | [Thermostat and Barostat](dynamics.py#thermostat-and-barostat) | [Barostats](../reference/dynamics.md#barostats) |
| step rule of an {class}`~schnetpack.dynamics.Optimizer` | the optimizer's loop, once per step | [Optimizer and Dynamics](dynamics.py#optimizer-and-dynamics-a-driver-of-your-own) | [Optimizers and structure providers](../reference/dynamics.md#optimizers-and-structure-providers) |
| {class}`~schnetpack.dynamics.StructureProvider` | `Dynamics.sample` and `Dynamics.sample_batches` | [StructureProvider](dynamics.py#structureprovider) | [Structure providers](../reference/dynamics.md#structure-providers) |
| {class}`~schnetpack.generative.View` | `Variable`, to read its state from the batch and write it back | [View](generative.md#view) | [Variables that ship](../reference/generation.md#variables-that-ship) |
| {class}`~schnetpack.generative.Prior` | `Interpolant` in training, a driver's `sample` for its starting structures | [Prior](generative.md#prior) | [Noising, schedule, prior and coupling](../reference/generation.md#noising-schedule-prior-and-coupling) |
| {class}`~schnetpack.generative.Coupling` | `Interpolant`, to pair data with prior draws | [Coupling](generative.md#coupling) | [Noising, schedule, prior and coupling](../reference/generation.md#noising-schedule-prior-and-coupling) |
| {class}`~schnetpack.generative.ForwardNoising` | `Diffuse`, once per variable and batch | [ForwardNoising](generative.md#forwardnoising) | [Noising, schedule, prior and coupling](../reference/generation.md#noising-schedule-prior-and-coupling) |
| {class}`~schnetpack.generative.Schedule` | `Interpolant`, the parametrization and the updates | [Schedule](generative.md#schedule) | [Noising, schedule, prior and coupling](../reference/generation.md#noising-schedule-prior-and-coupling) |
| {class}`~schnetpack.generative.Parametrization` | `Diffuse` for the label, an update to convert the head into its field | [Parametrization](generative.md#parametrization) | [Parametrizations, time input and loss weights](../reference/generation.md#parametrizations-time-input-and-loss-weights) |
| loss weight, a callable `(schedule, t, x_t)` | `Diffuse`, which writes the weight per row | [Loss weight](generative.md#loss-weight) | [Parametrizations, time input and loss weights](../reference/generation.md#parametrizations-time-input-and-loss-weights) |
| {class}`~schnetpack.generative.TimeSampler` | `Diffuse`, once per batch | [TimeSampler](generative.md#timesampler) | [Training times](../reference/generation.md#training-times) |
| {class}`~schnetpack.dynamics.Update` | `Sampler`, at every stage of a step | [Update](generative.md#update) | [Updates](../reference/generation.md#updates) |
| {class}`~schnetpack.dynamics.TimeGrid` | `Sampler`, for the times of a run | [TimeGrid](generative.md#timegrid) | [Time grids](../reference/generation.md#time-grids) |
| {class}`~schnetpack.dynamics.Integrator` | `ODEUpdate` and `SDEUpdate` | [Integrator](generative.md#integrator) | [Integrators](../reference/generation.md#integrators) |

Not in the table: {class}`~schnetpack.model.AtomisticModel`,
{class}`~schnetpack.data.DownloadableASEAtomsData` and
{class}`~schnetpack.transform.NeighborListTransform`, which the
[API reference](../api/index.md) describes, and a whole driver of your own, a
subclass of `Dynamics`, which
[Dynamics](dynamics.py#optimizer-and-dynamics-a-driver-of-your-own) covers next to
the step rule.

## Conventions of the library

- A toolbox, not paper code: a published method enters as general parts, each in the
  package of its kind (a transform in `schnetpack.transform`, a head in
  `schnetpack.model`, a schedule in `schnetpack.generative`).
- No paper presets: the settings of a published model are a config file, such as
  those in `benchmarks/configs/experiment/` of the repository, not a class.
- Math objects (schedules, views, priors) take plain numbers in their constructor,
  e.g. `CellParameters(length, angle, var_length, var_angle)`.
- Statistics of a dataset come from functions that take tensors and return those
  numbers: {func}`~schnetpack.utils.cell.cell_statistics` for that view,
  {func}`~schnetpack.data.structure_stats` and {func}`~schnetpack.data.fit_atomrefs`
  for the mean and the atom references of a property.

## Where to read on

To extend a force field:

1. [Train a model on your data](../examples/train.py), the run you start from.
2. [Data, models and training](data_models_training.md), the contracts of a
   transform, representation, output module and loss.
3. [Your own configs](../examples/own_configs.md), the config line for a class of
   your own.
4. [Training reference](../reference/training.md), what ships.

For research on generative methods:

1. [A generative model part by part](../examples/generative_model.py), the shipped
   parts in Python.
2. [Generative models](generative.md), the contract of each part.
3. [Theory of generative models](../generative/overview.md), the derivations.
4. [Generation reference](../reference/generation.md), what ships.
