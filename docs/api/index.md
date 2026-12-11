# API

The pages below are generated from the docstrings of the source code, one page per
module. Every public class and function is listed under its module with its
arguments and their defaults. The other pages of these docs name a
class and link here; they do not repeat its argument list.

| Module | What it holds | Where it is explained |
|---|---|---|
| {mod}`schnetpack` | The functions that save and load a model folder, the unit conversion and the batch keys of `schnetpack.properties` | [How SchNetPack fits together](../design/architecture.md), [Batch keys and units](../reference/batch_keys.md) |
| {mod}`schnetpack.data` | Datasets on an ASE database, loaders, the cache, splitting strategies, samplers and statistics | [Your data as a database](../examples/database.py), [Data, models and training](../design/data_models_training.md) |
| {mod}`schnetpack.datasets` | The benchmark datasets that download and convert themselves | [Benchmark datasets](../reference/datasets.md) |
| {mod}`schnetpack.transform` | Transforms of a structure or a batch before the model (neighbor lists, casts, offsets) and of its outputs after it | [Data, models and training](../design/data_models_training.md#transform), [Reference: Training](../reference/training.md#transforms-and-neighbor-lists) |
| {mod}`schnetpack.model` | The model class, the representations and the input and output modules | [Data, models and training](../design/data_models_training.md#how-a-model-is-built), [Reference: Training](../reference/training.md#model) |
| {mod}`schnetpack.nn` | The layers and functions that representations and output modules are built from | [Data, models and training](../design/data_models_training.md#representation-and-output-module) |
| {mod}`schnetpack.objectives` | The loss of a model in plain PyTorch: `ModelOutput`, loss masks and the functions that add up the loss of a batch | [Data, models and training](../design/data_models_training.md#modeloutput-lossmask-teacherwrapper) |
| {mod}`schnetpack.lightning` | The PyTorch Lightning task, data module and callbacks that `spk train` uses | [Train a model on your data](../examples/train.py), [Reference: Training](../reference/training.md#task) |
| {mod}`schnetpack.train` | Training parts that work without Lightning: the training step as a CUDA graph, the weight average, a learning-rate scheduler, distillation | [Data, models and training](../design/data_models_training.md#how-a-training-step-works), [Reference: Training](../reference/training.md#speed) |
| {mod}`schnetpack.dynamics` | The loops that move structures with a model (molecular dynamics, relaxation, sampling) with their calculators, hooks and guidance terms | [Dynamics](../design/dynamics.py), [Reference: Dynamics](../reference/dynamics.md) |
| {mod}`schnetpack.generative` | The parts of a diffusion or flow-matching model: variables, noising, schedules, parametrizations, time samplers and metrics | [Generative models](../design/generative.md), [Reference: Generation](../reference/generation.md) |
| {mod}`schnetpack.interfaces` | Connections to ASE, ORCA, MACE and LAMMPS | [Use a trained model: predict, ASE, LAMMPS](../examples/trained_model.md) |
| {mod}`schnetpack.uncertainty` | Measures of how far the models of an ensemble disagree | [Ensembles and uncertainty](../examples/ensembles.py) |
| {mod}`schnetpack.utils` | Helpers on unit cells, alignment, dtypes and configs, and the loader of pickled models | [Coming from 2.x](../migrating/from_2x.md), [Conditional generation, atom types and crystals](../examples/conditional_generation.md) |

The top-level package exports the names that most scripts need: `schnetpack.save_model`,
`load_model`, `load_hyperparameters`, `register`, `convert_units`, `ModelOutput`,
`UnsupervisedModelOutput`, `LossMask` and `AtomMask`. The names that moved between
SchNetPack 2 and 3 are listed in [Coming from 2.x](../migrating/from_2x.md).

```{toctree}
:hidden:

schnetpack
data
datasets
transform
model
nn
objectives
lightning
train
dynamics
generative
interfaces
uncertainty
utils
```
