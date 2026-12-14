# Data, models and training: how they are built and the contract of each part

This page is for readers who need a transform, a split, a representation, an output
module or a loss that does not ship, or who train without `spk train` or without
PyTorch Lightning. It says how the data pipeline, the model and the training step are
built and what a class of your own has to provide in each place. You need
[Your data as a database](../examples/database.py) and
[Train a model on your data](../examples/train.py). The classes that ship for each
place are the tables of [Reference: Training](../reference/training.md).

Most listings are taken from three files in `docs/_examples/`:
`data_models_training_plain_loop.py`, `data_models_training_cached_loop.py` and
`data_models_training_own_classes.py`. The docs build does not run them; the test suite
does. In the listings `spk` is `schnetpack`, `trn` is `schnetpack.transform` and
`properties` is `schnetpack.properties`; `nn` is `torch.nn`.

## How data reaches the model

A structure is a dictionary from string keys to tensors
([Batch keys and units](../reference/batch_keys.md)). A **transform** is a PyTorch
module that takes such a dictionary and returns it with entries changed or added.
Between the database and the loss, a structure meets these objects:

1. {class}`~schnetpack.data.ASEAtomsData` reads one structure from the ASE database,
   in float64, and passes it through the dataset transforms, for example a neighbor
   list.
2. {class}`~schnetpack.data.AtomsLoader`, a torch `DataLoader`, collates the
   structures of a batch, that is, joins them into one dictionary. It moves the batch
   to its `device` and passes it through the batch transforms, for example
   {class}`~schnetpack.transform.RemoveOffsets` and
   {class}`~schnetpack.transform.CastTo32`.
3. The model predicts from the batch. When it predicts for a user, its
   **postprocessors**, transforms on its outputs, undo what the batch transforms did to
   the targets ({class}`~schnetpack.transform.CastTo64`,
   {class}`~schnetpack.transform.AddOffsets`).

So transforms run in four places. With a **cache**, which holds the whole dataset in
memory ([A padded batch from the cache](#a-padded-batch-from-the-cache)), the dataset
transforms run only once:

| Place | Set by | Acts on | Runs |
|---|---|---|---|
| dataset transforms | `ASEAtomsData(transforms=...)` | one structure | on every read, in the loader's worker processes on the CPU; with a cache once, when the cache is made |
| per-split transforms | `train_transforms`, `val_transforms`, `test_transforms` of the dataset | one structure | in place of `transforms` for that split; not with a cache |
| batch transforms | `AtomsLoader(batch_transforms=...)`, `AtomsDataModule(batch_transforms=...)` | a collated batch | on every batch, after it is moved to the loader's device |
| model postprocessors | `NeuralNetworkPotential(postprocessors=...)` | the model's output | after the model when it predicts, not in the training loss |

{class}`~schnetpack.lightning.AtomsDataModule` builds these objects for the Lightning
route: it draws or loads the split into training, validation and test structures
([SplittingStrategy](#splittingstrategy)), computes the statistics of the training
split, and makes one loader per split. Without it, the same pipeline is a few lines.
`data.db` is a database as [Your data as a database](../examples/database.py) writes
it:

```{literalinclude} ../_examples/data_models_training_plain_loop.py
:start-after: "# -- data pipeline --"
:end-before: "# -- model --"
```

### Statistics

`RemoveOffsets`, `AddOffsets` and {class}`~schnetpack.transform.ScaleProperty` need
the mean, the standard deviation or the atom references of a property on the training
split. An **atom reference** is one value per element that is subtracted for every
atom of that element, usually the energy of the isolated atom. A transform gets these
numbers through its `initialize(stats)` method, where `stats` is a
[statistics source](#statistics-source).

- Who computes them: {class}`~schnetpack.data.StatsAtomrefProvider` reads the training
  split from the database, on the stored values, without the dataset transforms.
  {class}`~schnetpack.data.ArrayStats` computes them from a cache in memory, after the
  dataset transforms. The data module makes one of the two and passes every query on
  to it.
- Who reads them: the data module calls `initialize` of the dataset transforms and
  the batch transforms in `setup()`. {class}`~schnetpack.lightning.AtomisticTask`
  calls `model.initialize_transforms(datamodule)` when a fit starts, which reaches the
  postprocessors. Both read the same source, so `AddOffsets` adds back what
  `RemoveOffsets` removed. In a loop of your own these are two calls:
  `t.initialize(stats)` in the listing above and `model.initialize_transforms(stats)`
  in the next one.

### A collated batch

A batch joins its structures along the atom dimension, without padding. For four
structures with 9, 6, 9 and 6 atoms, positions and forces have 30 rows.
`_n_atoms` holds the four atom counts and `_idx_m` the structure of each atom
(0 to 3), which is what a module uses to sum over the atoms of a structure. A property
of the whole structure, such as the energy, has one row per structure. The pair indices
`_idx_i` and `_idx_j` count the atoms of the whole batch.

### A padded batch from the cache

{class}`~schnetpack.data.AtomsCache` reads every structure once, with the dataset
transforms, and holds the whole dataset as flat tensors in host memory: positions,
cells, properties and the pairs of the neighbor list, with periodic images stored as
whole-number cell shifts. A property must have one row per atom or one row per
structure. `AtomsLoader(cache=...)` then slices whole batches from the cache in the
main process, with no worker processes and no read per structure.

These batches are padded to fixed sizes, so that every training step has the same
tensor shapes:

- Padding atoms have atomic number 0, lie at the origin and form one extra structure,
  the last of the batch.
- Padding pairs join the first padding atom with itself through an offset of 1000
  along x. The pair is longer than any cutoff, so the cutoff function of the
  representation gives it a weight of zero.
- A training batch has a fixed number of structure slots. A slot that is not filled
  has `_n_atoms` 0 and `_idx` -1.
- `_atom_mask` and `_structure_mask` are 1 for real rows and 0 for padding
  ([Batch keys and units](../reference/batch_keys.md#padded-batches)). The loss and
  the metrics leave the padding rows out with them
  ([How a training step works](#how-a-training-step-works)).

A cache is made from the unsplit dataset, and the loader of each split names its
structures in it. The switches of the cache, its limits and the size of its batches are
in [Reference: Training](../reference/training.md#speed).

### Neighbors in periodic images

A neighbor list adds `_idx_i` and `_idx_j`, the two atoms of every pair within the
cutoff, and `_offsets`. With periodic boundary conditions a neighbor may lie in a copy
of the cell: `_idx_j` is then the atom in the cell, and the offset is the vector from
the cell to that copy, a whole number of cell vectors.
{class}`~schnetpack.model.PairwiseDistances` computes the vector of a pair as
`R[j] - R[i] + offset`. When the cutoff is longer than the cell, an atom is the
neighbor of another atom several times, once per copy, and a neighbor of itself.
Molecules have zero offsets.

The neighbor list is not part of the model: a dataset transform, a batch transform or
a calculator builds it before the model runs.

## How a model is built

A {class}`~schnetpack.model.NeuralNetworkPotential` runs four kinds of modules in a
fixed order. Every module reads from the batch dictionary and writes its results back
into it, so a later module finds what an earlier one computed.

| Part | Runs | Reads and writes |
|---|---|---|
| input modules | first, in list order | prepare the geometry: `PairwiseDistances` writes the pair vectors `_Rij`, {class}`~schnetpack.model.Strain` adds the strain for the stress |
| representation | once | reads the pair vectors and atomic numbers, writes features per atom under `scalar_representation` and, if it has them, `vector_representation` |
| output modules | in list order | read the features or earlier outputs and write a property under their output key; one that predicts a property from the features is called a head |
| postprocessors | last, only when `model.do_postprocessing` is true | transforms on the outputs |

The model of the plain loop:

```{literalinclude} ../_examples/data_models_training_plain_loop.py
:start-after: "# -- model --"
:end-before: "# -- training loop --"
```

The model returns only the keys that its modules declare, not the whole batch: each
output module lists its keys in `model_outputs`, and the model collects these lists
when it is built. Here `model.model_outputs` holds `energy` and `forces`.

### Derivatives

Forces and stress are derivatives of the energy, so the model has to track the
gradient of its inputs. A module that needs a derivative lists the input keys in
`required_derivatives`: {class}`~schnetpack.model.Forces` names the positions, and
with `calc_stress=True` the strain that `Strain` adds. The model collects these lists
when it is built and marks those inputs as requiring a gradient before every forward
pass.

In training mode `Forces` keeps the graph of the derivative, so that a loss on the
forces can be differentiated again with respect to the weights. This second derivative
makes a training step on forces more expensive than one on energies alone. In eval
mode the graph is dropped. Validation and testing still need autograd for the first
derivative: they run without `torch.no_grad()`, and a Lightning `Trainer` needs
`inference_mode=False`, which the trainer of `spk train` sets.

### What `save_model` records and accepts

Every registered module records the arguments it is built with.
{func}`schnetpack.save_model` writes these records and the weights to a folder,
whose files are described in
[Reference: Training](../reference/training.md#files-of-a-run-folder-and-of-a-model-folder).
Before it writes, it builds the model again from the records and compares the two. If
a module was added, removed or replaced after construction, or a weight has another
name or shape, the folder would load as a different model: `save_model` then writes
nothing and names the difference. Build the model the way it should be saved, then
save it.

A constructor argument of a saved module is one of:

- a JSON value: a number, a string, a boolean, `None`, a list, or a dict with string
  keys;
- a registered module, such as the representation and the output modules;
- a tensor that the class keeps as a weight (the file holds its shape, the values come
  from the weights);
- the torch modules `nn.SiLU` and `nn.Embedding`;
- the functions `torch.nn.functional.silu`, `schnetpack.nn.shifted_softplus`,
  `torch.nn.init.xavier_uniform_` and `torch.nn.init.zeros_`.

Any other argument is refused, with its place in the model. A class of your own
becomes savable with {func}`@spk.register <schnetpack.register>`
([Your own configs](../examples/own_configs.md) shows the line and the config that
names such a class).

## How a training step works

The loss is a weighted sum over a list of {class}`~schnetpack.objectives.ModelOutput`
objects, one per trained property:

$$
\mathcal{L} = \sum_k w_k \, \ell_k\big(\hat y_k, y_k\big),
$$

where $\hat y_k$ is the model output `name`, $y_k$ the batch entry `target_property`
(by default the same name), $\ell_k$ the `loss_fn` and $w_k$ the `loss_weight`. With a
mean squared error on energies and on forces, for a batch of $B$ structures with $N$
atoms in total, this is

$$
\mathcal{L} = w_E \, \frac{1}{B} \sum_{m=1}^{B} \big( \hat{E}_m - E_m \big)^2
+ w_F \, \frac{1}{3 N} \sum_{i=1}^{N}
\big\lVert \hat{\mathbf{F}}_i - \mathbf{F}_i \big\rVert^2 .
$$

The functions of `schnetpack.objectives` compute it, so the step is plain PyTorch.
The loop below continues the two listings above and trains the model:

```{literalinclude} ../_examples/data_models_training_plain_loop.py
:start-after: "# -- training loop --"
:end-before: "# -- end --"
```

Four points hold in every loop:

- **Targets first.** The model writes its results into the batch dictionary, so a
  target stored under the name of an output would be overwritten.
  {func}`~schnetpack.objectives.extract_targets` copies the targets, and the keys that
  the loss masks read, before the model runs.
- **No postprocessing in the loss.** The loss compares the raw outputs with the
  targets after the batch transforms, here energies with the mean removed, in float32.
  {func}`~schnetpack.objectives.predict_without_postprocessing` runs the model with
  its postprocessors switched off and restores the switch afterwards. The saved model
  has them on, so it predicts in the units and offsets of the data.
- **Train and eval mode.** `Forces` keeps the graph of its derivative only in
  training mode; switch back with `model.train()` after validation.
- **The weight average.** {class}`~schnetpack.train.EMA` updates an average of the
  weights after every step, $\bar\theta \leftarrow d\,\bar\theta + (1-d)\,\theta$.
  Training continues on the raw weights $\theta$. `ema.average_parameters()` swaps the
  average in for validation and saving and swaps the raw weights back afterwards.
  After $n$ updates the decay is $\min\big(d, (1+n)/(10+n)\big)$, so the average
  follows the fast changes of the first steps.

The same model object therefore runs in two ways:

| | In a training step | When it predicts ({func}`~schnetpack.load_model`, calculators) |
|---|---|---|
| postprocessors | off: the outputs are compared with the transformed targets | on: the outputs are in the units and offsets of the data |
| dtype | float32 batches, after `CastTo32` | from `load_model`: float32 inside the model, float64 after `CastTo64`; a calculator of `schnetpack.dynamics` given a path: float64 throughout, unless it gets `dtype=torch.float32` |
| derivative graph | kept, for the force loss | dropped (eval mode) |
| statistics | read from the training split before the first step | loaded from the model folder |

The Lightning route of `spk train` is built from the same pieces. Each row names the
plain object and the part of the Lightning route it stands for:

| Plain PyTorch | Lightning route |
|---|---|
| {class}`~schnetpack.data.AtomsLoader` | the loaders of `AtomsDataModule` |
| {class}`~schnetpack.data.StatsAtomrefProvider`, {class}`~schnetpack.data.ArrayStats` | the statistics of `AtomsDataModule` |
| {func}`~schnetpack.objectives.extract_targets`, {func}`~schnetpack.objectives.predict_without_postprocessing`, {func}`~schnetpack.objectives.calculate_loss` | the step of {class}`~schnetpack.lightning.AtomisticTask` |
| {func}`~schnetpack.objectives.calculate_padded_loss`, {func}`~schnetpack.objectives.padding_mask` | the same step on padded batches from a cache |
| {class}`~schnetpack.train.EMA` | the callback {class}`~schnetpack.lightning.ExponentialMovingAverage` |
| {class}`~schnetpack.train.ReduceLROnPlateau` | the scheduler of the task |
| {class}`~schnetpack.train.GraphStep` | the task with `cuda_graph=True` |
| {func}`~schnetpack.save_model` | the model folder of {class}`~schnetpack.lightning.ModelCheckpoint` |

### The step on padded batches

On padded batches from a cache the step differs in two calls.
{func}`~schnetpack.objectives.calculate_padded_loss` weights every row with its
padding mask, so the loss is the mean over the real rows, computed with fixed shapes.
A metric is updated on the rows where {func}`~schnetpack.objectives.padding_mask` is 1.
On a GPU, {class}`~schnetpack.train.GraphStep` records the model, the loss and its
gradients once as a CUDA graph and replays the graph on every later batch; the fixed
shapes make this possible. The file below does both: `GraphStep` on a GPU and the
written-out step on a CPU.

::::{dropdown} The loop on cached and padded batches
```{literalinclude} ../_examples/data_models_training_cached_loop.py
:start-after: "# -- cached and padded loop --"
:end-before: "# -- end --"
```
::::

(design-transform)=
## Transform

{class}`~schnetpack.transform.Transform` is the base class of everything in the four
places of [the table above](#how-data-reaches-the-model). The dataset calls a transform
with one structure, the loader with a collated batch, and the model with its outputs.
The shipped transforms and neighbor lists are the tables of
[Reference: Training](../reference/training.md#transforms-and-neighbor-lists).

Four rules follow from where a transform runs:

- **With a cache, the dataset transforms run once.** They must give the same result
  on every call. A transform that moves atoms, draws random numbers or needs
  statistics raises an error when the cache is made; it belongs among the batch
  transforms. Per-split transform lists
  are not supported with a cache.
- **A neighbor list comes after everything that moves atoms.** A transform with
  `moves_atoms = True` changes positions or cells, for example
  {class}`~schnetpack.generative.Diffuse` when it noises positions. Pairs built before
  it belong to the old positions. Put the neighbor list after it in the same list
  ({class}`~schnetpack.transform.BatchCutoffNeighborList` among the batch transforms),
  or use {class}`~schnetpack.transform.AllToAllNeighborList`, whose pairs do not
  depend on positions.
- **Batch transforms see collated batches.** They tell the structures apart by
  `_idx_m`, and with a cache they also see the padding rows.
- **Cast last.** `CastTo32` at the end of the batch transforms casts every float64
  tensor to float32, the precision models train in. `CastTo64` as the first
  postprocessor casts the output back, so that offsets are added in float64.

The contract:

- `forward(inputs)` takes the dictionary and returns it with entries changed or added.
- `moves_atoms` is an attribute, `False` by default: a class attribute, or set in
  `__init__` when it depends on the arguments, as in `Diffuse`. Set it to `True` if
  the transform changes positions or cells.
- `random` is an attribute too, `False` by default. Set it to `True` if the transform
  draws random numbers, so that a cache refuses it instead of freezing its draw.
- `initialize(stats)` is called once before training if the transform needs training
  statistics; `stats` is a [statistics source](#statistics-source). Store the values,
  not `stats` itself.

```{literalinclude} ../_examples/data_models_training_own_classes.py
:pyobject: ScalePositions
```

A postprocessor is a transform in the `postprocessors` list of the model. It becomes
part of the saved model, so its class needs `@spk.register` and constructor arguments
that [`save_model` accepts](#what-save_model-records-and-accepts).

## SplittingStrategy, training sampler, statistics source

These three decide which structures a training sees and which numbers describe them.
What ships for each is in [Reference: Training](../reference/training.md#data).

(design-splittingstrategy)=
### SplittingStrategy

A {class}`~schnetpack.data.SplittingStrategy` draws the train, validation and test
indices. `AtomsDataModule(splitting=...)` calls it in `setup()`, and only when no split
file exists: the data module then writes the three index lists to `split_file`, and
every later run loads that file instead.

The contract is one method, `split(dataset, num_train, num_val, num_test)`:

- `dataset` is the unsplit dataset, for its length and its `metadata`.
- The sizes are numbers of structures; the data module has converted fractions.
  `num_test` is `None` if it was not given, which stands for the rest.
- It returns three lists of indices into the dataset, in the order train, validation,
  test.

```{literalinclude} ../_examples/data_models_training_own_classes.py
:pyobject: BlockSplit
```

### Training sampler

By default the training loader shuffles the training split once per pass. A sampler
changes which structures a pass holds. It is given as a class and its arguments,
`AtomsDataModule(train_sampler_cls=..., train_sampler_args=...)`, because the data
module can build it only after the split is known. It calls
`train_sampler_cls(data_source=<training split>, num_samples=<its length>, **train_sampler_args)`
and wraps the result in a torch `BatchSampler` with `batch_size`.

So a sampler of your own is a `torch.utils.data.Sampler` whose constructor takes
`data_source` and `num_samples` and whose `__iter__` yields positions in the training
split. torch's own `RandomSampler` fits this contract:

```python
datamodule = AtomsDataModule(
    dataset,
    batch_size=10,
    num_train=100,
    num_val=20,
    train_sampler_cls=torch.utils.data.RandomSampler,
    train_sampler_args={"replacement": True},  # a structure may come twice per pass
)
```

A sampler does not work with a cache: `cache=True` with a sampler raises an error,
because the cached loader packs its own batches.

### Statistics source

A statistics source is any object with two methods. No base class is needed.

- `get_stats(property, divide_by_atoms, remove_atomref)` returns the mean and the
  standard deviation of a property over the training split as two tensors:
  per atom with `divide_by_atoms=True`, after subtracting the atom references with
  `remove_atomref=True`.
- `get_atomrefs(property, is_extensive, estimate=True)` returns
  `{property: tensor}` with one reference value per atomic number. With
  `estimate=True` a source without stored references fits them.

The data module is itself such a source and passes each call to the
`StatsAtomrefProvider` or `ArrayStats` that it made. `AtomsDataModule(provider=...)`
takes another class in place of `StatsAtomrefProvider`; it is built as
`provider(dataset, train_idx, stats_file=..., fingerprint=...)` and is not used with a
cache.

The numbers themselves come from functions that take tensors and return numbers:
{func}`~schnetpack.data.structure_stats` for the mean and standard deviation and
{func}`~schnetpack.data.fit_atomrefs` for a least-squares fit of one value per element.
{func}`~schnetpack.data.calculate_stats` and
{func}`~schnetpack.data.estimate_atomrefs` do the same for a dataset and a list of
indices. A source for labels that are held in memory:

```{literalinclude} ../_examples/data_models_training_own_classes.py
:pyobject: TensorStats
```

## Representation and output module

Both are plain `torch.nn.Module`s that take the batch dictionary and return it with
their results added; neither has a base class. The shipped representations, heads and
physics terms are the tables of
[Reference: Training](../reference/training.md#model).

### Representation

`NeuralNetworkPotential` calls the representation once, after the input modules. The
contract:

- It writes one feature vector per atom under `"scalar_representation"`, shape
  `(n_atoms, n_features)`. Heads that predict vectors or tensors also read
  `"vector_representation"`, shape `(n_atoms, 3, n_features)`, which must rotate with
  the structure.
- It has an attribute `cutoff`. `spk predict` and `spk md` read
  `model.representation.cutoff` to build the neighbor list of a model folder.
- On padded batches it must give padding atoms and padding pairs no effect on real
  atoms. The padding pairs lie beyond the cutoff, so a message that is multiplied by
  the cutoff function is zero for them.

```{literalinclude} ../_examples/data_models_training_own_classes.py
:pyobject: NeighborSum
```

Two further points:

- The shipped representations take a list of `electronic_embeddings`. Each is called as
  `embedding(x, inputs)` with the initial atom features and returns a term that is
  added to them; {class}`~schnetpack.nn.ElectronicEmbedding` does this for the total
  charge or the spin of a structure.
- A denoiser of a generative model needs nothing more from the representation. The
  time enters through {class}`~schnetpack.model.TimeConditioning`, an output module
  that adds an embedding of the time to `"scalar_representation"` before the heads,
  and the position head {class}`~schnetpack.model.AtomwiseVector` reads
  `"vector_representation"` ([Generative models](generative.md)).

### Output module

`NeuralNetworkPotential` calls the output modules in list order after the
representation. The contract:

- The module writes its result under its output key and lists that key in
  `self.model_outputs`. The model returns exactly the keys listed there.
- A module that differentiates with respect to an input lists the key of the input in
  `self.required_derivatives`, as `Forces` lists the positions
  ([Derivatives](#derivatives)).
- A property per structure is a sum over `_idx_m` with as many rows as `_n_atoms`
  has, so that it also has the right shape on padded batches.

```{literalinclude} ../_examples/data_models_training_own_classes.py
:pyobject: SumHead
```

Because the modules run in order, a module can combine or differentiate what earlier
ones wrote. In the model below the network predicts a short-range energy and partial
charges. The Coulomb energy of the charges and a ZBL repulsion, a screened repulsion
of the nuclei at short distances, are output modules as well,
{class}`~schnetpack.model.Aggregation` sums the three terms, and `Forces`, the last
module, differentiates the sum.
{class}`~schnetpack.model.FilterShortRange` splits the pairs: the neighbor list is
built with the long cutoff, the representation sees the pairs within the short one,
and `EnergyCoulomb` reads all of them.

```python
cutoff, lr_cutoff, n = 5.0, 10.0, 128
model = spk.model.NeuralNetworkPotential(
    input_modules=[
        spk.model.PairwiseDistances(),
        spk.model.FilterShortRange(short_range_cutoff=cutoff),
    ],
    representation=spk.model.PaiNN(
        n_atom_basis=n,
        n_interactions=3,
        radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
    ),
    output_modules=[
        spk.model.Atomwise(n_in=n, output_key="energy_nn"),
        spk.model.DipoleMoment(n_in=n, return_charges=True),
        spk.model.EnergyCoulomb(
            energy_unit="eV",
            position_unit="Ang",
            coulomb_potential=spk.model.CoulombPotential(),
            output_key="energy_coulomb",
            cutoff=lr_cutoff,
        ),
        spk.model.ZBLRepulsionEnergy(
            energy_unit="eV", position_unit="Ang", output_key="energy_zbl"
        ),
        spk.model.Aggregation(
            keys=["energy_nn", "energy_coulomb", "energy_zbl"], output_key="energy"
        ),
        spk.model.Forces(),
    ],
)
# the neighbor list of the dataset: trn.MatScipyNeighborList(cutoff=lr_cutoff)
```

## ModelOutput, LossMask, TeacherWrapper

These three define what a training step compares. The arguments of `ModelOutput`, the
metric names and the shipped mask and teachers are in
[Reference: Training](../reference/training.md#task).

(design-modeloutput)=
### ModelOutput

A {class}`~schnetpack.objectives.ModelOutput` is one term of the loss.
`calculate_loss` and `AtomisticTask` call its `loss_fn` and its metrics with the
prediction and the target of its property, restricted to the rows that its masks keep.

A loss function of your own is a callable `loss_fn(prediction, target)` that returns
one number. On padded batches the loss must also give its value per entry, because
the padding rows are weighted with zero before the mean is taken. The convention is
that of torch's losses: an attribute `reduction` that is `"mean"`, and with
`reduction = "none"` a result with the shape of the prediction. `MSELoss`, `L1Loss`
and `HuberLoss` follow it, and so does this class:

```{literalinclude} ../_examples/data_models_training_own_classes.py
:pyobject: LogCoshLoss
```

A metric of your own is a `torchmetrics.Metric` whose `update(prediction, target)`
takes the same two tensors. `ModelOutput` keeps one copy of it for each of training,
validation and test.

{class}`~schnetpack.objectives.UnsupervisedModelOutput` is a term without a target,
for example a regularizer on predicted charges: its `loss_fn` gets the model output
alone. It takes no masks, and it raises an error on padded batches from a cache,
because it cannot leave the padding rows out.

(design-lossmask)=
### LossMask

A {class}`~schnetpack.objectives.LossMask` restricts which entries of an output enter
its loss and its metrics. `ModelOutput(masks=[...])` calls each mask with the targets.
The contract:

- `forward(targets)` returns one bool per row of the prediction, per atom or per
  structure: `True` for rows that count.
- `required_keys` names the batch keys that `forward` reads, so that `extract_targets`
  copies them before the model runs.

The masks of one output combine by logical AND, and a mask never changes the model
output itself. A mask that leaves atoms with very large reference forces out of the
force loss:

```{literalinclude} ../_examples/data_models_training_own_classes.py
:pyobject: MaxForceMask
```

It is used as
`spk.ModelOutput("forces", loss_fn, masks=[MaxForceMask(max_force=3.0)])`.

(design-teacherwrapper)=
### TeacherWrapper

In distillation a frozen teacher model supplies the targets of a student
([Response properties and distillation](../examples/response_distillation.md)). A
{class}`~schnetpack.train.TeacherWrapper` is called with the student's batch and
returns `teacher_energy`, `teacher_forces` and, given a random direction (the probe),
`teacher_curvature`, the teacher's Hessian along the probe, all in the student's units
and dtype. A teacher of your own subclasses it and writes two methods:

- `load()` returns the teacher. It is called at construction and after unpickling, so
  a checkpoint holds the settings of the wrapper and not the teacher.
- `teacher_output(inputs, create_graph)` returns
  `{"energy": (n_structures,), "forces": (n_atoms, 3)}` in the teacher's units.
  `inputs` is the batch in the teacher's units and dtype, with the neighbor list cut to
  the teacher's cutoff. With `create_graph=True` the forces must be differentiable with
  respect to `inputs["_positions"]`, for the curvature.

{class}`~schnetpack.train.Distillation` joins the teacher, the student and the loss
terms; `AtomisticTask(teacher=...)` uses it. In a loop of your own it replaces the two
calls that extract the targets and run the model. The teacher's energy is given
relative to its own offsets per element (`teacher_offsets()`, zeros unless a subclass
knows them), and `setup` writes the same offsets into the student's `AddOffsets`,
which therefore needs `add_atomrefs=True`. Below, `teacher` is a
{class}`~schnetpack.train.SchNetPackTeacher` made from the path of a model folder,
`model` is such a student, and the loaders are those of the plain loop:

```python
from schnetpack.train import Distillation

outputs = [
    spk.ModelOutput(
        "energy",
        torch.nn.MSELoss(),
        loss_weight=0.01,
        target_property=properties.teacher_energy,
    ),
    spk.ModelOutput(
        "forces",
        torch.nn.MSELoss(),
        loss_weight=0.99,
        target_property=properties.teacher_forces,
    ),
    spk.ModelOutput(
        properties.curvature,
        torch.nn.MSELoss(),
        loss_weight=0.1,
        target_property=properties.teacher_curvature,
    ),
]
distillation = Distillation(outputs, model, teacher)
distillation.setup(stats)  # the teacher's offsets and the statistics into the student

for epoch in range(n_epochs):
    model.train()
    for batch in train:
        pred, targets = distillation.step(batch)
        loss = spk.objectives.calculate_loss(outputs, pred, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    distillation.reset_probes()  # the same probes in every validation pass
    for batch in val:  # with autograd: the curvature is a derivative
        pred, targets = distillation.step(batch, train=False)
        val_loss = spk.objectives.calculate_loss(outputs, pred, targets)
```

`AtomisticTask` with a teacher raises an error on padded batches from a cache.
