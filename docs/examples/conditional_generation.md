# Conditional generation, atom types and crystals

After this page you can extend the model of
[A generative model part by part](generative_model.py) in three ways: sample molecules
toward a target property, generate the atom types next to the positions, and generate
crystals with their cell. The jobs need a GPU and the QM9 or MP-20 database, and the
crystals also `pip install "schnetpack[crystals]"`; the docs build runs none of the
code on this page. No experiment ships for any of the three:
the conditional model is an experiment file of your own on top of `qm9_diffusion`
([Your own configs](own_configs.md)), and atom types and crystals are written in Python
first, because no YAML for them ships and `spk sample` cannot sample a moving cell.

The Python code uses the position variable of the `qm9_diffusion` preset, as its
`generative:` block defines it:

```python
import torch

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.data import ASEAtomsData
from schnetpack.dynamics import (
    AncestralUpdate,
    DatasetStructures,
    FieldCalculator,
    KarrasGrid,
    Sampler,
)
from schnetpack.generative import (
    EpsParametrization,
    GaussianInterpolant,
    GaussianPrior,
    Variable,
    VELinear,
)

positions = Variable(
    name="positions",
    view=properties.R,
    per="atom",
    noising=GaussianInterpolant(
        VELinear(sigma_max=30.0, t_min=0.0), prior=GaussianPrior(std=30.0)
    ),
    parametrization=EpsParametrization(),
    output_key="eps_pred",
)
grid = KarrasGrid(t_min=0.01 / 30.0, rho=5.0)  # the preset's grid
compositions = ASEAtomsData("qm9.db", load_properties=[], transforms=[])


def write(key, value):
    """A transform that writes ``value`` into every structure of a batch under ``key``."""

    def transform(batch):
        n_structures = batch[properties.n_atoms].shape[0]
        batch[key] = torch.full((n_structures,), value)
        return batch

    return transform
```

## A target property: classifier-free guidance

A conditional model reads one number per structure, here the HOMO-LUMO gap `gap` (eV)
the molecule should have. It is trained with the condition removed for a share of the
training structures, so that one model learns the conditional and the unconditional
head. At sampling the two are mixed with the guidance scale $w$:

$$
\text{head}=(1+w)\,\text{head}_{\text{conditional}}-w\,\text{head}_{\text{unconditional}} .
$$

$w=0$ is the conditional model; $w>0$ moves further away from the unconditional head.
The theory is in
[generation §3.3](../generative/theory/generation.md#33-classifier-free-guidance).

### Training

The experiment file `configs/experiment/my_gap_diffusion.yaml`:

```yaml
# @package _global_
defaults:
  - qm9_diffusion
  - _self_

run:
  experiment: my_gap_diffusion

data:
  dataset:
    load_properties: [gap]  # the condition is read from the database
  batch_transforms:  # a list is replaced as a whole: the preset's Diffuse comes first
    - _target_: schnetpack.generative.Diffuse
      _convert_: all
      variables:
        - ${generative.positions}
      t_sampler:
        _target_: schnetpack.generative.LogNormalTimes
        process: ${generative.noising}
        mean: -4.101197327
        std: 1.2
    - _target_: schnetpack.generative.DropCondition
      key: gap
      p: 0.1
    - _target_: schnetpack.transform.CastTo32

model:
  representation:
    electronic_embeddings:
      - _target_: schnetpack.nn.ConditionEmbedding
        property_key: gap
        num_features: ${globals.n_atom_basis}
        mean: ???  # mean of the gap over the training data
        std: ???  # its standard deviation
```

- {class}`~schnetpack.generative.DropCondition` replaces the gap of a structure by NaN
  with probability `p`; NaN means "no condition". It draws anew on every batch, so it
  goes among the batch transforms and not among the dataset's transforms, whose result
  the cache keeps.
- {class}`~schnetpack.nn.ConditionEmbedding` standardizes the gap with `mean` and
  `std`, passes it and a flag that says whether it is given through one linear layer,
  and adds the result to the embedding of every atom. It goes into the
  `electronic_embeddings` of SchNet, PaiNN or SO3net.

{func}`~schnetpack.data.calculate_stats` gives the two numbers. `data=qm9` loads the
gap in eV, while the database stores it in Hartree, so the statistics need the same
`property_units`:

```python
from schnetpack.data import calculate_stats

dataset = ASEAtomsData("qm9.db", load_properties=["gap"], property_units={"gap": "eV"})
mean, std = calculate_stats(dataset, {"gap": False})["gap"]
print(float(mean), float(std))
```

These are the statistics of the whole database. The two numbers only scale the input of
the embedding, so the training rows alone are not needed; with a split file at hand,
`indices=` restricts the computation to its `train_idx`.

Write them into the file and train:

```bash
spk train experiment=my_gap_diffusion
```

The embedding is linear in the standardized gap, so a requested gap far outside the
training values can give very large outputs; request values inside the training range.

In Python the same two pieces go into the model and the batch transforms of
[A generative model part by part](generative_model.py), whose dataset then loads the gap
in eV (`load_properties=["gap"], property_units={"gap": "eV"}`):

```python
from schnetpack.generative import DropCondition
from schnetpack.nn import ConditionEmbedding

representation = spk.model.PaiNN(
    ...,
    electronic_embeddings=[
        ConditionEmbedding(
            "gap", num_features=n_atom_basis, mean=float(mean), std=float(std)
        )
    ],
)
batch_transforms = [diffuse, DropCondition("gap", p=0.1), trn.CastTo32()]
```

### Sampling

```bash
spk sample model_dir=runs/<run id> 'sample.condition={gap: 4.8}' sample.cfg_scale=2.0
```

`sample.condition` writes the gap into every structure and `sample.cfg_scale` is $w$;
both keys are in
[Reference: Generation](../reference/generation.md#conditioning-and-guidance). A scale
other than 0 doubles the model calls.

In Python the {class}`~schnetpack.dynamics.FieldCalculator` mixes the two heads; it
calls the model a second time with the keys in `condition_keys` set to NaN:

```python
model = spk.load_model("runs/<run id>", device="cuda")
sampler = Sampler(
    FieldCalculator(model, device="cuda", cfg_scale=2.0, condition_keys=["gap"]),
    [AncestralUpdate(positions)],
    start=[positions],
    grid=grid,
    structures=DatasetStructures(
        compositions,
        transforms=[trn.AllToAllNeighborList(), trn.CastTo32(), write("gap", 4.8)],
    ),
)
batch = sampler.sample(n_samples=500, n_steps=64)
```

## A target property from a second model: classifier guidance

A model trained without a condition can be steered by a second model that predicts the
property. {class}`~schnetpack.dynamics.ClassifierGuidance` returns the gradient of a
Gaussian log-likelihood of the target $y$ around the prediction,

$$
G=-\tfrac12\,\nabla_R\big(\text{model}(x_t,t)-y\big)^2 ,
$$

and the update of the positions adds `weight` times $G$ to the field it steps on; the
unit of the weight and the field of each update are in
[Reference: Generation](../reference/generation.md#conditioning-and-guidance). The
theory is in [generation §3.2](../generative/theory/generation.md#32-guidance).

The property model sees the structure as the sampler holds it, noised and with its
time. It is therefore trained on noised structures of the same noising
({class}`~schnetpack.generative.Diffuse` among its batch transforms) with a time input
such as {class}`~schnetpack.model.TimeConditioning` in front of its
{class}`~schnetpack.model.Atomwise` head. The term differentiates it by the positions:
it computes its pair vectors from them ({class}`~schnetpack.model.PairwiseDistances`),
and is passed uncompiled, on the sampler's device.

The target goes into the batch through `sample.condition`, and the term into the
`guidance` list of the update:

```bash
spk sample model_dir=runs/<run id> \
    'sample.condition={gap_target: 4.8}' \
    'sample.updates.positions={_target_: schnetpack.dynamics.SDEUpdate, _partial_: true, guidance: [{_target_: schnetpack.dynamics.ClassifierGuidance, model: {_target_: schnetpack.load_model, path: <predictor folder>}, output_key: gap, target_key: gap_target, weight: 4.0}]}'
```

In Python:

```python
from schnetpack.dynamics import ClassifierGuidance, SDEUpdate

model = spk.load_model("runs/<run id>", device="cuda")  # a qm9_diffusion run
predictor = spk.load_model("<predictor folder>", device="cuda")
guidance = ClassifierGuidance(
    predictor, output_key="gap", target_key="gap_target", weight=4.0  # 1/eV^2
)
sampler = Sampler(
    FieldCalculator(model, device="cuda"),
    [SDEUpdate(positions, guidance=[guidance])],
    start=[positions],
    grid=grid,
    structures=DatasetStructures(
        compositions,
        transforms=[
            trn.AllToAllNeighborList(),
            trn.CastTo32(),
            write("gap_target", 4.8),
        ],
    ),
)
batch = sampler.sample(n_samples=500, n_steps=256)
```

A weight that is too large breaks single structures, with atoms on top of each other or
flung far away: compare a few weights by the validity of their samples. The two kinds
of guidance combine: a conditional model can be sampled with `sample.cfg_scale` and a
classifier term at once.

## Atom types next to the positions

A model that generates the atom types has a second variable. Types are noised by
masking: each atom keeps its type with probability $a(t)$ and is masked otherwise. A
masked atom has the type $Z=0$ ({data}`~schnetpack.generative.MASK`), which no element
has; at $t=1$ every atom is masked, and sampling starts there.

```python
from schnetpack.generative import (
    FlowMatching,
    LogitsParametrization,
    MaskedTypeWeight,
    MaskNoising,
)

T = 1000  # the number of sampling steps the loss weight is set for

types = Variable(
    name="types",
    view=properties.Z,
    per="atom",
    noising=MaskNoising(FlowMatching(t_min=1.0 / T, t_max=1.0)),
    parametrization=LogitsParametrization(),
    weight=MaskedTypeWeight(n_steps=T),
    output_key="type_logits",
)
```

- With {class}`~schnetpack.generative.FlowMatching` the probability to keep a type is
  $a(t)=1-t$.
- {class}`~schnetpack.generative.LogitsParametrization` reads the head as logits, one
  per atomic number, and its loss is a cross-entropy over the masked atoms. Its
  `n_classes` has to cover every $Z$ of the data
  ([Reference: Generation](../reference/generation.md#variables-that-ship)).
- {class}`~schnetpack.generative.MaskedTypeWeight` weighs a masked atom by the weight of
  one reverse step of a $T$-step sampler and a revealed one by 0
  ([variables §4.3](../generative/theory/variables.md#43-loss)). Its `n_steps` $=T$
  and the schedule's `t_min` $=1/T$ belong together.

The representations embed the atomic number with a table that has a row for $Z=0$, so
the mask is a type of its own and the model needs no change. The head returns one logit
per class and atom: an {class}`~schnetpack.model.Atomwise` without aggregation, added
to the `output_modules` of the model next to the position head:

```python
type_head = spk.model.Atomwise(
    n_in=n_atom_basis,
    n_out=101,  # the parametrization's n_classes
    aggregation_mode=None,
    output_key="type_logits",
    per_atom_output_key="type_logits",
)
```

Both variables go into one {class}`~schnetpack.generative.Diffuse`, and the task gets
one {class}`~schnetpack.generative.VariableOutput` per variable:

```python
from schnetpack.generative import Diffuse, VariableOutput

dataset_transforms = [trn.SubtractCenterOfGeometry(), trn.AllToAllNeighborList()]
batch_transforms = [Diffuse([types, positions]), trn.CastTo32()]
outputs = [
    VariableOutput(positions, loss_weight=1.0),
    VariableOutput(types, loss_weight=1.0),
]
```

The two losses have different scales. Log both on the validation split and set the
`loss_weight` of each from there;
[variables §4.3](../generative/theory/variables.md#43-loss) gives the factors of GEODE
as a starting point.

### Sampling types and positions

Masked types are stepped by {class}`~schnetpack.dynamics.AncestralUpdate`, which reveals
each masked atom with the probability of the step and draws its type from the head;
revealed types stay. The sampler starts from compositions without types:

```python
from schnetpack.dynamics import StatisticsStructures

model = spk.load_model("<model folder>", device="cuda")  # with both heads
qm9_elements = (1, 6, 7, 8, 9)
other_elements = [z for z in range(1, 101) if z not in qm9_elements]
sampler = Sampler(
    FieldCalculator(model, device="cuda", neighbor_list=trn.AllToAllNeighborList()),
    [
        AncestralUpdate(positions),
        AncestralUpdate(types, excluded=other_elements),
    ],
    start=[types, positions],
    structures=StatisticsStructures.from_dataset(compositions, atom_types=False),
)
batch = sampler.sample(n_samples=1000, n_steps=1000)
```

- {class}`~schnetpack.dynamics.StatisticsStructures` with `atom_types=False` draws the
  numbers of atoms from the dataset and no types; the types' prior masks every atom. It
  gives no neighbor list, so the calculator builds the all-pairs list on every call.
- `excluded` lists classes that are never drawn, here every element outside QM9.
- Without a `grid` the sampler ends at the largest `t_min` of the variables, here the
  types' one, which a masked variable has to reach
  ([time grids](../reference/generation.md#time-grids)).

A model folder whose `sample:` block has no update for the types gets one on the
command line of `spk sample`; the `+` adds the key:

```bash
spk sample model_dir=<model folder> db=qm9.db \
    '+sample.updates.types={_target_: schnetpack.dynamics.AncestralUpdate, _partial_: true}'
```

## One time per variable

Above, both variables are noised at one shared time. A time sampler that returns one
column per variable, such as {class}`~schnetpack.generative.IndependentTimes`, gives
each variable its own time; what changes is listed under
[Generative models, conventions](../design/generative.md#conventions). For the
positions and the types of a molecule, in an experiment file whose `generative:` block
also holds `types` (the Python variable above, written in the form of the preset's
`positions`):

```yaml
data:
  batch_transforms:
    - _target_: schnetpack.generative.Diffuse
      _convert_: all
      variables:
        - ${generative.positions}
        - ${generative.types}
      t_sampler:
        _target_: schnetpack.generative.IndependentTimes
        samplers:
          - _target_: schnetpack.generative.LogNormalTimes
            process: ${generative.positions.noising}
            mean: -4.101197327
            std: 1.2
          - _target_: schnetpack.generative.UniformTimes
            process: ${generative.types.noising}
    - _target_: schnetpack.transform.CastTo32

model:
  output_modules:  # one time input per variable, then the two heads
    - _target_: schnetpack.model.TimeConditioning
      n_atom_basis: ${globals.n_atom_basis}
      condition_key: t_positions
    - _target_: schnetpack.model.TimeConditioning
      n_atom_basis: ${globals.n_atom_basis}
      condition_key: t_types
    # ... the position head of the preset and the type head above

sample:
  updates:
    types:
      _target_: schnetpack.dynamics.AncestralUpdate
      _partial_: true
  grids:  # one grid per variable, all with the same number of steps
    positions:
      _target_: schnetpack.dynamics.KarrasGrid
      t_min: 0.0003333333333333333
      rho: 5.0
    types:
      _target_: schnetpack.dynamics.UniformGrid
      t_start: 1.0
      t_end: 0.0
```

`Diffuse` then writes the times `t_positions` and `t_types` and no shared `t`, and
`spk sample` reads the grids from the model folder. In Python `Diffuse` takes the time
sampler, and the sampler takes the grids as a dict by variable name:

```python
from schnetpack.dynamics import UniformGrid
from schnetpack.generative import IndependentTimes, LogNormalTimes, UniformTimes

diffuse = Diffuse(
    [positions, types],
    t_sampler=IndependentTimes(
        [
            LogNormalTimes(positions.noising, mean=-4.101197327, std=1.2),
            UniformTimes(types.noising),
        ]
    ),
)
model = spk.load_model("runs/<run id>", device="cuda")
sampler = Sampler(
    FieldCalculator(model, device="cuda", neighbor_list=trn.AllToAllNeighborList()),
    [AncestralUpdate(positions), AncestralUpdate(types)],
    start=[types, positions],
    grid={"positions": grid, "types": UniformGrid(t_start=1.0, t_end=0.0)},
    structures=StatisticsStructures.from_dataset(compositions, atom_types=False),
)
```

The theory is in [time §5](../generative/theory/time.md#5-one-time-per-variable).

## Crystals

A crystal model generates three variables: the cell, the atom types and the positions,
which are periodic in the cell. The types are the variable of the previous section.

### Data and variables

Every cell is reduced to its Niggli cell once, in the dataset's transforms, and the
atoms are wrapped into it. MP-20 ({class}`~schnetpack.datasets.MP20`) stores its
published split in the database's metadata, in the order train, validation, test. The
cell variable standardizes the six cell parameters with statistics of the training
cells, which {func}`~schnetpack.utils.cell.cell_statistics` takes from the reduced cells
and the numbers of atoms:

```python
from schnetpack.datasets import MP20
from schnetpack.generative import CellParameters
from schnetpack.utils.cell import cell_statistics

dataset = MP20(
    "mp20.db",
    load_properties=[],
    transforms=[trn.NiggliReduce(), trn.WrapPositions()],
)
train_idx = dataset.metadata["splits"]["train"][0]
cells = torch.cat([dataset[i][properties.cell] for i in train_idx])
n_atoms = torch.cat([dataset[i][properties.n_atoms] for i in train_idx])
cell_view = CellParameters(**cell_statistics(cells, n_atoms))
```

{class}`~schnetpack.generative.CellParameters` narrows the prior by `shrink`, so that a
noisy cell never has a length near zero or a degenerate angle
([variables §5.1](../generative/theory/variables.md#51-cell-parameters)).

```python
from schnetpack.generative import (
    VE,
    PeriodicGaussianInterpolant,
    PeriodicPositions,
    SNRWeight,
    VPCosine,
    X0Parametrization,
)

cell_schedule = VPCosine(t_min=1e-3)
cell = Variable(
    name="cell",
    view=cell_view,
    per="structure",
    noising=GaussianInterpolant(
        cell_schedule,
        # one row of six standardized parameters per structure, under a key the
        # batch does not hold
        prior=GaussianPrior(
            std=1.0, centered=False, key="cell_y", per="structure", dim=6
        ),
    ),
    parametrization=X0Parametrization(),
    weight=SNRWeight(),
    output_key="cell_x0",
)
positions = Variable(
    name="positions",
    view=PeriodicPositions(),
    per="atom",
    noising=PeriodicGaussianInterpolant(VE(sigma_min=0.01, sigma_max=10.0)),
    parametrization=EpsParametrization(),
    output_key="eps_R",
)
```

- The cell is noised on a variance-preserving schedule with a unit prior. Its head
  predicts the clean parameters, and {class}`~schnetpack.generative.SNRWeight`,
  $a^2/\sigma^2$, gives that x0 loss the scale of a noise loss
  ([variables §5.3](../generative/theory/variables.md#53-head-and-loss)).
- {class}`~schnetpack.generative.PeriodicPositions` writes the positions wrapped into
  the cell. {class}`~schnetpack.generative.PeriodicGaussianInterpolant` adds the noise
  in the cell and wraps it; it needs a variance-exploding schedule ($a=1$), since a
  crystal has no origin to contract toward
  ([variables §5.4](../generative/theory/variables.md#54-periodic-positions)).

### Model and training

The cell head deforms the noisy cell into the clean one with a symmetric strain $S$ per
structure, $L_0=L_t\,(1-S)^\top$. {class}`~schnetpack.model.PairwiseTensor` predicts $S$
from the directions between neighbors, and {class}`~schnetpack.model.CellDeformation`
applies it and returns the standardized parameters of the deformed cell through the
cell's view:

```python
cutoff, n_atom_basis = 5.0, 128

model = spk.model.NeuralNetworkPotential(
    representation=spk.model.PaiNN(
        n_atom_basis=n_atom_basis,
        n_interactions=3,
        radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
        electronic_embeddings=[spk.nn.TimeEmbedding(n_atom_basis)],
    ),
    input_modules=[spk.model.PairwiseDistances()],
    output_modules=[
        spk.model.AtomwiseVector(n_in=n_atom_basis, output_key="eps_R"),
        spk.model.Atomwise(
            n_in=n_atom_basis,
            n_out=101,
            aggregation_mode=None,
            output_key="type_logits",
            per_atom_output_key="type_logits",
        ),
        spk.model.PairwiseTensor(
            n_in=n_atom_basis,
            radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
            cutoff_fn=spk.nn.CosineCutoff(cutoff),
            output_key="strain",
        ),
        spk.model.CellDeformation(
            cell_view, strain_key="strain", output_key="cell_x0", schedule=cell_schedule
        ),
    ],
)
```

- {class}`~schnetpack.nn.TimeEmbedding` adds the time to the atom embeddings, so the
  interactions and every head see it.
- The arguments of the two cell modules are in
  [Reference: Generation](../reference/generation.md#variables-that-ship). With one
  time per variable `CellDeformation` reads `time_key="t_cell"`, and each variable
  gets a `TimeEmbedding` of its own (`key="t_cell"` and so on).

The cell comes first in {class}`~schnetpack.generative.Diffuse`
([conventions](../design/generative.md#conventions)). The noise moves the atoms and the
cell, so the neighbor list is built after it, on every batch, with
{class}`~schnetpack.transform.BatchCutoffNeighborList`. The data module selects the
published split as `spk train data=mp20` does:

```python
from schnetpack.data.splitting import SubsamplePartitions
from schnetpack.lightning import AtomsDataModule

datamodule = AtomsDataModule(
    dataset,
    batch_size=256,
    num_train=27136,
    num_val=9047,
    num_test=9046,
    splitting=SubsamplePartitions(["train", "val", "test"], split_id=0),
    batch_transforms=[
        Diffuse([cell, types, positions]),
        trn.BatchCutoffNeighborList(cutoff),
        trn.CastTo32(),
    ],
)
outputs = [VariableOutput(v) for v in (cell, types, positions)]
```

The task and the trainer are those of
[A generative model part by part](generative_model.py), except the checkpoint:
`spk.save_model` cannot write a `CellParameters` view yet, so a crystal model cannot be
saved as a model folder. Use Lightning's own
`pytorch_lightning.callbacks.ModelCheckpoint`, which keeps checkpoint files only, and
sample the trained `model` in the same session.

### Sampling with a moving cell

The cell changes at every step and the atoms with it, so the calculator rebuilds the
neighbor list at every model call with its `neighbor_list`:

```python
import ase.io

from schnetpack.interfaces.ase_interface import batch_to_atoms

calculator = FieldCalculator(
    model, device="cuda", neighbor_list=trn.BatchCutoffNeighborList(cutoff)
)
sampler = Sampler(
    calculator,
    [
        AncestralUpdate(positions, noise="reverse_diffusion"),
        AncestralUpdate(cell),
        AncestralUpdate(types),
    ],
    start=[cell, types, positions],
    structures=StatisticsStructures.from_dataset(dataset, atom_types=False, pbc=True),
)
batch = sampler.sample(n_samples=1000, n_steps=1000)
crystals = batch_to_atoms({key: value.detach().cpu() for key, value in batch.items()})
ase.io.write("crystals.db", crystals)
```

- `start` is the order in which the priors are drawn, the cell first, as in `Diffuse`.
- The updates write their new values in list order.
- `noise="reverse_diffusion"` draws the position noise with the standard deviation
  $\sqrt{\sigma_t^2-\sigma_s^2}$ of the reverse diffusion instead of the posterior's,
  as GEODE does ([variables §5.5](../generative/theory/variables.md#55-sampling)).
- `StatisticsStructures(..., pbc=True)` gives periodic structures without a cell; the
  cell variable writes it.

`spk sample` builds the neighbor list once and keeps it for every step, so a crystal
model, whose cell moves, is sampled in Python.

### Scoring the crystals

`spk evaluate` scores a database of periodic structures as crystals (it needs
`pip install "schnetpack[crystals]"`). With `known=` it adds the novelty against the
training and validation crystals of the split that `split=` names (here the one the
data module wrote):

```bash
spk evaluate dbs=crystals.db known=mp20.db split=split.npz
```

With a calculator, a model folder that predicts stress, the valid crystals are first
relaxed, cell and positions, and the scores are those of the relaxed crystals; the
relaxed crystals go to `relaxed/crystals.db` next to the database:

```bash
spk evaluate dbs=crystals.db known=mp20.db split=split.npz \
    'calculator={_target_: schnetpack.dynamics.ForceCalculator, model: <model folder>, stress_key: stress, device: cuda, neighbor_list: {_target_: schnetpack.dynamics.BatchNeighborList, neighbor_list: {_target_: schnetpack.transform.MatScipyNeighborList, cutoff: 6.0}}}'
```

The entries of `eval.json`, the keys for stability and crystal structure prediction,
and the Python functions behind each metric are in
[Reference: Generation](../reference/generation.md#spk-evaluate-and-metrics).

## Next

- [Reference: Generation](../reference/generation.md): the variables, updates, grids
  and metrics that ship, and every key of `spk sample` and `spk evaluate`.
- [Theory: several variables](../generative/theory/variables.md): masking, the cell
  parameters and periodic noise.
- [Generative models](../design/generative.md): how a variable is built and how to write
  parts of your own.
- [Dynamics](../design/dynamics.py): a guidance term of your own.
- [Benchmark datasets](../reference/datasets.md): MP-20 and QM9.
