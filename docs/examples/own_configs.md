# Your own configs

After this page your settings are in config files that `spk` finds: an experiment of
your own, a data option of your own, and a class of your own named in a config. You
need [The spk command](spk_command.md). The running example is `my_forcefield`, a
changed copy of the shipped experiment `forcefield`; each step ends with a call with
`--cfg job`, which prints the config without running anything. This job has no Python
half: in Python you build the objects yourself, as on
[Train a model on your data](train.py). The docs build runs none of the commands; the
outputs shown are from a run by hand.

## An experiment file of your own

An experiment file can start from a shipped experiment and change a few values. This
one goes to `configs/experiment/my_forcefield.yaml` below the folder you start
`spk train` in:

```{literalinclude} ../_examples/experiment/my_forcefield.yaml
:language: yaml
```

The first line, `# @package _global_`, places the keys of the file at the top of the
config, so `globals` and `data` here are the top-level keys of the same names. The
entry `forcefield` in `defaults` loads the shipped experiment first; the keys below
it change two values of the composed config, the cutoff of `forcefield` and the batch
size of its data option `custom`, and every other key keeps its value. The file is chosen by its name:

```bash
spk train experiment=my_forcefield data.dataset.datapath=my_data.db \
    data.num_train=0.8 data.num_val=0.1 --cfg job --package globals
```

`--package globals` prints only that part of the config:

```yaml
# @package globals
model_path: best_model
cutoff: 4.0
lr: 0.001
energy_key: energy
forces_key: forces
```

`spk train` looks for config files in the folder it is started in, in its subfolder
`configs/`, and in a folder given with `--config-dir`. Each of them has the layout of
the package's config folder `schnetpack/configs`: experiments in `experiment/`, data
options in `data/`, representations in `model/representation/`. The training recipes
in `benchmarks/` of the source repository are run this way, from a clone:

```bash
spk train --config-dir=benchmarks/configs experiment=painn_qm9_U0
```

## What overrides what

`train.yaml`, the config of `spk train`, builds the config from its defaults list:

```{literalinclude} ../../src/schnetpack/configs/train.yaml
:language: yaml
:start-at: "defaults:"
:end-before: "print_config"
```

A later entry overrides an earlier one. `experiment` comes last, so an experiment
overrides every group, and the command line overrides the experiment:
`data.batch_size=64` on the command line gives batches of 64, although `my_forcefield`
sets 32. `_self_` comes first, so every group overrides the keys written in
`train.yaml` itself. The groups and their options are listed in
[Reference: Training](../reference/training.md#config-groups).

A list is replaced as a whole. When a file gives `task.outputs` or
`model.output_modules`, it states every entry, also those it does not change. On the
command line an existing entry is changed through its index,
`task.outputs.1.loss_weight=0.9`, but no entry can be added:

```bash
spk train experiment=my_forcefield '+task.outputs.2={name: stress}' --cfg job
```

```text
Error merging override +task.outputs.2={name: stress}
list index out of range
    full_key: task.outputs[2]
    object_type=list
```

A third loss term therefore needs an experiment file that states all three entries
of `task.outputs`. For the stress one ships: `experiment=forcefield_stress`, used on
[Crystals with stress](crystals_stress.py).

## A data option of your own

A file in `configs/data/` is an option of the group `data`. This one fills in the
database, its units and the split sizes, which `data=custom` leaves open:

```{literalinclude} ../_examples/data/my_data.yaml
:language: yaml
```

It has no `@package` line: a file in `data/` is placed under the key `data`. Its
`defaults` entry `custom` loads the shipped option `data/custom.yaml` first, which
holds every key of the data module. The option is chosen with `data=my_data`; the
command line then needs no datapath and no split sizes:

```bash
spk train experiment=my_forcefield data=my_data --cfg job --package data
```

```yaml
# @package data
_target_: schnetpack.lightning.AtomsDataModule
dataset:
  _target_: schnetpack.data.ASEAtomsData
  datapath: my_data.db
  ...
  property_units:
    energy: kcal/mol
    forces: kcal/mol/Ang
  transforms:
  - _target_: schnetpack.transform.SubtractCenterOfMass
  - _target_: schnetpack.transform.MatScipyNeighborList
    cutoff: ${globals.cutoff}
  ...
batch_size: 32
num_train: 0.8
num_val: 0.1
...
```

The transforms and the batch size of 32 come from the experiment, which comes after
`data` in the defaults list. `spk train` stores the relative `datapath` in the run's
`config.yaml` as an absolute path, counted from the start folder. A representation,
an optimizer or a scheduler of your own is written the same way: a file
`configs/model/representation/small_painn.yaml` with `defaults: - painn` and
`n_atom_basis: 64` is chosen with `model/representation=small_painn`.

## Values used in several places

`globals` holds values that several groups read. `forcefield` sets `globals.cutoff`,
`globals.lr`, `globals.energy_key` and `globals.forces_key`, and the groups refer to
them as `${globals.cutoff}`, an *interpolation*: the value of another key, inserted
when the config is built. `cutoff: 4.0` in `my_forcefield` therefore reaches the
neighbor list, the radial basis and the cutoff function of the representation.
`--resolve` prints the config with the interpolations filled in: `globals.cutoff`
and the three keys that read it are 4.0.

```bash
spk train experiment=my_forcefield data=my_data --cfg job --resolve | grep "cutoff:"
```

```text
  cutoff: 4.0
      cutoff: 4.0
      cutoff: 4.0
      cutoff: 4.0
```

`${name:argument}` calls a function, a *resolver*, in place of reading a key. The
default name of a run folder is one: `run.id: ${uuid:1}` gives a new unique id. The
run's `config.yaml` keeps every `${...}` as written. The globals that each group reads
and the resolvers are listed in
[Reference: Training](../reference/training.md#top-level-keys-run-and-globals).

## A class of your own in a config

`_target_` takes any class that Python can import, a class of your own as well. Here
the energy head is `SumHead`, an output module in a package `mypkg` of your own, in
the file `mypkg/heads.py`:

```python
import schnetpack as spk
from torch import nn


@spk.register
class SumHead(nn.Module):
    def __init__(self, n_in: int, output_key: str): ...
```

{func}`@spk.register <schnetpack.register>` lets `spk train` save a model that
contains the class as a model folder. The body of the class and what an output
module must do are on
[Data, models and training](../design/data_models_training.md#output-module). An
experiment that puts `SumHead` in place of `Atomwise`, the shipped head, goes to
`configs/experiment/my_head.yaml`:

```{literalinclude} ../_examples/experiment/my_head.yaml
:language: yaml
```

`override /data: my_data` chooses a group option inside an experiment, as `data=` does
on the command line. `model.output_modules` is a list, so `Forces` is stated again.
The module must be importable where `spk train` runs: install your package, or put the
folder that holds `mypkg/` on `PYTHONPATH`:

```bash
PYTHONPATH=. spk train experiment=my_head run.id=head
```

The model folder `runs/head/best_model` names the class by its module path in
`hyperparameters.json`:

```json
{
  "_target_": "mypkg.heads.SumHead",
  "n_in": 128,
  "output_key": "energy"
}
```

`spk train` and `spk test` build the model from the run's `config.yaml`, so both work
with the same `PYTHONPATH`: `PYTHONPATH=. spk test run_dir=runs/head`. `spk predict`,
`spk md`, `spk sample` and `spk deploy` load the model folder and import only
SchNetPack, so they stop, also with `PYTHONPATH` set:

```text
ValueError: 'mypkg.heads.SumHead' is not a class a model file may name. The table holds the registered classes (@schnetpack.register) and torch.nn.SiLU, torch.nn.Embedding; a class of your own must be imported before the model is loaded.
```

Load such a model in Python after importing the module that defines the class:

```python
import mypkg.heads  # registers SumHead
import schnetpack as spk

model = spk.load_model("runs/head/best_model")
```

## Configs of spk md

`spk md`, `spk sample` and `spk evaluate` do not read the start folder or
`configs/`; `--config-dir` works for every command. A class of your own reaches
`spk md` through a config file: the `.hydra/config.yaml` that a run wrote, or the
output of `--cfg job`, saved as `my_md.yaml` with the entry of the class added. A
hook `PrintEnergy` of your own in `mypkg/hooks.py`, which prints the energy every
`every_n_steps` steps ([Dynamics](../design/dynamics.py) has the contract of a hook),
goes into the list `dynamics.simulation_hooks` of that file:

```yaml
dynamics:
  simulation_hooks:
  - _target_: mypkg.hooks.PrintEnergy
    every_n_steps: 5
```

```bash
PYTHONPATH=. spk md out=md_hook load_config=my_md.yaml
```

The same entry also works as a list override on the command line,
`'dynamics.simulation_hooks=[{_target_: mypkg.hooks.PrintEnergy, every_n_steps: 5}]'`.
A thermostat of your own goes into `dynamics.thermostat` the same way. How a run is
started from such a file is on
[Molecular dynamics and relaxation](molecular_dynamics.py). A group option of your
own, such as `my_md_configs/dynamics/thermostat/mine.yaml`, is found through
`--config-dir`:

```bash
spk md --config-dir=my_md_configs +dynamics/thermostat=mine ...
```

The `generative:` and `sample:` blocks of a generative experiment file are on
[A generative model part by part](generative_model.py#with-spk-the-blocks-of-the-preset).

## Next

- Every key, the globals each group reads, and the resolvers:
  [Reference: Training](../reference/training.md)
- An experiment with energies, forces and stress:
  [Crystals with stress](crystals_stress.py)
- An experiment file of a generative model:
  [A generative model part by part](generative_model.py)
- What a module of your own must do:
  [Data, models and training](../design/data_models_training.md)
- Every key of `spk md`: [Reference: Dynamics](../reference/dynamics.md)
