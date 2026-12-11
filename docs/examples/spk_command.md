# The spk command

After this page you have run a shipped experiment on 1000 molecules of the QM9
dataset, changed it from the command line, and can read any `spk` command line in
these docs. The first command downloads QM9 and writes it into a database file of
about 300 MB. The docs build runs none of the commands on this page; the outputs
shown are from a run by hand.

## Train a shipped experiment

`spk train` puts the data and the runs below the folder it is started in, so start
in a folder of its own:

```bash
mkdir spk_workdir
cd spk_workdir
spk train experiment=qm9_atomwise \
    data.num_train=1000 data.num_val=100 data.num_test=100 \
    trainer.max_epochs=10 run.id=first_run
```

An *experiment* is a YAML file that fixes the data, the model and the loss for one
kind of training. The experiment `qm9_atomwise` trains PaiNN [^painn], a
message-passing neural network, on the energy $U_0$ (the internal energy at 0 K) of
QM9 [^qm9], a set of about 131,000 small organic molecules with computed properties.
The shipped experiments are listed in [Reference: Training](../reference/training.md).

Each of the other arguments sets one value of the experiment: train on 1000
molecules, validate on 100, test on 100, stop after 10 epochs, and name the run
`first_run`. Without them the experiment trains on 110,000 molecules until the
validation loss has not improved for 200 epochs.

The command prints the config of the run, downloads QM9 to `data/qm9.db` if the file
is not there, and trains, on a GPU when there is one; the command takes about three
minutes on a laptop GPU. A `UserWarning` that `path=./configs is not available` is
harmless: `spk train` also looks for configs of your own in `./configs`
([Your own configs](own_configs.md)), and there are none yet. At the end the command
tests the model with the lowest validation loss on the 100 test molecules:

```text
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃        Test metric        ┃       DataLoader 0        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│    test_energy_U0_mae     │    0.8165791034698486     │
│    test_energy_U0_rmse    │    1.0047672986984253     │
│         test_loss         │    1.0095573663711548     │
└───────────────────────────┴───────────────────────────┘
```

`mae` is the mean absolute error and `rmse` the root mean squared error, both in eV.
They are large because the run saw 1000 molecules for 10 epochs. Your numbers differ:
without `seed=`, every run draws a new seed.

## Reading a command line

Apart from the two flags of the next section, every argument after the command name
has one of the six forms below. They are the override syntax of
[Hydra](https://hydra.cc/), the configuration library that all eight `spk` commands
are built on, and they work the same for every command. Each example is an argument
to append to the first command; `experiment=qm9_atomwise` itself is of the third form.

| Form | What it does | Example, and what it changes |
|---|---|---|
| `key=value` | Sets one value; a dot goes into a nested key. | `data.batch_size=64`: batches of 64 molecules |
| `key=[a,b]`, `key={a: 1}` | Sets a list or a mapping; quote it for the shell. | `'data.dataset.load_properties=[energy_U0]'`: only this property is read from the database |
| `group=option` | Loads another file of a *config group*, a folder of YAML files that are alternatives for one part of the run. | `model/representation=schnet`: SchNet [^schnet] in place of PaiNN |
| `+group=option` | Adds a group that the run does not load by default. | `+data/sampler=stratified_property`: training molecules are drawn so that ten bins of the energy are equally likely |
| `+key=value` | Adds a key that the config does not have. | `+matmul_precision=high`: torch's precision of float32 matrix products |
| `~key` | Removes a key; quote it for the shell. | `'~callbacks.early_stopping'`: the run no longer stops early |

Several of them in one command give the first run again with SchNet, five of its
interaction blocks and a learning rate of 1e-4:

```bash
spk train experiment=qm9_atomwise \
    data.num_train=1000 data.num_val=100 data.num_test=100 \
    trainer.max_epochs=10 run.id=schnet_run \
    model/representation=schnet model.representation.n_interactions=5 globals.lr=1e-4
```

Two errors are worth knowing. A key or a group that the config does not have yet needs
the `+`; without it Hydra stops and names the form:

```text
Could not override 'matmul_precision'.
To append to your config use +matmul_precision=high
```

A misspelled group name gets the same advice, here for `model/representaton=schnet`:

```text
Could not override 'model/representaton'.
To append to your config use +model/representaton=schnet
```

Following it adds a key `model/representaton` that nothing reads, and the run trains
PaiNN without a warning. When Hydra proposes a `+`, check the spelling first.

## Check before a long run

`--cfg job` prints the config that the arguments give, without running anything:

```bash
spk train experiment=qm9_atomwise --cfg job
```

This is the part of the output for the representation:

```yaml
model:
  representation:
    radial_basis:
      _target_: schnetpack.nn.radial.GaussianRBF
      n_rbf: 20
      cutoff: ${globals.cutoff}
    _target_: schnetpack.model.PaiNN
    n_atom_basis: 128
    n_interactions: 3
    shared_interactions: false
    shared_filters: false
    cutoff_fn:
      _target_: schnetpack.nn.cutoff.CosineCutoff
      cutoff: ${globals.cutoff}
```

A block with a `_target_` describes one Python object: `_target_` names the class,
and the other keys are the arguments of its constructor. `${globals.cutoff}` stands
for the value of the key `globals.cutoff`, which is 5.0 here. The block above is this
call:

```python
import schnetpack as spk

representation = spk.model.PaiNN(
    n_atom_basis=128,
    n_interactions=3,
    shared_interactions=False,
    shared_filters=False,
    radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=5.0),
    cutoff_fn=spk.nn.CosineCutoff(cutoff=5.0),
)
```

Every config in these docs reads this way, which is why the example pages can show a
job with `spk` first and then with the same objects in Python.

`spk train --help` prints the config groups with their options, for example
`model/representation: field_schnet, painn, schnet, so3net`, and then the config.

## Folders and paths

`spk train` writes one folder per run, `runs/<run.id>` below the start folder;
without `run.id` the name is a new random id.

```bash
ls runs/first_run
```

```text
best_model   config.yaml  split_stats.npz  tensorboard        train.log
checkpoints  split.npz    splitting.lock   test_metrics.json
```

`config.yaml` is the config from above, and `best_model` is the trained model, stored
as a *model folder*. [Train a model on your data](train.py) goes through the files.

Starting `spk train` again with the `run.id` of an existing run folder continues that
run from its last checkpoint, with the settings of the new command line: repeat the
arguments, and raise `trainer.max_epochs` to train longer. `spk predict`, `spk md`,
`spk sample` and `spk deploy` take the trained model as `model_dir=`, which is a run
folder or a model folder: `model_dir=runs/first_run` and
`model_dir=runs/first_run/best_model` load the same model.

The benchmark datasets are downloaded to and read from `run.data_dir`, by default
`data` in the start folder. A database of your own is named with
`data.dataset.datapath`, and a relative path counts from the start folder.
`spk train` works inside the run folder, so give its other paths (`run.data_dir`,
`run.path`, `data.split_file`) as absolute paths; the other commands read relative
paths from the start folder.

## Watch the run and test it

TensorBoard is the default logger. It shows the curves of every run below `runs`
while they train, here the two runs of this page over their 100 training steps:

```bash
tensorboard --logdir=runs
```

```{image} spk_command_tensorboard.png
:alt: TensorBoard with the learning rate, the training loss and the validation errors of first_run and schnet_run
```

`spk test` tests the best checkpoint of a finished run on its test split again,
prints the table from above and rewrites `test_metrics.json` in the run folder:

```bash
spk test run_dir=runs/first_run
```

## The other commands

`spk predict` runs a model on every structure of a database and `spk deploy` compiles
it for LAMMPS; both are on
[Use a trained model: predict, ASE, LAMMPS](trained_model.md). `spk md` runs
molecular dynamics with a model
([Molecular dynamics and relaxation](molecular_dynamics.py)). `spk sample` draws
structures from a generative model and `spk evaluate` scores them
([Generate molecules with the preset](generate_molecules.md)). `spk convert` updates
the units and atom references stored in a database of an older SchNetPack version
([Coming from 2.x](../migrating/from_2x.md)).

## Next

- Write structures and reference values of your own into a database:
  [Your data as a database](database.py)
- Train a force field on it, with `spk` and in Python:
  [Train a model on your data](train.py)
- Keep your settings in experiment files:
  [Your own configs](own_configs.md)
- Every key of `spk train`, `spk test`, `spk predict` and `spk convert`:
  [Reference: Training](../reference/training.md)

[^qm9]: R. Ramakrishnan, P.O. Dral, M. Rupp, O.A. von Lilienfeld.
    [Quantum chemistry structures and properties of 134 kilo molecules](https://doi.org/10.1038/sdata.2014.22).
    Scientific Data **1**, 140022, 2014.

[^painn]: K.T. Schütt, O.T. Unke, M. Gastegger.
    [Equivariant message passing for the prediction of tensorial properties and molecular spectra](https://proceedings.mlr.press/v139/schutt21a.html).
    ICML 2021.

[^schnet]: K.T. Schütt, P.-J. Kindermans, H.E. Sauceda, S. Chmiela, A. Tkatchenko, K.-R. Müller.
    [SchNet: A continuous-filter convolutional neural network for modeling quantum interactions](https://papers.nips.cc/paper/6700-schnet-a-continuous-filter-convolutional-neural-network-for-modeling-quantum-interactions).
    Advances in Neural Information Processing Systems **30**, 992–1002, 2017.
