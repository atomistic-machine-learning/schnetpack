# Coming from 2.x

After this page you know what to change so that the code, configs, databases and saved
models you wrote for SchNetPack 2.x work with 3.0. Nothing on it is run by the docs
build. What 3.0 adds is listed under Highlights in the
[changelog](../project/changelog.md#highlights). Molecular dynamics with
`schnetpack.md` or `spkmd`, now `schnetpack.dynamics` and `spk md`, has its own page,
[Porting MD from 2.x](md.md).

## Code and configs

```{include} ../../CHANGELOG.md
:start-after: "### Migrating from 2.x"
:end-before: "<!-- docs: the page Coming from 2.x includes"
```

## Old databases

A database written by SchNetPack 2.x opens as it is: its distance unit, property
units and atom references are in its metadata, and
{class}`~schnetpack.data.ASEAtomsData` reads them. A database written by SchNetPack 1.0
needs its metadata updated first. `spk convert` changes the file in place, so back it
up before:

```bash
spk convert db=data.db distunit=Ang 'propunit={energy:kcal/mol,forces:kcal/mol/Ang}'
```

Old datasets of response properties, as FieldSchNet used them, also need
`expand_property_dims=[...]` with the names of those properties: each of them gets a
leading dimension in every row. What `spk convert` does with the old atom references,
and its other keys, are in [Reference: Training](../reference/training.md#spk-convert).

## Saved models

SchNetPack 2.x saved a trained model as one pickled file, `best_model`. SchNetPack 3.0
saves a model folder instead (see
[the files of a model folder](../reference/training.md#files-of-a-run-folder-and-of-a-model-folder)).

### Loading a pickled model

A path that is a file, not a folder, is a model pickled by SchNetPack 2.x or by an
earlier 3.0 development version. {func}`schnetpack.load_model` loads it through
{func}`schnetpack.utils.load_model`:

```python
import schnetpack as spk

model = spk.load_model("old_run/best_model", device="cpu")
```

{func}`~schnetpack.utils.load_model` maps the module paths that moved in 3.0
(`schnetpack.representation.*` and `schnetpack.atomistic.*`, now below
`schnetpack.model`) before unpickling, and updates the model step by step from the
version it was saved with. A model without a version tag is treated as 2.0.4, with a
warning. A plain `torch.load` of the file fails.

Unpickling runs code from the file: load only files you trust.

The commands and calculators that take a model path load a pickled file the same way:
`spk predict`, `spk md`, {class}`~schnetpack.dynamics.ForceCalculator` and
{class}`~schnetpack.interfaces.ase_interface.SpkCalculator`.

### Saving it as a model folder

A pickled model cannot be saved with {func}`schnetpack.save_model`: it carries no record
of its constructor arguments. Build the same model in Python, load the pickled model's
weights into it, and save that. This assumes you know how the model was built, for
example from the `config.yaml` of its run:

```python
import schnetpack as spk
import schnetpack.transform as trn

old = spk.load_model("old_run/best_model")

cutoff = 5.0
model = spk.model.NeuralNetworkPotential(
    representation=spk.model.PaiNN(
        n_atom_basis=128,
        n_interactions=3,
        radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
    ),
    input_modules=[spk.model.PairwiseDistances()],
    output_modules=[
        spk.model.Atomwise(n_in=128, output_key="energy"),
        spk.model.Forces(),
    ],
    postprocessors=[
        trn.CastTo64(),
        trn.AddOffsets("energy", add_mean=True, property_mean=old.postprocessors[1].mean),
    ],
)
model.load_state_dict(old.state_dict())
spk.save_model(model, "best_model_folder")
```

The arguments have to match the old model: `print(old)` shows its modules and sizes,
and the run's `config.yaml` its settings. `load_state_dict` names every weight that is
missing or has another shape. A 2.x model can store the mean of
{class}`~schnetpack.transform.AddOffsets` as a scalar; passing the old value as
`property_mean`, as above, gives the new model the same shape.

The new folder loads with `spk.load_model("best_model_folder")`, without unpickling.

## What cannot be converted

- **Training checkpoints.** Checkpoints that hold a pickled model, written by 2.x or an
  earlier 3.0 version, cannot be resumed or tested by `spk train` and `spk test`. Their
  `best_model` still loads as above.
- **LAMMPS packages.** The LAMMPS pair style of 3.0 runs only the packages that
  `spk deploy` writes, not the TorchScript files of 2.x's `spkdeploy`: deploy the model
  again, as [Use a trained model](../examples/trained_model.md) shows.
- **TorchScript.** 3.0 models are not scriptable with `torch.jit.script`: use
  `torch.compile` for speed and `spk deploy` (AOTInductor) for deployment.

## Next

- Each 2.x MD run in its 3.0 form: [Porting MD from 2.x](md.md)
- The arguments, folders and run files of `spk`: [The spk command](../examples/spk_command.md)
- A database of your own data: [Your data as a database](../examples/database.py)
- Predictions, ASE and LAMMPS with a trained model:
  [Use a trained model](../examples/trained_model.md)
- Every key of `spk convert` and `spk train`: [Reference: Training](../reference/training.md)
