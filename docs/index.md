# SchNetPack

```{div} sd-text-left sd-font-italic
Neural networks for atomistic systems
```

---

SchNetPack is a toolbox for developing and applying deep neural networks for
molecules and materials. It trains atomistic networks such as SchNet, PaiNN and
SO3net on energies, forces and other quantum-chemical properties, runs molecular
dynamics and relaxations with the trained models, and trains diffusion and
flow-matching models that generate new structures.

```bash
pip install --upgrade schnetpack
mkdir spk_workdir && cd spk_workdir
spk train experiment=qm9_atomwise
```

The last command downloads the QM9 dataset of small organic molecules into `data/`
and trains a model on their energies, in a new folder under `runs/`.
[Installation](getting_started/installation.md) covers CUDA builds of PyTorch,
installing from source and the optional extras.

## The basic path

Six pages in reading order. Each one does a single job from start to end, and this
is what you have after it:

1. [Installation](getting_started/installation.md): `import schnetpack` and
   `spk --help` work.
2. [The spk command](examples/spk_command.md): a first training run of a shipped
   experiment on 1000 QM9 molecules, changed from the command line.
3. [Your data as a database](examples/database.py): your structures in an ASE
   database with their energies, forces and units.
4. [Train a model on your data](examples/train.py): a force field, which is a model
   trained on energies and forces, and its errors on a test set.
5. [Molecular dynamics and relaxation](examples/molecular_dynamics.py): a
   simulation at constant temperature with a trained model, its trajectory, and a
   batch of relaxed structures.
6. [Generate molecules with the preset](examples/generate_molecules.md): a
   diffusion model trained on QM9, molecules sampled from it, and their validity
   and uniqueness.

The `spk` command with its YAML files and Python are two spellings of the same
classes: a config block names a class and its constructor arguments. Pages 4 to 6 do
their job with `spk` first and then with the same objects in Python. Pages 3 to 5
are executed on a CPU when these docs are built; pages 2 and 6 download QM9, and
page 6 needs a GPU.

## Beyond the basic path

- **More examples** take one further job each. Training:
  [Your own configs](examples/own_configs.md),
  [Crystals with stress](examples/crystals_stress.py),
  [Response properties and distillation](examples/response_distillation.md).
  Using a model: [Ensembles and uncertainty](examples/ensembles.py),
  [Use a trained model: predict, ASE, LAMMPS](examples/trained_model.md).
  Generating: [A generative model part by part](examples/generative_model.py),
  [Conditional generation, atom types and crystals](examples/conditional_generation.md).
- **Design and theory** is for readers who replace a class or do methods research:
  [How SchNetPack fits together](design/architecture.md) is the map, then one page
  per subsystem, [Data, models and training](design/data_models_training.md),
  [Dynamics](design/dynamics.py) and [Generative models](design/generative.md),
  and the derivations in
  [Theory of generative models](generative/overview.md).
- **From 2.x**: SchNetPack 3 reorganizes the package.
  [Coming from 2.x](migrating/from_2x.md) says what changes for code, configs,
  datasets and saved models; [Porting MD from 2.x](migrating/md.md) does the same
  for molecular dynamics.

The tables of settings and `spk` keys are on the reference pages
[Training](reference/training.md), [Dynamics](reference/dynamics.md) and
[Generation](reference/generation.md). If you use SchNetPack in your research,
please cite the papers listed on [Citing](project/citing.md).

```{toctree}
:hidden:
:caption: "Examples: the basic path"

Installation <getting_started/installation>
The spk command <examples/spk_command>
Your data as a database <examples/database>
Train a model on your data <examples/train>
Molecular dynamics and relaxation <examples/molecular_dynamics>
Generate molecules with the preset <examples/generate_molecules>
```

```{toctree}
:hidden:
:caption: More examples

Your own configs <examples/own_configs>
Crystals with stress <examples/crystals_stress>
Ensembles and uncertainty <examples/ensembles>
Use a trained model: predict, ASE, LAMMPS <examples/trained_model>
Response properties and distillation <examples/response_distillation>
A generative model part by part <examples/generative_model>
Conditional generation, atom types and crystals <examples/conditional_generation>
```

```{toctree}
:hidden:
:caption: Design and theory

How SchNetPack fits together <design/architecture>
Data, models and training <design/data_models_training>
Dynamics <design/dynamics>
Generative models <design/generative>
Theory of generative models <generative/overview>
```

```{toctree}
:hidden:
:caption: Reference

Training <reference/training>
Dynamics <reference/dynamics>
Generation <reference/generation>
Benchmark datasets <reference/datasets>
Batch keys and units <reference/batch_keys>
Glossary <reference/glossary>
API <api/index>
```

```{toctree}
:hidden:
:caption: From 2.x and project

Coming from 2.x <migrating/from_2x>
Porting MD from 2.x <migrating/md>
Changelog <project/changelog>
Citing <project/citing>
Contributing <project/contributing>
```
