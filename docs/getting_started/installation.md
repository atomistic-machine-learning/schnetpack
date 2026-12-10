# Installation

After this page `import schnetpack` and `spk --help` work. You need Python 3.12 or
newer. The docs build runs nothing on this page.

## Requirements

| Package | Version |
| --- | --- |
| [Python](https://www.python.org/) | 3.12 or newer |
| [PyTorch](https://pytorch.org/) | 2.5 or newer |
| [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) | 2.6.1 or newer, below 3 |
| [NumPy](https://numpy.org/) | 2.0 or newer |
| [Hydra](https://hydra.cc/) | 1.3 or newer, below 2 |
| [ASE](https://ase-lib.org/) | 3.23 or newer |

pip installs these with SchNetPack, together with the smaller dependencies
(matscipy and vesin for neighbor lists, TensorBoard for logging, safetensors for
saved models, and others).

## PyTorch first

pip installs the PyTorch build that is the default on PyPI for your platform. For a
specific CUDA version, install PyTorch before SchNetPack with the command the
[PyTorch installation selector](https://pytorch.org/get-started/locally/) gives
you. pip keeps that build, since it meets the version above.

Check that PyTorch sees the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Install with pip

```bash
pip install --upgrade schnetpack
```

## Install from source

```bash
git clone https://github.com/atomistic-machine-learning/schnetpack.git
cd schnetpack
pip install .
```

## Install into a conda environment

Create an environment, install PyTorch into it as above, then SchNetPack with pip:

```bash
conda create -n schnetpack python=3.12
conda activate schnetpack
pip install --upgrade schnetpack
```

## Optional packages

Three of the extras matter for these docs: `rdkit` adds RDKit,
which scores generated molecules
([Generate molecules with the preset](../examples/generate_molecules.md));
`crystals` adds pymatgen and smact, which score generated crystals
([Conditional generation, atom types and crystals](../examples/conditional_generation.md));
`compile` raises PyTorch to 2.14 or newer, which compiled models need
([Reference: Training, Speed](../reference/training.md#speed)).

Several extras go into one install, separated by commas:

```bash
pip install "schnetpack[rdkit,crystals]"
```

TensorBoard comes with SchNetPack and is the default logger of `spk train`.
[Weights & Biases](https://wandb.ai/) and [Aim](https://github.com/aimhubio/aim)
are separate packages (`pip install wandb`, `pip install aim`); the table of loggers
is in [Reference: Training](../reference/training.md#logger).

## Check the installation

```bash
python -c "import schnetpack; print(schnetpack.__version__)"
spk --help
```

The first command prints the installed version, the second the commands of `spk`:

```text
usage: spk <command> key=value ...

commands: train, test, predict, sample, md, evaluate, convert, deploy

`spk <command> --help` prints the command's config.
```

## Next

- A first training run from the command line:
  [The spk command](../examples/spk_command.md)
- An editable install with the test, documentation and development extras:
  [Contributing](../project/contributing.md)
