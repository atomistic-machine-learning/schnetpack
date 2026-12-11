# Generate molecules with the preset

After this page you have trained the shipped QM9 diffusion preset, sampled 1000
molecules with it and know how many of them are valid and how many are distinct. The
commands are meant for a GPU and need the QM9 download and RDKit
(`pip install "schnetpack[rdkit]"`); the docs build runs none of them. The outputs
shown come from one run of the preset with SchNetPack at commit 3a9710e1 on an NVIDIA
A100 GPU. [A generative model part by part](generative_model.py) runs the same three
steps on a small stand-in on a CPU while the docs are built.

## The preset

The preset `qm9_diffusion` generates the positions of a molecule's atoms, given its
atom types and their number. Training adds Gaussian noise to the centered positions of
a QM9 molecule, with a noise scale that grows in proportion to the time $t$ up to 30 Å
at $t = 1$ ([Theory: Noising](../generative/theory/noising.md)). A PaiNN network whose
atom features depend on $t$ learns to predict that noise for every atom. To generate a
molecule, the sampler draws its positions from a Gaussian with a standard deviation of
30 Å and takes 64 steps down to a noise of 0.01 Å. Each step removes part of the noise
that the network predicts and adds back a smaller amount of fresh noise.

## With spk

### Train

```bash
spk train experiment=qm9_diffusion run.id=qm9_diffusion seed=0
```

On first use, `spk train` downloads QM9 into `data/` below the folder you started
from. `run.id` names the run folder and `seed` fixes the split and the start weights.
On a GPU, append the four switches of the fast route
([Speed](../reference/training.md#speed)):
`data.cache=true task.compile=true task.cuda_graph=true task.optimizer_args.fused=true`.

Training ends when the validation loss has not improved for 200 epochs. The run behind
the outputs on this page was stopped earlier, by the time limit
`+trainer.max_time={minutes:80}`, after 174 epochs; its last epoch had the lowest
validation loss so far, so the model was still improving, and a run to the end gives
other numbers.

The run folder `runs/qm9_diffusion` holds the model folder `best_model`. Next to the
network, its `hyperparameters.json` holds two blocks of the experiment: `generative:`,
which defines the generated variable, and `sample:`, the sampler settings of the
preset. A model folder alone also needs the compositions to sample, as `db=`, and a
seed, as `sample.seed=`; the run folder supplies both, from its test split and its
training seed.

### Sample

```bash
spk sample model_dir=runs/qm9_diffusion
```

The command

1. reads the `generative:` and `sample:` blocks from `best_model`;
2. draws 1000 compositions (atom types and numbers of atoms) at random from the test
   split of the run, or from an ASE database given as `db=`;
3. draws the positions of their atoms from the 30 Å Gaussian and takes the 64 steps,
   1000 molecules per batch, on the GPU when there is one;
4. writes the molecules to `runs/qm9_diffusion/samples/steps64_seed0.db`, named after
   the number of steps and the seed, which is the training seed unless `sample.seed`
   gives another.

On the A100, the 1000 molecules took 9.9 s. Every row of the db is one molecule with
its atom types, positions, cell and periodic boundary conditions; `row.toatoms()`
turns it into ASE `Atoms`:

```python
from ase.db import connect

with connect("runs/qm9_diffusion/samples/steps64_seed0.db") as db:
    row = db.get(id=1)
    print(row.formula, row.natoms, row.pbc)
```

```text
C5H7NO3 16 [False False False]
```

The db's metadata (`db.metadata`) record how it was made. They are listed in
[Reference: Generation](../reference/generation.md#spk-sample) with every key of
`spk sample`.

### Score

```bash
spk evaluate 'dbs=runs/qm9_diffusion/samples/*.db'
```

The quotes leave the pattern to the command instead of the shell. `spk evaluate`
writes `eval.json` next to the db, with one entry per db:

```json
{
  "steps64_seed0": {
    "n": 1000,
    "n_valid": 639,
    "n_unique": 639,
    "validity": 0.639,
    "uniqueness": 1.0,
    "rdkit": "2025.09.6",
    "seconds": 1.1935221776366234
  }
}
```

A molecule is valid when RDKit finds a single neutral, closed-shell molecule in it.
`validity` is the share of
valid molecules, 639 of 1000 here. `uniqueness` is the share of distinct canonical
SMILES among the valid molecules: all 639 differ. The other metrics and the fields of
`eval.json`, and the exact rule of validity, are in
[Reference: Generation](../reference/generation.md#spk-evaluate-and-metrics).

## In Python

The code below repeats sampling and scoring with the functions that `spk sample` uses.
`build_sampler` and `sample_settings` belong to the command-line module
`schnetpack.cli.sample`. {func}`~schnetpack.load_hyperparameters` and
{func}`~schnetpack.load_model` take the run folder and read its `best_model`.

```python
import numpy as np
import torch

import schnetpack as spk
from schnetpack.cli.sample import build_sampler, sample_settings
from schnetpack.data import ASEAtomsData
from schnetpack.generative import molecule_smiles, uniqueness
from schnetpack.interfaces.ase_interface import batch_to_atoms

device = torch.device("cuda")
blocks = spk.load_hyperparameters("runs/qm9_diffusion")
settings = sample_settings(blocks["sample"])  # configs/sample.yaml, then the saved block
model = spk.load_model("runs/qm9_diffusion", device=device)

# the compositions: the test split of the run
test_idx = np.load("runs/qm9_diffusion/split.npz")["test_idx"].tolist()
dataset = ASEAtomsData("data/qm9.db", load_properties=[], transforms=[])
dataset = dataset.subset(test_idx)

sampler = build_sampler(model, blocks["generative"], settings, dataset, device)
torch.manual_seed(0)  # the seed of spk sample
molecules = []
for batch in sampler.sample_batches(n_samples=1000, n_steps=64, batch_size=1000):
    molecules += batch_to_atoms(batch)

smiles = [molecule_smiles(atoms) for atoms in molecules]  # None for an invalid one
validity = sum(s is not None for s in smiles) / len(smiles)
print(f"validity {validity:.3f}, uniqueness {uniqueness(smiles):.3f}")
```

With seed 0 and the settings of the model folder, the sampler draws its compositions
and its noise from the same seed as `spk sample` above.

## Next

- The blocks of the preset one by one, and the same model built in Python:
  [A generative model part by part](generative_model.py)
- Sample toward a target property, or generate atom types and crystals:
  [Conditional generation, atom types and crystals](conditional_generation.md)
- Every setting of the preset and every key of `spk sample` and `spk evaluate`:
  [Reference: Generation](../reference/generation.md)
- How a generative model is built, and parts of your own:
  [Generative models](../design/generative.md)
- The derivations: [Theory of generative models](../generative/overview.md)
