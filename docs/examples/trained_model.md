# Use a trained model: predict, ASE, LAMMPS

After this page the model folder of a training run gives predictions for a database
with `spk predict`, in a Python script, as an ASE calculator and as the LAMMPS pair
style `schnetpack`. The commands use the run folder `runs/spk_run` of
[Train a model on your data](train.py), a model in eV and Å; the LAMMPS part also needs
a LAMMPS build, which the page shows. The docs build does not run this page.

ASE is the short route for one structure and for methods that only ASE has, the
dynamics engine of [Molecular dynamics and relaxation](molecular_dynamics.py) runs
many structures at once, and LAMMPS runs large systems on many MPI ranks
([the comparison](../reference/dynamics.md#ase-the-dynamics-engine-or-lammps)).

## Predict on a database with spk

`spk predict` reads its structures from an ASE database. Labels in it are not used,
so a database of bare structures will do. These lines write one from an extended XYZ
file `structures.xyz` of acetic-acid structures, like those the model was trained
on; [Your data as a database](database.py) shows the format:

```python
from ase.io import read

from schnetpack.data import ASEAtomsData

db = ASEAtomsData.create("structures.db", distance_unit="Ang", property_unit_dict={})
for atoms in read("structures.xyz", index=":"):
    db.add_system(atoms)
```

Then run the model on every structure of the database:

```bash
spk predict model_dir=runs/spk_run db=structures.db out=predictions enable_grad=true
```

`model_dir` takes a run folder, whose `best_model` is used, or a model folder. The
command builds the neighbor list of each structure with the cutoff of the model and
reads the positions as they are stored, so the database has to be in the length unit
the model was trained in. `enable_grad=true` is needed because the forces are the
gradient of the energy; without it the run stops with an autograd error.

The predictions are in one file, `predictions/predictions.pt`:

```python
import torch

predictions = torch.load("predictions/predictions.pt")
energy = predictions["energy"]  # one value per structure
forces = predictions["forces"]  # one row of three per atom
```

The rows are in the order of the database, and the values are in the units of the
model, eV and eV/Å here, after its postprocessing: the mean energy of the training
set is added back and the values are in double precision. Which structure an atom
belongs to, and the other keys of the command, are in
[Reference: Training](../reference/training.md#spk-predict).

## In Python

{func}`spk.load_model <schnetpack.load_model>` reads a model folder, or the
`best_model` of a run folder. It builds the model from `hyperparameters.json` with its
own table of SchNetPack classes and runs no code from the files.
{class}`~schnetpack.interfaces.ase_interface.AtomsConverter` turns ASE structures into
one batch with neighbor lists, which the model takes as input:

```python
from ase.io import read

import schnetpack as spk
from schnetpack.interfaces import AtomsConverter
from schnetpack.transform import MatScipyNeighborList

model = spk.load_model("runs/spk_run")
cutoff = float(model.representation.cutoff)  # 5.0 Å

converter = AtomsConverter(neighbor_list=MatScipyNeighborList(cutoff=cutoff))
batch = converter(read("structures.xyz", index=":"))
results = model(batch)
energy = results["energy"].detach()  # eV, one value per structure
forces = results["forces"].detach()  # eV/Å, one row per atom
```

These are the numbers of `predictions.pt`, up to rounding in single precision. The
model computes its forces with autograd, so it must not run under `torch.no_grad()`.
The converter passes the positions on in Å, as ASE holds them, and the outputs stay in
the units of the model.

## In ASE

{class}`~schnetpack.interfaces.ase_interface.SpkCalculator` makes the model an ASE
calculator for one structure at a time. It converts the energy, the forces and the
stress of the model to eV and Å, so it needs the energy unit of the model in
`energy_unit`; the default is kcal/mol. A relaxation needs double precision:

```python
import torch
from ase.io import read
from ase.optimize import BFGS

from schnetpack.interfaces import SpkCalculator
from schnetpack.transform import MatScipyNeighborList

atoms = read("structures.xyz", index=0)
atoms.calc = SpkCalculator(
    "runs/spk_run",
    neighbor_list=MatScipyNeighborList(cutoff=5.0),
    energy_unit="eV",
    dtype=torch.float64,
)
print(atoms.get_potential_energy())  # eV
BFGS(atoms).run(fmax=0.01)  # fmax in eV/Å
```

For a crystal, `stress_key="stress"` makes the calculator return the stress as well,
and ASE's `FrechetCellFilter` relaxes the cell with the atoms. A
model without a stress output is made to compute it. A model trained on stresses is on
[Crystals with stress](crystals_stress.py):

```python
from ase.filters import FrechetCellFilter

crystal = read("crystal.cif")  # periodic, with its cell
crystal.calc = SpkCalculator(
    "<model folder>",
    neighbor_list=MatScipyNeighborList(cutoff=5.0),
    energy_unit="eV",
    stress_key="stress",
    dtype=torch.float64,
)
BFGS(FrechetCellFilter(crystal)).run(fmax=0.01)
```

Molecular dynamics runs in the default single precision. A Langevin run at 300 K with
ASE's integrator:

```python
import numpy as np
from ase import units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

atoms.calc = SpkCalculator(
    "runs/spk_run", neighbor_list=MatScipyNeighborList(cutoff=5.0), energy_unit="eV"
)
rng = np.random.default_rng(0)
MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=rng)
md = Langevin(
    atoms, 0.5 * units.fs, temperature_K=300, friction=0.01 / units.fs, rng=rng
)
md.run(1000)
```

The positions reach the model in Å, as ASE holds them. For a model trained on
positions in another unit, such as Bohr, use the calculators of the dynamics engine,
which convert the positions too
([Reference: Dynamics](../reference/dynamics.md#calculators-and-neighbor-lists)).

## In LAMMPS

`spk deploy` compiles the model with PyTorch's AOTInductor into a package, and the
pair style `schnetpack` runs that package inside LAMMPS without Python. The package
holds the energy, the energies per atom, the forces and the virial, so NPT runs work.
The pair style lives in `interfaces/lammps` of the SchNetPack repository; its first
version was adapted from [pair_nequip](https://github.com/mir-group/pair_nequip)
(Batzner et al., Nat. Commun. 13, 2453, 2022). LAMMPS is described in Thompson et al.,
Comput. Phys. Commun. 271, 108171 (2022).

### Build LAMMPS and the pair style

You need:

- torch 2.14 or newer, the same version for `spk deploy` and for building the pair
  style: a package runs only with the libtorch version that compiled it.
- A C++20 compiler, such as GCC 13, cmake 3.20 or newer, and an MPI library.
- For a torch built with CUDA: the CUDA toolkit of its CUDA version, also for a build
  that runs on CPUs only. A GPU run needs a GPU that your torch build supports;
  `torch.cuda.get_arch_list()` lists them.

One environment for SchNetPack and the build is the simplest:

```bash
conda create -n spk_lammps python=3.12
conda activate spk_lammps
pip install "schnetpack[compile]" cmake
```

Build LAMMPS from a stable release with the PLUGIN package and MPI, and add the
LAMMPS packages you need:

```bash
git clone --depth 1 --branch stable https://github.com/lammps/lammps.git
cmake -S lammps/cmake -B lammps/build -D CMAKE_BUILD_TYPE=Release \
    -D PKG_PLUGIN=on -D BUILD_MPI=on
cmake --build lammps/build -j$(nproc)
```

Then build the pair style as a plugin, with the same compiler and MPI, against the
LAMMPS sources and the torch of your environment:

```bash
cd <path/to/schnetpack>/interfaces/lammps
cmake -S . -B build -D CMAKE_BUILD_TYPE=Release \
    -D LAMMPS_HEADER_DIR=<path/to/lammps>/src \
    -D CMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build
```

This writes `build/schnetpackplugin.so`. LAMMPS loads the plugins in the folders of
`LAMMPS_PLUGIN_PATH` when it starts:

```bash
export LAMMPS_PLUGIN_PATH=<path/to/schnetpack>/interfaces/lammps/build
```

or the input file loads it with the line
`plugin load <path/to/schnetpack>/interfaces/lammps/build/schnetpackplugin.so`.
After an update of torch, build the plugin again and deploy the models again. A build
of the pair style into LAMMPS itself, for example for a static build, is in
[Reference: Dynamics](../reference/dynamics.md#spk-deploy-and-the-lammps-pair-style).

### Deploy the model and run LAMMPS

The package runs only with the torch version and on the kind of device it was compiled
for, so deploy the model on the machine that runs LAMMPS:

```bash
spk deploy model_dir=runs/spk_run out=deployed_model.pt2
```

Add `device=cuda` for a package that runs on a GPU. The package is checked against
the model before it is written. In Python
the same is {func}`~schnetpack.interfaces.lammps_interface.deploy_lammps`:

```python
import schnetpack as spk
from schnetpack.interfaces.lammps_interface import deploy_lammps

deploy_lammps(spk.load_model("runs/spk_run"), "deployed_model.pt2", device="cpu")
```

LAMMPS reads the structure from a data file, which ASE writes. `specorder` fixes the
LAMMPS atom types: carbon is type 1, hydrogen type 2 and oxygen type 3:

```python
from ase.io import read, write

atoms = read("structures.xyz", index=0)
atoms.center(vacuum=10.0)
write(
    "acetic_acid.data",
    atoms,
    format="lammps-data",
    specorder=["C", "H", "O"],
    masses=True,
)
```

`pair_coeff` takes the package and the atomic number of each atom type, in the order
of the types. The pair style converts no units: LAMMPS hands the model positions and
gets energies and forces in the units the model was trained in. The model of this
page is in eV and Å, so the input uses `units metal`, in which the time step is in ps.
An input file `md.in` for 100 steps at constant energy:

```
units        metal
atom_style   atomic
boundary     s s s
read_data    acetic_acid.data
pair_style   schnetpack
pair_coeff   * * deployed_model.pt2 6 1 8
velocity     all create 300.0 1
fix          1 all nve
timestep     0.0005
thermo       20
run          100
```

```bash
lmp -in md.in
```

`lmp` is the program built above, `lammps/build/lmp`. The potential energy at step 0,
the column `E_pair`, is the energy that `SpkCalculator` gives for the same structure.
On several MPI ranks the same input runs with

```bash
mpirun -np 4 lmp -in md.in
```

For a model in kcal/mol and Å, the input uses `units real`. The aspirin example in
`interfaces/lammps/examples/aspirin` is one; it ships with its model:

```bash
cd <path/to/schnetpack>/interfaces/lammps/examples/aspirin
spk deploy model_dir=best_model out=deployed_model.pt2
lmp -in aspirin_md.in
```

With the virial, a periodic system runs at constant pressure with a line such as

```
fix  1 all npt temp 300.0 300.0 $(100.0*dt) iso 1.0 1.0 $(1000.0*dt)
```

## Limits

`spk deploy` takes the potentials listed in
[Reference: Dynamics](../reference/dynamics.md#spk-deploy-and-the-lammps-pair-style)
and stops with an error for other models, ensembles among them. A package deployed
with SchNetPack 2.x does not run in the pair style of 3.0; deploy the model again
([Coming from 2.x](../migrating/from_2x.md#what-cannot-be-converted)). A model that
names a class of your own loads in Python after its module is imported, but not in
`spk predict` or `spk deploy`
([Your own configs](own_configs.md#a-class-of-your-own-in-a-config)).

## Next

- Many structures at once with the dynamics engine:
  [Molecular dynamics and relaxation](molecular_dynamics.py)
- Several models as one, and where they disagree:
  [Ensembles and uncertainty](ensembles.py)
- Every key of `spk predict` and `spk test`, and the files of a model folder:
  [Reference: Training](../reference/training.md#spk-predict)
- Every key of `spk deploy`, the pair-style options and compiling for inference:
  [Reference: Dynamics](../reference/dynamics.md#spk-deploy-and-the-lammps-pair-style)
- Models and packages of SchNetPack 2.x: [Coming from 2.x](../migrating/from_2x.md)
