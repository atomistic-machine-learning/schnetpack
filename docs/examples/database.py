# %% [markdown]
# # Your data as a database
#
# After this page your structures are in an ASE database, with their energies,
# forces and units, and you have checked what the file holds. Every cell below ran
# on a CPU when these docs were built, on a stand-in for your reference
# calculations. The page is Python only, because no `spk` command writes a
# database; the path of the file goes into the `spk train` command of the next
# page, [Train a model on your data](train.py).

# %% tags=["remove-cell"]
# Settings of the docs build, set before torch is imported; not shown on the page.
import os
import sys

# shell commands find the `spk` of the Python that runs this notebook
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # a CPU on every build machine
os.environ["OMP_NUM_THREADS"] = "1"  # one thread: reproducible on any core count
for name in ("FORCE_COLOR", "CLICOLOR", "CLICOLOR_FORCE"):  # no colour codes
    os.environ.pop(name, None)

# %% [markdown]
# ## What you start from
#
# You need two lists of the same length: the structures as ASE `Atoms`, and for
# each structure a dictionary of numpy arrays with its properties. The stand-in
# takes six small molecules, displaces their atoms at random by about 0.05 Å, ten
# times each, and labels every copy with the energy and the forces of ASE's EMT
# calculator, a cheap empirical potential. Your arrays come from the output of
# your reference method instead.
#
# The shape of an array says what kind of property it is. A property of the whole
# structure, such as the energy, has a first dimension of one; a property per
# atom, such as the forces, has one row per atom.
# [Batch keys and units](../reference/batch_keys.md) lists the shapes of the usual
# properties.

# %%
import os
import tempfile

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.calculators.emt import EMT

from schnetpack import properties
from schnetpack.data import ASEAtomsData

os.chdir(tempfile.mkdtemp())  # everything this page writes goes into a new folder

rng = np.random.default_rng(0)
atoms_list, property_list = [], []
for name in ["H2O", "NH3", "CH4", "CH3OH", "C2H6", "CH3CH2OH"]:
    for _ in range(10):
        atoms = molecule(name)
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        atoms.calc = EMT()
        property_list.append(
            {
                "energy": np.array([atoms.get_potential_energy()]),
                "forces": atoms.get_forces(),
            }
        )
        atoms_list.append(atoms.copy())  # a copy carries no calculator

print(len(atoms_list), "structures; the first one:", atoms_list[0])
for key, value in property_list[0].items():
    print(f"  {key:7s} shape {value.shape}")

# %% [markdown]
# A third input is optional: the energy of each isolated atom, computed with the
# same method as the structures. These are the *atom references* of the energy,
# one value per element in a list indexed by atomic number. The section
# [Atom references](#atom-references) says what they are for.

# %%
atomrefs = [0.0] * 9  # index 1 is hydrogen, index 8 is oxygen
for symbol in ["H", "C", "N", "O"]:
    atom = Atoms(symbol, calculator=EMT())
    atomrefs[atom.numbers[0]] = float(atom.get_potential_energy())
print(atomrefs)

# %% [markdown]
# ## Write the database
#
# {meth}`ASEAtomsData.create <schnetpack.data.ASEAtomsData.create>` writes a new,
# empty database and returns a dataset on it. The metadata of the file holds the
# unit of the positions, the unit of every property and the atom references.
# {meth}`~schnetpack.data.ASEAtomsData.add_systems` adds the structures; every
# dictionary must hold every property that `property_unit_dict` names.

# %%
db = ASEAtomsData.create(
    "molecules_emt.db",
    distance_unit="Ang",
    property_unit_dict={"energy": "eV", "forces": "eV/Ang"},
    atomrefs={"energy": atomrefs},
)
db.add_systems(property_list, atoms_list)
print(len(db), "structures in molecules_emt.db")

# %% [markdown]
# Rules of the file:
#
# - its path ends in `.db`;
# - `create` raises an error when the file exists already;
# - to add structures later, open the file with `ASEAtomsData("molecules_emt.db")`
#   and call `add_systems` again, or `add_system` for one structure;
# - `add_systems` writes its whole list over one database connection, so a large
#   list goes into one call and not into one call per structure.
#
# ## Open it again and check
#
# `ASEAtomsData` with the path opens a database that exists. The dataset knows the
# number of structures, the properties and the units:

# %%
dataset = ASEAtomsData("molecules_emt.db")
print(len(dataset), "structures")
print("properties:", dataset.available_properties)
print("units:", dataset.units, "and positions in", dataset.distance_unit)

# %% [markdown]
# An index returns one structure as a dictionary of tensors. The keys with a
# leading underscore describe the structure: its index in the file, its number of
# atoms, the atomic numbers, the positions, the cell and the periodic boundary
# conditions. The other keys are the properties.

# %%
for key, value in dataset[0].items():
    print(f"{key:16s} shape {tuple(value.shape)}")

# %% [markdown]
# `load_properties` reads only the named properties, and
# {meth}`~schnetpack.data.ASEAtomsData.iter_properties` yields the dictionaries
# of the given indices. The cell reads the energies of three structures and
# prints them beside the arrays that went in:

# %%
energies = ASEAtomsData("molecules_emt.db", load_properties=["energy"])
for row in energies.iter_properties([0, 10, 59]):
    i = row[properties.idx].item()
    print(
        f"structure {i:2d}: {row[properties.n_atoms].item()} atoms, energy "
        f"{row['energy'].item():.4f} eV, written {property_list[i]['energy'][0]:.4f} eV"
    )

# %% [markdown]
# ## Units
#
# A unit is a string built from the names in `ase.units`, such as `Ang`, `eV`,
# `eV/Ang`, `kcal/mol` or `Hartree/Bohr`. The ångström is `Ang`: `A` is the ampere
# in ASE, which the file accepts, but every conversion of that property then fails.
# A property without a unit gets `None`.
#
# The file keeps the units it was written with. A dataset converts on reading when
# it is opened with `property_units` or `distance_unit`; the atom references are
# converted with their property. The cell reads the energies in kcal/mol:

# %%
in_kcal = ASEAtomsData("molecules_emt.db", property_units={"energy": "kcal/mol"})
print("units:", in_kcal.units)
print(
    f"{dataset[0]['energy'].item():.4f} eV = {in_kcal[0]['energy'].item():.2f} kcal/mol"
)

# %% [markdown]
# The rules for unit strings, and the units that training, molecular dynamics and
# LAMMPS work in, are under [Units](../reference/batch_keys.md#units).
#
# ## Atom references
#
# The sum of the atom references over the atoms of a structure is the energy of
# its separate atoms, and the energy minus this sum is the atomization energy.
# `dataset.atomrefs` returns the stored values as one tensor per property,
# indexed by atomic number. The cell prints both energies for the first copy of
# each molecule:

# %%
refs = dataset.atomrefs["energy"]
for i in range(0, 60, 10):
    row = dataset[i]
    energy = row["energy"].item()
    rest = energy - refs[row[properties.Z]].sum().item()
    formula = atoms_list[i].get_chemical_formula()
    print(f"{formula:6s} energy {energy:5.2f} eV, atomization energy {rest:6.2f} eV")

# %% [markdown]
# A total energy from a quantum chemistry code consists almost entirely of the
# energies of its atoms, and the atomization energy is the small part that depends
# on the structure. EMT energies are not total energies of this kind, so here the
# atomization energy is the larger number in magnitude. Training can subtract the
# stored references before the model sees an energy, or fit one value per element to
# the training set when the database has none; both are settings of
# {class}`~schnetpack.transform.RemoveOffsets`, described under [Statistics and atom
# references](../reference/training.md#statistics-and-atom-references).
# The `forcefield` experiment of the next page uses neither: it subtracts the mean
# energy per atom of the training set and leaves the stored references unused.
#
# ## Groups, metadata, periodic structures and ORCA outputs
#
# - Structures that belong together, such as the ten copies of each molecule
#   here: `db.update_metadata(groups_ids={"molecule": labels})` stores one label
#   per structure, and a split by groups keeps the structures of a label in one
#   part ([Splitting strategies](../reference/training.md#splitting-strategies)).
# - Values per structure that are not trained on, such as a material id or the
#   source file: `add_systems(..., atoms_metadata_list=[{"source": "run1.xyz"}, ...])`
#   stores one dictionary per structure, and `iter_properties(...,
#   load_metadata=True)` returns it under the key `metadata`.
# - Periodic structures: the cell and the periodic boundary conditions of the
#   `Atoms` are stored with every structure
#   ([Crystals with stress](crystals_stress.py)).
# - ORCA output files: {class}`~schnetpack.interfaces.orca.OrcaParser` reads them
#   and writes the database
#   ([Response properties and distillation](response_distillation.md)).
#
# ## Next
#
# - Train on the database; its path is the `data.dataset.datapath` of the command:
#   [Train a model on your data](train.py)
# - Energies, forces and stress of periodic structures:
#   [Crystals with stress](crystals_stress.py)
# - Datasets that download and write their database themselves:
#   [Benchmark datasets](../reference/datasets.md)
# - The keys of a structure and the shapes of its properties:
#   [Batch keys and units](../reference/batch_keys.md)
# - The data keys of `spk train`, among them splits and unit conversion:
#   [Reference: Training](../reference/training.md#data)
