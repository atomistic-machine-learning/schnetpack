# Benchmark datasets

This page lists the public datasets that SchNetPack downloads and converts, with
their stored properties, their `data=` options and the arguments of each class.

Every class of {mod}`schnetpack.datasets` is an
{class}`~schnetpack.data.ASEAtomsData` and takes its arguments (`load_properties`,
`property_units`, `distance_unit`, `transforms`, `subset_idx`). If the database at
`datapath` does not exist, the class downloads the raw data and writes the database
there first; with `download=False` a missing file raises an error instead. Several
processes that start together, such as one per GPU, download once: the first one
holds a lock file next to the database, and the others wait and read its result.

## The datasets

The property names are those of the database. The classes also carry them as
attributes, for example `QM9.U0` for `energy_U0`. The units are the stored ones; a
dataset converts on reading when it is opened with `property_units`
([unit strings](batch_keys.md#unit-strings)). Positions are stored in Å in every
dataset. A size is given where the class states it.

| Class | `data=` | Kind | Properties (stored unit) | Size | Arguments |
|---|---|---|---|---|---|
| {class}`~schnetpack.datasets.QM9` | `qm9` | molecules | `energy_U0`, `energy_U`, `enthalpy_H`, `free_energy`, `zpve`, `homo`, `lumo`, `gap` (Ha); `dipole_moment` (Debye); `isotropic_polarizability` (a0³); `electronic_spatial_extent` (a0²); `rotational_constant_A`, `_B`, `_C` (GHz); `heat_capacity` (cal/mol/K) | 133,885 molecules | `remove_uncharacterized` |
| {class}`~schnetpack.datasets.MD17` | `md17` | molecules | `energy` (kcal/mol), `forces` (kcal/mol/Å) | one database per molecule | `molecule` |
| {class}`~schnetpack.datasets.rMD17` | `rmd17` | molecules | `energy` (kcal/mol), `forces` (kcal/mol/Å) | one database per molecule | `molecule` |
| {class}`~schnetpack.datasets.MD22` | `md22` | molecules | `energy` (kcal/mol), `forces` (kcal/mol/Å) | one database per molecule | `molecule` |
| {class}`~schnetpack.datasets.ISO17` | `iso17` | molecules | `total_energy` (eV), `atomic_forces` (eV/Å) | one database per fold | `fold` |
| {class}`~schnetpack.datasets.ANI1` | `ani1` | molecules | `energy` (Hartree) | | `num_heavy_atoms`, `high_energies` |
| {class}`~schnetpack.datasets.QM7X` | `qm7x` | molecules | `energy`, `Eat`, `EPBE0`, `EMBD` (eV); `forces`, `FPBE0`, `FMBD` (eV/Å); `rmsd` (Å) | about 4.2 M structures | `raw_data_path`, `remove_duplicates`, `only_equilibrium`, `only_non_equilibrium` |
| {class}`~schnetpack.datasets.GEOMDrugs` | `geom_drugs` | molecules | `energy` (Ha); `relative_energy` (kcal/mol); `boltzmann_weight` (no unit) | 304,466 molecules with about 100 conformers each | `num_conformers`, `raw_data_path` |
| {class}`~schnetpack.datasets.MaterialsProject` | `materials_project` | crystals | `formation_energy_per_atom`, `energy_per_atom`, `band_gap` (eV); `total_magnetization` (no unit) | | `apikey` |
| {class}`~schnetpack.datasets.MPTraj` | `mptraj` | crystals | `energy`, `uncorrected_energy` (eV); `forces` (eV/Å); `stress` (eV/Å³); `magmoms` (no unit) | about 1.58 M frames of about 146 k crystals | `raw_data_path` |
| {class}`~schnetpack.datasets.MP20` | `mp20` | crystals | `formation_energy_per_atom`, `band_gap`, `e_above_hull` (eV) | 45,229 crystals | `raw_data_path` |
| {class}`~schnetpack.datasets.OrganicMaterialsDatabase` | `omdb` | crystals | `band_gap` (eV) | 12,500 crystals | `raw_path` |

## The data configs

`data=<option>` on the `spk train` command line selects a dataset; the shipped
experiments `qm9_atomwise`, `qm9_dipole`, `qm9_diffusion`, `md17` and `rmd17` select
theirs ([shipped experiments](training.md#shipped-experiments)). Each option builds on
`data=custom`, whose keys are listed under [data](training.md#data), and sets the
values below. `data.num_test` is `null` (the rest of the dataset) unless a third size
is given. The splitting strategies are described under
[Splitting strategies](training.md#splitting-strategies).

| Option | `num_train` / `num_val` | `batch_size` | Splitting | Keys of its own |
|---|---|---|---|---|
| `qm9` | 110000 / 10000 | 100 | random | `data.dataset.remove_uncharacterized: true` |
| `md17` | 950 / 50 | 10 | random | `data.molecule: aspirin` |
| `rmd17` | 950 / 50 | 10 | `rMD17Split`: random, or a published split with `data.splitting.split_id` 0 to 4 | `data.molecule: aspirin` |
| `md22` | 5700 / 300 | 10 | random | `data.molecule: Ac-Ala3-NHMe` |
| `iso17` | 0.9 / 0.1 | 32 | random | `data.fold: reference` |
| `ani1` | 10000000 / 100000 | 32 | random | `data.dataset.num_heavy_atoms: 8`, `data.dataset.high_energies: false` |
| `qm7x` | 5550 / 700 | 100 | `GroupSplit` on `smiles_id`; the sizes count molecules | `data.dataset.remove_duplicates: true`, `data.dataset.only_equilibrium: false`, `data.dataset.only_non_equilibrium: false` |
| `geom_drugs` | 0.8 / 0.1 | 64 | `GroupSplit` on `molecule_idx`; the sizes count molecules | `data.dataset.num_conformers: 30` |
| `materials_project` | 60000 / 2000 | 32 | random | `data.dataset.apikey: ???` |
| `mptraj` | 0.9 / 0.05 | 32 | `GroupSplit` on `material_idx`; the sizes count materials | |
| `mp20` | 27136 / 9047 / 9046 | 256 | `SubsamplePartitions`: the published split stored in the database | |
| `omdb` | 0.8 / 0.1 | 32 | random | `data.dataset.raw_path: null` |

`qm9` reads its eight energies (`energy_U0`, `energy_U`, `enthalpy_H`, `free_energy`,
`zpve`, `homo`, `lumo`, `gap`) in eV and `ani1` its `energy` in eV; the other options
read the stored units.

## Notes per dataset

**QM9.** `remove_uncharacterized=True` leaves out the 3,054 molecules that failed a
consistency check; the `qm9` config sets it. A database holds either all molecules or
the reduced set, and opening it with the other setting raises an error, so each
setting needs its own file. Atom references, the values of the free atoms, are stored
for `energy_U0`, `energy_U`, `enthalpy_H`, `free_energy`, `zpve` and `heat_capacity`,
so {class}`~schnetpack.transform.RemoveOffsets` needs no fit
([Statistics and atom references](training.md#statistics-and-atom-references)). The
stored units of `isotropic_polarizability`, `electronic_spatial_extent`, the
rotational constants and `heat_capacity` are not names of `ase.units`, so
`property_units` cannot convert these properties.

**MD17, rMD17, MD22.** `molecule` selects one molecule, and each molecule is a
database of its own. MD17 and rMD17 have `aspirin`, `azobenzene`, `benzene`,
`ethanol`, `malonaldehyde`, `naphthalene`, `paracetamol`, `salicylic_acid`, `toluene`
and `uracil`; MD22 has `Ac-Ala3-NHMe`, `DHA`, `stachyose`, `AT-AT`, `AT-AT-CG-CG`,
`buckyball-catcher` and `double-walled_nanotube`. In the configs,
`data.molecule=ethanol` sets it. All three store atom references of the energy for H,
C, N and O. rMD17 also stores its five published splits into training and test
structures. {class}`~schnetpack.datasets.rMD17Split` with `split_id` 0 to 4 draws the
training and the validation set from the training structures of that split and the
test set from its test structures; the default `split_id=None` draws a random split.

**ISO17.** `datapath` is a folder: the five folds `reference`, `reference_eq`,
`test_within`, `test_other` and `test_eq` are written to `<datapath>/iso17/<fold>.db`,
and `fold` selects one.

**ANI1.** `num_heavy_atoms` (default 8) takes the molecules with up to that many heavy
atoms, and `high_energies=True` adds the high-energy conformations. Both settings are
stored in the database; opening it with other values raises an error. Atom references
of the energy are stored for H, C, N and O.

**QM7X.** Every structure has four group labels in the metadata (`smiles_id`,
`stereo_iso_id`, `conform_id`, `step_id`). The `qm7x` config splits on `smiles_id`, so
the conformers of one molecule stay in one split. `remove_duplicates` (the default)
leaves out the duplicate molecules that the authors list; `only_equilibrium` and
`only_non_equilibrium` select by `step_id`. Atom references of the PBE0 free atoms are
stored for `energy`.

**GEOM-Drugs.** The conformers of the drug-like molecules of GEOM, found by CREST
with GFN2-xTB. `energy` is the GFN2-xTB total energy, `relative_energy` the energy
above the lowest conformer of the molecule, and `boltzmann_weight` the weight of the
conformer among all conformers of its molecule. `num_conformers` keeps that many
lowest-energy conformers of each molecule and `None` (the default) all of them; the
`geom_drugs` config keeps 30, the common choice in 3D molecule generation. The
setting is stored in the database, and opening it with another value raises an
error. The conformers of a molecule follow each other, sorted by energy, and carry
the SMILES and the GEOM id as metadata; the config splits by molecule. Building the
database needs the package `msgpack`.

**Materials Project.** The download goes through the Materials Project API and needs
a key of the current API (32 characters, `apikey`) and the packages `mp-api` and
`pymatgen`. In Python, opening a database that exists needs no key; the
`materials_project` config asks for `data.dataset.apikey` in every run. The material
id of each structure is stored as metadata.

**MPTraj.** The frames of the Materials Project relaxations that CHGNet was trained
on. `energy` is the total energy after the MP2020 corrections and
`uncorrected_energy` the raw one. `stress` follows the sign convention of
[Batch keys](batch_keys.md#properties). `magmoms` is NaN for the frames without
magnetic moments. The frames of one relaxation are strongly correlated, which is why
the `mptraj` config splits by material. By using the data you agree to the Materials
Project terms of use.

**MP-20.** Crystals with at most 20 atoms per cell, the common benchmark of crystal
generation ([Conditional generation, atom types and crystals](../examples/conditional_generation.md)).
The published split of 27,136 training, 9,047 validation and 9,046 test crystals is
stored in the metadata, and the `mp20` config selects it.

**OMDB.** The data is free for academic users after registration, so the class does
not download it: pass the downloaded archive (`.tar.gz`) as `raw_path`, and the class
converts it.

## Where downloads go

`spk train` keeps the databases in `run.data_dir`, by default `data/` in the folder
it is started in, and builds a database that is missing there. The file is
`<option>.db`, with three exceptions: `<molecule>.db` for `md17` and `md22`,
`rmd17_<molecule>.db` for `rmd17`, and `iso17/<fold>.db` for `iso17`. `spk test` and
`spk sample` read the path from the run's config; give them `data_dir=<folder>` when
the data has moved since training.

Two datasets cannot be built without something from you: `materials_project` needs
an API key (`data.dataset.apikey=<key>`) and `omdb` the downloaded archive
(`data.dataset.raw_path=<file>`). The raw file of `mptraj` has 12 GB and the one of
`geom_drugs` 43 GB; it is downloaded into a temporary folder next to the database and
deleted after the conversion. The argument `raw_data_path` of `MPTraj`, `QM7X`,
`GEOMDrugs` and `MP20` names a folder that keeps the raw files instead.

## Loading in Python

A dataset class is opened like a database of your own
([Your data as a database](../examples/database.py)) and goes into an
{class}`~schnetpack.lightning.AtomsDataModule` in the same way
([Train a model on your data](../examples/train.py)). This listing is not run when
the docs are built, because it downloads the data.

```python
import schnetpack.transform as trn
from schnetpack.datasets import QM9, MaterialsProject, MPTraj

neighbors = [trn.MatScipyNeighborList(cutoff=5.0)]
qm9 = QM9(
    "data/qm9.db",  # downloaded and converted on first use
    remove_uncharacterized=True,
    load_properties=[QM9.U0],
    property_units={QM9.U0: "eV"},
    transforms=neighbors,
)
print(qm9.atomrefs[QM9.U0][[1, 6, 7, 8, 9]])  # free H, C, N, O and F atoms, in eV

mp = MaterialsProject(
    "data/materials_project.db", apikey="<32 characters>", transforms=neighbors
)
mptraj = MPTraj("data/mptraj.db", raw_data_path="data/raw", transforms=neighbors)
```
