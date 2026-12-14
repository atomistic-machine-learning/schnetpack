# Batch keys and units

SchNetPack passes structures around as a batch: a dictionary of tensors that holds
one or more structures with their atoms concatenated
([The batch dictionary](../design/architecture.md#the-batch-dictionary)). This page
lists the keys of {mod}`schnetpack.properties`, the keys that the dynamics drivers
and generative models add, the units each part of the library works in, and the
form of a unit string.

In code, use the names of {mod}`schnetpack.properties` and not the strings:

```python
from schnetpack import properties

positions = batch[properties.R]  # batch["_positions"]
```

Keys that start with an underscore describe the structure or how it is batched. The
other keys are properties: inputs such as the total charge, or targets that a model
predicts and a loss compares.

## Structure

The shapes are for a batch of `n_structures` structures with `n_atoms` atoms in
total. Positions and cells are in the distance unit of the dataset.

| Key | Name in `properties` | Content | Shape |
| --- | --- | --- | --- |
| `_atomic_numbers` | `Z` | atomic number of every atom | `(n_atoms,)` |
| `_positions` | `R`, `position` | Cartesian positions | `(n_atoms, 3)` |
| `_n_atoms` | `n_atoms` | number of atoms of each structure | `(n_structures,)` |
| `_idx_m` | `idx_m` | index of the structure that each atom belongs to | `(n_atoms,)` |
| `_idx` | `idx` | index of each structure in its dataset | `(n_structures,)` |
| `_cell` | `cell` | cell vectors as rows | `(n_structures, 3, 3)` |
| `_pbc` | `pbc` | periodic boundary conditions along the three cell vectors | `(3 * n_structures,)` from a loader, `(n_structures, 3)` from `atoms_to_batch`; read it with `.view(-1, 3)` |
| `masses` | `masses` | atomic masses in amu, written by {func}`~schnetpack.interfaces.ase_interface.atoms_to_batch`; without the key, molecular dynamics takes the standard mass of each element | `(n_atoms,)` |

## Neighbor list

A neighbor list transform
([Transforms and neighbor lists](training.md#transforms-and-neighbor-lists)) writes
the pairs of atoms within the cutoff. The indices count the atoms of the whole batch.

| Key | Name in `properties` | Content | Shape |
| --- | --- | --- | --- |
| `_idx_i`, `_idx_j` | `idx_i`, `idx_j` | center and neighbor atom of every pair | `(n_pairs,)` |
| `_idx_i_local`, `_idx_j_local` | `lidx_i`, `lidx_j` | the same, counted within each structure; written when a loader without a cache collates the structures | `(n_pairs,)` |
| `_offsets` | `offsets` | shift of the neighbor to its periodic image, a Cartesian vector: `_Rij = R[j] - R[i] + _offsets`; zero without periodic boundaries | `(n_pairs, 3)` |
| `_Rij` | `Rij` | vector from atom i to atom j, written by {class}`~schnetpack.model.PairwiseDistances` | `(n_pairs, 3)` |
| `_n_nbh` | `n_nbh` | number of neighbors of each atom that has at least one; an atom without neighbors gets no entry ({class}`~schnetpack.transform.CountNeighbors`) | `(n_atoms,)` when every atom has a neighbor |
| `_idx_i_triples` | `idx_i_triples` | center atom of every triple of a center and two of its neighbors ({class}`~schnetpack.transform.CollectAtomTriples`) | `(n_triples,)` |
| `_idx_j_triples`, `_idx_k_triples` | `idx_j_triples`, `idx_k_triples` | the two neighbors of every triple, as positions in the pair list: `_idx_j[_idx_j_triples]` is the atom, `_Rij[_idx_j_triples]` its vector | `(n_triples,)` |
| `_idx_i_lr`, `_idx_j_lr`, `_Rij_lr` | `idx_i_lr`, `idx_j_lr`, `Rij_lr` | the full neighbor list for long-range terms such as electrostatics, kept by {class}`~schnetpack.model.FilterShortRange` when it cuts `_idx_i`, `_idx_j` and `_Rij` to a short-range cutoff | as above |

## Padded batches

A loader with a cache returns batches of fixed size, filled with padding atoms and
structures ([A padded batch from the cache](../design/data_models_training.md#a-padded-batch-from-the-cache)).
Two masks mark the real rows; losses and metrics use them to leave out the padding.

| Key | Name in `properties` | Content | Shape |
| --- | --- | --- | --- |
| `_atom_mask` | `atom_mask` | 1.0 for real atoms, 0.0 for padding atoms | `(n_atoms,)` |
| `_structure_mask` | `structure_mask` | 1.0 for real structures, 0.0 for padding | `(n_structures,)` |

Here `n_atoms` and `n_structures` count the padding too. The structure rows are the
real structures, then the slots that are not filled, then one padding structure that
owns the padding atoms. `_idx` is -1 for a slot that is not filled; the padding
structure repeats the `_idx` of the first structure, so select real structures with
`_structure_mask`.

## Properties

These are the names that the shipped datasets, heads and calculators use. A dataset
may hold any other name as well. Values are in the units of the dataset.

| Key | Content | Shape |
| --- | --- | --- |
| `energy` | energy of each structure | `(n_structures,)` |
| `forces` | forces on each atom | `(n_atoms, 3)` |
| `stress` | stress tensor, an energy per volume (eV/Å³ for data in eV and Å; 1 eV/Å³ = 160.2 GPa), positive under tension as in ASE | `(n_structures, 3, 3)` |
| `strain` | strain by which the energy is differentiated to get the stress, written by {class}`~schnetpack.model.Strain` | `(n_structures, 3, 3)` |
| `dipole_moment` | dipole moment | `(n_structures, 3)` |
| `polarizability` | polarizability tensor | `(n_structures, 3, 3)` |
| `partial_charges` | charge of each atom | `(n_atoms,)` |
| `total_charge` | total charge, an input of an {class}`~schnetpack.nn.ElectronicEmbedding` | `(n_structures,)` |
| `spin_multiplicity` | spin multiplicity, an input of an {class}`~schnetpack.nn.ElectronicEmbedding` | `(n_structures,)` |
| `hessian` | second derivative of the energy by the positions | [Outputs of Response](training.md#outputs-of-response) |
| `dipole_derivatives`, `polarizability_derivatives` | derivatives by the positions, for IR and Raman spectra | [Outputs of Response](training.md#outputs-of-response) |
| `shielding`, `nuclear_spin_coupling` | magnetic response properties | [Outputs of Response](training.md#outputs-of-response) |
| `electric_field`, `magnetic_field` | external fields that the response properties are derivatives by ({class}`~schnetpack.model.StaticExternalFields`) | `(n_structures, 3)` |
| `nuclear_magnetic_moments` | magnetic moment of each nucleus; shieldings and spin couplings are derivatives by it | `(n_atoms, 3)` |
| `curvature` | curvature along a probe vector $v$, $-(\partial F/\partial R)^\top v$ | `(n_atoms, 3)` |
| `teacher_energy`, `teacher_forces`, `teacher_curvature` | targets written by the teacher in distillation ([Response properties and distillation](../examples/response_distillation.md)) | as `energy`, `forces`, `curvature` |

`properties.required_external_fields` maps each response property to the field it
needs: the electric field for dipole moments, partial charges, polarizabilities and
their derivatives, the magnetic field for shieldings and spin couplings.

The keys `_seg_m`, `_offsets_lr`, `_positions_strained` and `_cell_strained` are
defined in {mod}`schnetpack.properties`, but no SchNetPack module writes them.

### Shapes in a database

The shape of an array that is written to a database
([Your data as a database](../examples/database.py)) says how the property is
batched:

| Kind | Shape in the database | Shape in a batch | Examples |
| --- | --- | --- | --- |
| per structure | `(1, ...)` | `(n_structures, ...)` | energy `(1,)`, dipole moment `(1, 3)`, stress `(1, 3, 3)` |
| per atom | `(n_atoms, ...)` | `(n_atoms, ...)`, the structures end to end | forces `(n_atoms, 3)`, partial charges `(n_atoms,)` |

## Dynamics and generative models

| Key | Name | Content | Shape |
| --- | --- | --- | --- |
| `_momenta` | `properties.momenta` | momenta, in the units of `ase.Atoms.get_momenta()` (amu Å per ASE time unit) | `(n_atoms, 3)` |
| `_fixed_atoms` | `properties.fixed_atoms` | atoms that molecular dynamics and the optimizers hold in place ([Fixed atoms](dynamics.md#fixed-atoms)) | `(n_atoms,)`, bool |
| `_positions_reference` | `properties.R_reference` | the positions at which {class}`~schnetpack.dynamics.FreezeScaffold` holds the fixed atoms | `(n_atoms, 3)` |
| `t` | `properties.t` | time of a noised structure, one value per atom | `(n_atoms,)` |
| `t_structure` | `schnetpack.generative.STRUCTURE_TIME_KEY` | the same time, once per structure | `(n_structures,)` |

{class}`~schnetpack.generative.Diffuse` noises a structure and writes these keys for
each {class}`~schnetpack.generative.Variable`, where `<name>` is the name of the
variable:

| Key | Content |
| --- | --- |
| the key of the variable's view, e.g. `_positions` | the noisy value $x_t$ |
| `label_<name>` | the training target of the variable's parametrization |
| `weight_<name>` | the loss weight of each row; 0 on the padding rows of a padded batch |
| `t_<name>` | the variable's time, one value per atom: the key that a network reads |
| `t_structure_<name>` | the variable's time per structure, for a variable with one row per structure |
| `clean_<name>` | the clean value $x_0$, with `Diffuse(keep_clean=True)` |

`Diffuse` writes `t` and `t_structure` only when all variables share one time. With
one time per variable, a model reads the keys of the variables
([One time per variable](generation.md#one-time-per-variable)).
`Diffuse(context_key=<key>)` reads one more key, which you name: a boolean per atom
that marks the atoms it leaves without noise. At sampling,
`GaussianPrior(fixed_key=properties.fixed_atoms)` reads the mask of
`FreezeScaffold` in the same way.

{class}`~schnetpack.dynamics.HarmonicRestraint`, a guidance term, reads the pairs it
restrains from the batch, so every structure can have its own. The default keys are
attributes of the class; `n_restrained` is the number of restrained pairs in the
batch:

| Key | Attribute of `HarmonicRestraint` | Content | Shape |
| --- | --- | --- | --- |
| `_n_restraints` | `n_restraints` | number of restrained pairs of each structure | `(n_structures,)` |
| `_restraint_pairs` | `restraint_pairs` | the pairs of all structures end to end, as atom indices counted within their structure | `(n_restrained, 2)` |
| `_restraint_lengths` | `restraint_lengths` | target distance of each pair, in Å | `(n_restrained,)` |
| `_restraint_constants` | `restraint_constants` | force constant of each pair, in eV/Å² | `(n_restrained,)` |

## Units

Nothing in the library fixes the units of the data. A database stores its units, a
model works in the units it was trained in, and each program that runs a model is
told these units and converts.

| Stage | Works in | Set with | Default |
| --- | --- | --- | --- |
| Database | the units it is written with, kept in its metadata (`_distance_unit`, `_property_unit_dict`) | `distance_unit` and `property_unit_dict` of {meth}`ASEAtomsData.create <schnetpack.data.ASEAtomsData.create>` | none, both are required |
| Dataset | the stored units, or others that it converts to on reading | `distance_unit` and `property_units` of {class}`~schnetpack.data.ASEAtomsData`; `data.dataset.distance_unit` and `data.dataset.property_units` of `spk train` | the stored units |
| Model | the units of the dataset it was trained on; the model folder does not record them | | |
| {class}`~schnetpack.dynamics.ForceCalculator`, {class}`~schnetpack.dynamics.EnsembleCalculator` | eV and Å towards the driver; it converts positions and cell to the units of the model, and energy, forces and stress back | `energy_unit`, `position_unit`: the units of the model | `eV`, `Ang` |
| `spk md` with `calculator=spk` or `calculator=spk_ensemble` | the same | `calculator.energy_unit`, `calculator.position_unit` | `kcal/mol`, `Angstrom` |
| `spk md` with `calculator=lj` | the same | the same keys | `kJ/mol`, `Angstrom` |
| {class}`~schnetpack.interfaces.ase_interface.SpkCalculator`, {class}`~schnetpack.interfaces.ase_interface.SpkEnsembleCalculator` | eV and Å, the units of ASE | `energy_unit`, `position_unit`: the units of the model | `kcal/mol`, `Angstrom` |
| Drivers of {mod}`schnetpack.dynamics` | positions in Å, energies in eV, masses in amu; time steps and time constants in fs, temperatures in K, pressures in bar | fixed | |
| LAMMPS pair style | the units of the model: it converts nothing | the LAMMPS `units` style has to match the model, e.g. `units metal` for eV and Å, `units real` for kcal/mol and Å | |

A model trained in eV and Å therefore needs `calculator.energy_unit=eV` on the
`spk md` command line and `energy_unit="eV"` in `SpkCalculator`.

## Unit strings

{func}`schnetpack.units.convert_units` turns two unit strings into a conversion
factor, and every `distance_unit`, `property_units`, `energy_unit` and
`position_unit` argument goes through it. A unit string is built from the names in
`ase.units`:

| Form | Example | Meaning |
| --- | --- | --- |
| one name | `eV`, `Ha`, `Bohr`, `GPa` | the unit of that name |
| names separated by `/` | `kcal/mol`, `Ha/Bohr`, `eV/Ang/Ang` | each `/` divides by the name after it |
| names separated by a space | `Bohr Bohr Bohr` | product |
| a number in place of a string | `0.5` | the factor itself, relative to the units of ASE (eV, Å) |

Strings for common quantities:

| Quantity | Strings |
| --- | --- |
| length | `Ang` (or `Angstrom`), `Bohr`, `nm` |
| energy | `eV`, `Hartree` (or `Ha`), `kcal/mol`, `kJ/mol` |
| force | `eV/Ang`, `Hartree/Bohr`, `kcal/mol/Ang` |
| stress | `eV/Ang/Ang/Ang`, `GPa` |
| Hessian | `eV/Ang/Ang`, `Hartree/Bohr/Bohr` |
| dipole moment | `Debye` |
| time | `fs` |

- Powers (`Ang**3`, `Ang^3`) raise an error; repeat the name.
- `A` raises an error, since it is the ampere in ASE; write `Ang` or `Angstrom`.
- A property without a unit gets `None`, or a label such as `"arb. unit"`, in
  `property_unit_dict`. Such a property cannot be converted on reading.

```python
from schnetpack.units import convert_units

convert_units("kcal/mol", "eV")  # 0.0434
convert_units("Ha/Bohr", "eV/Ang")  # 51.42
convert_units("eV/Ang/Ang/Ang", "GPa")  # 160.2
```
