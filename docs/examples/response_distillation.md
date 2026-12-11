# Response properties and distillation

After this page you can train two kinds of model whose targets are not plain
reference energies and forces: with `experiment=response`, a model whose dipole
moment, polarizability and nuclear shieldings are derivatives of its energy with
respect to external fields; with `experiment=distillation`, a small *student* model
trained on the predictions of a frozen *teacher* model. You need:
[Train a model on your data](train.py). The docs build runs none of the commands on
this page.

## Response properties

### The data

The response experiment trains on a database with the keys `energy`, `forces`,
`dipole_moment`, `polarizability` and `shielding`.
{class}`~schnetpack.interfaces.orca.OrcaParser` writes such a database from ORCA
output files:

```python
import glob

from schnetpack.interfaces.orca import OrcaParser

parser = OrcaParser(
    "orca_data.db",
    target_properties=[
        "energy", "forces", "dipole_moment", "polarizability", "shielding"
    ],
    distance_unit="Bohr",
    property_units={"energy": "Hartree", "forces": "Hartree/Bohr"},
)
parser.parse_data(glob.glob("calculations/*.out"))
```

The parser keeps ORCA's atomic units: positions in Bohr, energies in Hartree,
forces in Hartree/Bohr, and the dipole moment, polarizability and shieldings in
atomic units. Name the units of positions, energy and forces as above. Without them
the database records the number 1.0 as every unit, which a unit conversion on reading
takes as ASE's base units (Å and eV): it would then read Bohr as Å and Hartree as eV.

### The idea

The model learns one energy $E(R, \mathbf{F}, \mathbf{B}, \mathbf{I})$ of the
positions $R$, an external electric field $\mathbf{F}$, a magnetic field $\mathbf{B}$
and the nuclear magnetic moments $\mathbf{I}$. The response properties are its
derivatives:

$$
\boldsymbol{\mu} = -\frac{\partial E}{\partial \mathbf{F}}, \qquad
\boldsymbol{\alpha} = -\frac{\partial^2 E}{\partial \mathbf{F}^2}, \qquad
\boldsymbol{\sigma}_i = \frac{\partial^2 E}{\partial \mathbf{B}\,\partial \mathbf{I}_i},
$$

the dipole moment, the polarizability and the shielding tensor of atom $i$
(Gastegger, Schütt and Müller, Chem. Sci. 12, 11473 (2021)). Three modules work
together. {class}`~schnetpack.model.StaticExternalFields`, an input module, puts zero
fields into the batch unless the batch already holds one.
{class}`~schnetpack.model.FieldSchNet`, the representation, couples the atomic
features to these fields, so that the energy depends on them.
{class}`~schnetpack.model.Response`, an output module after the energy head, takes the
derivatives with autograd.

### With spk

```bash
spk train experiment=response data.dataset.datapath=orca_data.db \
    data.dataset.distance_unit=Bohr data.num_train=<n> data.num_val=<n>
```

The experiment trains `FieldSchNet` on all five properties. It expects the positions
in Bohr: its cutoff of 9.448 Bohr is 5 Å. `data.dataset.distance_unit=Bohr` keeps
them in Bohr; without it the experiment's own setting, the number 1.0, converts the
positions of a database recorded in Bohr to Å when they are read.
Shieldings differ in size by element, so {class}`~schnetpack.transform.SplitShielding`
splits them, in the labels and in the predictions, into `shielding_1`,
`shielding_6` and `shielding_8`, each with a loss term of its own. To train on fewer
properties or other elements, write an experiment of your own.

### In Python

The data module of the experiment, with the same three batch transforms.
`ASEAtomsData` keeps the units of the database, Bohr here:

```python
import schnetpack as spk
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.data import ASEAtomsData
from schnetpack.lightning import AtomsDataModule

cutoff = 9.448  # 5 Å in Bohr

dataset = ASEAtomsData(
    "orca_data.db",
    transforms=[trn.SubtractCenterOfMass(), trn.MatScipyNeighborList(cutoff=cutoff)],
)
datamodule = AtomsDataModule(
    dataset,
    batch_size=10,
    num_train=0.8,
    num_val=0.1,
    batch_transforms=[
        trn.RemoveOffsets(properties.energy, remove_mean=True),
        trn.CastTo32(),
        trn.SplitShielding(properties.shielding, atomic_numbers=[1, 6, 8]),
    ],
)
```

The same model:

```python
n_atom_basis = 128
response_properties = [
    properties.forces,
    properties.dipole_moment,
    properties.polarizability,
    properties.shielding,
]

model = spk.model.NeuralNetworkPotential(
    representation=spk.model.FieldSchNet(
        n_atom_basis=n_atom_basis,
        n_interactions=5,
        radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
        response_properties=response_properties,
    ),
    input_modules=[
        spk.model.PairwiseDistances(),
        spk.model.StaticExternalFields(response_properties=response_properties),
    ],
    output_modules=[
        spk.model.Atomwise(n_in=n_atom_basis, output_key=properties.energy),
        trn.ScaleProperty(properties.energy),  # scale set from the training data
        spk.model.Response(
            energy_key=properties.energy, response_properties=response_properties
        ),
        trn.SplitShielding(properties.shielding, atomic_numbers=[1, 6, 8]),
    ],
    postprocessors=[trn.CastTo64(), trn.AddOffsets(properties.energy, add_mean=True)],
)
```

All three modules take the same `response_properties` and work out from it which
fields and derivatives they need. `AtomisticTask` trains it like the model of
[Train a model on your data](train.py), with one `ModelOutput` per property and
`shielding_1`, `shielding_6` and `shielding_8` in place of `shielding`; their loss
weights are in the experiment file `configs/experiment/response.yaml`
([Reference: Training](../reference/training.md#shipped-experiments)). Like forces,
the response properties need autograd, also at prediction time.

### Use the predictions

`spk predict` needs `enable_grad=true`, as for forces
([Use a trained model](trained_model.md#predict-on-a-database-with-spk)). It reads
the positions as stored, so the database has to be in Bohr, like the training data:

```bash
spk predict model_dir=runs/<run> db=structures_bohr.db out=predictions enable_grad=true
```

In Python, {func}`~schnetpack.load_model` reads the model and
{class}`~schnetpack.interfaces.ase_interface.AtomsConverter` turns ASE structures into a batch. The
converter passes the positions on as they are, so convert them to Bohr first:

```python
import torch
from ase import units
from ase.io import read

import schnetpack as spk
from schnetpack import properties
from schnetpack.interfaces import AtomsConverter

model = spk.load_model("runs/<run>/best_model")
atoms = read("molecule.xyz")
atoms.positions /= units.Bohr  # the response experiment trains in Bohr
converter = AtomsConverter(
    neighbor_list=spk.transform.MatScipyNeighborList(cutoff=9.448)
)

results = model(converter(atoms))  # energy, forces, dipole_moment, ...

batch = converter(atoms)
batch[properties.electric_field] = torch.tensor([[0.0, 0.0, 0.01]])  # one per structure
results_in_field = model(batch)
```

The results are in the units of the training data, here atomic units. The second
call predicts in an electric field of 0.01 atomic units along z;
`StaticExternalFields` leaves a field that is in the batch as it is.

In molecular dynamics with `spk md`, `calculator.energy_unit=Hartree` and
`calculator.position_unit=Bohr` give the units of the model (the calculator assumes
kcal/mol and Å), and `'dynamics.outputs=[dipole_moment]'` and
`'callbacks.hdf5.properties=[energy,dipole_moment]'` record the dipole moment of every
step ([Further model outputs](../reference/dynamics.md#further-model-outputs)); an IR
spectrum is computed from it as in
[Vibrational spectra](../reference/dynamics.md#vibrational-spectra).

## Distillation

### The idea

A teacher supplies three targets for every batch the student sees: its energy, its
forces, and its curvature $H_t v$, its Hessian along a random vector $v$ (the
*probe*), drawn from $\mathcal N(0, 1)$ per atom and Cartesian component in every
training step. The dataset needs structures only, no labels. The student is probed
along the same $v$, and since

$$
\mathbb E_v\,\lVert(H_s - H_t)\,v\rVert^2 = \lVert H_s - H_t\rVert_F^2 ,
$$

the squared error of the two products measures, on average, the squared Frobenius
distance of the two Hessians (Amin, Raja and Krishnapriyan, ICLR 2025). The teacher's
energy is relative to its own offsets per element; before training they are written
into the student's {class}`~schnetpack.transform.AddOffsets`, so the student adds the
same offsets.

### With spk

The teacher is a SchNetPack model folder, for example the `best_model` of a run:

```bash
spk train experiment=distillation data.dataset.datapath=structures.db \
    data.num_train=<n> data.num_val=<n> \
    task.teacher.model_path=$PWD/runs/teacher/best_model
```

The teacher's path is absolute (`$PWD/`), as the other paths of `spk train`
([The spk command](spk_command.md#folders-and-paths)). The experiment trains a PaiNN student on `teacher_energy`,
`teacher_forces` and `teacher_curvature` with the loss weights 0.01, 0.99 and 0.1.
The curvature weight is a starting value: curvature errors are far larger than force
errors, so try several.

A MACE model as teacher, here MACE-OFF23 for organic molecules, is read from a
`torch.export` archive (`.pt2`). Loading an archive needs no `mace-torch`; writing one
does:

```bash
pip install "schnetpack[mace]"
```

```python
from schnetpack.interfaces.mace_interface import export_mace_off

path = export_mace_off("medium")  # downloads the weights on first use
```

`export_mace_off` returns the path of the archive,
`MACE-OFF23_medium_mace-<version>.pt2`. The option `task/teacher=mace` selects the MACE teacher:

```bash
spk train experiment=distillation task/teacher=mace \
    task.teacher.model_path=<path> \
    data.dataset.datapath=structures.db data.num_train=<n> data.num_val=<n>
```

The teacher's cutoff, `globals.teacher_cutoff`, must not be below the `r_max` of the
MACE model, which is 5 Å for MACE-OFF23, the value the option sets. MACE-OFF is
licensed for academic use only (Academic Software License).

Teacher and student read one neighbor list, built by the data pipeline at the larger
of their two cutoffs by {class}`~schnetpack.transform.DistillationNeighborList`. Each
model prunes it to its own cutoff: the student with the input module
{class}`~schnetpack.model.FilterShortRange`, the teacher in its wrapper.

### In Python

The same run with a SchNetPack teacher:

```python
import pytorch_lightning as pl
import torch

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.data import ASEAtomsData
from schnetpack.lightning import AtomisticTask, AtomsDataModule, ModelCheckpoint
from schnetpack.train import SchNetPackTeacher

cutoff = teacher_cutoff = 5.0  # Å
teacher = SchNetPackTeacher("runs/teacher/best_model", cutoff=teacher_cutoff)

dataset = ASEAtomsData(
    "structures.db",
    load_properties=[],  # every target comes from the teacher
    transforms=[
        trn.SubtractCenterOfMass(),
        trn.DistillationNeighborList(
            trn.MatScipyNeighborList(cutoff=cutoff),
            teacher_cutoff=teacher_cutoff,
            teacher_distance_unit="Ang",
            student_distance_unit="Ang",
        ),
    ],
)
datamodule = AtomsDataModule(
    dataset,
    batch_size=10,
    num_train=0.8,
    num_val=0.1,
    batch_transforms=[trn.CastTo32()],
)

n_atom_basis = 128
student = spk.model.NeuralNetworkPotential(
    representation=spk.model.PaiNN(
        n_atom_basis=n_atom_basis,
        n_interactions=3,
        radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
    ),
    input_modules=[spk.model.PairwiseDistances(), spk.model.FilterShortRange(cutoff)],
    output_modules=[
        spk.model.Atomwise(n_in=n_atom_basis, output_key="energy"),
        spk.model.Forces(),
    ],
    postprocessors=[
        trn.CastTo64(),
        trn.AddOffsets("energy", add_mean=True, add_atomrefs=True),
    ],
)
outputs = [
    spk.ModelOutput(
        "energy",
        target_property=properties.teacher_energy,
        loss_fn=torch.nn.MSELoss(),
        loss_weight=0.01,
    ),
    spk.ModelOutput(
        "forces",
        target_property=properties.teacher_forces,
        loss_fn=torch.nn.MSELoss(),
        loss_weight=0.99,
    ),
    spk.ModelOutput(
        properties.curvature,
        target_property=properties.teacher_curvature,
        loss_fn=torch.nn.MSELoss(),
        loss_weight=0.1,
    ),
]
task = AtomisticTask(
    model=student,
    outputs=outputs,
    teacher=teacher,
    optimizer_cls=torch.optim.AdamW,
    optimizer_args={"lr": 5e-4},
)
trainer = pl.Trainer(
    max_epochs=100,
    callbacks=[ModelCheckpoint(model_path="student/best_model", monitor="val_loss")],
    default_root_dir="student",
    inference_mode=False,  # the forces and the curvature are derivatives
)
trainer.fit(task, datamodule=datamodule)
```

Each `ModelOutput` names the student output it trains and, with `target_property`,
the teacher's target it is compared with. `AtomisticTask(teacher=...)` runs the
teacher on every batch and probes both models.

Distillation runs without compilation (`task.compile=true` is ignored with a warning,
`task.cuda_graph=true` refuses a teacher) and without the cached data pipeline
(`data.cache=true`). Every training step costs a teacher evaluation with its
curvature on top of the student's step. A student whose forces are a derivative of
its energy runs in train mode while its curvature is taken, in validation too, so a
student with modules that act differently in train and eval mode, such as dropout,
is refused.

## Next

- What `experiment=response` and `experiment=distillation` set, the properties
  `Response` computes and the teacher settings:
  [Reference: Training](../reference/training.md#shipped-experiments)
- Distillation in a training loop of your own, and a teacher of your own:
  [Data, models and training](../design/data_models_training.md#teacherwrapper)
- Train on fewer response properties with an experiment of your own:
  [Your own configs](own_configs.md)
- Write ORCA results or other reference data into a database:
  [Your data as a database](database.py)
- Run a trained model in Python, ASE or LAMMPS:
  [Use a trained model: predict, ASE, LAMMPS](trained_model.md)
