# Molecular dynamics from 2.x to 3.0

SchNetPack 2 ran molecular dynamics (MD) in its own package, `schnetpack.md`: a
`Simulator` moved a `System` through integrator and hook objects, in internal units
(nm, kJ/mol, ps). In SchNetPack 3 one class,
{class}`~schnetpack.dynamics.MolecularDynamics`, steps the same batch, calculator and
hooks as batch-wise relaxation and sampling, in Å, eV and fs. `spkmd` becomes
`spk md`, with the same config groups.

This page sets each 2.x run next to its 3.0 form. The
[MD tutorial](tutorials/molecular_dynamics.py) explains the new API from the start, and
the [command line guide](guides/md_cli.md) covers `spk md`.

## Where each part went

`schnetpack/md/` (30 Python files) is spread over `schnetpack/dynamics/`. The MD-only
parts are in `dynamics/md/`; the calculator, neighbor list, hooks and trajectory files
are the ones relaxation and sampling use as well.

**2.x: `schnetpack/md/`**

```text
simulator.py            Simulator: the step loop
system.py               System: state in internal units
integrators.py          VelocityVerlet, RingPolymer, NPT variants
initial_conditions.py   UniformInit, MaxwellBoltzmannInit
simulation_hooks/
  thermostats*.py       10 thermostats, ring-polymer ones apart
  barostats*.py         NHC iso and aniso, PILE
  basic_hooks.py        RemoveCOMMotion, WrapPositions
  callback_hooks.py     FileLogger + streams, Checkpoint,
                        TensorBoardLogger
calculators/            SchNetPack, ensemble, LJ, ORCA
neighborlist_md.py      NeighborListMD
data/                   HDF5Loader, spectra
utils/                  normal modes, GLE files, config merger
parsers/                ORCA output parser
cli.py, md_configs/     spkmd
```

**3.0: `schnetpack/`**

```text
dynamics/md/
  molecular_dynamics.py   MolecularDynamics, maxwell_boltzmann,
                          ring_polymer, RemoveCOMMotion,
                          TensorBoardLogger
  thermostats.py          Berendsen, Langevin, NHC, GLE
  barostats.py            NHC iso and aniso, PILE
  observables.py          temperature, pressure, volume
  spectra.py              power, IR and Raman spectra
dynamics/calculator.py    ForceCalculator, EnsembleCalculator
dynamics/neighborlist.py  BatchNeighborList
dynamics/hooks.py         Checkpoint, WrapPositions
dynamics/trajectory.py    TrajectoryWriter, HDF5Loader
interfaces/               AseModel (ORCA through ASE),
                          orca.py (ORCA output parser)
model/                    LJModel
cli/md.py, configs/md/    spk md
```

## The same runs in Python

The examples use the ethanol model and structure of SchNetPack's tests
(`tests/testdata/md_ethanol.model` and `md_ethanol.xyz`); the model predicts energies in
kcal/mol. The 2.x code is that of SchNetPack 2.2.

::::{tab-set}

:::{tab-item} Classical NVT
The `System`, the integrator and the `Simulator` become one `MolecularDynamics`, and the
state is a plain batch. `FileLogger` with its two streams becomes `TrajectoryWriter`.

```python
# 2.x
import torch
from ase.io import read

import schnetpack as spk
from schnetpack import properties
from schnetpack.md import Simulator, System, UniformInit
from schnetpack.md.calculators import SchNetPackCalculator
from schnetpack.md.integrators import VelocityVerlet
from schnetpack.md.neighborlist_md import NeighborListMD
from schnetpack.md.simulation_hooks import (
    Checkpoint, FileLogger, LangevinThermostat,
    MoleculeStream, PropertyStream,
)

device = "cuda" if torch.cuda.is_available() else "cpu"

calculator = SchNetPackCalculator(
    "md_ethanol.model",
    force_key="forces",
    energy_unit="kcal/mol",
    position_unit="Angstrom",
    energy_key="energy",
    neighbor_list=NeighborListMD(
        cutoff=5.0,
        cutoff_shell=2.0,
        base_nbl=spk.transform.MatScipyNeighborList,
    ),
)

# the state lives in a System, in internal units (nm, kJ/mol, ps)
system = System()
system.load_molecules(
    read("md_ethanol.xyz"),
    n_replicas=1,
    position_unit_input="Angstrom",
)
UniformInit(
    300,
    remove_center_of_mass=True,
    remove_translation=True,
    remove_rotation=True,
).initialize_system(system)

hooks = [
    LangevinThermostat(300, time_constant=100),  # K, fs
    FileLogger(
        "nvt.hdf5",
        buffer_size=100,
        data_streams=[
            MoleculeStream(store_velocities=True),
            PropertyStream(target_properties=[properties.energy]),
        ],
    ),
    Checkpoint("nvt.chk", every_n_steps=100),
]
simulator = Simulator(
    system, VelocityVerlet(0.5), calculator, simulator_hooks=hooks
)
simulator = simulator.to(torch.float32).to(device)
simulator.simulate(2000)
```

```python
# 3.0
import torch
from ase.io import read

from schnetpack.dynamics import (
    BatchNeighborList, Checkpoint, ForceCalculator,
    LangevinThermostat, MolecularDynamics, TrajectoryWriter,
    maxwell_boltzmann,
)
from schnetpack.interfaces.ase_interface import atoms_to_batch
from schnetpack.transform import MatScipyNeighborList

device = "cuda" if torch.cuda.is_available() else "cpu"

calculator = ForceCalculator(
    "md_ethanol.model",
    energy_unit="kcal/mol",  # the unit the model was trained in
    neighbor_list=BatchNeighborList(
        MatScipyNeighborList(cutoff=5.0), cutoff_skin=2.0
    ),
    device=device,
    dtype=torch.float32,
)

# the state is a plain batch, in Angstrom, eV and amu
structures = read("md_ethanol.xyz", index=":")
batch = atoms_to_batch(structures, dtype=torch.float64)
batch = maxwell_boltzmann(
    batch, 300.0, exact=True, remove_rotation=True  # K
)

md = MolecularDynamics(
    calculator,
    time_step=0.5,  # fs
    thermostat=LangevinThermostat(300.0, time_constant=100.0),
    hooks=[
        TrajectoryWriter("nvt.hdf5"),
        Checkpoint("nvt.chk", every_n_steps=100),
    ],
    seed=0,
)
batch = md.run(batch, 2000)  # returns the final batch
```
:::

:::{tab-item} Restart
In 2.x a restart rebuilt the `Simulator` and its hooks around a loaded state. Now the
checkpoint is a batch, and the same driver runs on it. The step count, the thermostat
state and the random generator come with it, and the trajectory is appended to.

```python
# 2.x: continues the NVT tab, same calculator, imports and device
state = torch.load("nvt.chk", weights_only=False)

simulator = Simulator(
    System(),
    VelocityVerlet(0.5),
    calculator,
    simulator_hooks=[
        LangevinThermostat(300, time_constant=100),
        FileLogger(
            "nvt.hdf5",
            buffer_size=100,
            data_streams=[
                MoleculeStream(store_velocities=True),
                PropertyStream(target_properties=[properties.energy]),
            ],
        ),
    ],
)
simulator.restart_simulation(state)
simulator = simulator.to(torch.float32).to(device)
simulator.simulate(2000)  # steps 2000 to 4000
```

```python
# 3.0: continues the NVT tab, the same md
from schnetpack.dynamics import load_checkpoint

# the state, step count, thermostat state and generator
batch = load_checkpoint("nvt.chk")
# steps 2000 to 4000, appended to nvt.hdf5
batch = md.run(batch, 2000)
```
:::

:::{tab-item} Ring polymer
2.x loaded `n_replicas` copies into a `System` and picked the `RingPolymer` integrator and
a PILE thermostat class. Now `ring_polymer` copies the batch into beads, and `n_beads`
switches the step. On a ring polymer the Langevin thermostat is PILE-L;
`centroid="global"` gives PILE-G and `centroid=None` gives TRPMD.

```python
# 2.x: continues the NVT tab, same calculator and imports
from schnetpack.md.integrators import RingPolymer
from schnetpack.md.simulation_hooks import PILELocalThermostat

system = System()
system.load_molecules(
    read("md_ethanol.xyz"),
    n_replicas=4,
    position_unit_input="Angstrom",
)
UniformInit(
    300,
    remove_center_of_mass=True,
    remove_translation=True,
    remove_rotation=True,
).initialize_system(system)

simulator = Simulator(
    system,
    RingPolymer(0.25, 4, 300),  # fs, beads, K
    calculator,
    simulator_hooks=[
        PILELocalThermostat(300, time_constant=100),
        FileLogger(
            "rpmd.hdf5",
            buffer_size=100,
            data_streams=[
                MoleculeStream(store_velocities=True),
                PropertyStream(target_properties=[properties.energy]),
            ],
        ),
    ],
)
simulator = simulator.to(torch.float32).to(device)
simulator.simulate(800)
```

```python
# 3.0: continues the NVT tab, same calculator, imports, structures
from schnetpack.dynamics import ring_polymer

start = atoms_to_batch(structures, dtype=torch.float64)
# each bead is drawn on its own: at 4 x 300 K the centroid starts at 300 K
beads = maxwell_boltzmann(ring_polymer(start, 4), 4 * 300.0)

rpmd = MolecularDynamics(
    calculator,
    time_step=0.25,
    # on a ring polymer the Langevin thermostat is PILE-L
    thermostat=LangevinThermostat(300.0, time_constant=100.0),
    n_beads=4,  # springs at the thermostat's temperature
    hooks=[TrajectoryWriter("rpmd.hdf5")],
)
beads = rpmd.run(beads, 800)
```
:::

:::{tab-item} Constant pressure
2.x passed the barostat twice, to an NPT integrator and as a hook. Now it is one
argument. The NHC barostat thermostats the particles itself, so a thermostat beside it
raises an error. `crystal.model` stands for any periodic model.

```python
# 2.x: continues the NVT tab, same imports
from schnetpack.md.integrators import NPTVelocityVerlet
from schnetpack.md.simulation_hooks import NHCBarostatIsotropic

calculator = SchNetPackCalculator(
    "crystal.model",
    force_key="forces",
    energy_unit="kcal/mol",
    position_unit="Angstrom",
    energy_key="energy",
    stress_key="stress",
    neighbor_list=NeighborListMD(
        cutoff=5.0,
        cutoff_shell=2.0,
        base_nbl=spk.transform.MatScipyNeighborList,
    ),
)
system = System()
system.load_molecules(
    read("crystal.xyz"), position_unit_input="Angstrom"
)
UniformInit(300).initialize_system(system)

# target pressure in bar, temperature in K, time constant in fs
barostat = NHCBarostatIsotropic(1.0, 300, time_constant=100)
simulator = Simulator(
    system,
    NPTVelocityVerlet(0.5, barostat),
    calculator,
    simulator_hooks=[barostat],
)
simulator = simulator.to(torch.float32).to(device)
simulator.simulate(2000)
```

```python
# 3.0: continues the NVT tab, same imports
from schnetpack.dynamics import NHCBarostatIsotropic

calculator = ForceCalculator(
    "crystal.model",
    energy_unit="kcal/mol",
    stress_key="stress",  # the model is made to compute it
    neighbor_list=BatchNeighborList(
        MatScipyNeighborList(cutoff=5.0), cutoff_skin=2.0
    ),
    device=device,
    dtype=torch.float32,
)
structures = read("crystal.xyz", index=":")
crystal = atoms_to_batch(structures, dtype=torch.float64)

npt = MolecularDynamics(
    calculator,
    time_step=0.5,
    # target pressure in bar, temperature in K, time constant in fs
    barostat=NHCBarostatIsotropic(1.0, 300.0, time_constant=100.0),
    hooks=[
        TrajectoryWriter(
            "npt.hdf5", properties=["energy", "stress"]
        )
    ],
)
crystal = npt.run(maxwell_boltzmann(crystal, 300.0), 2000)
```
:::

:::{tab-item} Reading the trajectory
The loader keeps its getters. It now returns Å, eV and fs instead of nm, kJ/mol and ps,
and it reads 2.x files too.

```python
# 2.x
from schnetpack import properties
from schnetpack import units as spk_units
from schnetpack.md.data import HDF5Loader, PowerSpectrum

data = HDF5Loader("nvt.hdf5", skip_initial=500)
temperature = data.get_temperature()  # K
# in the model's unit
energy = data.get_property(properties.energy, atomistic=False)
angstrom = spk_units.unit2internal("Angstrom")  # in nm
positions = data.get_positions() / angstrom
atoms = data.convert_to_atoms()

spectrum = PowerSpectrum(data, resolution=4096)
spectrum.compute_spectrum(molecule_idx=0)
frequencies, intensities = spectrum.get_spectrum()
```

```python
# 3.0
from schnetpack.dynamics import HDF5Loader, PowerSpectrum

data = HDF5Loader("nvt.hdf5", skip_initial=500)
temperature = data.get_temperature()  # K
energy = data.get_potential_energy()  # eV
positions = data.get_positions()  # Angstrom
atoms = data.convert_to_atoms()  # list of ase.Atoms

spectrum = PowerSpectrum(data, resolution=4096)
spectrum.compute_spectrum(molecule_idx=0)
frequencies, intensities = spectrum.get_spectrum()

# a 2.x file: name the unit of its model's properties
v2 = HDF5Loader(
    "v2_run/simulation.hdf5",
    property_units={"energy": "kcal/mol"},
)
```
:::
::::

## On the command line

The config groups and the override syntax stay. `out` replaces `simulation_dir`, and
`model_dir` replaces `calculator.model_file`. It takes a model file, a model folder or
a run folder of `spk train`, and the neighbor-list cutoff now comes from the model.

::::{tab-set}

:::{tab-item} NVT
```bash
# 2.x
spkmd simulation_dir=nvt \
    calculator.model_file=md_ethanol.model \
    calculator.neighbor_list.cutoff=5.0 \
    system.molecule_file=md_ethanol.xyz \
    dynamics.n_steps=20000 \
    +dynamics/thermostat=langevin
```

```bash
# 3.0
spk md out=nvt \
    model_dir=md_ethanol.model \
    system.molecule_file=md_ethanol.xyz \
    dynamics.n_steps=20000 \
    +dynamics/thermostat=langevin
```
:::

:::{tab-item} Ring polymer
```bash
# 2.x
spkmd simulation_dir=rpmd \
    calculator.model_file=md_ethanol.model \
    calculator.neighbor_list.cutoff=5.0 \
    system.molecule_file=md_ethanol.xyz \
    dynamics/integrator=rpmd system.n_replicas=4 \
    +dynamics/thermostat=pile_local
```

```bash
# 3.0
spk md out=rpmd \
    model_dir=md_ethanol.model \
    system.molecule_file=md_ethanol.xyz \
    dynamics/integrator=rpmd system.n_replicas=4 \
    +dynamics/thermostat=pile_local
```
:::

:::{tab-item} Constant pressure
```bash
# 2.x
spkmd simulation_dir=npt \
    calculator.model_file=crystal.model \
    calculator.neighbor_list.cutoff=5.0 \
    calculator.stress_key=stress \
    system.molecule_file=crystal.xyz \
    +dynamics/barostat=nhc_iso
```

```bash
# 3.0: no thermostat, the NHC barostat thermostats the particles itself
spk md out=npt \
    model_dir=crystal.model \
    calculator.stress_key=stress \
    system.molecule_file=crystal.xyz \
    +dynamics/barostat=nhc_iso
```
:::

:::{tab-item} Restart
20,000 more steps, into a new folder:

```bash
# 2.x
spkmd simulation_dir=nvt_2 \
    load_config=nvt/.hydra/config.yaml \
    restart=nvt/checkpoint.chk \
    dynamics.n_steps=20000
```

```bash
# 3.0
spk md out=nvt_2 \
    load_config=nvt/.hydra/config.yaml \
    restart=nvt/checkpoint.chk \
    dynamics.n_steps=20000
```
:::
::::

Both versions write the same three outputs into the run folder. SchNetPack 3 also
writes the config the run really used to `.hydra/config.yaml`, including a seed drawn
when none was given; that is the file `load_config` reads back.

```text
nvt/                     after spk md out=nvt ...
├── .hydra/config.yaml   the config of the run, with its seed
├── checkpoint.chk       every 10 steps and at the end
├── simulation.hdf5      Å, eV, fs (2.x: nm, kJ/mol, ps)
├── logs/                TensorBoard
└── md.log               the log (2.x: cli.log)
```

## What behaves differently

The port was checked against 2.x: in float64 from the same start and seed, the new
driver reproduces 2.x's reference runs of every integrator, thermostat and barostat to
1e-10 Å (`tests/dynamics/md/test_reference_runs.py`), except where a 2.x bug was fixed.
What changes for a user:

```{include} ../CHANGELOG.md
:start-after: "run next to its 3.0 form, in Python and on the command line."
:end-before: "### Added"
```

The bugs of 2.x fixed on the way are listed under Fixed in the
[changelog](changelog.md).
