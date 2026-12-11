"""
The reference runs of SchNetPack 2's ``schnetpack.md``, replayed on
:class:`~schnetpack.dynamics.MolecularDynamics`: the same systems, the matching
thermostat, frame 0 of the reference file as the start, and a generator seeded as
md's global one was.

Each file in ``tests/testdata/md_reference`` is a short seeded float64 run of md on
one of two systems: two Lennard-Jones argon cells of different size, or a methanol
molecule held by springs between all its atom pairs (:class:`HarmonicPairs`). It holds
the case as JSON (thermostat, barostat, integrator, steps, seed, and a ``note`` where
an md bug touched the run) and the frames in ASE units, every ``record_every`` steps;
frame 0 is the initial state. The files were written by ``tests/md/reference_runs.py``
with md before it was removed (md merge, S0); ``gle.txt`` and ``piglet.txt`` are the
GLE matrices of those runs, and ``v2_methanol_nve.h5`` the first 40 steps of
methanol_nve as md's FileLogger wrote them (float32; energy and forces in kJ/mol and
kJ/mol/nm).
"""

import json
import pathlib

import numpy as np
import torch
from ase import Atoms
from ase.build import bulk, molecule
from torch import nn

import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.dynamics import (
    BatchNeighborList,
    BerendsenThermostat,
    ForceCalculator,
    GLEThermostat,
    Hook,
    LangevinThermostat,
    MolecularDynamics,
    NHCBarostatAnisotropic,
    NHCBarostatIsotropic,
    NHCThermostat,
    PILEBarostat,
    ring_polymer,
)
from schnetpack.interfaces.ase_interface import atoms_to_batch
from schnetpack.model import LJModel

REFERENCE_DIR = pathlib.Path(__file__).parents[2] / "testdata" / "md_reference"
#: every reference run, by name
CASES = sorted(path.stem for path in REFERENCE_DIR.glob("*.npz"))
#: md's FileLogger file of the first 40 steps of methanol_nve, every step
V2_TRAJECTORY = REFERENCE_DIR / "v2_methanol_nve.h5"

# Lennard-Jones argon: sigma (Angstrom), 4 epsilon (kJ/mol), cutoff and healing
# length (Angstrom); the neighbor list keeps pairs up to cutoff + skin
LJ = dict(r_equilibrium=3.405, well_depth=3.984264, cutoff=6.0, healing_length=1.5)
LJ_SKIN = 1.0
# springs of the methanol molecule (eV/Angstrom^2)
SPRING_CONSTANT = 20.0


def structures(system: str) -> list[Atoms]:
    """The undisplaced structures of a system."""
    if system == "argon":
        return [
            bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2)),
            bulk("Ar", "fcc", a=5.40, cubic=True).repeat((3, 2, 2)),
        ]
    if system == "methanol":
        return [molecule("CH3OH")]
    raise ValueError(system)


def load(name: str) -> tuple[dict, dict[str, np.ndarray]]:
    """A reference file: its case and its frames."""
    with np.load(REFERENCE_DIR / f"{name}.npz") as f:
        frames = {k: f[k] for k in f.files if k != "case"}
        case = json.loads(str(f["case"]))
    return case, frames


def write_gle_file(
    path: pathlib.Path, a: list[np.ndarray], c: list[np.ndarray] | None = None
):
    """A GLE matrix file as gle4md writes it: A in 1/ps, C in K, one block per normal mode."""
    lines = []
    for title, unit, blocks in (("A", "picoseconds^-1", a), ("C", "K", c)):
        if blocks is None:
            continue
        lines.append(f"# {title} MATRIX: ({unit})")
        for k, block in enumerate(blocks):
            if len(blocks) > 1:
                lines.append(f"# Matrix for normal mode {k}")
            lines += [" ".join(f"{x:.16e}" for x in row) for row in block]
    path.write_text("\n".join(lines) + "\n")


class HarmonicPairs(nn.Module):
    """
    Springs between all atom pairs of one molecule, E = k/2 sum_{i<j} (r_ij - r0_ij)^2
    with r0 the pair distances of ``positions``, on batches whose structures are all
    copies of that molecule. Positions in Angstrom; returns the energy per structure
    (eV) and the forces (eV/Angstrom).
    """

    def __init__(self, positions: np.ndarray, k: float):
        super().__init__()
        r0 = torch.cdist(torch.tensor(positions), torch.tensor(positions))
        self.register_buffer("r0", r0.fill_diagonal_(1.0))
        self.k = k

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        n = self.r0.shape[0]
        positions = inputs[properties.R].view(-1, n, 3)
        r_ij = positions[:, :, None] - positions[:, None, :]
        eye = torch.eye(n, dtype=torch.bool, device=positions.device)
        r = torch.where(eye, 1.0, r_ij.norm(dim=-1))
        stretch = r - self.r0
        energy = 0.25 * self.k * (stretch**2).sum((1, 2))
        forces = -self.k * ((stretch / r)[..., None] * r_ij).sum(2)
        return {properties.energy: energy, properties.forces: forces.view(-1, 3)}


def no_forces(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A model under which every atom moves freely."""
    positions = inputs[properties.R]
    return {
        properties.energy: positions.new_zeros(len(inputs[properties.n_atoms])),
        properties.forces: torch.zeros_like(positions),
    }


def calculator(system: str) -> ForceCalculator:
    """The force calculator of a reference system, in float64."""
    if system == "argon":
        lj = dict(LJ)
        cutoff = lj.pop("cutoff")
        return ForceCalculator(
            LJModel(**lj, cutoff=cutoff),
            energy_unit="kJ/mol",
            stress_key=properties.stress,
            neighbor_list=BatchNeighborList(
                trn.MatScipyNeighborList(cutoff=cutoff), cutoff_skin=LJ_SKIN
            ),
            dtype=torch.float64,
        )
    model = HarmonicPairs(structures(system)[0].positions, SPRING_CONSTANT)
    return ForceCalculator(model, dtype=torch.float64)


def thermostat(spec: dict | None):
    """The thermostat of the port that matches an md thermostat spec."""
    if spec is None:
        return None
    spec = dict(spec)
    cls = spec.pop("cls")
    if cls == "BerendsenThermostat":
        # md applies the full time step in both half steps
        return BerendsenThermostat(spec["temperature_bath"], spec["time_constant"] / 2)
    if cls == "LangevinThermostat":
        return LangevinThermostat(**spec)
    if cls == "PILELocalThermostat":
        return LangevinThermostat(**spec, centroid="local")
    if cls == "PILEGlobalThermostat":
        return LangevinThermostat(**spec, centroid="global")
    if cls == "TRPMDThermostat":
        return LangevinThermostat(
            spec["temperature_bath"], centroid=None, damping=spec["damping_factor"]
        )
    if cls == "NHCThermostat":
        return NHCThermostat(**spec)
    if cls == "NHCRingPolymerThermostat":
        centroid = "local" if spec.pop("local") else "global"
        return NHCThermostat(**spec, centroid=centroid)
    if cls in ("GLEThermostat", "RPMDGLEThermostat", "PIGLETThermostat"):
        return GLEThermostat(
            spec["temperature_bath"], str(REFERENCE_DIR / spec["gle_file"])
        )
    raise NotImplementedError(cls)


def barostat(spec: dict | None):
    """The barostat of the port that matches an md barostat spec."""
    if spec is None:
        return None
    spec = dict(spec)
    cls = {
        "NHCBarostatIsotropic": NHCBarostatIsotropic,
        "NHCBarostatAnisotropic": NHCBarostatAnisotropic,
        "PILEBarostat": PILEBarostat,
    }[spec.pop("cls")]
    return cls(**spec)


class Recorder(Hook):
    """Records the state at the start and every ``every`` steps, shaped as md's."""

    def __init__(self, every: int, n_beads: int = 1):
        self.every, self.n_beads, self.frames = every, n_beads, []

    def _record(self, batch):
        n = self.n_beads
        self.frames.append(
            dict(
                positions=batch[properties.R].view(n, -1, 3).numpy().copy(),
                momenta=batch[properties.momenta].view(n, -1, 3).numpy().copy(),
                cells=batch[properties.cell].view(n, -1, 3, 3).numpy().copy(),
                energy=batch[properties.energy].view(n, -1).numpy().copy(),
            )
        )

    def start(self, dynamics, batch):
        self._record(batch)

    def after_step(self, batch, step, n_steps):
        if step % self.every == 0:
            self._record(batch)
        return batch


def start_batch(case: dict, start: dict[str, np.ndarray]) -> dict:
    """The batch of frame 0 of a reference file."""
    batch = atoms_to_batch(structures(case["system"]), dtype=torch.float64)
    batch = ring_polymer(batch, case["n_beads"])
    return {
        **batch,
        properties.R: torch.tensor(start["positions"][0].reshape(-1, 3)),
        properties.momenta: torch.tensor(start["momenta"][0].reshape(-1, 3)),
        properties.cell: torch.tensor(start["cells"][0].reshape(-1, 3, 3)),
    }


def run_port(case: dict, start: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Run a case on MolecularDynamics from frame 0 of ``start``."""
    recorder = Recorder(case["record_every"], case["n_beads"])
    md = MolecularDynamics(
        calculator(case["system"]),
        case["integrator"]["time_step"],
        thermostat=thermostat(case["thermostat"]),
        barostat=barostat(case["barostat"]),
        n_beads=case["n_beads"],
        bead_temperature=case["integrator"].get("temperature"),
        hooks=[recorder],
        seed=case["seed"],
    )
    md.run(start_batch(case, start), case["n_steps"])
    return {k: np.stack([f[k] for f in recorder.frames]) for k in recorder.frames[0]}
