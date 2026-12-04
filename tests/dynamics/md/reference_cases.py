"""
The reference runs of today's md (tests/md/reference_runs.py) replayed on
:class:`~schnetpack.dynamics.MolecularDynamics`: the same systems, the matching
thermostat, frame 0 of the reference file as the start, and a generator seeded as
md's global one was.
"""

import numpy as np
import torch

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
from tests.md.reference_runs import (
    LJ,
    LJ_SKIN,
    REFERENCE_DIR,
    SPRING_CONSTANT,
    HarmonicPairs,
    structures,
)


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
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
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
    finally:
        torch.set_num_threads(n_threads)
    return {k: np.stack([f[k] for f in recorder.frames]) for k in recorder.frames[0]}
