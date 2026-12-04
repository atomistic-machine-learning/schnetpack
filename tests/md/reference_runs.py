"""
Reference runs of :mod:`schnetpack.md`, for the port of its integrators, thermostats
and barostats into :mod:`schnetpack.dynamics`.

Each case in :data:`CASES` is a short seeded float64 run on one of two systems: two
Lennard-Jones argon cells of different size in one ``System``, or a methanol molecule
held by springs between all its atom pairs (:class:`HarmonicPairs`).
``python tests/md/reference_runs.py`` runs every case with today's md and writes one
file per case to ``tests/testdata/md_reference``: the case as JSON and the trajectory
in ASE units (Angstrom, eV, amu, ASE time), every ``record_every`` steps. Frame 0 is
the initial state: displaced positions and Maxwell-Boltzmann momenta drawn by
:func:`initial_state`, not by md, so a port starts from the same numbers by reading
frame 0. Stochastic thermostats and barostats draw their noise from torch's global
generator, seeded with the case's ``seed`` right before the run, on the cpu.

The hooks are built with float64 as torch's default dtype, so their constants (kB T,
time constants, pressures) carry no float32 rounding a float64 port would not have.

Where a known md bug touches a case, the case's ``note`` says how the fixed code
reproduces it. The other cases avoid the bugs: the GLE matrices are symmetric, and
PILE-G runs on one structure.
"""

import json
import pathlib

import numpy as np
import torch
from ase import Atoms, units
from ase.build import bulk, molecule
from torch import nn

import schnetpack.md.integrators as md_integrators
import schnetpack.md.simulation_hooks as md_hooks
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack import units as spk_units
from schnetpack.md import Simulator, System
from schnetpack.md.calculators import LJCalculator, MDCalculator
from schnetpack.md.neighborlist_md import NeighborListMD

REFERENCE_DIR = pathlib.Path(__file__).parents[1] / "testdata" / "md_reference"

# md's internal units (nm, kJ/mol, ps, amu) in ASE units
LENGTH = spk_units.length
ENERGY = spk_units.energy
MOMENTUM = spk_units.mass * spk_units.length / spk_units.time

# Lennard-Jones argon: sigma (Angstrom), 4 epsilon (kJ/mol), cutoff and healing
# length (Angstrom); the neighbor list keeps pairs up to cutoff + skin
LJ = dict(r_equilibrium=3.405, well_depth=3.984264, cutoff=6.0, healing_length=1.5)
LJ_SKIN = 1.0
# springs of the methanol molecule (eV/Angstrom^2)
SPRING_CONSTANT = 20.0

# GLE drift matrices (1/ps), symmetric and positive definite: md's noise matrix is
# right for them (it is wrong for a non-normal A)
GLE_A = np.array([[40.0, 60.0, 20.0], [60.0, 400.0, 0.0], [20.0, 0.0, 150.0]])
# PIGLET: one A and one C (K) per normal mode of a 4-bead ring polymer at 300 K
PIGLET_A = [f * GLE_A for f in (1.0, 2.0, 3.0, 4.0)]
PIGLET_C = [1200.0 * np.eye(3)] * 4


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


# per system: temperature of the initial momenta, displacement of the positions
# (Angstrom), bath temperature (K), time step (fs), thermostat time constant (fs)
SYSTEMS = {
    "argon": dict(start=150.0, displacement=0.05, bath=100.0, dt=2.0, tau=50.0),
    "methanol": dict(start=500.0, displacement=0.02, bath=300.0, dt=0.5, tau=20.0),
}


def _classical(system: str) -> dict[str, dict]:
    s = SYSTEMS[system]
    T, tau = s["bath"], s["tau"]
    nhc = dict(temperature_bath=T, time_constant=tau, chain_length=3, multi_step=2)
    thermostats = {
        "nve": None,
        "langevin": dict(
            cls="LangevinThermostat", temperature_bath=T, time_constant=tau
        ),
        "berendsen": dict(
            cls="BerendsenThermostat", temperature_bath=T, time_constant=2 * tau
        ),
        "nhc": dict(cls="NHCThermostat", massive=False, integration_order=3, **nhc),
        "nhc_massive": dict(
            cls="NHCThermostat", massive=True, integration_order=3, **nhc
        ),
        "gle": dict(cls="GLEThermostat", temperature_bath=T, gle_file="gle.txt"),
    }
    notes = {
        "berendsen": (
            "md's Berendsen applies the full time step in each of its two calls per step:"
            f" the fixed thermostat reproduces this run with time_constant {tau}"
        )
    }
    return {
        f"{system}_{kind}": dict(
            system=system,
            n_beads=1,
            integrator=dict(cls="VelocityVerlet", time_step=s["dt"]),
            thermostat=thermostat,
            barostat=None,
            note=notes.get(kind, ""),
        )
        for kind, thermostat in thermostats.items()
    }


def _ring_polymer() -> dict[str, dict]:
    T, tau = 300.0, 20.0
    nhc = dict(cls="NHCRingPolymerThermostat", temperature_bath=T, time_constant=tau)
    thermostats = {
        "rpmd": None,
        "rpmd_pile_local": dict(
            cls="PILELocalThermostat", temperature_bath=T, time_constant=tau
        ),
        "rpmd_pile_global": dict(
            cls="PILEGlobalThermostat", temperature_bath=T, time_constant=tau
        ),
        "rpmd_trpmd": dict(
            cls="TRPMDThermostat", temperature_bath=T, damping_factor=0.8
        ),
        "rpmd_nhc_local": dict(local=True, **nhc),
        "rpmd_nhc_global": dict(local=False, **nhc),
        "rpmd_gle": dict(
            cls="RPMDGLEThermostat", temperature_bath=T, gle_file="gle.txt"
        ),
        "rpmd_piglet": dict(
            cls="PIGLETThermostat", temperature_bath=T, gle_file="piglet.txt"
        ),
    }
    notes = {
        "rpmd_pile_global": (
            "one structure: md takes the extra noise term of the centroid's velocity "
            "rescaling from the first structure for every structure"
        )
    }
    return {
        f"methanol_{kind}": dict(
            system="methanol",
            n_beads=4,
            integrator=dict(
                cls="RingPolymer", time_step=0.25, n_beads=4, temperature=T
            ),
            thermostat=thermostat,
            barostat=None,
            note=notes.get(kind, ""),
        )
        for kind, thermostat in thermostats.items()
    }


def _constant_pressure() -> dict[str, dict]:
    T, dt = SYSTEMS["argon"]["bath"], SYSTEMS["argon"]["dt"]
    nhc = dict(
        target_pressure=1000.0,
        temperature_bath=T,
        time_constant=50.0,
        time_constant_cell=500.0,
        time_constant_barostat=250.0,
        chain_length=4,
        multi_step=2,
        integration_order=3,
        massive=True,
    )
    pile = dict(
        cls="PILEBarostat",
        target_pressure=1000.0,
        temperature_bath=T,
        time_constant=250.0,
    )
    return {
        "argon_npt_nhc_iso": dict(
            system="argon",
            n_beads=1,
            integrator=dict(cls="NPTVelocityVerlet", time_step=dt),
            thermostat=None,
            barostat=dict(cls="NHCBarostatIsotropic", **nhc),
            note="",
        ),
        "argon_npt_nhc_aniso": dict(
            system="argon",
            n_beads=1,
            integrator=dict(cls="NPTVelocityVerlet", time_step=dt),
            thermostat=None,
            barostat=dict(cls="NHCBarostatAnisotropic", **nhc),
            note="",
        ),
        "argon_rpmd_npt": dict(
            system="argon",
            n_beads=2,
            integrator=dict(
                cls="NPTRingPolymer", time_step=dt, n_beads=2, temperature=T
            ),
            thermostat=dict(
                cls="PILELocalThermostat", temperature_bath=T, time_constant=50.0
            ),
            barostat=pile,
            note=(
                "md's PILE barostat drifts the centroid with the momentum it has already "
                "scaled: the fixed barostat reproduces argon_rpmd_npt_exact_drift instead"
            ),
        ),
        "argon_rpmd_npt_exact_drift": dict(
            system="argon",
            n_beads=2,
            integrator=dict(
                cls="NPTRingPolymer", time_step=dt, n_beads=2, temperature=T
            ),
            thermostat=dict(
                cls="PILELocalThermostat", temperature_bath=T, time_constant=50.0
            ),
            barostat=pile,
            md_patch="exact_pile_drift",
            note=(
                "argon_rpmd_npt with md's centroid drift made the exact flow "
                "(_ExactPileDrift): the run the fixed barostat reproduces"
            ),
        ),
    }


CASES = {
    name: {**case, "n_steps": 100, "record_every": 20, "seed": 0}
    for name, case in {
        **_classical("argon"),
        **_classical("methanol"),
        **_ring_polymer(),
        **_constant_pressure(),
    }.items()
}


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


class _ModelCalculator(MDCalculator):
    """md calculator of a model in eV and Angstrom that needs no neighbor list."""

    def __init__(self, model: nn.Module):
        super().__init__(
            required_properties=[],
            force_key=properties.forces,
            energy_unit="eV",
            position_unit="Angstrom",
            energy_key=properties.energy,
        )
        self.model = model

    def calculate(self, system: System):
        self.results = self.model(self._get_system_molecules(system))
        self._update_system(system)


def calculator(system: str) -> MDCalculator:
    """The md calculator of a system."""
    if system == "argon":
        lj = dict(LJ)
        neighbor_list = NeighborListMD(
            cutoff=lj.pop("cutoff"),
            cutoff_shell=LJ_SKIN,
            base_nbl=trn.MatScipyNeighborList,
        )
        return LJCalculator(
            **lj,
            force_key=properties.forces,
            energy_unit="kJ/mol",
            position_unit="Angstrom",
            neighbor_list=neighbor_list,
            energy_key=properties.energy,
            stress_key=properties.stress,
        )
    return _ModelCalculator(
        HarmonicPairs(structures(system)[0].positions, SPRING_CONSTANT)
    )


def initial_state(case: dict) -> dict[str, np.ndarray]:
    """
    Positions displaced per bead and Maxwell-Boltzmann momenta at the system's start
    temperature without the center-of-mass momentum of each structure and bead, in ASE
    units: arrays of shape (1, n_beads, ...), frame 0 of a reference file.
    """
    s = SYSTEMS[case["system"]]
    atoms = structures(case["system"])
    n_beads = case["n_beads"]
    rng = np.random.default_rng(case["seed"])
    positions = np.concatenate([a.positions for a in atoms])
    masses = np.concatenate([a.get_masses() for a in atoms])[:, None]
    index = np.repeat(np.arange(len(atoms)), [len(a) for a in atoms])
    positions = positions + s["displacement"] * rng.normal(
        size=(n_beads, *positions.shape)
    )
    momenta = np.sqrt(masses * units.kB * s["start"]) * rng.normal(size=positions.shape)
    for m in range(len(atoms)):
        sel = index == m
        velocity = momenta[:, sel].sum(1, keepdims=True) / masses[sel].sum()
        momenta[:, sel] -= masses[sel] * velocity
    cells = np.stack([a.cell.array for a in atoms])
    return {
        "positions": positions[None],
        "momenta": momenta[None],
        "cells": np.broadcast_to(cells, (1, n_beads, *cells.shape)).copy(),
    }


class _Recorder(md_hooks.SimulationHook):
    """Records the state in ASE units at the start and after every ``every`` steps."""

    def __init__(self, every: int):
        super().__init__()
        self.every = every
        self.frames = []

    def _record(self, simulator: Simulator):
        s = simulator.system
        self.frames.append(
            dict(
                positions=(s.positions * LENGTH).numpy().copy(),
                momenta=(s.momenta * MOMENTUM).numpy().copy(),
                cells=(s.cells * LENGTH).numpy().copy(),
                energy=(s.energy[..., 0] * ENERGY).numpy().copy(),
            )
        )

    def on_simulation_start(self, simulator: Simulator):
        self._record(simulator)

    def on_step_finalize(self, simulator: Simulator):
        # md counts the step only after this hook
        if (simulator.step + 1) % self.every == 0:
            self._record(simulator)


class _ExactPileDrift:
    """
    Stands in for the sinh(x)/x of md's PILE barostat, x = v dt with v the cell
    velocity. md drifts the centroid positions with the momenta it has already scaled
    by exp(-x); returning sinh(x)/x exp(x) makes the drift the exact flow,
    q exp(x) + p/m dt sinh(x)/x.
    """

    @staticmethod
    def f(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x == 0, 1.0, torch.sinh(x) / x) * torch.exp(x)


def _hook(spec: dict | None):
    if spec is None:
        return None
    spec = dict(spec)
    cls = getattr(md_hooks, spec.pop("cls"))
    if "gle_file" in spec:
        spec["gle_file"] = str(REFERENCE_DIR / spec["gle_file"])
    return cls(**spec)


def run_md(case: dict, start: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Run a case with today's md from frame 0 of ``start``; returns the recorded frames
    (positions, momenta, cells, energy) in ASE units, stacked over frames. Runs on one
    cpu thread, which is faster for these small tensors.
    """
    default_dtype, n_threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    try:
        system = System()
        system.load_molecules(structures(case["system"]), n_replicas=case["n_beads"])
        system.positions = torch.tensor(start["positions"][0]) / LENGTH
        system.momenta = torch.tensor(start["momenta"][0]) / MOMENTUM
        system.cells = torch.tensor(start["cells"][0]) / LENGTH

        thermostat, barostat = _hook(case["thermostat"]), _hook(case["barostat"])
        hooks = [h for h in (thermostat, barostat) if h is not None]
        spec = dict(case["integrator"])
        integrator_cls = getattr(md_integrators, spec.pop("cls"))
        if barostat is not None:
            spec["barostat"] = barostat
        integrator = integrator_cls(**spec)
        if case.get("md_patch") == "exact_pile_drift":
            barostat.sinhdx = _ExactPileDrift()

        recorder = _Recorder(case["record_every"])
        simulator = Simulator(
            system,
            integrator,
            calculator(case["system"]),
            hooks + [recorder],
            progress=False,
        )
        torch.manual_seed(case["seed"])
        simulator.simulate(case["n_steps"])
    finally:
        torch.set_default_dtype(default_dtype)
        torch.set_num_threads(n_threads)
    return {k: np.stack([f[k] for f in recorder.frames]) for k in recorder.frames[0]}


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


def load(name: str) -> tuple[dict, dict[str, np.ndarray]]:
    """A reference file: its case and its frames."""
    with np.load(REFERENCE_DIR / f"{name}.npz") as f:
        frames = {k: f[k] for k in f.files if k != "case"}
        case = json.loads(str(f["case"]))
    return case, frames


def main():
    REFERENCE_DIR.mkdir(exist_ok=True)
    write_gle_file(REFERENCE_DIR / "gle.txt", [GLE_A])
    write_gle_file(REFERENCE_DIR / "piglet.txt", PIGLET_A, PIGLET_C)
    for name, case in CASES.items():
        frames = run_md(case, initial_state(case))
        np.savez_compressed(
            REFERENCE_DIR / f"{name}.npz", case=json.dumps(case), **frames
        )
        print(name, {k: v.shape for k, v in frames.items()})


if __name__ == "__main__":
    main()
