"""
Analytic checks of today's md: the stationary temperature its thermostats keep, the
energy its integrators conserve, and the exact flows of the pieces with known bugs.
The checks today's md fails are marked xfail (strict) with the bug as the reason; the
port to schnetpack.dynamics fixes these bugs and carries the checks over.
"""

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import molecule

import schnetpack.md.simulation_hooks as md_hooks
from schnetpack import units as spk_units
from schnetpack.md import Simulator, System
from schnetpack.md.integrators import NPTRingPolymer, RingPolymer, VelocityVerlet
from schnetpack.md.utils import StableSinhDiv

from .reference_runs import (
    CASES,
    REFERENCE_DIR,
    calculator,
    initial_state,
    run_md,
    structures,
    write_gle_file,
)

T = 300.0

# a GLE drift matrix (1/ps) whose symmetric part is positive definite but which is not
# normal (A A^T != A^T A)
GLE_A_NON_NORMAL = 300.0 * (
    np.array(
        [
            [1.0, 0.3, 0.0, 0.2],
            [0.3, 2.0, 0.4, 0.0],
            [0.0, 0.4, 1.5, 0.3],
            [0.2, 0.0, 0.3, 0.8],
        ]
    )
    + np.array(
        [
            [0.0, 1.5, -0.7, 0.4],
            [-1.5, 0.0, 0.9, -1.2],
            [0.7, -0.9, 0.0, 1.0],
            [-0.4, 1.2, -1.0, 0.0],
        ]
    )
)


@pytest.fixture(autouse=True)
def float64_on_one_thread():
    """float64 as in the reference runs, one cpu thread (faster for small tensors)."""
    dtype, n_threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(n_threads)


class _NoForces:
    """Zero forces, so that only the thermostat changes the momenta."""

    def calculate(self, system: System):
        system.forces = torch.zeros_like(system.positions)
        system.energy = torch.zeros(system.n_replicas, system.n_molecules, 1)


class _Every(md_hooks.SimulationHook):
    """Collects ``value(system)`` every ``every`` steps."""

    def __init__(self, every: int, value):
        super().__init__()
        self.every, self.value, self.values = every, value, []

    def on_step_finalize(self, simulator: Simulator):
        if (simulator.step + 1) % self.every == 0:
            self.values.append(self.value(simulator.system))


def _free_particles(n_atoms: int, n_beads: int = 1) -> System:
    """Free argon atoms with Maxwell-Boltzmann momenta at the beads' temperature n T."""
    system = System()
    atoms = Atoms(f"Ar{n_atoms}", positions=np.zeros((n_atoms, 3)))
    system.load_molecules([atoms], n_replicas=n_beads)
    std = torch.sqrt(system.masses * spk_units.kB * n_beads * T)
    system.momenta = std * torch.randn_like(system.momenta)
    return system


def _p2(system: System) -> float:
    """<p^2 / (m kB T)> over all degrees of freedom."""
    return (system.momenta**2 / system.masses).mean().item() / (spk_units.kB * T)


@pytest.mark.parametrize(
    "thermostat",
    [
        "langevin",
        "gle",
        pytest.param(
            "gle_non_normal",
            marks=pytest.mark.xfail(
                strict=True,
                reason="md's GLE noise matrix is sqrtm(C - c1 C c1^T), but its row-form "
                "drift p c1 needs C - c1^T C c1: <p^2> is 0.90 m kT for this A",
            ),
        ),
    ],
)
def test_thermostat_keeps_free_particles_at_the_bath_temperature(thermostat, tmp_path):
    if thermostat == "langevin":
        hook = md_hooks.LangevinThermostat(T, time_constant=50.0)
    elif thermostat == "gle":
        hook = md_hooks.GLEThermostat(T, str(REFERENCE_DIR / "gle.txt"))
    else:
        write_gle_file(tmp_path / "gle.txt", [GLE_A_NON_NORMAL])
        hook = md_hooks.GLEThermostat(T, str(tmp_path / "gle.txt"))
    record = _Every(10, _p2)
    system = _free_particles(2000)

    Simulator(
        system, VelocityVerlet(1.0), _NoForces(), [hook, record], progress=False
    ).simulate(500)

    assert np.mean(record.values[10:]) == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize(
    "thermostat",
    [
        lambda: md_hooks.PILELocalThermostat(T, time_constant=20.0),
        lambda: md_hooks.PILEGlobalThermostat(T, time_constant=20.0),
        pytest.param(
            lambda: md_hooks.NHCRingPolymerThermostat(
                T, time_constant=20.0, local=False
            ),
            marks=pytest.mark.slow,
        ),
        lambda: md_hooks.RPMDGLEThermostat(T, str(REFERENCE_DIR / "gle.txt")),
        lambda: md_hooks.PIGLETThermostat(T, str(REFERENCE_DIR / "piglet.txt")),
    ],
    ids=["pile_local", "pile_global", "nhc_global", "pi_gle", "piglet"],
)
def test_ring_polymer_thermostat_keeps_the_centroid_at_the_bath_temperature(thermostat):
    """Free ring polymers of 4 beads, whose centroid temperature is T; the free
    propagator is exact at any time step. (NHC with one chain per degree of freedom is
    left out: it is not ergodic for free particles.)"""
    record = _Every(5, lambda system: system.centroid_temperature.mean().item())
    system = _free_particles(1000, n_beads=4)

    Simulator(
        system,
        RingPolymer(0.5, 4, T),
        _NoForces(),
        [thermostat(), record],
        progress=False,
    ).simulate(400)

    assert np.mean(record.values[20:]) / T == pytest.approx(1.0, abs=0.04)


@pytest.mark.xfail(
    strict=True,
    reason="md's Berendsen thermostat applies the full time step in each of its two "
    "calls per step, so the temperature relaxes with tau / 2",
)
def test_berendsen_relaxes_the_temperature_with_its_time_constant():
    system = _free_particles(10)
    system.momenta = system.momenta * torch.sqrt(2.0 * T / system.temperature)
    tau, n_steps = 100.0, 100  # time step 1 fs

    Simulator(
        system,
        VelocityVerlet(1.0),
        _NoForces(),
        [md_hooks.BerendsenThermostat(T, tau)],
        progress=False,
    ).simulate(n_steps)

    # dT/dt = (T_bath - T) / tau; 410.4 K here, md gives 340.2 K
    expected = T + T * np.exp(-n_steps / tau)
    assert system.temperature.item() == pytest.approx(expected, abs=1.0)


def _total_energy(case: dict, frames: dict[str, np.ndarray]) -> np.ndarray:
    """Kinetic plus potential energy per frame, summed over beads and structures; with
    the spring energy of the ring polymer for more than one bead (eV)."""
    masses = np.concatenate([a.get_masses() for a in structures(case["system"])])
    energy = (frames["momenta"] ** 2 / (2 * masses[:, None])).sum((1, 2, 3))
    energy = energy + frames["energy"].sum((1, 2))
    n_beads = case["n_beads"]
    if n_beads > 1:
        hbar = units._hbar * units.J * units.s
        omega = n_beads * units.kB * case["integrator"]["temperature"] / hbar
        q = frames["positions"]
        stretch = ((q - np.roll(q, 1, axis=1)) ** 2).sum(-1)
        energy = energy + 0.5 * omega**2 * (masses * stretch).sum((1, 2))
    return energy


@pytest.mark.parametrize(
    "name, tolerance", [("argon_nve", 1e-3), ("methanol_rpmd", 5e-3)]
)
def test_nve_conserves_the_energy(name, tolerance):
    """Over 500 steps the total energy (of the ring polymer, with its springs) stays
    within ``tolerance`` times the initial kinetic energy: 7.5e-5 and 1.2e-3 of it over
    1000 steps today."""
    case = {**CASES[name], "n_steps": 500, "record_every": 10}
    start = initial_state(case)
    masses = np.concatenate([a.get_masses() for a in structures(case["system"])])
    kinetic = (start["momenta"] ** 2 / (2 * masses[:, None])).sum()

    energy = _total_energy(case, run_md(case, start))

    assert np.abs(energy - energy[0]).max() < tolerance * kinetic


@pytest.mark.xfail(
    strict=True,
    reason="md's PILE barostat drifts the centroid with the momenta it has already "
    "scaled by exp(-v dt)",
)
def test_pile_barostat_drifts_the_centroid_by_the_exact_flow():
    """dq/dt = p/m + v q, dp/dt = -v p, dh/dt = v h for the centroid q, its momentum p
    and the cell h, at the cell velocity v."""
    system = System()
    system.load_molecules(structures("argon"), n_replicas=2)
    system.positions = system.positions + 0.1 * torch.randn_like(system.positions)
    system.momenta = torch.randn_like(system.momenta)
    barostat = md_hooks.PILEBarostat(1000.0, 100.0, 250.0)
    simulator = Simulator(
        system,
        NPTRingPolymer(2.0, 2, 100.0, barostat),
        calculator("argon"),
        [barostat],
        progress=False,
    )
    barostat.on_simulation_start(simulator)
    dt = barostat.time_step
    x = torch.tensor([0.1, -0.05])  # v dt of each cell
    barostat.cell_momenta = x / dt * barostat.mass
    q, p, cells = (
        system.positions_normal[0].clone(),
        system.momenta_normal[0].clone(),
        system.cells.clone(),
    )

    barostat.propagate_main_step(system)

    x_atoms = x[system.index_m][:, None]
    mass = system.masses[0]
    torch.testing.assert_close(system.momenta_normal[0], p * torch.exp(-x_atoms))
    torch.testing.assert_close(system.cells, cells * torch.exp(x)[None, :, None, None])
    torch.testing.assert_close(
        system.positions_normal[0],
        q * torch.exp(x_atoms) + p / mass * dt * torch.sinh(x_atoms) / x_atoms,
    )


SINH_BUG = pytest.mark.xfail(
    strict=True,
    reason="StableSinhDiv sends every negative x to its series (x < eps, not |x| < eps), "
    "whose x^4 term is x^3",
)


@pytest.mark.parametrize(
    "x",
    [pytest.param(x, marks=SINH_BUG) for x in (-2.0, -0.5, -1e-3)]
    + [-1e-6, 0.0, 1e-6, 1e-3, 0.5, 2.0],
)
def test_stable_sinh_div_is_sinh_over_x(x):
    x = torch.tensor(x)
    expected = torch.sinh(x) / x if x != 0 else torch.tensor(1.0)

    torch.testing.assert_close(StableSinhDiv().f(x), expected, rtol=1e-12, atol=0.0)


@pytest.mark.xfail(
    strict=True,
    reason="md's remove_translation subtracts the mean momentum from every atom, not "
    "m_i P / M, which adds kinetic energy for unequal masses",
)
def test_remove_translation_removes_only_the_center_of_mass_motion():
    system = System()
    system.load_molecules([molecule("CH3OH")])
    system.momenta = system.masses * torch.randn_like(system.momenta)
    total = system.momenta.sum(1)
    kinetic = system.kinetic_energy.item()

    system.remove_translation()

    torch.testing.assert_close(system.momenta.sum(1), torch.zeros_like(total))
    expected = kinetic - (total**2).sum().item() / (2 * system.masses.sum().item())
    assert system.kinetic_energy.item() == pytest.approx(expected, rel=1e-12)
