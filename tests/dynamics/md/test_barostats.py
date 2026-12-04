"""
Barostats: sinh(x)/x for every sign of x, the exact flow of the PILE barostat's drift,
continuing a constant-pressure run, and the combinations MolecularDynamics refuses.
"""

import pytest
import torch

from schnetpack import properties
from schnetpack.dynamics import (
    LangevinThermostat,
    MolecularDynamics,
    NHCBarostatAnisotropic,
    NHCBarostatIsotropic,
    PILEBarostat,
    sinh_over_x,
)
from tests.dynamics.md.reference_cases import barostat, calculator, start_batch
from tests.md.reference_runs import load


@pytest.fixture(autouse=True)
def one_thread():
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n_threads)


@pytest.mark.parametrize("x", [-2.0, -0.5, -1e-3, -1e-6, 0.0, 1e-6, 1e-3, 0.5, 2.0])
def test_sinh_over_x(x):
    x = torch.tensor(x, dtype=torch.float64)
    expected = torch.sinh(x) / x if x != 0 else torch.tensor(1.0, dtype=torch.float64)

    torch.testing.assert_close(sinh_over_x(x), expected, rtol=1e-12, atol=0.0)


def test_pile_barostat_drifts_the_centroid_by_the_exact_flow():
    """dq/dt = p/m + v q, dp/dt = -v p, dh/dt = v h for the centroid q, its momentum p
    and the cell h, at the cell velocity v."""
    case, frames = load("argon_rpmd_npt_exact_drift")
    pile = PILEBarostat(1000.0, 100.0, 250.0)
    md = MolecularDynamics(
        calculator("argon"),
        2.0,
        LangevinThermostat(100.0, 50.0),
        barostat=pile,
        n_beads=2,
    )
    batch = start_batch(case, frames)
    generator = torch.Generator().manual_seed(0)
    batch[properties.momenta] = torch.randn(
        batch[properties.R].shape, generator=generator, dtype=torch.float64
    )
    x = torch.tensor([0.1, -0.05], dtype=torch.float64)  # v dt of each cell
    batch[pile.keys[0]] = x / md.dt * pile._mass(batch, md)
    rows = len(batch[properties.R]) // 2
    q, p = (
        md.to_normal(batch[key])[:rows] for key in (properties.R, properties.momenta)
    )

    moved = pile.drift(batch, md)

    x_atoms = x[batch[properties.idx_m][:rows], None]
    mass = batch[properties.masses][:rows, None]
    torch.testing.assert_close(
        md.to_normal(moved[properties.momenta])[:rows], p * torch.exp(-x_atoms)
    )
    torch.testing.assert_close(
        moved[properties.cell],
        batch[properties.cell] * torch.exp(x).repeat(2)[:, None, None],
    )
    torch.testing.assert_close(
        md.to_normal(moved[properties.R])[:rows],
        q * torch.exp(x_atoms) + p / mass * md.dt * torch.sinh(x_atoms) / x_atoms,
    )


@pytest.mark.parametrize(
    "name", ["argon_npt_nhc_iso", "argon_npt_nhc_aniso", "argon_rpmd_npt_exact_drift"]
)
def test_two_constant_pressure_runs_are_one_run(name):
    case, frames = load(name)

    def run(*n_steps):
        batch = start_batch(case, frames)
        for n in n_steps:
            thermostat = case["thermostat"]
            md = MolecularDynamics(
                calculator("argon"),
                case["integrator"]["time_step"],
                LangevinThermostat(
                    **{k: v for k, v in thermostat.items() if k != "cls"}
                )
                if thermostat
                else None,
                barostat=barostat(case["barostat"]),
                n_beads=case["n_beads"],
                seed=0,
            )
            batch = md.run(batch, n)
        return batch

    once, twice = run(10), run(4, 6)

    for key in (properties.R, properties.cell):
        torch.testing.assert_close(twice[key], once[key], rtol=0, atol=0)


def test_molecular_dynamics_refuses_what_a_barostat_cannot_run():
    nhc = NHCBarostatIsotropic(1.0, 300.0, 100.0)
    with pytest.raises(ValueError, match="stress_key"):
        MolecularDynamics(calculator("methanol"), 1.0, barostat=nhc)
    with pytest.raises(ValueError, match="without a thermostat"):
        MolecularDynamics(
            calculator("argon"), 1.0, LangevinThermostat(300.0, 100.0), barostat=nhc
        )
    with pytest.raises(ValueError, match="ring polymers only"):
        MolecularDynamics(
            calculator("argon"), 1.0, barostat=PILEBarostat(1.0, 300.0, 100.0)
        )
    with pytest.raises(ValueError, match="one bead only"):
        MolecularDynamics(
            calculator("argon"),
            1.0,
            barostat=NHCBarostatAnisotropic(1.0, 300.0, 100.0),
            n_beads=2,
            bead_temperature=300.0,
        )
    case, frames = load("argon_nve")
    batch = start_batch(case, frames)
    fixed = torch.zeros(len(batch[properties.R]), dtype=torch.bool)
    with pytest.raises(ValueError, match="fixed atoms"):
        MolecularDynamics(calculator("argon"), 1.0, barostat=nhc).run(
            {**batch, properties.fixed_atoms: fixed}, 1
        )
