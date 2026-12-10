"""
MolecularDynamics: what reaches the model, how often it is called, continuing a run,
fixed atoms, the hooks of a run, and the analytic behaviour of the thermostats.
"""

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import molecule

from schnetpack import properties
from schnetpack.dynamics import (
    BerendsenThermostat,
    Checkpoint,
    ForceCalculator,
    GLEThermostat,
    LangevinThermostat,
    MolecularDynamics,
    NHCThermostat,
    RemoveCOMMotion,
    TensorBoardLogger,
    WrapPositions,
    load_checkpoint,
    maxwell_boltzmann,
    remove_rotation,
    remove_translation,
    ring_polymer,
    temperature,
)
from schnetpack.interfaces.ase_interface import atoms_to_batch
from schnetpack.transform import CastTo64
from tests.dynamics.md.reference_cases import (
    REFERENCE_DIR,
    SPRING_CONSTANT,
    HarmonicPairs,
    calculator,
    load,
    start_batch,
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
def one_thread():
    """One cpu thread, faster for these small tensors."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    yield
    torch.set_num_threads(n_threads)


class Spy(torch.nn.Module):
    """The springs of methanol, recording the keys of every call and adding a dipole."""

    def __init__(self):
        super().__init__()
        self.springs = HarmonicPairs(
            structures("methanol")[0].positions, SPRING_CONSTANT
        )
        self.calls = []

    def forward(self, inputs):
        self.calls.append(set(inputs))
        outputs = self.springs(inputs)
        n_structures = len(inputs[properties.n_atoms])
        dipole = inputs[properties.R].new_zeros(n_structures, 3)
        return {**outputs, properties.dipole_moment: dipole}


def methanol(n: int = 1) -> dict:
    """``n`` methanol molecules at 300 K, float64."""
    batch = atoms_to_batch(structures("methanol") * n, dtype=torch.float64)
    return maxwell_boltzmann(batch, T, generator=torch.Generator().manual_seed(1))


def free_particles(n_atoms: int) -> dict:
    """Argon atoms that feel no force, at 300 K."""
    rng = np.random.default_rng(0)
    atoms = Atoms("Ar" * n_atoms, positions=rng.uniform(0, 50, (n_atoms, 3)))
    batch = atoms_to_batch([atoms], dtype=torch.float64)
    return maxwell_boltzmann(batch, T, generator=torch.Generator().manual_seed(1))


def no_forces(inputs):
    positions = inputs[properties.R]
    n_structures = len(inputs[properties.n_atoms])
    return {
        properties.energy: positions.new_zeros(n_structures),
        properties.forces: torch.zeros_like(positions),
    }


def test_the_model_sees_only_the_structures():
    spy = Spy()
    md = MolecularDynamics(
        ForceCalculator(spy, dtype=torch.float64),
        0.5,
        thermostat=NHCThermostat(T, 20.0),
        outputs=[properties.dipole_moment],
        seed=0,
    )

    md.run(md.run(methanol(), 3), 3)

    seen = set.union(*spy.calls)
    assert seen <= set(atoms_to_batch(structures("methanol")))
    assert not seen & md.state_keys


@pytest.mark.parametrize("system", ["methanol", "argon"])
def test_one_model_call_per_step(system):
    calc = calculator(system)
    calls = []
    calc.model.register_forward_pre_hook(lambda module, args: calls.append(1))
    case, frames = load(f"{system}_langevin")
    md = MolecularDynamics(
        calc,
        case["integrator"]["time_step"],
        thermostat=LangevinThermostat(T, 100.0),
        outputs=[properties.energy],
        seed=0,
    )

    final = md.run(start_batch(case, frames), 5)

    assert len(calls) == 5 + 1
    if system == "argon":
        assert final[properties.stress].shape == (2, 3, 3)


@pytest.mark.parametrize(
    "thermostat",
    [
        lambda: LangevinThermostat(T, 50.0),
        lambda: NHCThermostat(T, 20.0, massive=True),
        lambda: GLEThermostat(T, str(REFERENCE_DIR / "gle.txt")),
    ],
    ids=["langevin", "nhc_massive", "gle"],
)
def test_two_runs_are_one_run(thermostat):
    def run(*n_steps):
        batch = methanol(2)
        for n in n_steps:
            md = MolecularDynamics(
                calculator("methanol"), 0.5, thermostat=thermostat(), seed=0
            )
            batch = md.run(batch, n)
        return batch

    once, twice = run(20), run(12, 8)

    for key in (properties.R, properties.momenta, MolecularDynamics.step_key):
        torch.testing.assert_close(twice[key], once[key], rtol=0, atol=0)


def test_a_checkpoint_continues_the_run(tmp_path):
    path = str(tmp_path / "checkpoint.pt")
    thermostat = GLEThermostat(T, str(REFERENCE_DIR / "gle.txt"))
    md = MolecularDynamics(calculator("methanol"), 0.5, thermostat=thermostat, seed=0)
    straight = md.run(methanol(), 20)

    MolecularDynamics(
        calculator("methanol"),
        0.5,
        thermostat=thermostat,
        hooks=[Checkpoint(path, every_n_steps=5)],
        seed=0,
    ).run(methanol(), 12)
    resumed = md.run(load_checkpoint(path), 8)

    torch.testing.assert_close(resumed[properties.R], straight[properties.R])
    structures_only = load_checkpoint(path, extended=False)
    assert set(structures_only) == set(methanol()) | {properties.momenta}


def test_fixed_atoms_stay_where_they_are():
    batch = methanol()
    fixed = torch.tensor([True, True, False, False, False, False])
    batch = maxwell_boltzmann({**batch, properties.fixed_atoms: fixed}, T)
    md = MolecularDynamics(
        calculator("methanol"), 0.5, thermostat=LangevinThermostat(T, 20.0), seed=0
    )

    final = md.run(batch, 20)

    torch.testing.assert_close(final[properties.R][:2], batch[properties.R][:2])
    assert (final[properties.momenta][:2] == 0).all()
    assert (final[properties.R][2:] != batch[properties.R][2:]).all()


@pytest.mark.parametrize(
    "thermostat", [None, LangevinThermostat(T, 20.0)], ids=["nve", "langevin"]
)
def test_remove_com_motion_leaves_fixed_atoms_at_rest(thermostat):
    batch = methanol()
    fixed = torch.tensor([True, True, False, False, False, False])
    batch = maxwell_boltzmann({**batch, properties.fixed_atoms: fixed}, T)
    md = MolecularDynamics(
        calculator("methanol"),
        0.5,
        thermostat=thermostat,
        hooks=[RemoveCOMMotion(every_n_steps=1, remove_rotation=True)],
        seed=0,
    )

    final = md.run(batch, 20)

    torch.testing.assert_close(final[properties.R][:2], batch[properties.R][:2])
    assert (final[properties.momenta][:2] == 0).all()
    total = final[properties.momenta][2:].sum(0)
    torch.testing.assert_close(total, torch.zeros_like(total), rtol=0, atol=1e-12)


def test_wrap_positions_moves_atoms_into_the_cell_without_changing_the_energy():
    case, frames = load("argon_nve")
    batch = start_batch(case, frames)
    shift = torch.tensor([[7.0, -11.0, 23.0]], dtype=torch.float64)
    calc = calculator("argon")
    md = MolecularDynamics(calc, 2.0, hooks=[WrapPositions()])

    final = md.run({**batch, properties.R: batch[properties.R] + shift}, 1)
    direct = MolecularDynamics(calculator("argon"), 2.0).run(batch, 1)

    cells = final[properties.cell][final[properties.idx_m]]
    frac = (final[properties.R][:, None] @ torch.linalg.inv(cells))[:, 0]
    assert ((frac >= -1e-6) & (frac < 1)).all()
    torch.testing.assert_close(final[properties.energy], direct[properties.energy])


def test_maxwell_boltzmann_draws_the_temperature():
    batch = free_particles(3000)
    args = (batch[properties.idx_m], batch[properties.n_atoms])

    drawn = maxwell_boltzmann(batch, T)
    exact = maxwell_boltzmann(batch, [T], exact=True, remove_rotation=True)

    masses = drawn[properties.masses]
    assert temperature(drawn[properties.momenta], masses, *args).item() == (
        pytest.approx(T, rel=0.05)
    )
    assert temperature(exact[properties.momenta], masses, *args).item() == (
        pytest.approx(T, rel=1e-12)
    )
    total = exact[properties.momenta].sum(0)
    torch.testing.assert_close(total, torch.zeros_like(total))
    unrotated = remove_rotation(
        batch[properties.R], exact[properties.momenta], masses, args[0], 1
    )
    torch.testing.assert_close(unrotated, exact[properties.momenta])


def well(inputs):
    """A harmonic well around 0.05 Angstrom on every coordinate."""
    d = inputs[properties.R] - 0.05
    energy = torch.zeros(len(inputs[properties.n_atoms]), dtype=d.dtype)
    energy = energy.index_add_(0, inputs[properties.idx_m], 0.5 * (d**2).sum(-1))
    return {properties.energy: energy, properties.forces: -d}


@pytest.mark.parametrize(
    "thermostat, n_beads",
    [
        (lambda: BerendsenThermostat(T, 100.0), 1),
        (lambda: LangevinThermostat(T, 100.0, centroid="global"), 1),
        (lambda: LangevinThermostat(T, 100.0, centroid="global"), 4),
    ],
    ids=["berendsen", "pile_global", "pile_global_4_beads"],
)
def test_thermostats_start_from_rest(thermostat, n_beads):
    """A batch without momenta: the rescaling thermostats keep a structure at rest
    as it is until the forces move it, instead of dividing by its zero kinetic energy."""
    batch = atoms_to_batch([molecule("H2O")], dtype=torch.float64)
    if n_beads > 1:
        batch = ring_polymer(batch, n_beads)
    md = MolecularDynamics(well, 0.5, thermostat(), n_beads=n_beads, seed=0)

    final = md.run(batch, 20)

    momenta = final[properties.momenta]
    assert torch.isfinite(momenta).all()
    args = (
        final[properties.masses],
        final[properties.idx_m],
        final[properties.n_atoms],
    )
    assert (temperature(momenta, *args) > 0).all()


def test_maxwell_boltzmann_exact_edge_cases():
    batch = atoms_to_batch([molecule("H2O")], dtype=torch.float64)
    at_rest = maxwell_boltzmann(batch, 0.0, exact=True)
    assert (at_rest[properties.momenta] == 0).all()

    # one argon atom without its translation has nothing left to scale
    water_and_argon = atoms_to_batch(
        [molecule("H2O"), Atoms("Ar", positions=[[0.0, 0.0, 0.0]])],
        dtype=torch.float64,
    )
    for seed in range(20):
        generator = torch.Generator().manual_seed(seed)
        drawn = maxwell_boltzmann(water_and_argon, T, exact=True, generator=generator)
        assert torch.isfinite(drawn[properties.momenta]).all()
        assert (drawn[properties.momenta][-1].abs() < 1e-8).all()

    all_fixed = {**batch, properties.fixed_atoms: torch.ones(3, dtype=torch.bool)}
    drawn = maxwell_boltzmann(all_fixed, T, exact=True)
    assert (drawn[properties.momenta] == 0).all()


def test_remove_translation_removes_only_the_center_of_mass_motion():
    batch = methanol(2)
    masses, idx_m = batch[properties.masses], batch[properties.idx_m]
    momenta = masses[:, None] * torch.randn_like(batch[properties.R])
    total = torch.zeros(2, 3, dtype=momenta.dtype).index_add_(0, idx_m, momenta)
    mass = torch.zeros(2, dtype=momenta.dtype).index_add_(0, idx_m, masses)

    removed = remove_translation(momenta, masses, idx_m, 2)

    remaining = torch.zeros_like(total).index_add_(0, idx_m, removed)
    torch.testing.assert_close(remaining, torch.zeros_like(remaining))
    kinetic = ((momenta**2).sum(-1) / masses).sum() / 2
    expected = kinetic - ((total**2).sum(-1) / mass).sum() / 2
    assert ((removed**2).sum(-1) / masses).sum() / 2 == pytest.approx(expected.item())


def test_remove_com_motion_hook():
    batch = methanol(2)
    pushed = batch[properties.momenta] + batch[properties.masses][:, None]
    hook = RemoveCOMMotion(every_n_steps=2, remove_rotation=True)

    kept = hook.after_step({**batch, properties.momenta: pushed}, 1, 2)
    removed = hook.after_step({**batch, properties.momenta: pushed}, 2, 2)

    assert kept[properties.momenta] is pushed
    total = torch.zeros(2, 3, dtype=pushed.dtype).index_add_(
        0, batch[properties.idx_m], removed[properties.momenta]
    )
    torch.testing.assert_close(total, torch.zeros_like(total))


def test_tensorboard_logger_writes_at_the_step_count_of_the_batch(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    batch = methanol(2)
    for n_steps in (4, 2):
        logger = TensorBoardLogger(str(tmp_path), every_n_steps=2)
        md = MolecularDynamics(calculator("methanol"), 0.5, hooks=[logger])
        batch = md.run(batch, n_steps)

    events = EventAccumulator(str(tmp_path))
    events.Reload()
    logged = {
        name: events.Scalars(f"{name}/structure_01")
        for name in ("temperature", "kinetic_energy", "potential_energy")
    }
    assert [entry.step for entry in logged["temperature"]] == [2, 4, 6]
    expected = temperature(
        batch[properties.momenta],
        batch[properties.masses],
        batch[properties.idx_m],
        batch[properties.n_atoms],
    )[1]
    assert logged["temperature"][-1].value == pytest.approx(expected.item(), rel=1e-6)
    assert logged["potential_energy"][-1].value == pytest.approx(
        batch[properties.energy][1].item(), rel=1e-6
    )


@pytest.mark.parametrize("thermostat", ["langevin", "gle", "gle_non_normal"])
def test_thermostat_keeps_free_particles_at_the_bath_temperature(thermostat, tmp_path):
    if thermostat == "langevin":
        thermostat = LangevinThermostat(T, time_constant=50.0)
    elif thermostat == "gle":
        thermostat = GLEThermostat(T, str(REFERENCE_DIR / "gle.txt"))
    else:
        write_gle_file(tmp_path / "gle.txt", [GLE_A_NON_NORMAL])
        thermostat = GLEThermostat(T, str(tmp_path / "gle.txt"))
    batch = free_particles(2000)
    values = []

    def record(batch):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        values.append(((momenta**2).mean(-1) / masses).mean().item() / (units.kB * T))
        return batch

    md = MolecularDynamics(no_forces, 1.0, thermostat=thermostat, seed=0)
    for _ in range(50):
        batch = record(md.run(batch, 10))

    assert np.mean(values[1:]) == pytest.approx(1.0, abs=0.03)


def test_nhc_counts_only_the_free_atoms():
    """Half of 200 free particles fixed: the chain thermostats the 3 N_free degrees
    of freedom of the free half, which stay at T within 0.05."""
    batch = free_particles(200)
    fixed = torch.arange(200) < 100
    batch[properties.fixed_atoms] = fixed
    batch[properties.momenta] = batch[properties.momenta].masked_fill(fixed[:, None], 0)
    args = (
        batch[properties.masses],
        batch[properties.idx_m],
        batch[properties.n_atoms],
    )
    md = MolecularDynamics(no_forces, 1.0, NHCThermostat(T, 50.0), seed=0)
    values = []
    for _ in range(100):
        batch = md.run(batch, 10)
        values.append(temperature(batch[properties.momenta], *args, fixed).item())

    assert np.mean(values[20:]) / T == pytest.approx(1.0, abs=0.05)


def test_berendsen_relaxes_the_temperature_with_its_time_constant():
    batch = free_particles(10)
    args = (
        batch[properties.masses],
        batch[properties.idx_m],
        batch[properties.n_atoms],
    )
    start = temperature(batch[properties.momenta], *args)
    batch[properties.momenta] = batch[properties.momenta] * torch.sqrt(2.0 * T / start)
    tau, n_steps = 100.0, 100  # time step 1 fs
    md = MolecularDynamics(no_forces, 1.0, thermostat=BerendsenThermostat(T, tau))

    final = md.run(batch, n_steps)

    # dT/dt = (T_bath - T) / tau
    expected = T + T * np.exp(-n_steps / tau)
    assert temperature(final[properties.momenta], *args).item() == pytest.approx(
        expected, abs=1.0
    )


def test_nve_conserves_the_energy():
    """Over 500 steps of argon the total energy stays within 1e-3 of the kinetic."""
    case, frames = load("argon_nve")
    md = MolecularDynamics(calculator("argon"), case["integrator"]["time_step"])
    batch = start_batch(case, frames)
    energies = []

    def total(batch):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        kinetic = ((momenta**2).sum(-1) / masses).sum() / 2
        return (kinetic + batch[properties.energy].sum()).item(), kinetic.item()

    for _ in range(50):
        batch = md.run(batch, 10)
        energies.append(total(batch)[0])
    start, kinetic = total(md.run(start_batch(case, frames), 0))

    assert np.abs(np.array(energies) - start).max() < 1e-3 * kinetic


def test_molecular_dynamics_needs_a_physical_force():
    calc = ForceCalculator(no_forces, kind="pseudo")
    with pytest.raises(TypeError, match="physical"):
        MolecularDynamics(calc, 1.0)


def test_masses_default_to_the_elements():
    batch = atoms_to_batch([molecule("H2O")], dtype=torch.float64)
    del batch[properties.masses]

    final = MolecularDynamics(no_forces, 1.0).run(batch, 1)

    np.testing.assert_allclose(
        final[properties.masses].numpy(), molecule("H2O").get_masses()
    )


class CastsTo64(torch.nn.Module):
    """The springs of methanol behind a CastTo64 postprocessor, as spk train saves
    models: float64 outputs whatever the inputs."""

    def __init__(self):
        super().__init__()
        self.springs = HarmonicPairs(
            structures("methanol")[0].positions, SPRING_CONSTANT
        )
        self.cast = CastTo64()

    def forward(self, inputs):
        return self.cast(self.springs(inputs))


def test_a_float32_run_stays_float32_behind_a_model_that_casts_to_float64():
    calc = ForceCalculator(CastsTo64(), dtype=torch.float32)
    md = MolecularDynamics(calc, 0.5, thermostat=LangevinThermostat(T, 20.0), seed=0)

    final = md.run(methanol(2), 10)

    assert final[properties.R].dtype == torch.float32
    assert final[properties.momenta].dtype == torch.float32
    assert final[properties.energy].dtype == torch.float64
