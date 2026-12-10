"""
Ring-polymer molecular dynamics: the bead batch, the free propagator, the thermostats on
the centroid, the hooks that act on the centroid, and the spectrum of the centroid.
"""

import numpy as np
import pytest
import torch
from ase import Atoms, units

from schnetpack import properties
from schnetpack.dynamics import (
    BerendsenThermostat,
    ForceCalculator,
    GLEThermostat,
    HDF5Loader,
    LangevinThermostat,
    MolecularDynamics,
    NHCThermostat,
    PowerSpectrum,
    RemoveCOMMotion,
    TrajectoryWriter,
    WrapPositions,
    centroid,
    maxwell_boltzmann,
    ring_polymer,
    temperature,
)
from schnetpack.dynamics.md.thermostats import read_gle_file
from schnetpack.interfaces.ase_interface import atoms_to_batch
from tests.dynamics.md.reference_cases import (
    REFERENCE_DIR,
    HarmonicPairs,
    calculator,
    load,
    start_batch,
    structures,
    write_gle_file,
)

T = 300.0


@pytest.fixture(autouse=True)
def one_thread():
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    yield
    torch.set_num_threads(n_threads)


def no_forces(inputs):
    positions = inputs[properties.R]
    return {
        properties.energy: positions.new_zeros(len(inputs[properties.n_atoms])),
        properties.forces: torch.zeros_like(positions),
    }


def test_ring_polymer_repeats_the_structures_bead_major():
    batch = atoms_to_batch(structures("methanol") * 2, dtype=torch.float64)
    batch[properties.idx_i] = torch.tensor([0, 1, 6])
    batch[properties.idx_j] = torch.tensor([1, 0, 7])
    batch[properties.energy] = torch.zeros(2)

    beads = ring_polymer(batch, 3)

    assert properties.energy not in beads
    torch.testing.assert_close(
        beads[properties.R].view(3, 12, 3), batch[properties.R].expand(3, 12, 3)
    )
    assert beads[properties.idx_m].tolist() == [m for m in range(6) for _ in range(6)]
    assert beads[properties.idx_i].tolist() == [0, 1, 6, 12, 13, 18, 24, 25, 30]
    assert beads[properties.n_atoms].tolist() == [6] * 6
    with pytest.raises(ValueError, match="dipole_moment"):
        ring_polymer({**batch, properties.dipole_moment: torch.zeros(2, 3)}, 3)


def test_a_ring_polymer_run_needs_a_ring_polymer_batch():
    batch = atoms_to_batch(structures("methanol"), dtype=torch.float64)
    md = MolecularDynamics(no_forces, 0.5, n_beads=4, bead_temperature=T)

    with pytest.raises(ValueError, match="ring_polymer"):
        md.run(batch, 1)
    with pytest.raises(ValueError, match="classical"):
        MolecularDynamics(no_forces, 0.5, BerendsenThermostat(T, 10.0), n_beads=4)
    with pytest.raises(ValueError, match="bead_temperature"):
        MolecularDynamics(no_forces, 0.5, n_beads=4)


def free_ring_polymers(n_atoms: int, n_beads: int) -> dict:
    rng = np.random.default_rng(0)
    atoms = Atoms("Ar" * n_atoms, positions=rng.uniform(0, 50, (n_atoms, 3)))
    batch = ring_polymer(atoms_to_batch([atoms], dtype=torch.float64), n_beads)
    # beads at n T, so the centroid starts at T
    generator = torch.Generator().manual_seed(1)
    return maxwell_boltzmann(batch, n_beads * T, generator=generator)


@pytest.mark.parametrize(
    "thermostat",
    [
        lambda: LangevinThermostat(T, 20.0, centroid="local"),
        lambda: LangevinThermostat(T, 20.0, centroid="global"),
        lambda: NHCThermostat(T, 20.0, centroid="global"),
        lambda: GLEThermostat(T, str(REFERENCE_DIR / "gle.txt")),
        lambda: GLEThermostat(T, str(REFERENCE_DIR / "piglet.txt")),
    ],
    ids=["pile_local", "pile_global", "nhc_global", "pi_gle", "piglet"],
)
def test_ring_polymer_thermostat_keeps_the_centroid_at_the_bath_temperature(thermostat):
    """Free ring polymers of 4 beads, whose centroid temperature is T; the free
    propagator is exact at any time step. (NHC with one chain per degree of freedom is
    left out: it is not ergodic for free particles.)"""
    n_beads = 4
    batch = free_ring_polymers(1000, n_beads)
    md = MolecularDynamics(no_forces, 0.5, thermostat(), n_beads=n_beads, seed=0)
    rows = len(batch[properties.R]) // n_beads
    args = (batch[properties.masses][:rows], batch[properties.idx_m][:rows])
    values = []

    for _ in range(80):
        batch = md.run(batch, 5)
        momenta = centroid(batch[properties.momenta], n_beads)
        values.append(temperature(momenta, *args, batch[properties.n_atoms][:1]).item())

    assert np.mean(values[20:]) / T == pytest.approx(1.0, abs=0.04)


@pytest.mark.parametrize(
    "thermostat",
    [
        lambda: LangevinThermostat(T, 20.0, centroid="global"),
        lambda: NHCThermostat(T, 20.0, centroid="global"),
    ],
    ids=["pile_global", "nhc_global"],
)
def test_global_centroid_thermostats_count_only_the_free_atoms(thermostat):
    """The first half of 400 free ring polymers fixed: the centroid of the free half
    stays at T within 0.05."""
    n_beads = 4
    batch = free_ring_polymers(400, n_beads)
    fixed = (torch.arange(400) < 200).repeat(n_beads)
    batch[properties.fixed_atoms] = fixed
    batch[properties.momenta] = batch[properties.momenta].masked_fill(fixed[:, None], 0)
    md = MolecularDynamics(no_forces, 0.5, thermostat(), n_beads=n_beads, seed=0)
    args = (batch[properties.masses][:400], batch[properties.idx_m][:400])
    values = []
    for _ in range(80):
        batch = md.run(batch, 5)
        momenta = centroid(batch[properties.momenta], n_beads)
        n_atoms = batch[properties.n_atoms][:1]
        values.append(temperature(momenta, *args, n_atoms, fixed[:400]).item())

    assert np.mean(values[20:]) / T == pytest.approx(1.0, abs=0.05)


class GLEStub:
    """The parts of MolecularDynamics a GLE thermostat reads."""

    def __init__(self):
        self.dt, self.n_beads = 0.5 * units.fs, 4
        self.generator = torch.Generator().manual_seed(0)


def test_piglet_holds_every_normal_mode_at_its_c():
    """gle4md's PIGLET file for 4 beads at 300 K (SchNetPack 1's test file), whose C
    and non-symmetric A differ per normal mode, on free momenta (500 atoms, mass 2):
    <p^2>/m settles at C_pp in every mode, within 0.03."""
    path = str(REFERENCE_DIR / "piglet_gle4md.txt")
    thermostat = GLEThermostat(T, path)
    n_atoms = 500
    batch = {
        properties.momenta: torch.zeros(4 * n_atoms, 3, dtype=torch.float64),
        properties.masses: torch.full((4 * n_atoms,), 2.0, dtype=torch.float64),
    }
    md = GLEStub()
    batch = thermostat.init(batch, md)
    values = []
    for i in range(2000):
        batch = thermostat.half_step(batch, md)
        if i >= 1000:
            p = batch[properties.momenta].view(4, n_atoms, 3)
            values.append((p**2 / 2.0).mean((1, 2)).numpy())

    c_pp = read_gle_file(path)[1][:, 0, 0]
    np.testing.assert_allclose(np.mean(values, 0) / c_pp, 1.0, atol=0.03)


def test_gle_rejects_an_invalid_matrix_pair(tmp_path):
    """The PIGLET file with every A transposed: its noise matrix has negative
    eigenvalues in the internal modes."""
    a, c = read_gle_file(str(REFERENCE_DIR / "piglet_gle4md.txt"))
    path = tmp_path / "transposed.txt"
    picosecond = 1000.0 * units.fs
    write_gle_file(path, a.transpose(0, 2, 1) * picosecond, c / units.kB)

    with pytest.raises(ValueError, match="normal mode 1"):
        GLEThermostat(T, str(path)).init(
            {
                properties.momenta: torch.zeros(4, 3, dtype=torch.float64),
                properties.masses: torch.ones(4, dtype=torch.float64),
            },
            GLEStub(),
        )


def test_ring_polymer_nve_conserves_the_energy():
    """Over 500 steps the energy of the ring polymer with its springs stays within 5e-3
    of the initial kinetic energy (1.2e-3 over 1000 steps in SchNetPack 2's md)."""
    case, frames = load("methanol_rpmd")
    n_beads = case["n_beads"]
    md = MolecularDynamics(
        calculator("methanol"),
        case["integrator"]["time_step"],
        n_beads=n_beads,
        bead_temperature=case["integrator"]["temperature"],
    )
    hbar = units._hbar * units.J * units.s
    omega = n_beads * units.kB * case["integrator"]["temperature"] / hbar

    def energies(batch):
        momenta, masses = batch[properties.momenta], batch[properties.masses]
        kinetic = ((momenta**2).sum(-1) / masses).sum() / 2
        q = batch[properties.R].view(n_beads, -1, 3)
        stretch = ((q - q.roll(1, 0)) ** 2).sum(-1)
        springs = 0.5 * omega**2 * (masses.view(n_beads, -1) * stretch).sum()
        total = kinetic + batch[properties.energy].sum() + springs
        return total.item(), kinetic.item()

    batch = md.run(start_batch(case, frames), 0)
    start, kinetic = energies(batch)
    drift = []
    for _ in range(50):
        batch = md.run(batch, 10)
        drift.append(energies(batch)[0] - start)

    assert np.abs(drift).max() < 5e-3 * kinetic


def test_two_ring_polymer_runs_are_one_run():
    case, frames = load("methanol_rpmd_pile_global")

    def run(*n_steps):
        batch = start_batch(case, frames)
        for n in n_steps:
            md = MolecularDynamics(
                calculator("methanol"),
                0.25,
                GLEThermostat(T, str(REFERENCE_DIR / "piglet.txt")),
                n_beads=4,
                seed=0,
            )
            batch = md.run(batch, n)
        return batch

    once, twice = run(20), run(7, 13)

    torch.testing.assert_close(twice[properties.R], once[properties.R], rtol=0, atol=0)


def test_hooks_act_on_the_centroid():
    case, frames = load("methanol_rpmd")
    batch = start_batch(case, frames)
    n = case["n_beads"]
    md = MolecularDynamics(no_forces, 0.25, n_beads=n, bead_temperature=T)
    pushed = batch[properties.momenta] + 0.1 * batch[properties.masses][:, None]
    # atom 0's centroid just inside a cell face, three cells away: its beads straddle it
    start = centroid(batch[properties.R], n)[0]
    shift = torch.tensor([30.0 + 1e-4, -13.0, 7.0], dtype=torch.float64)
    shift[0] -= start[0]
    cell = 10.0 * torch.eye(3, dtype=torch.float64).expand(n, 3, 3)
    periodic = {
        **batch,
        properties.R: batch[properties.R] + shift,
        properties.cell: cell,
        properties.pbc: torch.ones(n, 3, dtype=torch.bool),
    }
    wrap, remove = WrapPositions(), RemoveCOMMotion(every_n_steps=1)
    wrap.start(md, periodic)
    remove.start(md, batch)

    wrapped = wrap.after_step(periodic, 1, 1)
    removed = remove.after_step({**batch, properties.momenta: pushed}, 1, 1)

    spread = batch[properties.R].view(n, -1, 3) - centroid(batch[properties.R], n)
    after = wrapped[properties.R].view(n, -1, 3)
    torch.testing.assert_close(after - centroid(wrapped[properties.R], n), spread)
    frac = centroid(wrapped[properties.R], n) / 10.0
    assert ((frac >= 0) & (frac < 1)).all()
    p = centroid(removed[properties.momenta], n)
    total = p.sum(0)
    torch.testing.assert_close(total, torch.zeros_like(total))
    internal = md.to_normal(removed[properties.momenta]).view(n, -1, 3)[1:]
    torch.testing.assert_close(internal, md.to_normal(pushed).view(n, -1, 3)[1:])


def test_fixed_atoms_of_a_ring_polymer_stay_where_they_are():
    case, frames = load("methanol_rpmd")
    batch = start_batch(case, frames)
    fixed = torch.tensor([True, False, False, False, False, False]).repeat(4)
    batch = {**batch, properties.fixed_atoms: fixed}
    md = MolecularDynamics(
        calculator("methanol"),
        0.25,
        LangevinThermostat(T, 20.0),
        n_beads=4,
        seed=0,
    )

    final = md.run(batch, 20)

    torch.testing.assert_close(final[properties.R][fixed], batch[properties.R][fixed])
    assert (final[properties.momenta][fixed] == 0).all()


def spectrum_peak(path: str, n_beads: int, tmp_path) -> float:
    """Peak of the centroid power spectrum of a vibrating H2, beads spread along the bond."""
    k, bond, dt = 20.0, 0.74, 0.25
    axis = np.ones(3) / np.sqrt(3.0)
    atoms = Atoms("H2", positions=[np.zeros(3), bond * axis])
    springs = HarmonicPairs(atoms.positions, k)
    atoms.positions[1] += 0.05 * axis
    batch = ring_polymer(atoms_to_batch([atoms], dtype=torch.float64), n_beads)
    spread = torch.linspace(-0.02, 0.02, 2 * n_beads, dtype=torch.float64)
    batch[properties.R] = batch[properties.R] + spread[:, None] * torch.tensor(axis)
    md = MolecularDynamics(
        ForceCalculator(springs, dtype=torch.float64),
        dt,
        n_beads=n_beads,
        bead_temperature=T,
        hooks=[TrajectoryWriter(path, properties=[], buffer_size=1000)],
    )
    md.run(batch, 2100)

    data = HDF5Loader(path, load_properties=False)
    assert data.n_replicas == n_beads
    spectrum = PowerSpectrum(data, resolution=2048)
    spectrum.compute_spectrum(0)
    frequencies, intensities = spectrum.get_spectrum()
    return frequencies[np.argmax(intensities)]


def test_md_and_rpmd_centroid_spectra_of_a_harmonic_oscillator_agree(tmp_path):
    """The centroid of a harmonic ring polymer moves as the classical oscillator, so
    both spectra peak at its frequency, while the internal modes oscillate faster."""
    masses = Atoms("H2").get_masses()
    omega = np.sqrt(20.0 / (masses.prod() / masses.sum())) * units.fs
    expected = omega / (2 * np.pi) / (units._c / 1e13)  # 1/cm

    classical = spectrum_peak(str(tmp_path / "md.h5"), 1, tmp_path)
    rpmd = spectrum_peak(str(tmp_path / "rpmd.h5"), 4, tmp_path)

    assert classical == pytest.approx(expected, rel=0.005)
    assert rpmd == pytest.approx(expected, rel=0.005)
