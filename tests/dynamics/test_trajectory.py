"""
TrajectoryWriter and HDF5Loader: the round trip of a molecular dynamics run, cells and
stress, continuing a run, an optimizer's trajectory, and SchNetPack 2 files.
"""

import json

import h5py
import numpy as np
import pytest
import torch
from ase import units

from schnetpack import properties
from schnetpack.dynamics import (
    GradientDescent,
    HDF5Loader,
    Hook,
    LangevinThermostat,
    MolecularDynamics,
    TrajectoryWriter,
)
from tests.dynamics.md.reference_cases import (
    V2_TRAJECTORY,
    Recorder,
    calculator,
    load,
    start_batch,
)


@pytest.fixture(autouse=True)
def one_thread():
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n_threads)


def run(system, path, n_steps, batch=None, every=5, **writer):
    """A Langevin run of a reference system, written every ``every`` steps."""
    case, frames = load(f"{system}_langevin")
    recorder = Recorder(every)
    writer = TrajectoryWriter(str(path), every_n_steps=every, precision=64, **writer)
    md = MolecularDynamics(
        calculator(system),
        case["integrator"]["time_step"],
        thermostat=LangevinThermostat(300.0, 50.0),
        hooks=[recorder, writer],
        seed=0,
    )
    batch = md.run(start_batch(case, frames) if batch is None else batch, n_steps)
    return batch, recorder.frames[1:], case["integrator"]["time_step"]


def test_a_run_comes_back_from_the_file(tmp_path):
    path = tmp_path / "md.h5"
    final, frames, dt = run(
        "methanol", path, 20, properties=[properties.energy, properties.forces]
    )

    data = HDF5Loader(str(path))

    assert data.entries == 4
    assert data.time_step == pytest.approx(5 * dt)
    assert (
        json.loads(h5py.File(path)["molecules"].attrs["units"])["length"] == "Angstrom"
    )
    positions = np.stack([f["positions"][0] for f in frames])
    np.testing.assert_allclose(data.get_positions(), positions)
    masses = final[properties.masses].numpy()
    velocities = np.stack([f["momenta"][0] for f in frames]) / masses[:, None]
    np.testing.assert_allclose(data.get_velocities(), velocities * units.fs)
    energy = np.stack([f["energy"][0, 0] for f in frames])
    np.testing.assert_allclose(data.get_potential_energy(), energy)
    np.testing.assert_allclose(data.get_property(properties.energy, False), energy)
    np.testing.assert_allclose(
        data.get_property(properties.forces, True)[-1], final[properties.forces]
    )
    kinetic = ((final[properties.momenta] ** 2).sum(-1) / masses).sum() / 2
    assert data.get_kinetic_energy()[-1] == pytest.approx(kinetic.item())


def test_cells_and_stress_of_a_periodic_run(tmp_path):
    path = tmp_path / "md.h5"
    final, frames, _ = run("argon", path, 10)

    data = HDF5Loader(str(path))

    assert data.n_molecules == 2
    for mol in range(2):
        np.testing.assert_allclose(
            data.get_stress(mol)[-1], final[properties.stress][mol]
        )
        np.testing.assert_allclose(
            data.get_volume(mol)[-1], torch.linalg.det(final[properties.cell][mol])
        )
        assert np.isfinite(data.get_pressure(mol)).all()
    atoms = data.convert_to_atoms(1)
    assert len(atoms) == 2 and atoms[0].pbc.all()


def test_a_continued_run_appends_and_a_new_one_refuses(tmp_path):
    path = tmp_path / "md.h5"
    half, first, _ = run("methanol", path, 10)
    final, second, _ = run("methanol", path, 10, batch=half)

    data = HDF5Loader(str(path), load_properties=False)

    assert data.entries == 4
    positions = np.stack([f["positions"][0] for f in first + second])
    np.testing.assert_allclose(data.get_positions(), positions)
    with pytest.raises(FileExistsError):
        run("methanol", path, 10)


def test_a_continued_run_refuses_a_file_out_of_step(tmp_path):
    path = tmp_path / "md.h5"
    half, _, _ = run("methanol", path, 10)  # 2 entries, every 5 steps
    later = {**half, MolecularDynamics.step_key: half[MolecularDynamics.step_key] + 5}

    with pytest.raises(ValueError, match="holds 2 entries.*from step 15, after 3"):
        run("methanol", path, 10, batch=later)

    assert HDF5Loader(str(path), load_properties=False).entries == 2


class Interrupt(Hook):
    """A KeyboardInterrupt after ``step``."""

    def __init__(self, step):
        self.step = step

    def after_step(self, batch, step, n_steps):
        if step == self.step:
            raise KeyboardInterrupt
        return batch


def test_an_interrupted_run_writes_its_buffer(tmp_path):
    path = tmp_path / "md.h5"
    case, frames = load("methanol_nve")
    writer = TrajectoryWriter(str(path), every_n_steps=1, buffer_size=10)
    md = MolecularDynamics(
        calculator("methanol"),
        case["integrator"]["time_step"],
        hooks=[writer, Interrupt(15)],
    )

    with pytest.raises(KeyboardInterrupt):
        md.run(start_batch(case, frames), 20)

    assert writer.file is None
    assert HDF5Loader(str(path), load_properties=False).entries == 15


def test_an_optimizer_trajectory(tmp_path):
    path = tmp_path / "relax" / "traj.h5"  # the folder is created
    case, frames = load("methanol_nve")
    batch = start_batch(case, frames)
    batch.pop(properties.momenta)
    writer = TrajectoryWriter(str(path), every_n_steps=1, properties=[], precision=64)

    GradientDescent(calculator("methanol"), 1e-3, hooks=[writer]).run(batch, 5)

    data = HDF5Loader(str(path), load_properties=False)
    assert data.entries == 5
    assert "velocities" not in data.properties
    energy = data.get_potential_energy()
    assert (np.diff(energy) < 0).all()


def test_a_schnetpack_2_file_loads_in_angstrom_ev_and_fs():
    case, frames = load("methanol_nve")

    data = HDF5Loader(str(V2_TRAJECTORY))
    converted = HDF5Loader(
        str(V2_TRAJECTORY), property_units={properties.energy: "kJ/mol"}
    )

    # entry k holds the state after k + 1 steps; frames 1 and 2 are steps 20 and 40
    assert data.time_step == pytest.approx(case["integrator"]["time_step"], rel=1e-12)
    np.testing.assert_allclose(
        data.get_positions()[[19, 39]], frames["positions"][1:3, 0], atol=1e-6
    )
    masses = data.get_property(properties.masses, True)
    velocities = frames["momenta"][1:3, 0] / masses[:, None] * units.fs
    np.testing.assert_allclose(data.get_velocities()[[19, 39]], velocities, atol=1e-8)
    np.testing.assert_allclose(
        data.get_potential_energy()[[19, 39]], frames["energy"][1:3, 0, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        converted.get_property(properties.energy, False),
        data.get_property(properties.energy, False) * units.kJ / units.mol,
        rtol=1e-6,
    )
