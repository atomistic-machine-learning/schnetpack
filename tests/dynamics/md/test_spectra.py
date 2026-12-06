"""The power spectrum of a harmonic oscillator peaks at its frequency."""

import numpy as np
import pytest
import torch
from ase import Atoms, units

from schnetpack.dynamics import (
    ForceCalculator,
    HDF5Loader,
    MolecularDynamics,
    PowerSpectrum,
    TrajectoryWriter,
)
from schnetpack.interfaces.ase_interface import atoms_to_batch
from tests.dynamics.md.reference_cases import HarmonicPairs


def test_power_spectrum_peaks_at_the_harmonic_frequency(tmp_path):
    k, bond, dt = 20.0, 0.74, 0.25  # eV/Angstrom^2, Angstrom, fs
    axis = np.ones(3) / np.sqrt(3.0)  # every velocity component moves
    atoms = Atoms("H2", positions=[np.zeros(3), bond * axis])
    springs = HarmonicPairs(atoms.positions, k)
    atoms.positions[1] += 0.05 * axis
    path = str(tmp_path / "h2.h5")
    md = MolecularDynamics(
        ForceCalculator(springs, dtype=torch.float64),
        dt,
        hooks=[TrajectoryWriter(path, properties=[], buffer_size=1000)],
    )
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        md.run(atoms_to_batch([atoms], dtype=torch.float64), 2100)
    finally:
        torch.set_num_threads(n_threads)

    spectrum = PowerSpectrum(HDF5Loader(path, load_properties=False), resolution=2048)
    spectrum.compute_spectrum(0)
    frequencies, intensities = spectrum.get_spectrum()

    reduced_mass = atoms.get_masses().prod() / atoms.get_masses().sum()
    omega = np.sqrt(k / reduced_mass) * units.fs  # 1/fs
    expected = omega / (2 * np.pi) / (units._c / 1e13)  # 1/cm
    assert frequencies[np.argmax(intensities)] == pytest.approx(expected, rel=0.005)
