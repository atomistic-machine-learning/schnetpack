import numpy as np
import pytest

from schnetpack.dynamics.md.spectra import IRSpectrum, PowerSpectrum, RamanSpectrum

C_CM_PER_FS = 2.99792458e-5  # speed of light in cm/fs
TIME_STEP = 0.5  # fs
TIME = np.arange(4000) * TIME_STEP


class FakeLoader:
    """The parts of HDF5Loader the spectra use."""

    time_step = TIME_STEP

    def __init__(self, velocities=None, **properties):
        self.velocities = velocities
        self.properties = properties

    def get_velocities(self, mol_idx=0):
        return self.velocities

    def get_property(self, name, atomistic, mol_idx=0):
        return self.properties[name]


def wave(wavenumber):
    return np.sin(2 * np.pi * wavenumber * C_CM_PER_FS * TIME)


def peak(frequencies, intensities, wavenumber):
    i = np.argmin(np.abs(frequencies - wavenumber))
    return intensities[i - 5 : i + 6].max()


def test_power_spectrum_fixed_atom_no_nan():
    velocities = np.random.default_rng(0).normal(size=(TIME.size, 3, 3)) * 0.01
    velocities[:, 2] = 0.0  # a fixed atom
    spectrum = PowerSpectrum(FakeLoader(velocities), resolution=1024)
    spectrum.compute_spectrum()
    _, intensities = spectrum.get_spectrum()
    assert np.isfinite(intensities).all()


def test_power_spectrum_all_constant_gives_zeros():
    spectrum = PowerSpectrum(FakeLoader(np.ones((TIME.size, 2, 3))), resolution=1024)
    spectrum.compute_spectrum()
    _, intensities = spectrum.get_spectrum()
    np.testing.assert_array_equal(intensities, 0.0)


def test_power_spectrum_peaks_at_signal_frequency():
    velocities = np.zeros((TIME.size, 2, 3))
    velocities[:, 0, 0] = wave(1500.0)
    spectrum = PowerSpectrum(FakeLoader(velocities), resolution=1024)
    spectrum.compute_spectrum()
    frequencies, intensities = spectrum.get_spectrum()
    assert abs(frequencies[np.argmax(intensities)] - 1500.0) < 10.0


def test_ir_spectrum_keeps_relative_strengths():
    # The time derivative of the dipole is what is correlated, so the dipole is the
    # integral: amplitude / (2 pi nu c) gives derivative amplitudes 1 and 0.01.
    dipole = np.zeros((TIME.size, 3))
    for axis, (amplitude, wavenumber) in enumerate([(1.0, 1000.0), (0.01, 3000.0)]):
        omega = 2 * np.pi * wavenumber * C_CM_PER_FS
        dipole[:, axis] = -amplitude / omega * np.cos(omega * TIME)
    spectrum = IRSpectrum(FakeLoader(dipole_moment=dipole), resolution=1024)
    spectrum.compute_spectrum()
    frequencies, intensities = spectrum.get_spectrum()
    ratio = peak(frequencies, intensities, 1000.0) / peak(
        frequencies, intensities, 3000.0
    )
    assert 3e3 < ratio < 3e4  # amplitude ratio 100, power ratio 1e4


@pytest.mark.filterwarnings("ignore:divide by zero")
def test_raman_spectrum_peaks_at_signal_frequency():
    polarizability = np.zeros((TIME.size, 3, 3))
    polarizability[:, 0, 0] = wave(1200.0)
    spectrum = RamanSpectrum(
        FakeLoader(polarizability=polarizability),
        incident_frequency=19455.25,
        temperature=300.0,
        resolution=1024,
    )
    spectrum.compute_spectrum()
    (frequencies, xx), (_, xy) = spectrum.get_spectrum()
    # The cross section grows like 1/frequency^2 towards 0, so look above 500 cm^-1.
    above = frequencies > 500.0
    assert abs(frequencies[above][np.argmax(xx[above])] - 1200.0) < 10.0
    np.testing.assert_array_equal(xy, 0.0)
