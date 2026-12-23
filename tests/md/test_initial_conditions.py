import pytest
import torch
from ase import Atoms

from schnetpack import units as spk_units
from schnetpack.md import MaxwellBoltzmannInit, System


@pytest.fixture
def system():
    """Two molecules of different size, each made of many atoms of one mass."""
    rng = torch.Generator().manual_seed(0)
    molecules = [
        Atoms(f"Ar{n_atoms}", positions=torch.rand(n_atoms, 3, generator=rng).numpy())
        for n_atoms in (4000, 6000)
    ]
    system = System()
    system.load_molecules(molecules, n_replicas=2)
    return system


def test_maxwell_boltzmann_temperature_per_molecule(system):
    temperatures = [100.0, 500.0]
    initializer = MaxwellBoltzmannInit(
        temperatures, remove_center_of_mass=False, remove_translation=False
    )
    torch.manual_seed(0)
    initializer.initialize_system(system)

    assert system.momenta.shape == (2, 10000, 3)
    # every replica of a molecule is drawn at the temperature of that molecule
    expected = torch.tensor(temperatures)[None, :, None].expand(2, 2, 1)
    torch.testing.assert_close(system.temperature, expected, rtol=0.05, atol=0.0)

    # the momenta of each molecule follow its own Maxwell-Boltzmann width
    for idx_m, temperature in enumerate(temperatures):
        mask = system.index_m == idx_m
        stddev = torch.sqrt(system.masses[0, mask, 0][0] * spk_units.kB * temperature)
        torch.testing.assert_close(
            system.momenta[:, mask].std(), stddev, rtol=0.05, atol=0.0
        )


def test_maxwell_boltzmann_single_temperature(system):
    initializer = MaxwellBoltzmannInit(
        300.0, remove_center_of_mass=False, remove_translation=False
    )
    torch.manual_seed(0)
    initializer.initialize_system(system)

    expected = torch.full((2, 2, 1), 300.0)
    torch.testing.assert_close(system.temperature, expected, rtol=0.05, atol=0.0)
