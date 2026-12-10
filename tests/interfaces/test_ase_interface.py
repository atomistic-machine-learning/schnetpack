"""AseModel, an ASE calculator as the model of a ForceCalculator; and the ASE
calculators of schnetpack models."""

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.calculators.emt import EMT

from schnetpack import properties
from schnetpack.dynamics import (
    ForceCalculator,
    MolecularDynamics,
    NHCBarostatIsotropic,
    maxwell_boltzmann,
)
from schnetpack.interfaces.ase_interface import (
    AseModel,
    SpkCalculator,
    SpkEnsembleCalculator,
    atoms_to_batch,
    batch_to_atoms,
)
from schnetpack.transform import ASENeighborList
from schnetpack.units import convert_units


def emt_calculator() -> ForceCalculator:
    return ForceCalculator(
        AseModel(EMT(), stress=True),
        stress_key=properties.stress,
        enable_grad=False,
        dtype=torch.float64,
    )


def check_against_emt(batch, outputs):
    n_atoms = batch[properties.n_atoms].tolist()
    for atoms, energy, forces, stress in zip(
        batch_to_atoms(batch),
        outputs[properties.energy],
        outputs[properties.forces].split(n_atoms),
        outputs[properties.stress],
    ):
        atoms.calc = EMT()
        assert energy.item() == pytest.approx(atoms.get_potential_energy(), rel=1e-12)
        np.testing.assert_allclose(forces, atoms.get_forces(), rtol=1e-12)
        np.testing.assert_allclose(stress, atoms.get_stress(voigt=False), rtol=1e-12)


def crystals() -> dict:
    structures = [bulk("Cu", cubic=True).repeat(2), bulk("Au", cubic=True)]
    for seed, atoms in enumerate(structures):
        atoms.rattle(0.05, seed=seed)
    return atoms_to_batch(structures, dtype=torch.float64)


def test_ase_model_returns_the_results_of_its_calculator_per_structure():
    batch = crystals()

    check_against_emt(batch, emt_calculator()(batch))


def test_ase_model_runs_molecular_dynamics_at_constant_pressure():
    md = MolecularDynamics(
        emt_calculator(),
        2.0,
        barostat=NHCBarostatIsotropic(1.0, 300.0, 100.0),
        seed=0,
    )
    start = maxwell_boltzmann(crystals(), 300.0)

    final = md.run(start, 3)

    volumes = [torch.linalg.det(batch[properties.cell]) for batch in (start, final)]
    assert (volumes[1] != volumes[0]).all()
    check_against_emt(final, final)


class Spring(torch.nn.Module):
    """E = |R|^2 / 2 per structure and F = -R, in the model's units; records the
    positions, the cell and the pairs it was handed."""

    def forward(self, inputs):
        self.seen = {key: value.detach().clone() for key, value in inputs.items()}
        R = inputs[properties.R]
        energy = torch.zeros(inputs[properties.n_atoms].shape[0], dtype=R.dtype)
        energy = energy.index_add(0, inputs[properties.idx_m], 0.5 * (R**2).sum(1))
        return {properties.energy: energy, properties.forces: -R}


def test_spk_calculators_hand_a_model_its_own_length_unit():
    """A model in Bohr gets the positions, the cell and the neighbor list in Bohr,
    and its energy and forces come back in eV and eV/Angstrom, as from a
    ForceCalculator."""
    atoms = bulk("Cu", cubic=True)  # nearest neighbors at 2.55 A, next at 3.61 A
    atoms.rattle(0.01, seed=0)
    bohr = convert_units("Bohr", "Angstrom")
    units = dict(energy_unit="eV", position_unit="Bohr", dtype=torch.float64)
    model = Spring()
    reference = ForceCalculator(Spring(), energy_unit="eV", position_unit="Bohr")(
        atoms_to_batch(atoms, dtype=torch.float64)
    )

    atoms.calc = SpkCalculator(model, ASENeighborList(cutoff=5.0), **units)
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()

    seen = model.seen
    np.testing.assert_allclose(seen[properties.R], atoms.positions / bohr, rtol=1e-12)
    np.testing.assert_allclose(seen[properties.cell][0], atoms.cell.array / bohr)
    # the cutoff of 5 Bohr (2.65 A) holds the 12 nearest neighbors of each atom
    assert seen[properties.idx_i].shape[0] == 4 * 12
    assert energy == pytest.approx(reference[properties.energy].item(), rel=1e-12)
    np.testing.assert_allclose(forces, reference[properties.forces], rtol=1e-12)
    np.testing.assert_allclose(forces, -atoms.positions / bohr**2, rtol=1e-12)

    ensemble = SpkEnsembleCalculator(
        [Spring(), Spring()], ASENeighborList(cutoff=5.0), **units
    )
    atoms.calc = ensemble
    assert atoms.get_potential_energy() == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(atoms.get_forces(), forces, rtol=1e-12)
