"""AseModel: an ASE calculator as the model of a ForceCalculator."""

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
from schnetpack.interfaces.ase_interface import AseModel, atoms_to_batch, batch_to_atoms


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
