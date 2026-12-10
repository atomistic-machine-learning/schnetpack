"""AseModel, an ASE calculator as the model of a ForceCalculator; and the ASE
calculators of schnetpack models."""

import numpy as np
import pytest
import torch
from ase import Atoms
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
    AtomsConverter,
    SpkCalculator,
    SpkEnsembleCalculator,
    atoms_to_batch,
    batch_to_atoms,
)
from schnetpack.transform import ASENeighborList
from schnetpack.uncertainty import AbsoluteUncertainty, RelativeUncertainty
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


class StiffSpring(Spring):
    """Spring with a stiffness parameter, so that the dtype of the model shows."""

    def __init__(self):
        super().__init__()
        self.k = torch.nn.Parameter(torch.ones(()))

    def forward(self, inputs):
        return {key: self.k * value for key, value in super().forward(inputs).items()}


@pytest.mark.parametrize("dtype", [torch.float64, "float64"])
def test_the_spk_calculators_and_converters_take_the_dtype_by_name(dtype):
    atoms = bulk("Cu", cubic=True)
    model = StiffSpring()
    atoms.calc = SpkCalculator(model, ASENeighborList(cutoff=3.0), dtype=dtype)
    atoms.get_potential_energy()
    assert model.k.dtype == model.seen[properties.R].dtype == torch.float64
    atoms.calc = SpkEnsembleCalculator(
        [StiffSpring()], ASENeighborList(cutoff=3.0), dtype=dtype
    )
    atoms.get_potential_energy()
    assert {p.dtype for p in atoms.calc.model.parameters()} == {torch.float64}
    assert atoms_to_batch(atoms, dtype=dtype)[properties.R].dtype == torch.float64
    batch = AtomsConverter(None, dtype=dtype)(atoms)
    assert batch[properties.R].dtype == torch.float64


# SpkEnsembleCalculator on constant models, in kcal/mol and Angstrom


class Constant(torch.nn.Module):
    """Energy, the forces on two atoms and the stress, every entry ``value``."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, inputs):
        return {
            "energy": torch.tensor([self.value]),
            "forces": torch.full((2, 3), self.value),
            "stress": torch.full((3, 3), self.value),
        }


def constant_ensemble(values, uncertainty=None):
    return SpkEnsembleCalculator(
        models=[Constant(value) for value in values],
        neighbor_list=None,
        converter=lambda **kwargs: lambda atoms: {},
        stress_key="stress",
        uncertainty=uncertainty,
    )


KCAL = convert_units("kcal/mol", "eV")


def test_the_ensemble_reports_the_mean_in_ev():
    calc = constant_ensemble([1.0, 2.0])
    calc.calculate(Atoms("H2"))

    assert calc.results["energy"] == pytest.approx(1.5 * KCAL)
    np.testing.assert_allclose(calc.results["forces"], np.full((2, 3), 1.5 * KCAL))
    np.testing.assert_allclose(calc.results["stress"], np.full((3, 3), 1.5 * KCAL))


@pytest.mark.parametrize(
    "cls, expected",
    [
        # a spread of 0.5; per force and stress row over three components
        (AbsoluteUncertainty, (0.5 * KCAL, 0.5 * 3**0.5 * KCAL, 0.5 * 3**0.5 * KCAL)),
        (RelativeUncertainty, (1 / 3, 1 / 3, 1 / 3)),
    ],
)
def test_the_uncertainty_of_each_property(cls, expected):
    for weights, value in zip(np.eye(3), expected):
        calc = constant_ensemble([1.0, 2.0], cls(*weights))
        calc.calculate(Atoms("H2"))
        assert calc.results["uncertainty"] == pytest.approx(value, rel=1e-2)
    # the default weighs the forces alone
    calc = constant_ensemble([1.0, 2.0], cls())
    calc.calculate(Atoms("H2"))
    assert isinstance(calc.results["uncertainty"], float)
    assert calc.results["uncertainty"] == pytest.approx(expected[1], rel=1e-2)
    calc = constant_ensemble([1.0, 1.0], cls())
    calc.calculate(Atoms("H2"))
    assert calc.results["uncertainty"] == pytest.approx(0.0)


def test_several_uncertainties_are_reported_under_their_keys():
    atoms = Atoms("H2")
    uncertainty = {"absolute": AbsoluteUncertainty(), "relative": RelativeUncertainty()}
    calc = constant_ensemble([1.0, 2.0], uncertainty)
    calc.calculate(atoms)
    assert "uncertainty" not in calc.results
    for key in ("absolute", "relative"):
        assert isinstance(calc.results[key], float)
        assert calc.get_uncertainty(atoms, key) == calc.results[key]


def test_an_uncertainty_must_be_an_uncertainty():
    with pytest.raises(TypeError, match="not an Uncertainty"):
        constant_ensemble([1.0, 2.0], lambda results: 0.5)


def test_a_model_without_the_energy_is_reported():
    calc = SpkEnsembleCalculator(
        models=[torch.nn.Identity()],
        neighbor_list=None,
        converter=lambda **kwargs: lambda atoms: {"not_energy": torch.zeros(1)},
    )
    with pytest.raises(Exception, match="energy"):
        calc.calculate(Atoms("H2"))
