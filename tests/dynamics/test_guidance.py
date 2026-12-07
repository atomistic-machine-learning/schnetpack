import numpy as np
import pytest
import torch
from ase.build import molecule

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.dynamics import (
    LBFGS,
    AncestralUpdate,
    ClassifierGuidance,
    DirectDenoising,
    Euler,
    FieldCalculator,
    ForceCalculator,
    Guidance,
    HarmonicRestraint,
    Heun,
    ODEUpdate,
    SDEUpdate,
)
from schnetpack.generative import (
    SDE,
    STRUCTURE_TIME_KEY,
    VP,
    EpsParametrization,
    GaussianInterpolant,
    ScoreParametrization,
    VelocityParametrization,
)
from tests.dynamics.test_sampling import (
    IDLE,
    analytic_score,
    batch_model,
    sde_sampler,
    variable,
)


def restrained_batch(n_atoms, pairs, lengths, constants, seed=0):
    """A float64 batch of structures of ``n_atoms`` atoms with the given restraints."""
    generator = torch.Generator().manual_seed(seed)
    n_restraints = [len(p) for p in pairs]
    flat = [pair for structure in pairs for pair in structure]
    return {
        properties.n_atoms: torch.tensor(n_atoms),
        properties.idx_m: torch.repeat_interleave(
            torch.arange(len(n_atoms)), torch.tensor(n_atoms)
        ),
        properties.R: torch.randn(
            sum(n_atoms), 3, dtype=torch.float64, generator=generator
        ),
        HarmonicRestraint.n_restraints: torch.tensor(n_restraints),
        HarmonicRestraint.restraint_pairs: torch.tensor(flat, dtype=torch.long).view(
            -1, 2
        ),
        HarmonicRestraint.restraint_lengths: torch.tensor(lengths, dtype=torch.float64),
        HarmonicRestraint.restraint_constants: torch.tensor(
            constants, dtype=torch.float64
        ),
    }


def terms(batch, positions):
    """The restraint's energy and forces at ``positions``."""
    restraint = HarmonicRestraint()
    inputs = {**batch, properties.R: positions}
    return restraint.energy(inputs), restraint(inputs)


@pytest.fixture
def mixed_batch():
    # three structures of differing size, with 0, 1 and 2 restraints
    return restrained_batch(
        [2, 3, 4],
        [[], [(0, 2)], [(1, 3), (0, 1)]],
        [1.2, 0.8, 1.5],
        [10.0, 4.0, 2.0],
    )


# --- the restraint itself -------------------------------------------------- #


def test_harmonic_restraint_forces_are_the_negative_energy_gradient(mixed_batch):
    positions = mixed_batch[properties.R].clone().requires_grad_(True)
    energy, forces = terms(mixed_batch, positions)
    (grad,) = torch.autograd.grad(energy.sum(), positions)
    assert torch.allclose(forces, -grad)


def test_harmonic_restraint_energy_per_structure(mixed_batch):
    positions = mixed_batch[properties.R]
    energy, forces = terms(mixed_batch, positions)

    def term(i, j, d0, k):
        return 0.5 * k * (torch.norm(positions[j] - positions[i]) - d0) ** 2

    # structure 1 starts at atom 2, structure 2 at atom 5
    expected = torch.stack(
        [
            torch.tensor(0.0, dtype=torch.float64),
            term(2, 4, 1.2, 10.0),
            term(6, 8, 0.8, 4.0) + term(5, 6, 1.5, 2.0),
        ]
    )
    assert torch.allclose(energy, expected)
    assert torch.equal(forces[:2], torch.zeros(2, 3, dtype=torch.float64))


def test_harmonic_restraint_checks_the_key_shapes(mixed_batch):
    batch = {**mixed_batch, HarmonicRestraint.restraint_lengths: torch.ones(2)}
    with pytest.raises(ValueError, match="restraint_lengths"):
        terms(batch, batch[properties.R])


def test_harmonic_restraint_returns_its_forces_and_leaves_the_batch(mixed_batch):
    before = dict(mixed_batch)
    out = HarmonicRestraint()(mixed_batch)
    assert isinstance(out, torch.Tensor)
    assert out.shape == mixed_batch[properties.R].shape
    assert mixed_batch.keys() == before.keys()
    for key, value in before.items():
        assert mixed_batch[key] is value


def periodic_pair(pbc, cell):
    """One structure of two atoms 0.3 Angstrom apart across the cell's boundary,
    restrained to 1 Angstrom."""
    batch = restrained_batch([2], [[(0, 1)]], [1.0], [5.0])
    cell = torch.tensor(cell, dtype=torch.float64)
    near = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64)
    shift = torch.tensor([-0.1, 0.2, 0.1], dtype=torch.float64)
    # the second atom one cell vector a + b away from its nearest image
    batch[properties.R] = torch.stack([near, near + shift + cell[0] + cell[1]])
    batch[properties.cell] = cell.view(1, 3, 3)
    batch[properties.pbc] = torch.tensor([pbc])
    return batch, shift


@pytest.mark.parametrize(
    "pbc, cell",
    [
        # skewed, periodic in all directions
        ([True, True, True], [[4.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.0, 0.5, 5.0]]),
        # a slab: no third cell vector
        ([True, True, False], [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
    ],
)
def test_harmonic_restraint_measures_the_nearest_periodic_image(pbc, cell):
    batch, shift = periodic_pair(pbc, cell)
    positions = batch[properties.R].clone().requires_grad_(True)

    energy, forces = terms(batch, positions)
    (grad,) = torch.autograd.grad(energy.sum(), positions)

    expected = 0.5 * 5.0 * (torch.norm(shift) - 1.0) ** 2
    torch.testing.assert_close(energy, expected.view(1))
    torch.testing.assert_close(forces, -grad)


def test_harmonic_restraint_without_pbc_measures_the_atoms_themselves():
    batch, _ = periodic_pair([False, False, False], np.diag([4.0, 4.0, 5.0]))
    positions = batch[properties.R]
    energy, _ = terms(batch, positions)

    d = torch.norm(positions[1] - positions[0])
    torch.testing.assert_close(energy, (0.5 * 5.0 * (d - 1.0) ** 2).view(1))


# --- relaxation: the restraint is part of the surface ---------------------- #


class ZeroModel:
    """A flat surface: whatever a relaxation does, the restraint did."""

    def __call__(self, inputs):
        positions = inputs[properties.R]
        n_structures = inputs[properties.n_atoms].shape[0]
        return {
            "energy": torch.zeros(n_structures, dtype=positions.dtype),
            "forces": torch.zeros_like(positions),
        }


def restrained(*guidance, model=None, **kwargs):
    """A force calculator on ``model`` (default: flat) carrying ``guidance``."""
    model = model if model is not None else ZeroModel()
    return ForceCalculator(model, guidance=list(guidance), **kwargs)


def test_relaxer_relaxes_onto_the_restraint():
    batch = restrained_batch([3, 3], [[(0, 2)], [(0, 1)]], [1.3, 0.9], [5.0, 5.0])
    positions = LBFGS(restrained(HarmonicRestraint()), fmax=1e-4).run(batch, 200)[
        properties.R
    ]
    assert torch.norm(positions[2] - positions[0]) == pytest.approx(1.3, abs=1e-4)
    assert torch.norm(positions[4] - positions[3]) == pytest.approx(0.9, abs=1e-4)
    # the unrestrained atom feels nothing and stays put
    assert torch.equal(positions[1], batch[properties.R][1])


def test_relaxer_holds_fixed_atoms_against_the_restraint():
    batch = restrained_batch([3], [[(0, 2)]], [1.3], [5.0])
    batch[properties.fixed_atoms] = torch.tensor([True, False, False])
    positions = LBFGS(restrained(HarmonicRestraint()), fmax=1e-4).run(batch, 200)[
        properties.R
    ]
    assert torch.equal(positions[0], batch[properties.R][0])
    assert torch.norm(positions[2] - positions[0]) == pytest.approx(1.3, abs=1e-4)


def test_relaxer_evaluates_the_restraint_in_angstrom_whatever_the_models_units():
    # the model works in nm; the batch and the restraint's 1.3 Angstrom do not
    batch = restrained_batch([2], [[(0, 1)]], [1.3], [5.0])
    calculator = restrained(HarmonicRestraint(), position_unit="nm")
    positions = LBFGS(calculator, fmax=1e-4).run(batch, 200)[properties.R]
    assert torch.norm(positions[1] - positions[0]) == pytest.approx(1.3, abs=1e-4)


def test_force_guidance_sums_the_terms():
    batch = restrained_batch([3], [[(0, 2)]], [1.3], [5.0])
    _, expected = terms(batch, batch[properties.R])
    calculator = restrained(HarmonicRestraint(), HarmonicRestraint())
    assert torch.allclose(calculator.forces(batch), 2 * expected)


def test_force_guidance_scales_each_term_by_its_weight():
    batch = restrained_batch([3], [[(0, 2)]], [1.3], [5.0])
    _, expected = terms(batch, batch[properties.R])
    calculator = restrained(
        HarmonicRestraint(weight=2.0), HarmonicRestraint(weight=0.5)
    )
    assert torch.allclose(calculator.forces(batch), 2.5 * expected)


def test_force_calculator_energy_adds_the_weighted_restraint_energy():
    batch = restrained_batch([3], [[(0, 2)]], [1.3], [5.0])
    energy, _ = terms(batch, batch[properties.R])
    calculator = restrained(HarmonicRestraint(weight=2.0))

    torch.testing.assert_close(calculator.energy(batch), 2.0 * energy)
    # the plain call stays the model's
    assert torch.equal(calculator(batch)["energy"], torch.zeros(1, dtype=torch.float64))


def test_guidance_without_an_energy_adds_none():
    class Push(Guidance):
        def forward(self, batch):
            return torch.ones_like(batch[properties.R])

    batch = restrained_batch([3], [[(0, 2)]], [1.3], [5.0])

    assert Push().energy(batch) is None
    assert torch.equal(
        restrained(Push()).energy(batch), torch.zeros(1, dtype=torch.float64)
    )


def test_force_guidance_stays_out_of_the_model_outputs():
    batch = restrained_batch([3], [[(0, 2)]], [1.3], [5.0])
    calculator = restrained(HarmonicRestraint())
    assert torch.equal(
        calculator(batch)["forces"], torch.zeros(3, 3, dtype=torch.float64)
    )
    assert not torch.equal(calculator.forces(batch), calculator(batch)["forces"])


# --- sampling: the restraint guides the score ------------------------------ #


def sampler_and_batch(parametrization, integrator, eta2, weight, model):
    batch = restrained_batch([3, 2], [[(0, 2)], [(0, 1)]], [1.3, 0.9], [5.0, 5.0])
    process = GaussianInterpolant(VP())
    sampler = sde_sampler(
        model,
        process,
        parametrization,
        eta2=eta2,
        integrator=integrator,
        guidance=[HarmonicRestraint(weight=weight)],
    )
    plain = sde_sampler(
        model, process, parametrization, eta2=eta2, integrator=integrator
    )
    t = torch.tensor(0.4, dtype=torch.float64)
    return sampler, plain, batch, t


def field(sampler, batch, t):
    """The field the sampler's one update steps on, at ``batch`` and time t."""
    batch = sampler.calculator.with_time(batch, t)
    return sampler.updates[0].field(batch, sampler.calculator(batch), t)


def drift(sampler, batch, t):
    x = batch[properties.R]
    return sampler.updates[0].drift(x, t, field(sampler, batch, t))


def test_score_guidance_shifts_score_and_drift_by_the_weighted_forces():
    model = batch_model(analytic_score(GaussianInterpolant(VP()), 0.5, 1.0))
    guided, unguided, batch, t = sampler_and_batch(
        ScoreParametrization(), Euler(), 1.0, 2.5, model
    )
    _, forces = terms(batch, batch[properties.R])

    shift = field(guided, batch, t) - field(unguided, batch, t)
    assert torch.allclose(shift, 2.5 * forces)
    g2 = SDE(VP()).g2(t)
    assert torch.allclose(
        drift(guided, batch, t) - drift(unguided, batch, t), -g2 * 2.5 * forces
    )


def test_velocity_guidance_goes_through_g2():
    model = batch_model(lambda x, t: torch.zeros_like(x))
    sampler, plain, batch, t = sampler_and_batch(
        VelocityParametrization(), Heun(), 0.0, 2.5, model
    )
    _, forces = terms(batch, batch[properties.R])

    g2 = SDE(VP()).g2(t)
    shift = drift(sampler, batch, t) - drift(plain, batch, t)
    assert torch.allclose(shift, -0.5 * g2 * 2.5 * forces)


def test_score_guidance_scales_each_term_by_its_weight():
    model = batch_model(analytic_score(GaussianInterpolant(VP()), 0.5, 1.0))
    sampler, plain, batch, t = sampler_and_batch(
        ScoreParametrization(), Euler(), 1.0, 2.5, model
    )
    sampler.updates[0].guidance = [
        HarmonicRestraint(weight=3.0),
        HarmonicRestraint(weight=0.5),
    ]
    _, forces = terms(batch, batch[properties.R])
    shift = field(sampler, batch, t) - field(plain, batch, t)
    assert torch.allclose(shift, 3.5 * forces)


def test_guidance_is_added_to_every_field_as_it_is():
    # no conversion: the score, the velocity and x0 each move by the same w F
    v = variable(GaussianInterpolant(VP()), EpsParametrization())
    t = torch.tensor(0.4, dtype=torch.float64)
    calculator = FieldCalculator(batch_model(lambda x, t: torch.tanh(x)))
    batch = restrained_batch([3, 2], [[(0, 2)], [(0, 1)]], [1.3, 0.9], [5.0, 5.0])
    batch = calculator.with_time(batch, t)
    outputs = calculator(batch)
    _, forces = terms(batch, batch[properties.R])

    for build in (SDEUpdate, ODEUpdate, AncestralUpdate):
        guided = build(v, guidance=[HarmonicRestraint(weight=2.5)])
        plain = build(v)
        torch.testing.assert_close(
            guided.field(batch, outputs, t) - plain.field(batch, outputs, t),
            2.5 * forces,
        )


class TimeGuidance(Guidance):
    """A guidance term that depends on the path time: t on every component."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, batch):
        t = batch[properties.t]
        self.seen.append(t)
        return t.unsqueeze(-1).expand_as(batch[properties.R]).clone()


def test_guidance_sees_the_time_it_is_evaluated_at():
    model = batch_model(analytic_score(GaussianInterpolant(VP()), 0.5, 1.0))
    sampler, plain, batch, _ = sampler_and_batch(
        ScoreParametrization(), Euler(), 1.0, 2.5, model
    )
    guidance = TimeGuidance()
    sampler.updates[0].guidance = [guidance]
    # not the batch's own time: an integrator's evaluation point
    t = torch.tensor(0.7, dtype=torch.float64)
    shift = field(sampler, batch, t) - field(plain, batch, t)
    assert torch.equal(guidance.seen[-1], t.expand(5))
    assert torch.allclose(shift, torch.full_like(shift, 0.7))


def test_sampler_runs_with_a_restraint():
    model = batch_model(analytic_score(GaussianInterpolant(VP()), 0.0, 1.0))
    batch = restrained_batch([3, 2], [[(0, 2)], [(0, 1)]], [1.3, 0.9], [5.0, 5.0])
    process = GaussianInterpolant(VP())
    sampler = sde_sampler(model, process, guidance=[HarmonicRestraint()])
    out = sampler.run(batch, 10)
    assert torch.isfinite(out[properties.R]).all()


# --- classifier guidance ---------------------------------------------------- #


class DipoleLikeModel(torch.nn.Module):
    """y = sum over the atoms of c . R, plus the structure's time."""

    def __init__(self):
        super().__init__()
        self.register_buffer("c", torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))

    def forward(self, batch):
        per_atom = batch[properties.R] @ self.c
        y = torch.zeros_like(batch[STRUCTURE_TIME_KEY])
        y = y.index_add(0, batch[properties.idx_m], per_atom)
        return {"y": y + batch[STRUCTURE_TIME_KEY]}


def timed_batch(t=0.4):
    """Structures of 3 and 2 atoms at time t, with a requested property each."""
    n_atoms = torch.tensor([3, 2])
    batch = {
        properties.n_atoms: n_atoms,
        properties.idx_m: torch.repeat_interleave(torch.arange(2), n_atoms),
        properties.R: torch.randn(5, 3, dtype=torch.float64),
        "y_target": torch.tensor([1.5, -0.5], dtype=torch.float64),
    }
    return FieldCalculator(IDLE).with_time(batch, torch.tensor(t, dtype=torch.float64))


def test_classifier_guidance_is_the_gradient_of_the_log_likelihood():
    torch.manual_seed(0)
    batch = timed_batch(t=0.4)
    model = DipoleLikeModel()
    guidance = ClassifierGuidance(model, "y", "y_target")

    with torch.no_grad():  # as in a sampler that runs without autograd
        term = guidance(batch)
        error = model(batch)["y"] - batch["y_target"]

    # -1/2 d/dR (y - y_target)^2 = -(y - y_target) c for every atom of the structure
    expected = -error[batch[properties.idx_m], None] * model.c
    torch.testing.assert_close(term, expected)
    assert not term.requires_grad
    assert not batch[properties.R].requires_grad


def test_classifier_guidance_differentiates_a_network_and_leaves_the_batch():
    torch.manual_seed(0)
    model = spk.model.NeuralNetworkPotential(
        representation=spk.model.PaiNN(
            n_atom_basis=16,
            n_interactions=2,
            radial_basis=spk.nn.GaussianRBF(n_rbf=8, cutoff=5.0),
            cutoff_fn=spk.nn.CosineCutoff(5.0),
        ),
        input_modules=[spk.model.PairwiseDistances()],
        output_modules=[spk.model.Atomwise(n_in=16, output_key="gap")],
    ).double()
    converter = spk.interfaces.AtomsConverter(
        neighbor_list=trn.MatScipyNeighborList(cutoff=5.0), dtype=torch.float64
    )
    batch = converter([molecule("CH3CH2OH"), molecule("H2O")])
    batch["gap_target"] = torch.tensor([0.3, -0.2], dtype=torch.float64)
    keys = set(batch)
    term = ClassifierGuidance(model, "gap", "gap_target")(batch)
    assert set(batch) == keys

    def log_likelihood(positions):
        gap = model({**batch, properties.R: positions})["gap"]
        return -0.5 * ((gap - batch["gap_target"]) ** 2).sum()

    # a central difference along a random direction
    direction = torch.randn_like(term)
    h = 1e-5
    positions = batch[properties.R]
    difference = (
        log_likelihood(positions + h * direction)
        - log_likelihood(positions - h * direction)
    ) / (2 * h)
    torch.testing.assert_close(
        (term * direction).sum(), difference.detach(), rtol=1e-6, atol=1e-9
    )


def test_classifier_guidance_needs_one_target_per_structure():
    batch = timed_batch()
    batch["y_target"] = torch.zeros(5, dtype=torch.float64)
    with pytest.raises(ValueError, match="one per structure"):
        ClassifierGuidance(DipoleLikeModel(), "y", "y_target")(batch)


def test_classifier_guidance_moves_the_samples_toward_the_target():
    # y = c . R of one atom; unguided samples have y around 0
    torch.manual_seed(0)
    process = GaussianInterpolant(VP())
    model = batch_model(analytic_score(process, 0.0, 1.0))

    def mean_y(guidance):
        sampler = sde_sampler(model, process, guidance=guidance)
        n = 2000
        batch = {
            properties.n_atoms: torch.ones(n, dtype=torch.long),
            properties.idx_m: torch.arange(n),
            properties.R: torch.randn(n, 3, dtype=torch.float64),
            "y_target": torch.full((n,), 4.0, dtype=torch.float64),
        }
        positions = sampler.run(batch, 50)[properties.R]
        return (positions @ DipoleLikeModel().c).mean().item()

    guided = mean_y([ClassifierGuidance(DipoleLikeModel(), "y", "y_target")])
    unguided = mean_y([])
    assert abs(unguided) < 0.2
    assert 2.0 < guided < 4.5


# --- who refuses what ------------------------------------------------------- #


def test_pseudo_force_guidance_is_added_as_a_length():
    # w in Angstrom^2/eV turns the restraint's eV/Angstrom into Angstrom
    batch = restrained_batch([3], [[(0, 2)]], [1.3], [5.0])
    _, expected = terms(batch, batch[properties.R])
    calculator = ForceCalculator(
        IDLE, kind="pseudo", guidance=[HarmonicRestraint(weight=0.1)]
    )
    torch.testing.assert_close(calculator.forces(batch), 0.1 * expected)


def test_direct_denoising_relaxes_onto_a_restraint():
    # a flat pseudo-force: the jump x + F/2 follows the restraint alone
    batch = restrained_batch([3, 3], [[(0, 2)], [(0, 1)]], [1.3, 0.9], [5.0, 5.0])
    calculator = ForceCalculator(
        IDLE, kind="pseudo", guidance=[HarmonicRestraint(weight=0.1)]
    )
    positions = DirectDenoising(calculator).run(batch, 200)[properties.R]
    assert torch.norm(positions[2] - positions[0]) == pytest.approx(1.3, abs=1e-4)
    assert torch.norm(positions[4] - positions[3]) == pytest.approx(0.9, abs=1e-4)


def test_guidance_passed_as_a_hook_is_redirected():
    with pytest.raises(TypeError, match="as guidance"):
        LBFGS(ZeroModel(), hooks=[HarmonicRestraint()])
    with pytest.raises(TypeError, match="as guidance"):
        sde_sampler(IDLE, GaussianInterpolant(VP()), hooks=[HarmonicRestraint()])


def test_unknown_hooks_and_guidance_are_refused():
    with pytest.raises(TypeError, match="not a Hook"):
        LBFGS(ZeroModel(), hooks=[object()])
    with pytest.raises(TypeError, match="not a Guidance"):
        ForceCalculator(ZeroModel(), guidance=[object()])
    with pytest.raises(TypeError, match="not a Guidance"):
        SDEUpdate(variable(GaussianInterpolant(VP())), guidance=[object()])
