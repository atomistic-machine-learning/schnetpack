import pytest
import torch
from ase.build import bulk

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.dynamics import (
    LBFGS,
    Calculator,
    DirectDenoising,
    EnsembleCalculator,
    FieldCalculator,
    ForceCalculator,
    Heun,
    Sampler,
    SDEUpdate,
)
from schnetpack.generative import (
    VP,
    EpsParametrization,
    GaussianInterpolant,
    Variable,
    VelocityParametrization,
)
from schnetpack.model.compile import compile_supported


class InPlaceNeighborList:
    """Writes into its input like spk's neighbor-list transforms; counts calls and resets."""

    def __init__(self):
        self.calls = 0
        self.resets = 0

    def __call__(self, inputs):
        self.calls += 1
        inputs[properties.idx_i] = torch.arange(inputs[properties.R].shape[0])
        return inputs

    def reset(self):
        self.resets += 1


def zero_model(batch):
    assert properties.idx_i in batch
    return {"prediction": torch.zeros_like(batch[properties.R])}


def test_neighbor_list_runs_on_every_model_call_and_never_reaches_the_loop():
    # Heun evaluates twice per step; each call gets a fresh neighbor list,
    # built on a copy, so the loop's batch never holds a derived key.
    nbl = InPlaceNeighborList()
    process = GaussianInterpolant(VP())
    v = Variable(
        "x", properties.R, "atom", process, VelocityParametrization(), "prediction"
    )
    calculator = FieldCalculator(zero_model, neighbor_list=nbl)
    sampler = Sampler(calculator, [SDEUpdate(v, eta2=0.0, integrator=Heun())], [v])
    batch = {
        properties.R: torch.randn(5, 3),
        properties.idx_m: torch.zeros(5, dtype=torch.long),
        properties.n_atoms: torch.tensor([5]),
    }
    out = sampler.run(batch, 4)
    assert nbl.calls == 8
    assert nbl.resets == 1
    assert properties.idx_i not in out and properties.idx_i not in batch


def test_prepare_moves_floats_to_the_run_dtype_and_leaves_the_rest():
    calculator = Calculator(zero_model, dtype=torch.float64)
    batch = {
        properties.R: torch.zeros(2, 3),
        properties.Z: torch.tensor([1, 6]),
        "flag": 7,
    }
    out = calculator.prepare(batch)
    assert out[properties.R].dtype == torch.float64
    assert out[properties.Z].dtype == torch.int64
    assert out["flag"] == 7
    assert batch[properties.R].dtype == torch.float32


def test_a_calculator_takes_the_dtype_by_name():
    model = torch.nn.Linear(3, 1)
    calculator = Calculator(model, dtype="float64")
    assert model.weight.dtype == torch.float64
    batch = calculator.prepare({properties.R: torch.zeros(2, 3)})
    assert batch[properties.R].dtype == torch.float64
    with pytest.raises(KeyError):
        Calculator(zero_model, dtype="float65")


def test_driver_runs_in_the_calculators_dtype():
    seen = []

    def model(batch):
        seen.append(batch[properties.R].dtype)
        return {"prediction": torch.zeros_like(batch[properties.R])}

    sampler = DirectDenoising(
        ForceCalculator(model, kind="pseudo", dtype=torch.float64)
    )
    out = sampler.run({properties.R: torch.randn(3, 3)}, 2)
    assert seen == [torch.float64, torch.float64]
    assert out[properties.R].dtype == torch.float64


def test_grad_policy_is_the_calculators():
    seen = []

    def model(batch):
        seen.append(torch.is_grad_enabled())
        return {"prediction": torch.zeros_like(batch[properties.R])}

    batch = {properties.R: torch.randn(2, 3)}
    Calculator(model)(batch)
    Calculator(model, enable_grad=True)(batch)
    assert seen == [False, True]


# ------------------------------------------------------------------ last-call cache


class CountingModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, batch):
        self.calls += 1
        return {"prediction": batch[properties.R] * 2.0}


def test_no_cache_by_default():
    model = CountingModel()
    calculator = Calculator(model)
    batch = {properties.R: torch.ones(2, 3)}
    calculator(batch)
    calculator(batch)
    assert model.calls == 2


def test_the_cache_answers_an_unchanged_batch():
    model = CountingModel()
    calculator = Calculator(model, cache_last=True)
    batch = {properties.R: torch.ones(2, 3)}
    first = calculator(batch)
    # a new dict holding the same tensors is the same batch
    second = calculator(dict(batch))
    assert model.calls == 1
    assert torch.equal(first["prediction"], second["prediction"])


def test_the_cache_notices_a_replaced_or_edited_tensor():
    model = CountingModel()
    calculator = Calculator(model, cache_last=True)
    batch = {properties.R: torch.ones(2, 3), properties.t: torch.zeros(2)}
    calculator(batch)

    calculator({**batch, properties.R: torch.ones(2, 3)})
    assert model.calls == 2, "a replaced tensor is a new batch, even if equal"

    batch = {properties.R: torch.ones(2, 3), properties.t: torch.zeros(2)}
    calculator(batch)
    batch[properties.t] += 1.0
    calculator(batch)
    assert model.calls == 4, "an in-place edit of any key is noticed"

    calculator({**batch, "extra": torch.zeros(1)})
    assert model.calls == 5, "an added key is a new batch"


def test_reset_clears_the_cache():
    model = CountingModel()
    calculator = Calculator(model, cache_last=True)
    batch = {properties.R: torch.ones(2, 3)}
    calculator(batch)
    calculator.reset()
    calculator(batch)
    assert model.calls == 2


def test_cached_outputs_are_detached():
    def model(batch):
        r = batch[properties.R].requires_grad_()
        return {"prediction": r * 2.0}

    calculator = Calculator(model, enable_grad=True, cache_last=True)
    out = calculator({properties.R: torch.ones(2, 3)})
    assert not out["prediction"].requires_grad


def test_the_drivers_positions_never_require_grad():
    """The model marks its input positions; that must not reach the caller's tensor."""

    def model(batch):
        r = batch[properties.R].requires_grad_()
        return {"prediction": r * 2.0}

    batch = {properties.R: torch.ones(2, 3)}
    Calculator(model, enable_grad=True)(batch)
    assert not batch[properties.R].requires_grad


def test_a_batch_neighbor_list_plugs_in_as_a_transform():
    from schnetpack.dynamics import BatchNeighborList

    assert callable(BatchNeighborList.__call__)
    assert BatchNeighborList.__call__ is not object.__call__


# ------------------------------------------------------------- force-field units

KCAL = 1 / 23.0605480121  # eV per kcal/mol


class RecordingForceField:
    """Unit-sized outputs of every kind, and a record of the inputs it was handed."""

    def __init__(self):
        self.inputs = None
        self.grad_enabled = None

    def __call__(self, batch):
        self.inputs = dict(batch)
        self.grad_enabled = torch.is_grad_enabled()
        n_structures = batch[properties.n_atoms].shape[0]
        return {
            "energy": torch.ones(n_structures),
            "forces": torch.ones_like(batch[properties.R]),
            "stress": torch.ones(n_structures, 3, 3),
            "dipole_moment": torch.ones(n_structures, 3),
        }


def angstrom_batch():
    return {
        properties.n_atoms: torch.tensor([2, 1]),
        properties.R: torch.randn(3, 3),
        properties.cell: torch.randn(2, 3, 3),
    }


def test_the_model_and_the_neighbor_list_see_the_models_units():
    seen = {}

    def neighbor_list(inputs):
        seen["positions"] = inputs[properties.R].clone()
        return inputs

    model = RecordingForceField()
    batch = angstrom_batch()
    before = {key: value.clone() for key, value in batch.items()}
    ForceCalculator(model, neighbor_list=neighbor_list, position_unit="nm")(batch)

    torch.testing.assert_close(seen["positions"], batch[properties.R] / 10.0)
    torch.testing.assert_close(model.inputs[properties.R], batch[properties.R] / 10.0)
    torch.testing.assert_close(
        model.inputs[properties.cell], batch[properties.cell] / 10.0
    )
    for key, value in before.items():
        assert torch.equal(batch[key], value), key


def test_the_offsets_a_batch_carries_are_converted_too():
    # pairs built into the batch in Angstrom: their offsets reach the model in
    # its unit, as the positions and the cell do
    model = RecordingForceField()
    batch = {**angstrom_batch(), properties.offsets: torch.randn(4, 3)}
    ForceCalculator(model, position_unit="nm")(batch)

    torch.testing.assert_close(
        model.inputs[properties.offsets], batch[properties.offsets] / 10.0
    )


def test_energy_forces_and_stress_come_back_in_ev_and_angstrom():
    calculator = ForceCalculator(
        RecordingForceField(),
        energy_unit="kcal/mol",
        position_unit="nm",
        stress_key="stress",
    )
    out = calculator(angstrom_batch())

    torch.testing.assert_close(out["energy"], torch.full((2,), KCAL))
    torch.testing.assert_close(out["forces"], torch.full((3, 3), KCAL / 10.0))
    torch.testing.assert_close(out["stress"], torch.full((2, 3, 3), KCAL / 1000.0))
    # what is not a force-field quantity passes through as the model reported it
    torch.testing.assert_close(out["dipole_moment"], torch.ones(2, 3))


def test_stress_is_left_alone_without_a_stress_key():
    calculator = ForceCalculator(RecordingForceField(), position_unit="nm")
    torch.testing.assert_close(
        calculator(angstrom_batch())["stress"], torch.ones(2, 3, 3)
    )


def test_a_model_in_ev_and_angstrom_gets_the_positions_as_they_are():
    model = RecordingForceField()
    batch = angstrom_batch()
    ForceCalculator(model, enable_grad=False)(batch)
    assert model.inputs[properties.R] is batch[properties.R]
    assert model.inputs[properties.cell] is batch[properties.cell]


@pytest.mark.parametrize("missing", ["energy", "forces"])
def test_a_force_field_must_return_energy_and_forces(missing):
    def model(batch):
        outputs = RecordingForceField()(batch)
        del outputs[missing]
        return outputs

    with pytest.raises(KeyError, match=missing):
        ForceCalculator(model)(angstrom_batch())


def test_a_force_field_runs_with_grad_by_default():
    model = RecordingForceField()
    ForceCalculator(model)(angstrom_batch())
    assert model.grad_enabled


def test_the_cache_answers_an_unchanged_angstrom_batch():
    calls = []

    def model(batch):
        calls.append(1)
        return {
            "energy": torch.zeros(2),
            "forces": torch.zeros_like(batch[properties.R]),
        }

    calculator = ForceCalculator(model, position_unit="nm", cache_last=True)
    batch = angstrom_batch()
    first = calculator(batch)
    second = calculator(batch)
    assert len(calls) == 1
    torch.testing.assert_close(first["forces"], second["forces"])


def test_the_sampler_refuses_a_force_calculator():
    # it reads the head of every variable from one model call at time t
    v = Variable(
        "x", properties.R, "atom", GaussianInterpolant(VP()), EpsParametrization(), "y"
    )
    with pytest.raises(TypeError, match="FieldCalculator"):
        Sampler(ForceCalculator(zero_model), [SDEUpdate(v)], [v])


@pytest.mark.parametrize("build", [LBFGS, DirectDenoising], ids=["LBFGS", "DD"])
def test_time_free_drivers_refuse_a_field_calculator(build):
    # its heads need a time, and it names no units
    calculator = FieldCalculator(zero_model)
    with pytest.raises(TypeError, match="ForceCalculator"):
        build(calculator)


# ------------------------------------------------------------------ pseudo-forces


def test_a_pseudo_force_model_sees_time_zero_and_returns_a_length():
    seen = {}

    def gpff(batch):
        seen["t"] = batch[properties.t]
        return {"prediction": -batch[properties.R]}

    batch = angstrom_batch()
    batch[properties.t] = torch.ones(3)
    for unit in ("Ang", "nm"):
        calculator = ForceCalculator(gpff, kind="pseudo", position_unit=unit)
        forces = calculator.forces(batch)
        assert torch.equal(seen["t"], torch.zeros(3))
        # the jump x + F lands on the model's x0 = 0 in any unit
        torch.testing.assert_close(batch[properties.R] + forces, torch.zeros(3, 3))
    assert not calculator.physical
    assert not calculator.enable_grad


def test_a_pseudo_force_has_no_energy_and_no_stress():
    calculator = ForceCalculator(zero_model, kind="pseudo")
    with pytest.raises(TypeError, match="energy"):
        calculator.energy(angstrom_batch())
    with pytest.raises(ValueError, match="stress"):
        ForceCalculator(zero_model, kind="pseudo", stress_key="stress")
    with pytest.raises(ValueError, match="kind"):
        ForceCalculator(zero_model, kind="virtual")


# ------------------------------------------------------------------ classifier-free guidance


class ConditionalModel:
    """eps = gap * R with a condition and -R without one, per atom."""

    def __init__(self):
        self.calls = 0

    def __call__(self, batch):
        self.calls += 1
        gap = batch["gap"][batch[properties.idx_m], None]
        positions = batch[properties.R]
        eps = torch.where(torch.isnan(gap), -positions, gap * positions)
        return {"eps_pred": eps}


def conditioned_batch():
    n_atoms = torch.tensor([2, 3])
    return {
        properties.R: torch.randn(5, 3),
        properties.n_atoms: n_atoms,
        properties.idx_m: torch.repeat_interleave(torch.arange(2), n_atoms),
        "gap": torch.tensor([2.0, 5.0]),
    }


def test_cfg_combines_the_conditional_and_the_unconditional_heads():
    torch.manual_seed(0)
    batch = conditioned_batch()
    model = ConditionalModel()
    calculator = FieldCalculator(model, cfg_scale=1.5, condition_keys=["gap"])

    eps = calculator(batch)["eps_pred"]

    positions = batch[properties.R]
    conditional = batch["gap"][batch[properties.idx_m], None] * positions
    torch.testing.assert_close(eps, 2.5 * conditional + 1.5 * positions)
    assert model.calls == 2
    # the sampler's batch keeps its condition
    torch.testing.assert_close(batch["gap"], torch.tensor([2.0, 5.0]))


def test_cfg_scale_zero_is_one_call_of_the_conditional_model():
    torch.manual_seed(0)
    batch = conditioned_batch()
    model = ConditionalModel()
    eps = FieldCalculator(model)(batch)["eps_pred"]
    gap = batch["gap"][batch[properties.idx_m], None]
    torch.testing.assert_close(eps, gap * batch[properties.R])
    assert model.calls == 1


def test_cfg_scale_minus_one_is_the_unconditional_model():
    torch.manual_seed(0)
    batch = conditioned_batch()
    calculator = FieldCalculator(
        ConditionalModel(), cfg_scale=-1.0, condition_keys=["gap"]
    )
    torch.testing.assert_close(calculator(batch)["eps_pred"], -batch[properties.R])


def test_cfg_needs_the_condition_keys():
    with pytest.raises(ValueError, match="condition_keys"):
        FieldCalculator(ConditionalModel(), cfg_scale=2.0)


def test_cfg_on_the_head_is_cfg_on_the_field_an_update_steps_on():
    # eps -> x0 is affine at a given x_t and t, and the two weights add up to 1
    torch.manual_seed(0)
    batch = conditioned_batch()
    schedule, w = VP(), 1.5
    x_t, t = batch[properties.R], torch.tensor(0.4)

    def x0(calculator):
        eps = calculator(batch)["eps_pred"]
        return EpsParametrization().to_x0(schedule, eps, x_t, t)

    guided = x0(
        FieldCalculator(ConditionalModel(), cfg_scale=w, condition_keys=["gap"])
    )
    conditional = x0(FieldCalculator(ConditionalModel()))
    unconditional = x0(
        FieldCalculator(ConditionalModel(), cfg_scale=-1.0, condition_keys=["gap"])
    )
    torch.testing.assert_close(guided, (1 + w) * conditional - w * unconditional)


# --- the stress of a potential trained without it -------------------------- #


def potential(stress: bool, forces: bool = True):
    """A small seeded SchNet potential; with ``stress`` it is built to return it."""
    torch.manual_seed(0)
    outputs = [spk.model.Atomwise(n_in=8, output_key=properties.energy)]
    if forces:
        outputs.append(spk.model.Forces(calc_stress=stress))
    return spk.model.NeuralNetworkPotential(
        representation=spk.model.SchNet(
            n_atom_basis=8,
            n_interactions=1,
            radial_basis=spk.nn.GaussianRBF(n_rbf=8, cutoff=3.0),
            cutoff_fn=spk.nn.CosineCutoff(3.0),
        ),
        input_modules=([spk.model.Strain()] if stress else [])
        + [spk.model.PairwiseDistances()],
        output_modules=outputs,
    ).double()


def crystal_batch():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
    atoms.rattle(0.05, seed=0)
    converter = spk.interfaces.AtomsConverter(
        neighbor_list=trn.MatScipyNeighborList(cutoff=3.0), dtype=torch.float64
    )
    return converter(atoms)


def test_stress_key_makes_a_potential_without_stress_compute_it():
    batch = crystal_batch()
    expected = ForceCalculator(potential(stress=True), stress_key="stress").stress(
        batch
    )

    stress = ForceCalculator(potential(stress=False), stress_key="stress").stress(batch)

    torch.testing.assert_close(stress, expected)
    assert stress.abs().max() > 1e-6


def test_stress_key_makes_every_ensemble_member_compute_it():
    batch = crystal_batch()
    expected = ForceCalculator(potential(stress=True), stress_key="stress").stress(
        batch
    )
    members = [potential(stress=False), potential(stress=False)]

    calculator = EnsembleCalculator(members, stress_key="stress")

    assert all("stress" in member.model_outputs for member in members)
    # equal members: their mean is each one's
    torch.testing.assert_close(calculator.stress(batch), expected)


def test_stress_key_on_a_potential_without_forces_raises():
    with pytest.raises(ValueError, match="no Forces or Response"):
        ForceCalculator(potential(stress=False, forces=False), stress_key="stress")


@pytest.mark.slow
@pytest.mark.skipif(not compile_supported(), reason="compiling needs torch >= 2.14")
def test_stress_key_makes_the_potential_compute_it_before_compiling():
    batch = crystal_batch()
    expected = ForceCalculator(potential(stress=True), stress_key="stress").stress(
        batch
    )

    calculator = ForceCalculator(
        potential(stress=False).eval(), stress_key="stress", compile=True
    )

    torch.testing.assert_close(calculator.stress(batch), expected)


def test_an_ensemble_folder_takes_the_runs_with_a_best_model(tmp_path):
    for run in ("a", "b"):
        (tmp_path / run / "best_model").mkdir(parents=True)
    (tmp_path / "notes.txt").write_text("")
    (tmp_path / "unfinished").mkdir()

    paths = EnsembleCalculator._resolve(str(tmp_path))

    assert paths == [str(tmp_path / run / "best_model") for run in ("a", "b")]
    with pytest.raises(ValueError, match="best_model"):
        EnsembleCalculator._resolve(str(tmp_path / "unfinished"))
