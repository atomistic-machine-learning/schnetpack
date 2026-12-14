import pytest
import torch

from schnetpack import properties
from schnetpack.dynamics import (
    Calculator,
    DirectDenoising,
    Dynamics,
    ForceCalculator,
    FreezeScaffold,
    GradientDescent,
    Hook,
    MolecularDynamics,
    UniformGrid,
)
from schnetpack.generative import VE, VP, GaussianInterpolant, GaussianPrior
from tests.dynamics.test_sampling import batch_model, sde_sampler, toy_batch


class Recorder(Hook):
    """Logs (hook, step, t) and leaves the state alone; t is None if time-free."""

    def __init__(self):
        self.log = []

    def before_step(self, batch, step, n_steps):
        self.log.append(("before", step, batch.get(properties.t)))
        return batch

    def after_step(self, batch, step, n_steps):
        self.log.append(("after", step, batch.get(properties.t)))
        return batch


def direct_denoising(fn, **kwargs):
    """Direct denoising on a pseudo-force fn(x, t), from VE(0.01, 3)'s prior."""
    return DirectDenoising(
        ForceCalculator(batch_model(fn), kind="pseudo"),
        prior=GaussianInterpolant(VE(0.01, 3.0)).sampling_prior(),
        **kwargs,
    )


# --- the loop ------------------------------------------------------------- #


def test_sampler_hooks_see_grid_times_around_each_step():
    vp = GaussianInterpolant(VP())
    recorder = Recorder()
    sampler = sde_sampler(batch_model(lambda x, t: -x), vp, hooks=[recorder])
    n_steps = 4
    sampler.run(vp.prior(toy_batch((3, 1))), n_steps)

    ts = sampler.grid(n_steps)
    assert len(recorder.log) == 2 * n_steps
    for i in range(n_steps):
        hook, step, t = recorder.log[2 * i]
        assert (hook, step) == ("before", i)
        assert torch.allclose(t, ts[i].expand(3))
        hook, step, t = recorder.log[2 * i + 1]
        assert (hook, step) == ("after", i + 1)
        assert torch.allclose(t, ts[i + 1].expand(3))


def test_sampler_run_starts_at_the_grids_t_start():
    recorder = Recorder()
    vp = GaussianInterpolant(VP())
    sampler = sde_sampler(
        batch_model(lambda x, t: -x),
        vp,
        grid=UniformGrid(0.5, vp.schedule.t_min),
        hooks=[recorder],
    )
    sampler.run({**toy_batch((2, 1)), properties.R: torch.randn(2, 1)}, 3)
    assert torch.allclose(recorder.log[0][2], torch.full((2,), 0.5))


def test_direct_denoising_hooks_run_around_each_step_without_a_time():
    recorder = Recorder()
    sampler = direct_denoising(lambda x, t: torch.zeros_like(x), hooks=[recorder])
    sampler.run(sampler.prior({properties.R: torch.empty(2, 1)}), 3)
    assert [(h, s) for h, s, _ in recorder.log] == [
        ("before", 0),
        ("after", 1),
        ("before", 1),
        ("after", 2),
        ("before", 2),
        ("after", 3),
    ]
    assert all(t is None for _, _, t in recorder.log)


class Bracket(Hook):
    """Logs start, end (with the driver and the positions) and the steps between."""

    def __init__(self):
        self.log = []

    def start(self, dynamics, batch):
        self.log.append(("start", dynamics, batch[properties.R].clone()))

    def after_step(self, batch, step, n_steps):
        self.log.append(("after", step, None))
        return batch

    def end(self, dynamics, batch):
        self.log.append(("end", dynamics, batch[properties.R].clone()))


def test_sampler_hooks_start_before_the_first_step_and_end_after_the_last():
    vp = GaussianInterpolant(VP())
    bracket = Bracket()
    sampler = sde_sampler(batch_model(lambda x, t: -x), vp, hooks=[bracket])
    start = vp.prior(toy_batch((3, 1)))

    out = sampler.run(start, 2)

    assert [entry[:2] for entry in bracket.log] == [
        ("start", sampler),
        ("after", 1),
        ("after", 2),
        ("end", sampler),
    ]
    assert torch.equal(bracket.log[0][2], start[properties.R])
    assert torch.equal(bracket.log[-1][2], out[properties.R])


def test_optimizer_hooks_end_also_after_an_early_stop():
    # x <- x + F with F = -x lands on the minimum in one step
    def model(batch):
        return {"energy": torch.zeros(1), "forces": -batch[properties.R]}

    bracket = Bracket()
    optimizer = GradientDescent(
        ForceCalculator(model), step_size=1.0, fmax=1e-3, hooks=[bracket]
    )
    out = optimizer.run({**toy_batch((3, 3)), properties.R: torch.ones(3, 3)}, 10)

    assert [entry[:2] for entry in bracket.log] == [
        ("start", optimizer),
        ("after", 1),
        ("end", optimizer),
    ]
    assert torch.equal(bracket.log[-1][2], out[properties.R])


class FailsAtStep(Hook):
    """Raises ``error`` in after_step at ``step``."""

    def __init__(self, step, error=RuntimeError):
        self.step, self.error = step, error

    def after_step(self, batch, step, n_steps):
        if step == self.step:
            raise self.error(f"step {step}")
        return batch


def zero_energy_model(batch):
    """F = -x, energy zero."""
    return {"energy": torch.zeros(1), "forces": -batch[properties.R]}


@pytest.mark.parametrize("driver", ["molecular_dynamics", "optimizer", "sampler"])
def test_hooks_end_also_after_an_exception(driver):
    bracket = Bracket()
    hooks = [bracket, FailsAtStep(2)]
    batch = {**toy_batch((3, 3)), properties.R: torch.ones(3, 3)}
    if driver == "molecular_dynamics":
        batch[properties.Z] = torch.ones(3, dtype=torch.long)
        dynamics = MolecularDynamics(zero_energy_model, 0.5, hooks=hooks)
    elif driver == "optimizer":
        dynamics = GradientDescent(
            ForceCalculator(zero_energy_model), step_size=0.1, hooks=hooks
        )
    else:
        vp = GaussianInterpolant(VP())
        dynamics = sde_sampler(batch_model(lambda x, t: -x), vp, hooks=hooks)
        batch = vp.prior(toy_batch((3, 1)))

    with pytest.raises(RuntimeError, match="step 2"):
        dynamics.run(batch, 5)

    assert [entry[:2] for entry in bracket.log] == [
        ("start", dynamics),
        ("after", 1),
        ("after", 2),
        ("end", dynamics),
    ]


# --- scaffold ------------------------------------------------------------- #


def scaffold_batch(mask, reference):
    return {
        properties.R: torch.empty_like(reference),
        properties.fixed_atoms: mask,
        properties.R_reference: reference,
    }


def test_scaffold_direct_denoising_model_sees_clean_scaffold():
    mask = torch.tensor([True, False, True, False])
    reference = torch.tensor([[1.0, 2.0], [0.0, 0.0], [-3.0, 0.5], [0.0, 0.0]])
    seen = []

    def model(x, t):
        seen.append(x[mask].clone())
        return 1.0 - x  # pseudo force pulling everything to (1, 1)

    sampler = direct_denoising(model, hooks=[FreezeScaffold()])
    out = sampler.run(sampler.prior(scaffold_batch(mask, reference)), 6)
    x = out[properties.R]

    # the scaffold atoms are fixed: held and overwritten
    assert all(torch.equal(s, reference[mask]) for s in seen)
    assert torch.equal(x[mask], reference[mask])
    # the free atoms jumped to the model's x0, not to the reference's zeros
    torch.testing.assert_close(x[~mask], torch.ones(2, 2))


def test_scaffold_sampler_model_sees_clean_scaffold():
    mask = torch.tensor([True, False, True, False])
    reference = torch.tensor([[1.0, 2.0], [0.0, 0.0], [-3.0, 0.5], [0.0, 0.0]])
    seen = []

    def model(x, t):
        seen.append(x[mask].clone())
        return -x

    vp = GaussianInterpolant(VP())
    sampler = sde_sampler(batch_model(model), vp, hooks=[FreezeScaffold()])
    batch = {**toy_batch(reference.shape), **scaffold_batch(mask, reference)}
    out = sampler.run(vp.prior(batch), 5)

    assert all(torch.equal(s, reference[mask]) for s in seen)
    assert torch.equal(out[properties.R][mask], reference[mask])


class Descent(Dynamics):
    """Minimal non-generative driver: x <- x + 0.5 * force."""

    def run(self, batch, n_steps):
        batch = self.calculator.prepare(batch)
        for i in range(n_steps):
            batch = self.before_step(batch, i, n_steps)
            force = self.calculator(batch)["forces"]
            batch = {**batch, properties.R: batch[properties.R] + 0.5 * force}
            batch = self.after_step(batch, i + 1, n_steps)
        return batch


def test_scaffold_non_generative_dynamics_overwrites():
    mask = torch.tensor([True, False, True])
    reference = torch.tensor([[1.0, 2.0], [0.0, 0.0], [-3.0, 0.5]])
    seen = []

    def model(batch):
        x = batch[properties.R]
        seen.append(x[mask].clone())
        return {"forces": -x}

    batch = scaffold_batch(mask, reference)
    batch[properties.R] = torch.ones(3, 2)
    out = Descent(Calculator(model), hooks=[FreezeScaffold()]).run(batch, 4)
    x = out[properties.R]

    assert all(torch.equal(s, reference[mask]) for s in seen)
    assert torch.equal(x[mask], reference[mask])
    assert torch.allclose(x[~mask], torch.full((1, 2), 0.5**4))


@pytest.mark.parametrize(
    "optimizer, options",
    [("GradientDescent", {"step_size": 0.1}), ("LBFGS", {})],
    ids=["GradientDescent", "LBFGS"],
)
def test_freeze_scaffold_costs_one_model_call_per_step(optimizer, options):
    # the hook's before_step keeps the batch its after_step froze, so the
    # calculator's cache holds for the step after the convergence test
    import schnetpack.dynamics as dynamics

    calls = []

    def model(batch):
        calls.append(1)
        x = batch[properties.R]
        return {"energy": 0.5 * x.pow(2).sum().view(1), "forces": -x}

    mask = torch.tensor([True, False, False])
    reference = torch.tensor([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    batch = scaffold_batch(mask, reference)
    batch.update(
        {
            properties.R: torch.ones(3, 3),
            properties.idx_m: torch.zeros(3, dtype=torch.long),
            properties.n_atoms: torch.tensor([3]),
        }
    )
    run = getattr(dynamics, optimizer)(
        dynamics.ForceCalculator(model),
        fmax=1e-9,
        hooks=[FreezeScaffold()],
        **options,
    )
    out = run.run(batch, 10)
    # one call per step, plus the convergence test at the final batch
    assert len(calls) <= 12
    assert torch.equal(out[properties.R][mask], reference[mask])


def test_sample_without_structures_raises():
    with pytest.raises(ValueError, match="no structures"):
        Descent(Calculator(lambda batch: {})).sample(2, 1)


def test_scaffold_validates_its_keys():
    sampler = direct_denoising(lambda x, t: x, hooks=[FreezeScaffold()])
    bad_mask = scaffold_batch(torch.tensor([True, False]), torch.zeros(3, 1))
    with pytest.raises(ValueError, match="one flag per row"):
        sampler.run(sampler.prior(bad_mask), 2)
    bad_reference = scaffold_batch(
        torch.tensor([True, False, False]), torch.zeros(3, 1)
    )
    bad_reference[properties.R_reference] = torch.zeros(2, 1)
    with pytest.raises(ValueError, match="shaped like"):
        sampler.run(sampler.prior(bad_reference), 2)


@pytest.mark.parametrize("fixed_key", [properties.fixed_atoms, None])
def test_a_prior_with_the_scaffold_key_keeps_the_generated_centre_at_the_origin(
    fixed_key,
):
    """A model trained with Diffuse(context_key=...) expects the generated atoms
    centred on the origin; the pocket sits wherever the user placed it."""
    torch.manual_seed(0)
    mask = torch.tensor([True, True, True, False, False, False, False])
    reference = torch.zeros(7, 3)
    reference[mask] = torch.randn(3, 3) + 10.0
    vp = GaussianInterpolant(VP(), prior=GaussianPrior(fixed_key=fixed_key))
    sampler = sde_sampler(batch_model(lambda x, t: -x), vp, hooks=[FreezeScaffold()])
    batch = {**toy_batch(reference.shape), **scaffold_batch(mask, reference)}
    out = sampler.run(vp.prior(batch), 50)
    centre = out[properties.R][~mask].mean(0).abs().max().item()
    assert torch.equal(out[properties.R][mask], reference[mask])
    if fixed_key is None:
        assert centre > 1e-3  # the noise is centred over the pocket too
    else:
        assert centre < 1e-5
