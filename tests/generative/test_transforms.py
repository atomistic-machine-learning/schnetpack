import pytest
import torch

from schnetpack import properties
from schnetpack.generative import (
    VE,
    VP,
    Diffuse,
    DropCondition,
    EpsParametrization,
    FlowMatching,
    GaussianInterpolant,
    GaussianPrior,
    Interpolant,
    KeyView,
    PseudoForceParametrization,
    ScoreParametrization,
    Variable,
    VelocityParametrization,
    X0Parametrization,
    expand_t,
)
from tests.generative.test_variables import cell_like


def structure(n_atoms=7):
    """A single pre-collation structure, as a dataloader worker would see it."""
    return {
        properties.Z: torch.randint(1, 9, (n_atoms,)),
        properties.R: torch.randn(n_atoms, 3),
        properties.n_atoms: torch.tensor([n_atoms]),
        properties.cell: torch.zeros(1, 3, 3),
        properties.pbc: torch.zeros(1, 3, dtype=torch.bool),
    }


def positions(process, parametrization=None, name="positions"):
    return Variable(
        name=name,
        view=properties.R,
        per="atom",
        noising=process,
        parametrization=parametrization or EpsParametrization(),
        output_key="prediction",
    )


# --- what it writes ------------------------------------------------------- #


def test_writes_x_t_label_weight_and_times(vp):
    torch.manual_seed(0)
    inputs = structure(7)
    x0 = inputs[properties.R].clone()

    out = Diffuse([positions(vp)])(inputs)

    assert out[properties.R].shape == x0.shape
    assert not torch.allclose(out[properties.R], x0)  # positions were noised
    assert out["label_positions"].shape == x0.shape
    assert torch.equal(out["weight_positions"], torch.ones(7))
    assert out["t"].shape == (7,)  # per atom, for conditioning
    assert out["t_structure"].shape == (1,)  # per structure, for a time head


def test_keeps_the_clean_structure_when_asked(vp):
    torch.manual_seed(0)
    inputs = structure()
    x0 = inputs[properties.R].clone()
    out = Diffuse([positions(vp)], keep_clean=True)(inputs)
    assert torch.allclose(out["clean_positions"], x0)


def test_optional_keys_are_skipped_when_none(vp):
    out = Diffuse([positions(vp)], structure_time_key=None)(structure())
    assert "t_structure" not in out
    assert "clean_positions" not in out


def test_untouched_properties_survive(vp):
    inputs = structure(6)
    z = inputs[properties.Z].clone()
    out = Diffuse([positions(vp)])(inputs)
    assert torch.equal(out[properties.Z], z)
    assert torch.equal(out[properties.n_atoms], torch.tensor([6]))


# --- the label is the parametrization's ----------------------------------- #


@pytest.mark.parametrize(
    "param_cls",
    [
        ScoreParametrization,
        EpsParametrization,
        X0Parametrization,
        VelocityParametrization,
    ],
    ids=lambda c: c.__name__,
)
def test_label_matches_the_parametrizations_target(vp, param_cls):
    # The whole point of "arbitrary label": swapping the parametrization must
    # swap the target with no other change. The targets themselves are checked
    # per schedule in test_parametrizations.
    torch.manual_seed(0)
    parametrization = param_cls()
    inputs = structure(6)
    x0 = inputs[properties.R].clone()

    out = Diffuse([positions(vp, parametrization)])(inputs)

    # recover the noise the transform drew, then rebuild the target by hand
    t = out["t"]
    a = expand_t(vp.schedule.a(t), x0)
    b = expand_t(vp.schedule.b(t), x0)
    x1 = (out[properties.R] - a * x0) / b

    expected = parametrization.target(vp.schedule, x0, x1, t)
    assert torch.allclose(out["label_positions"], expected, rtol=1e-4, atol=1e-5)


# --- the axes stay swappable ---------------------------------------------- #


def test_time_sampler_hook_is_used(vp):
    out = Diffuse(
        [positions(vp)],
        t_sampler=lambda n, device: torch.full((n,), 0.42, device=device),
    )(structure())
    assert out["t_structure"].item() == pytest.approx(0.42)
    assert torch.allclose(out["t"], torch.full((7,), 0.42))


def test_custom_keys(vp):
    out = Diffuse(
        [positions(vp, name="eps")],
        time_key="time",
        structure_time_key="time_mol",
    )(structure())
    assert "label_eps" in out and "time" in out and "time_mol" in out
    assert "t" not in out and "t_structure" not in out


def test_can_diffuse_a_property_other_than_positions():
    torch.manual_seed(0)
    inputs = structure()
    inputs["velocities"] = torch.randn(7, 3)
    r = inputs[properties.R].clone()
    v = Variable(
        name="velocities",
        view="velocities",
        per="atom",
        noising=GaussianInterpolant(VP(), prior=GaussianPrior(key="velocities")),
        parametrization=EpsParametrization(),
        output_key="prediction",
    )
    out = Diffuse([v])(inputs)
    assert not torch.allclose(out["velocities"], torch.zeros(7, 3))
    assert torch.equal(out[properties.R], r)  # positions untouched


# --- several variables ---------------------------------------------------- #


def test_per_structure_rows_and_one_time():
    inputs = {**structure(5), "y": torch.randn(1, 6)}
    out = Diffuse([cell_like(), positions(GaussianInterpolant(VP()))])(inputs)
    assert out["y"].shape == (1, 6)
    assert out["label_cell"].shape == (1, 6)
    assert out["weight_cell"].shape == (1,)
    assert out["t"].shape == (5,)
    assert out["t_structure"].shape == (1,)
    assert torch.all(out["t"] == out["t_structure"])


def test_noises_in_order_and_each_variable_sees_what_the_others_wrote():
    shift = 100.0

    class MovesAtoms(KeyView):
        """Stands in for the cell's view: the atoms follow the noisy cell."""

        def write(self, batch, x):
            moved = batch[properties.R] + shift * x.sum()
            return {**batch, self.key: x, properties.R: moved}

    clean = structure()
    inputs = {**clean, "y": torch.randn(1, 6)}
    v_pos = positions(
        GaussianInterpolant(VE(0.01, 10.0), prior=GaussianPrior(10.0, centered=False))
    )
    out = Diffuse([cell_like(MovesAtoms("y")), v_pos], keep_clean=True)(inputs)

    expected = clean[properties.R] + shift * out["y"].sum()
    assert torch.allclose(out["clean_positions"], expected)
    sigma = v_pos.noising.schedule.sigma(out["t"])[:, None]
    x0_seen = out[properties.R] - sigma * out["label_positions"]  # VE: a = 1
    assert torch.allclose(x0_seen, expected, atol=1e-4)


def test_writes_the_variables_weight(vp):
    calls = []

    def weight(schedule, t, x_t):
        calls.append((schedule, t, x_t))
        return 2.0 * torch.ones_like(t)

    v = positions(vp)
    v.weight = weight
    out = Diffuse([v])(structure())
    assert torch.equal(out["weight_positions"], 2.0 * torch.ones(7))
    ((schedule, t, x_t),) = calls
    assert schedule is vp.schedule
    assert torch.equal(x_t, out[properties.R])


def test_draws_times_on_the_shared_range():
    a = positions(Interpolant(FlowMatching(0.2, 0.9)), VelocityParametrization())
    transform = Diffuse([a, cell_like()])
    assert (transform.t_min, transform.t_max) == (0.2, 0.9)
    t = transform.sample_t(1000)
    assert t.min() >= 0.2 and t.max() <= 0.9
    assert t.min() < 0.3 and t.max() > 0.8  # covers the range


def test_refuses_duplicate_names_disjoint_ranges_and_no_variables(vp):
    with pytest.raises(ValueError, match="unique"):
        Diffuse([positions(vp), positions(vp)])
    a = positions(Interpolant(FlowMatching(0.0, 0.3)), VelocityParametrization())
    b = positions(
        Interpolant(FlowMatching(0.5, 1.0)), VelocityParametrization(), name="b"
    )
    with pytest.raises(ValueError, match="share no time range"):
        Diffuse([a, b])
    with pytest.raises(ValueError, match="at least one variable"):
        Diffuse([])


# --- shape and dtype ------------------------------------------------------ #


def test_time_matches_the_property_dtype(vp):
    inputs = structure()
    inputs[properties.R] = inputs[properties.R].double()
    out = Diffuse([positions(vp)])(inputs)
    assert out["t"].dtype == torch.float64
    assert out[properties.R].dtype == torch.float64


def test_diffuse_holds_the_variables_noising(vp):
    d = Diffuse([positions(vp)])
    assert d.variables[0].noising is vp


# --- dropping the condition ----------------------------------------------- #


def test_drop_condition_removes_the_share_p_of_the_conditions():
    torch.manual_seed(0)
    gap = torch.rand(100_000) + 1.0
    out = DropCondition("gap", p=0.1)({"gap": gap.clone()})["gap"]
    dropped = torch.isnan(out)
    # the binomial std of the share is 0.001
    assert abs(dropped.float().mean().item() - 0.1) < 0.005
    torch.testing.assert_close(out[~dropped], gap[~dropped])


@pytest.mark.parametrize("p, dropped", [(0.0, False), (1.0, True)])
def test_drop_condition_on_one_structure(p, dropped):
    inputs = structure()
    inputs["gap"] = torch.tensor([6.5], dtype=torch.float64)
    out = DropCondition("gap", p=p)(inputs)["gap"]
    assert out.shape == (1,) and out.dtype == torch.float64
    assert torch.isnan(out).item() == dropped


def test_drop_condition_refuses_a_p_that_is_no_probability():
    with pytest.raises(ValueError, match="probability"):
        DropCondition("gap", p=1.5)


# --- context-atom mask: fixed atoms are not noised and do not count -------- #


def _complex(n_structures=2, n_atoms=6, n_context=2):
    """Collated structures whose first atoms are context (a pocket)."""
    n = n_structures * n_atoms
    context = torch.zeros(n, dtype=torch.bool)
    for m in range(n_structures):
        context[m * n_atoms : m * n_atoms + n_context] = True
    return {
        properties.Z: torch.randint(1, 9, (n,)),
        properties.R: 3.0 * torch.randn(n, 3, dtype=torch.float64) + 5.0,
        properties.n_atoms: torch.full((n_structures,), n_atoms),
        properties.idx_m: torch.arange(n_structures).repeat_interleave(n_atoms),
        "context": context,
    }


def _centres(x, idx_m, rows):
    n = int(idx_m.max()) + 1
    sums = x.new_zeros(n, 3).index_add_(0, idx_m[rows], x[rows])
    return (
        sums
        / x.new_zeros(n).index_add_(0, idx_m[rows], x.new_ones(int(rows.sum())))[
            :, None
        ]
    )


@pytest.mark.parametrize(
    "noising, head",
    [
        (GaussianInterpolant(VE(0.01, 30.0), prior=GaussianPrior(std=30.0)), None),
        (GaussianInterpolant(VP()), None),
        (Interpolant(FlowMatching(), prior=GaussianPrior()), VelocityParametrization()),
    ],
    ids=["VE", "VP", "FM"],
)
def test_diffuse_noises_only_the_generated_atoms_around_their_own_centre(noising, head):
    torch.manual_seed(0)
    v = positions(noising, head)
    batch = _complex()
    clean, context, idx_m = (
        batch[properties.R].clone(),
        batch["context"],
        batch[properties.idx_m],
    )
    out = Diffuse(
        [v], context_key="context", t_sampler=lambda n, d: torch.full((n,), 0.7)
    )(batch)
    x_t = out[properties.R]
    # the structure is shifted so that the generated atoms' clean centre is the origin
    shift = _centres(clean, idx_m, ~context)[idx_m]
    torch.testing.assert_close(x_t[context], (clean - shift)[context])
    assert not torch.allclose(x_t[~context], (clean - shift)[~context])
    # and their noised centre stays there, on every schedule
    torch.testing.assert_close(
        _centres(x_t, idx_m, ~context), torch.zeros(2, 3, dtype=torch.float64)
    )
    assert (out[v.weight_key][context] == 0).all() and (
        out[v.weight_key][~context] > 0
    ).all()
    assert (out[v.label_key][context] == 0).all()


def test_diffuse_draws_and_pairs_only_the_generated_atoms():
    drawn = []

    class Counting(GaussianPrior):
        def __call__(self, batch):
            out = super().__call__(batch)
            drawn.append(out[self.key].shape[0])
            return out

    v = positions(GaussianInterpolant(VP(), prior=Counting()))
    Diffuse([v], context_key="context")(_complex())
    assert drawn == [8]  # 2 structures x 4 generated atoms of 6


def test_a_prior_with_a_fixed_key_draws_and_centres_the_free_rows_only():
    torch.manual_seed(0)
    batch = _complex()
    fixed = batch.pop("context")
    batch[properties.fixed_atoms] = fixed
    prior = GaussianPrior(fixed_key=properties.fixed_atoms)
    for x in (prior(batch)[properties.R], prior.noise_like(batch[properties.R], batch)):
        assert (x[fixed] == 0).all() and (x[~fixed] != 0).all()
        torch.testing.assert_close(
            _centres(x, batch[properties.idx_m], ~fixed),
            torch.zeros(2, 3, dtype=x.dtype),
        )
    # without the key in the batch every row is drawn
    assert (GaussianPrior(fixed_key="absent")(batch)[properties.R] != 0).all()


def test_diffuse_without_a_context_mask_noises_every_atom():
    torch.manual_seed(0)
    v = positions(GaussianInterpolant(VE(0.01, 30.0)))
    inp = structure(n_atoms=6)
    clean = inp[properties.R].clone()
    out = Diffuse([v], context_key="context")(inp)  # key absent from the batch
    assert not torch.allclose(out[properties.R], clean)
    assert (out[v.weight_key] > 0).all()


def test_a_forward_noising_with_a_schedule_trains_an_x0_and_a_pseudo_force_head():
    # The general level: a noising that returns no endpoint x1 trains an x0
    # and a pseudo-force head; Diffuse takes the time range from its schedule.
    from schnetpack.generative.noising import ForwardNoising

    class Jitter(ForwardNoising):
        schedule = FlowMatching()

        def perturb(self, x0, t, batch=None, groups=None):
            return x0 + 0.2 * torch.randn_like(x0), x0, None, t

    torch.manual_seed(0)
    inputs = structure()
    x0 = inputs[properties.R].clone()
    out = Diffuse([positions(Jitter(), X0Parametrization())])(inputs)
    assert torch.equal(out["label_positions"], x0)
    assert not torch.equal(out[properties.R], x0)
    # and the pseudo force x0 - x_t
    inputs = structure()
    x0 = inputs[properties.R].clone()
    out = Diffuse([positions(Jitter(), PseudoForceParametrization())])(inputs)
    assert torch.allclose(out["label_positions"], x0 - out[properties.R])
