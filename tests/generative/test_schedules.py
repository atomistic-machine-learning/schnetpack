"""Schedule geometry of the schedules and the SDE they define."""

import copy
import math

import pytest
import torch

from schnetpack.generative import (
    SDE,
    VE,
    VP,
    FlowMatching,
    GaussianInterpolant,
    GaussianSchedule,
    GeometricSNR,
    Interpolant,
    InverseSigmoidSNR,
    LinearNoiseSNR,
    ReverseSDE,
    Schedule,
    SNRSchedule,
    VELinear,
    VPCosine,
    VPFlowMatching,
    expand_t,
)


def gaussian_schedules():
    return [
        VP(),
        VE(2e-4, 1.0),
        VELinear(),
        VPFlowMatching(),
        GeometricSNR(5e3, 1e-3),
        InverseSigmoidSNR(1.5, 1.0),
        LinearNoiseSNR(1e-2),
        VPCosine(),
    ]


def all_schedules():
    return gaussian_schedules() + [FlowMatching()]


def schedule_ids(schedules):
    return [type(s).__name__ for s in schedules]


@pytest.fixture(params=all_schedules(), ids=schedule_ids(all_schedules()))
def schedule(request):
    return request.param


@pytest.fixture(params=gaussian_schedules(), ids=schedule_ids(gaussian_schedules()))
def gaussian(request):
    return request.param


@pytest.fixture
def process(schedule):
    return Interpolant(schedule)


@pytest.fixture
def ve():
    return GaussianInterpolant(VE(2e-4, 1.0))


def interior_times(schedule, n=5):
    """Times strictly inside [t_min, t_max], safe for finite differences."""
    lo, hi = schedule.t_min, schedule.t_max
    pad = 0.05 * (hi - lo)
    return torch.linspace(lo + pad, hi - pad, n, dtype=torch.float64)


# --- schedules and their derivatives ------------------------------------- #


def test_derivatives_match_finite_differences(schedule):
    t = interior_times(schedule)
    eps = 1e-6 * (schedule.t_max - schedule.t_min)

    d_a = (schedule.a(t + eps) - schedule.a(t - eps)) / (2 * eps)
    d_b = (schedule.b(t + eps) - schedule.b(t - eps)) / (2 * eps)

    assert torch.allclose(schedule.a_dot(t), d_a, rtol=1e-4, atol=1e-6)
    assert torch.allclose(schedule.b_dot(t), d_b, rtol=1e-4, atol=1e-6)


def test_vp_derived_drift_and_diffusion_match_analytic(vp):
    # The VP process is defined in the literature by f = -beta/2 and g^2 = beta.
    # Deriving both from (a, b) must reproduce exactly that.
    t = torch.linspace(0.05, 1.0, 10, dtype=torch.float64)
    beta = vp.schedule.beta(t)
    assert torch.allclose(SDE(vp.schedule).f(t), -0.5 * beta, rtol=1e-6)
    assert torch.allclose(SDE(vp.schedule).g2(t), beta, rtol=1e-6)


def test_ve_derived_diffusion_matches_analytic(ve):
    t = torch.linspace(0.0, 1.0, 10, dtype=torch.float64)
    b_min = ve.schedule.sigma_min / ve.schedule.sigma_max
    expected = 2.0 * math.log(1.0 / b_min) * ve.schedule.b(t) ** 2
    assert torch.allclose(SDE(ve.schedule).g2(t), expected, rtol=1e-6)
    assert torch.allclose(SDE(ve.schedule).f(t), torch.zeros_like(t), atol=1e-12)


@pytest.mark.parametrize("eta2", [0.0, 1.0], ids=["probability-flow", "anderson"])
def test_reverse_drift_is_the_anderson_form(vp, eta2):
    # Anderson: f x - 1/2 (1 + eta2) g^2 s; eta2 = 0 is the probability flow.
    sde = SDE(vp.schedule)
    x, s = torch.randn(2, 16, 2, dtype=torch.float64)
    t = torch.full((16,), 0.5, dtype=torch.float64)
    expected = expand_t(sde.f(t), x) * x - (1 + eta2) / 2 * expand_t(sde.g2(t), x) * s
    drift = ReverseSDE(sde, eta2=eta2).drift(x, t, s)
    assert torch.allclose(drift, expected, rtol=1e-8)


@pytest.mark.parametrize("eta2", [0.25, 1.0])
def test_reverse_diffusion(vp, eta2):
    t = torch.tensor([0.3, 0.7], dtype=torch.float64)
    rev = ReverseSDE(SDE(vp.schedule), eta2=eta2)
    expected = torch.sqrt(eta2 * SDE(vp.schedule).g2(t))
    assert torch.allclose(rev.diffusion(t), expected)


# --- marginals ------------------------------------------------------------ #


def test_vp_marginals_variance_preserving(vp):
    t = torch.rand(1000) * vp.schedule.t_max
    a, b = vp.schedule.a(t), vp.schedule.b(t)
    assert torch.allclose(a**2 + b**2, torch.ones_like(t), atol=1e-5)

    t0, tT = torch.tensor([0.0]), torch.tensor([vp.schedule.t_max])
    a0, s0 = vp.schedule.a(t0), vp.schedule.b(t0)
    aT, sT = vp.schedule.a(tT), vp.schedule.b(tT)
    assert a0.item() == pytest.approx(1.0)
    assert s0.item() == pytest.approx(0.0, abs=1e-4)
    assert aT.item() < 1e-2
    assert sT.item() == pytest.approx(1.0, abs=1e-3)


def test_ve_marginals(ve):
    t = torch.tensor([0.0, ve.schedule.t_max])
    a, b = ve.schedule.a(t), ve.schedule.b(t)
    assert torch.allclose(a, torch.ones_like(t))
    assert b[0].item() == pytest.approx(ve.schedule.sigma_min / ve.schedule.sigma_max)
    assert b[1].item() == pytest.approx(1.0, rel=1e-6)


def test_b_is_normalized_to_one_at_t_max(schedule):
    # The convention the whole subpackage relies on: b(t_max) = 1 (within the
    # t_max approximation), so x_{t_max} is exactly the prior's endpoint and
    # the scale of the interpolant lives on the prior alone.
    b_end = schedule.b(torch.tensor([schedule.t_max], dtype=torch.float64)).item()
    assert b_end == pytest.approx(1.0, abs=2e-3)

    t = torch.linspace(schedule.t_min, schedule.t_max, 50, dtype=torch.float64)
    assert (schedule.b(t) >= 0).all()
    assert (schedule.b(t) <= 1.0 + 1e-9).all()


def test_interpolate_matches_marginal_stats(vp):
    # One-shot noising is interpolate on a drawn pair; for Gaussian x1 the
    # result must carry the closed-form marginal variance a^2 + b^2.
    torch.manual_seed(0)
    x0 = torch.randn(20000, 1)
    x1 = torch.randn_like(x0)
    t = torch.full((20000,), 0.5)
    x_t = vp.interpolate(x0, x1, t)
    a, b = vp.schedule.a(t[:1]), vp.schedule.b(t[:1])
    expected_std = math.sqrt(a.item() ** 2 + b.item() ** 2)
    assert x_t.std().item() == pytest.approx(expected_std, abs=0.02)


def test_per_sample_times_broadcast(vp):
    x0 = torch.randn(8, 5, 3)
    t = torch.rand(8) * 0.9 + 0.05

    x_t = vp.interpolate(x0, torch.randn_like(x0), t)
    assert x_t.shape == x0.shape
    assert SDE(vp.schedule).g2(t).shape == t.shape
    assert SDE(vp.schedule).f(t).shape == t.shape


# --- the log-derivative identity ------------------------------------------ #


def test_log_derivatives_equal_the_quotients_they_replace(schedule):
    # d/dt log x = x_dot / x. Away from the endpoints both forms are fine and
    # must agree; the identity earns its keep where they are not.
    t = interior_times(schedule)
    assert torch.allclose(
        schedule.log_a_dot(t), schedule.a_dot(t) / schedule.a(t), rtol=1e-6
    )


def test_g2_equals_the_quotient_free_form(gaussian):
    # g^2 = 2 sigma (sigma' - f sigma) is (at unit scale) the same number as
    # 2 b b' - 2 f b^2.
    t = interior_times(gaussian)
    b = gaussian.b(t)
    old_form = 2.0 * b * gaussian.b_dot(t) - 2.0 * SDE(gaussian).f(t) * b**2
    assert torch.allclose(SDE(gaussian).g2(t), old_form, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    "schedule, sigma_max", [(VE(6e-3, 30.0), 30.0), (VELinear(sigma_max=4.0), 4.0)]
)
def test_sigma_is_b_times_sigma_max(schedule, sigma_max):
    t = torch.linspace(0.1, 0.9, 5)
    assert schedule.sigma_max == sigma_max
    assert torch.allclose(schedule.sigma(t), schedule.b(t) * sigma_max)


def test_ve_sigma_route_reproduces_the_classic_schedule():
    # VE(sigma_min, sigma_max) does the dimensionless split once: the
    # resulting sigma(t) is exactly sigma_min^(1-t) sigma_max^t.
    smin, smax = 0.3, 30.0
    process = GaussianInterpolant(VE(smin, smax))
    t = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
    expected = smin ** (1.0 - t) * smax**t
    assert torch.allclose(process.schedule.sigma(t), expected, rtol=1e-6)


def test_g2_scales_with_std_squared():
    unit = GaussianInterpolant(VE(2e-4, 1.0))
    scaled = GaussianInterpolant(VE(7.0 * 2e-4, 7.0))
    t = torch.linspace(0.1, 0.9, 5)
    assert torch.allclose(
        SDE(scaled.schedule).g2(t), 49.0 * SDE(unit.schedule).g2(t), rtol=1e-6
    )


def test_the_chart_refuses_a_plain_schedule():
    # The closed forms live on the chart, and a schedule without sigma(t)
    # cannot construct it — one refusal, at acquisition, instead of a check
    # per closed form.
    process = Interpolant(FlowMatching())
    with pytest.raises(TypeError, match="chart"):
        SDE(process.schedule)


def test_g2_is_non_negative(gaussian):
    t = interior_times(gaussian, n=9)
    assert (SDE(gaussian).g2(t) >= 0).all()


def test_vp_flow_matching_keeps_the_ratio_of_the_straight_path_at_unit_norm():
    t = torch.linspace(1e-3, 0.999, 50, dtype=torch.float64)
    s, straight = VPFlowMatching(), FlowMatching()
    torch.testing.assert_close(s.a(t) ** 2 + s.sigma(t) ** 2, torch.ones_like(t))
    torch.testing.assert_close(s.a(t) / s.b(t), straight.a(t) / straight.b(t))
    # the pull towards the prior's mean, (1 - a) / b: 1 on the straight path,
    # vanishing with t here
    torch.testing.assert_close((1 - straight.a(t)) / straight.b(t), torch.ones_like(t))
    assert ((1 - s.a(t[:5])) / s.b(t[:5]) < 0.6 * t[:5] + 1e-12).all()


def test_a_closed_form_log_derivative_survives_a_0_over_0_quotient():
    # Why f routes through log_a_dot rather than dividing. Give a a
    # double zero and a_dot vanishes with it, so a_dot/a is 0/0 =
    # nan. A schedule that knows d/dt log a in closed form -- as VP knows
    # -beta/2 -- never forms the quotient and answers correctly.
    #
    # Note the autograd *default* would not save you here: it applies the chain
    # rule as (1/a) * a_dot, which is the same 0/0. The identity buys
    # the override, not magic.
    class DoubleZero(GaussianSchedule):
        def a(self, t):
            return (1.0 - t) ** 2

        def sigma(self, t):
            return t

        def log_a_dot(self, t):
            return -2.0 / (1.0 - t)  # closed form: a never appears

    p = DoubleZero(sigma_max=1.0, t_min=0.0, t_max=1.0)

    t = torch.tensor([0.5], dtype=torch.float64)
    # agrees away from 0
    assert torch.allclose(SDE(p).f(t), torch.full_like(t, -4.0))

    at_zero = torch.ones(1, dtype=torch.float64)  # a(1) == a_dot(1) == 0
    assert torch.isnan(p.a_dot(at_zero) / p.a(at_zero)).all()
    assert torch.isneginf(SDE(p).f(at_zero)).all()


# --- autograd derivatives ------------------------------------------------- #


def test_autograd_derivatives_match_the_analytic_ones(schedule):
    # Every schedule here overrides a_dot/b_dot for speed. Strip the
    # overrides and the base class's autograd must reproduce them, which is what
    # makes those overrides an optimization rather than a second source of truth.
    Auto = type(
        f"Auto{type(schedule).__name__}",
        (type(schedule),),
        {"a_dot": Schedule.a_dot, "b_dot": Schedule.b_dot},
    )
    auto = copy.copy(schedule)
    auto.__class__ = Auto

    t = interior_times(schedule)
    assert torch.allclose(auto.a_dot(t), schedule.a_dot(t), rtol=1e-6, atol=1e-9)
    assert torch.allclose(auto.b_dot(t), schedule.b_dot(t), rtol=1e-6, atol=1e-9)


def test_autograd_derivatives_survive_no_grad(schedule):
    # Sampling runs under torch.no_grad(); the derivative still has to build its
    # own graph there or every reverse step would fail.
    t = interior_times(schedule)
    with torch.no_grad():
        assert torch.isfinite(Schedule.a_dot(schedule, t)).all()
        assert torch.isfinite(Schedule.b_dot(schedule, t)).all()


def test_autograd_derivatives_return_a_plain_tensor(schedule):
    # No graph comes back out, even when the caller's t carries one. Diffuse
    # builds targets in the dataloader, and a target with a grad_fn cannot be
    # pickled to a worker process.
    t = interior_times(schedule).requires_grad_(True)
    for dot in (Schedule.a_dot(schedule, t), Schedule.b_dot(schedule, t)):
        assert not dot.requires_grad
        assert dot.grad_fn is None


# --- the interpolant ------------------------------------------------------ #


def test_interpolate_is_exactly_two_term(process):
    x0, x1 = torch.randn(6, 3), torch.randn(6, 3)
    t = torch.full((6,), 0.5 * (process.schedule.t_min + process.schedule.t_max))

    expected = (
        expand_t(process.schedule.a(t), x0) * x0
        + expand_t(process.schedule.b(t), x1) * x1
    )
    assert torch.equal(process.interpolate(x0, x1, t), expected)


def test_two_term_interpolate_consumes_no_rng(process):
    x0, x1 = torch.randn(6, 3), torch.randn(6, 3)
    t = torch.full((6,), 0.5 * (process.schedule.t_min + process.schedule.t_max))

    state = torch.random.get_rng_state()
    process.interpolate(x0, x1, t)
    assert torch.equal(torch.random.get_rng_state(), state)


# --- structure ------------------------------------------------------------ #


def test_schedules_expose_a_usable_time_range(schedule):
    assert schedule.t_min < schedule.t_max
    assert schedule.b(torch.tensor([schedule.t_min])).item() > 0.0


def test_schedule_is_abstract():
    with pytest.raises(TypeError):
        Schedule(t_min=0.0, t_max=1.0)


def test_the_parametrization_axis_does_not_leak_into_the_process(process):
    # The axis separation, pinned: an interpolant knows its schedule, endpoint and
    # pairing, and nothing about what a network predicts. Targets, field
    # conversions and reverse processes belong to the parametrization. If one
    # of these comes back, an axis has leaked.
    for leaked in [
        "target_score",
        "target_eps",
        "target_x0",
        "target_velocity",
        "score_from_eps",
        "eps_from_score",
        "score_from_x0",
        "x0_from_score",
        "velocity_from_score",
        "score_from_velocity",
        "reverse",
        "probability_flow",
        "diffuse",
        "marginal_prob",
    ]:
        assert not hasattr(process, leaked), leaked


# --- schedules given by the signal-to-noise ratio ------------------------- #


def snr_schedules(scale=1.7, ratio=0.3):
    return [
        cls(*args, scale=scale, ratio=ratio, variance=variance)
        for cls, args in (
            (GeometricSNR, (200.0, 0.05)),
            (InverseSigmoidSNR, (1.5, 1.0)),
            (LinearNoiseSNR, (0.05,)),
        )
        for variance in ("preserving", "exploding")
    ]


@pytest.mark.parametrize(
    "new, old",
    [
        (GeometricSNR(170.0, 0.17, scale=1.7, variance="exploding"), VE(0.01, 10.0)),
        (LinearNoiseSNR(1.7 / 30.0, scale=1.7, variance="exploding"), VELinear(30.0)),
        (InverseSigmoidSNR(eta=1.0, kappa=0.0), VPFlowMatching()),
        (
            GeometricSNR(
                340.0, 0.34, scale=1.7, ratio=0.5, variance="exploding", t_max=0.9
            ),
            VE(0.01, 10.0, t_max=0.9),
        ),
        (
            LinearNoiseSNR(
                3.4 / 30.0, scale=1.7, ratio=0.5, variance="exploding", t_max=0.9
            ),
            VELinear(30.0, t_max=0.9),
        ),
    ],
    ids=["VE", "VELinear", "VPFlowMatching", "VE-ratio", "VELinear-ratio"],
)
def test_snr_schedules_reproduce_the_schedules_they_generalize(new, old):
    t = interior_times(old, n=50)
    assert new.sigma_max == pytest.approx(old.sigma_max)
    for name in ("a", "b", "sigma", "a_dot", "sigma_dot", "log_a_dot"):
        got, want = getattr(new, name)(t), getattr(old, name)(t)
        assert torch.allclose(got, want, rtol=1e-9, atol=1e-12), name


@pytest.mark.parametrize(
    "schedule", snr_schedules(), ids=lambda s: f"{type(s).__name__}-{s.preserving}"
)
def test_snr_schedule_has_the_snr_and_the_variance_it_states(schedule):
    t = interior_times(schedule, n=20)
    a, sigma = schedule.a(t), schedule.sigma(t)
    snr = a * schedule.scale / sigma
    assert torch.allclose(snr, 0.3 * schedule.log_profile(t).exp(), rtol=1e-9)
    assert torch.allclose(snr.log(), schedule.log_snr(t), atol=1e-9)
    assert (snr[1:] < snr[:-1]).all()
    if schedule.preserving:
        total = (a * schedule.scale) ** 2 + sigma**2
        assert torch.allclose(total, torch.full_like(t, 1.7**2), rtol=1e-9)
        assert schedule.sigma_max == 1.7
    else:
        assert torch.equal(a, torch.ones_like(t))
        t_max = torch.tensor(schedule.t_max, dtype=torch.float64)
        assert schedule.sigma_max == pytest.approx(float(schedule.sigma(t_max)))


@pytest.mark.parametrize(
    "schedule", snr_schedules(), ids=lambda s: f"{type(s).__name__}-{s.preserving}"
)
def test_snr_schedule_derivatives_match_finite_differences(schedule):
    t = interior_times(schedule, n=20)
    eps = 1e-6
    for f, f_dot in (
        (schedule.a, schedule.a_dot),
        (schedule.sigma, schedule.sigma_dot),
        (schedule.log_profile, schedule.log_profile_dot),
        (schedule.log_profile, lambda t: SNRSchedule.log_profile_dot(schedule, t)),
    ):
        fd = (f(t + eps) - f(t - eps)) / (2 * eps)
        assert torch.allclose(f_dot(t), fd, rtol=1e-5, atol=1e-7)
    # g^2 = -2 sigma^2 d/dt log snr on both types (Kahouli et al., eq. 10)
    g2 = -2.0 * schedule.sigma(t) ** 2 * schedule.log_profile_dot(t)
    assert torch.allclose(SDE(schedule).g2(t), g2, rtol=1e-9)


def test_both_variance_types_share_the_snr():
    t = torch.linspace(0.05, 0.95, 20, dtype=torch.float64)
    for vp, ve in zip(snr_schedules()[0::2], snr_schedules()[1::2]):
        # x_t of the preserving type is that of the exploding type, scaled
        shrink = vp.a(t)
        assert torch.allclose(vp.sigma(t), shrink * ve.sigma(t), rtol=1e-9)


def test_schedules_with_one_profile_keep_the_ratio_of_their_snr():
    t = torch.linspace(0.01, 0.99, 30, dtype=torch.float64)
    positions = InverseSigmoidSNR(1.0, 2.0, scale=1.5, variance="exploding")
    types = InverseSigmoidSNR(1.0, 2.0, scale=0.4, ratio=0.1)

    def snr(s):
        return s.a(t) * s.scale / s.sigma(t)

    assert torch.allclose(snr(types) / snr(positions), torch.full_like(t, 0.1))


def test_inverse_sigmoid_snr_has_the_kappa_and_eta_it_states():
    schedule = InverseSigmoidSNR(eta=1.5, kappa=1.0)
    half = torch.tensor(0.5, dtype=torch.float64)
    assert schedule.log_profile(half).item() == pytest.approx(1.0)
    # the profile reaches p at t = 1 / (1 + (p exp(-kappa))^(1 / eta))
    t = 1.0 / (1.0 + (3.0 * math.exp(-1.0)) ** (1.0 / 1.5))
    t = torch.tensor(t, dtype=torch.float64)
    assert schedule.log_profile(t).exp().item() == pytest.approx(3.0)


def test_inverse_sigmoid_snr_is_finite_at_the_ends_of_the_unit_interval():
    schedule = InverseSigmoidSNR(1.0, 2.0, scale=1.5, t_min=0.0, t_max=1.0)
    ends = torch.tensor([0.0, 1.0], dtype=torch.float64)
    assert schedule.a(ends).tolist() == [1.0, 0.0]
    assert schedule.sigma(ends).tolist() == [0.0, 1.5]


def test_snr_schedule_rejects_what_it_cannot_build():
    with pytest.raises(ValueError, match="variance"):
        GeometricSNR(10.0, 0.1, variance="constant")
    with pytest.raises(ValueError, match="positive"):
        GeometricSNR(10.0, 0.1, scale=0.0)
    with pytest.raises(ValueError, match="positive"):
        GeometricSNR(10.0, 0.1, ratio=0.0)
    with pytest.raises(ValueError, match="eta"):
        InverseSigmoidSNR(eta=0.0)
    with pytest.raises(ValueError, match="snr_min"):
        LinearNoiseSNR(snr_min=0.0)
    with pytest.raises(ValueError, match="snr_min"):
        GeometricSNR(0.1, 10.0)
    with pytest.raises(ValueError, match="no prior"):
        InverseSigmoidSNR(variance="exploding", t_max=1.0)


@pytest.mark.parametrize("schedule", [VPCosine(), VPFlowMatching()])
def test_vp_schedules_stop_before_a_vanishes(schedule):
    # an SDE step's drift is d log a / dt, infinite where a(1) = 0
    t_max = torch.tensor(schedule.t_max, dtype=torch.float64)
    assert schedule.t_max < 1.0
    assert torch.isfinite(schedule.log_a_dot(t_max))
    assert schedule.b(t_max) > 0.999
