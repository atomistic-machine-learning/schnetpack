import pytest
import torch

from schnetpack import properties
from schnetpack.generative import (
    VE,
    VP,
    CategoricalNoising,
    EpsParametrization,
    FlowMatching,
    GaussianInterpolant,
    GaussianPrior,
    Interpolant,
    MaskNoising,
    Parametrization,
    PCVarianceCoupling,
    PeriodicGaussianInterpolant,
    PeriodicInterpolant,
    PermutationCoupling,
    PseudoForceParametrization,
    ScoreParametrization,
    SNRWeight,
    UniformCellPrior,
    Variable,
    VELinear,
    VelocityParametrization,
    VPCosine,
    VPFlowMatching,
    X0Parametrization,
    expand_t,
)

PARAM_CLASSES = [
    ScoreParametrization,
    EpsParametrization,
    X0Parametrization,
    VelocityParametrization,
    PseudoForceParametrization,
]

# The score and noise parametrizations demand the Gaussian kernel; the x0 head
# takes any noising, the velocity and pseudo-force heads any interpolant.
GAUSSIAN_ONLY = [ScoreParametrization, EpsParametrization]
ANY_PROCESS = [X0Parametrization, VelocityParametrization, PseudoForceParametrization]


@pytest.fixture(params=PARAM_CLASSES, ids=lambda c: c.__name__)
def parametrization(request):
    return request.param()


# at unit scale, and with an endpoint of std 7.5 that the prior owns
@pytest.fixture(
    params=[
        VP(),
        VE(2e-4, 1.0),
        VELinear(),
        VPFlowMatching(),
        VE(2e-4 * 7.5, 7.5),
        VELinear(7.5),
    ],
    ids=["VP", "VE", "VELinear", "VPFlowMatching", "VE-7.5", "VELinear-7.5"],
)
def process(request):
    return GaussianInterpolant(request.param)


# --- assembly-time validity ------------------------------------------------ #


def test_score_and_noise_parametrizations_require_the_gaussian_kernel():
    # The score/noise targets are statements about a Gaussian kernel; a
    # schedule without sigma is refused by validate, which a Variable calls
    # when it is built.
    for cls in GAUSSIAN_ONLY:
        with pytest.raises(TypeError, match="Gaussian kernel"):
            cls().validate(Interpolant(FlowMatching()))
        # the same head on a Gaussian interpolant is fine
        cls().validate(GaussianInterpolant(VP()))


@pytest.mark.parametrize(
    "noising",
    [
        Interpolant(VP(), coupling=PermutationCoupling()),
        Interpolant(VP(), prior=UniformCellPrior()),
        Interpolant(VP(), prior=GaussianPrior(std=2.0)),
        Interpolant(VE(0.01, 3.0), prior=GaussianPrior(std=1.0)),
        PeriodicInterpolant(FlowMatching()),
        MaskNoising(VPCosine()),
        CategoricalNoising(VPCosine()),
    ],
    ids=[
        "repaired",
        "uniform-prior",
        "prior-std",
        "prior-below-sigma-max",
        "periodic-uniform",
        "mask",
        "categorical",
    ],
)
@pytest.mark.parametrize("cls", GAUSSIAN_ONLY, ids=lambda c: c.__name__)
def test_the_noising_is_judged_not_the_schedule(noising, cls):
    # VP is a Gaussian schedule, but re-paired endpoints, a prior that is not
    # isotropic Gaussian, one of another std than sigma_max, or a discrete
    # noising take the Gaussian kernel away: the variable refuses a score or
    # noise head
    with pytest.raises(TypeError, match="Gaussian kernel"):
        Variable(
            name="positions",
            view=properties.R,
            per="atom",
            noising=noising,
            parametrization=cls(),
            output_key="head",
        )


@pytest.mark.parametrize(
    "noising",
    [GaussianInterpolant(VP()), PeriodicGaussianInterpolant(VE(0.01, 5.0))],
    ids=["gaussian", "periodic-gaussian"],
)
@pytest.mark.parametrize("cls", GAUSSIAN_ONLY, ids=lambda c: c.__name__)
def test_a_gaussian_interpolant_takes_a_score_or_noise_head(noising, cls):
    Variable("positions", properties.R, "atom", noising, cls(), "head")


def test_conditional_expectation_parametrizations_accept_any_process():
    plain = Interpolant(VE(6e-3, 30.0), coupling=PCVarianceCoupling())
    for cls in ANY_PROCESS:
        cls().validate(plain)  # must not raise


def test_gpff_pseudo_force_runs_on_any_configuration():
    # The headline: swapping the prior/coupling is one argument, not a new
    # process class. Plain GPFF is a Gaussian VE; shape-prior or aligned-noise
    # GPFF is the same parametrization on the same class, reconfigured.
    PseudoForceParametrization().validate(GaussianInterpolant(VE(0.3, 30.0)))
    PseudoForceParametrization().validate(Interpolant(FlowMatching()))


def test_parametrization_is_abstract():
    with pytest.raises(TypeError):
        Parametrization()


# --- round trips ---------------------------------------------------------- #


def test_every_head_gives_the_fields_of_the_process(process, parametrization):
    # Regressing a head's target and converting back must land on the true
    # conditional score -(x_t - a x0) / sigma^2, the velocity and x0, whatever
    # the endpoint's scale, for per-sample times on a batch of structures.
    schedule = process.schedule
    torch.manual_seed(0)
    x0 = torch.randn(16, 4, 3, dtype=torch.float64)
    x1 = schedule.sigma_max * torch.randn(16, 4, 3, dtype=torch.float64)
    lo, hi = schedule.t_min, schedule.t_max
    t = torch.linspace(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), 16).double()
    x_t = process.interpolate(x0, x1, t)
    a, sigma = expand_t(schedule.a(t), x0), expand_t(schedule.sigma(t), x0)

    target = parametrization.target(schedule, x0, x1, t)
    torch.testing.assert_close(
        parametrization.to_score(schedule, target, x_t, t),
        -(x_t - a * x0) / sigma**2,
        rtol=1e-6,
        atol=1e-8,
    )
    torch.testing.assert_close(
        parametrization.to_velocity(schedule, target, x_t, t),
        VelocityParametrization().target(schedule, x0, x1, t),
        rtol=1e-6,
        atol=1e-8,
    )
    torch.testing.assert_close(
        parametrization.to_x0(schedule, target, x_t, t), x0, rtol=1e-5, atol=1e-7
    )
    # the eps head regresses unit noise at any endpoint scale
    eps = EpsParametrization().target(schedule, x0, x1, t)
    torch.testing.assert_close(eps, x1 / schedule.sigma_max)


def test_x0_and_velocity_heads_convert_without_a_sigma():
    # flow matching has no sigma, and its chart diverges at t = 1, where a = 0
    schedule = FlowMatching(t_max=1.0)
    torch.manual_seed(0)
    x0, x1 = torch.randn(2, 16, 3, dtype=torch.float64)
    t = torch.linspace(schedule.t_min, 1.0, 16, dtype=torch.float64)
    x_t = (1.0 - t)[:, None] * x0 + t[:, None] * x1

    velocity = X0Parametrization().to_velocity(schedule, x0, x_t, t)
    torch.testing.assert_close(velocity, x1 - x0)
    x0_hat = VelocityParametrization().to_x0(schedule, x1 - x0, x_t, t)
    torch.testing.assert_close(x0_hat, x0)


# --- direct routes -------------------------------------------------------- #


@pytest.mark.parametrize(
    "cls, method",
    [
        (VelocityParametrization, "to_velocity"),
        (X0Parametrization, "to_x0"),
        (EpsParametrization, "to_noise"),
        (PseudoForceParametrization, "to_pseudo_force"),
    ],
)
def test_a_head_returns_its_own_field_untouched(cls, method):
    # The whole point: no conversion, hence nothing to go singular.
    output = torch.randn(8, 3)
    field = getattr(cls(), method)(
        VP(), output, torch.randn(8, 3), torch.full((8,), 0.5)
    )
    assert torch.equal(field, output)


def test_clamped_snr_weight_on_ve_is_min_of_one_and_inverse_variance():
    # on VE, SNR = 1 / sigma^2; max_weight=1 clamps it to min(1, 1 / sigma^2)
    schedule = VELinear(sigma_max=30.0, t_min=0.0)
    t = torch.tensor([0.001, 0.01, 1.0 / 30.0, 0.1, 1.0], dtype=torch.float64)
    sigma = 30.0 * t
    weight = SNRWeight(max_weight=1.0)(schedule, t, None)
    torch.testing.assert_close(weight, (1.0 / sigma**2).clamp(max=1.0))
    torch.testing.assert_close(SNRWeight()(schedule, t, None), 1.0 / sigma**2)


@pytest.mark.parametrize("cls", PARAM_CLASSES, ids=lambda c: c.__name__)
def test_noise_and_pseudo_force_follow_from_score_and_x0(cls):
    # eps = -sigma score and F = x0 - x_t, whichever route computes them
    schedule = VP()
    p = cls()
    torch.manual_seed(0)
    output = torch.randn(8, 3, dtype=torch.float64)
    x_t = torch.randn(8, 3, dtype=torch.float64)
    t = torch.linspace(0.2, 0.8, 8, dtype=torch.float64)
    sigma = expand_t(schedule.sigma(t), x_t)
    torch.testing.assert_close(
        p.to_noise(schedule, output, x_t, t),
        -sigma * p.to_score(schedule, output, x_t, t),
    )
    torch.testing.assert_close(
        p.to_pseudo_force(schedule, output, x_t, t),
        p.to_x0(schedule, output, x_t, t) - x_t,
    )


def test_pseudo_force_magnitude_carries_b_on_a_ve_schedule():
    # The claim the parametrization exists for: on VE a = 1, so the target
    # collapses to -b x1 and the spread of F estimates b. This is what
    # lets a GPFF head do without a time input.
    process = GaussianInterpolant(VE(2e-4, 1.0))
    p = PseudoForceParametrization()
    torch.manual_seed(0)
    x0 = torch.randn(4096, 3, dtype=torch.float64)
    x1 = torch.randn(4096, 3, dtype=torch.float64)

    for t_val in [0.1, 0.5, 0.9]:
        t = torch.full((4096,), t_val, dtype=torch.float64)
        b = process.schedule.b(t)[0].item()

        target = p.target(process.schedule, x0, x1, t)
        assert torch.allclose(target, -b * x1, rtol=1e-9, atol=1e-9)
        # b read back off the prediction alone, told nothing about t
        assert target.std().item() == pytest.approx(b, rel=0.05)


def test_pseudo_force_recovers_x0_where_a_b_division_would_not():
    # x0 = x_t + F never divides, so unlike the score route it is exact as
    # b -> 0 rather than 0/0.
    process = GaussianInterpolant(VE(2e-4, 1.0))
    p = PseudoForceParametrization()
    torch.manual_seed(0)
    x_t = torch.randn(8, 3, dtype=torch.float64)
    output = torch.randn(8, 3, dtype=torch.float64)
    t = torch.zeros(8, dtype=torch.float64)  # b = b_min

    x0_hat = p.to_x0(process.schedule, output, x_t, t)
    assert torch.allclose(x0_hat, x_t + output)
    assert torch.isfinite(x0_hat).all()


def test_direct_routes_survive_where_the_generic_one_would_not():
    # At t -> 0 on a linear-sigma schedule, g^2 -> 0: the velocity's route back through
    # the score is 2 (f x - v) / g^2 and blows up by 1/g^2, while the direct
    # routes stay O(1). Not a NaN — just a drift large enough to wreck a step,
    # which is why eta2 = 0 must never take that route.
    process = GaussianInterpolant(VELinear())
    torch.manual_seed(0)
    x_t = torch.randn(8, 3)
    t = torch.full((8,), 1e-8)
    output = torch.randn(8, 3)

    velocity = VelocityParametrization().to_velocity(process.schedule, output, x_t, t)
    x0_hat = X0Parametrization().to_x0(process.schedule, output, x_t, t)
    score = VelocityParametrization().to_score(process.schedule, output, x_t, t)

    assert velocity.abs().max().item() < 10.0
    assert x0_hat.abs().max().item() < 10.0
    assert score.abs().max().item() > 1e6


def test_ve_score_target_spans_orders_of_magnitude():
    # Why VE + ScoreParametrization wants weight=b^2: the -x1/b target
    # grows like 1/b, so an unweighted L2 is dominated by the low-noise end
    # and the model never learns the rest. Documented on VE.
    torch.manual_seed(0)
    process = GaussianInterpolant(VE(2e-4, 1.0))
    x1 = torch.randn(4096)

    score_param = ScoreParametrization()
    lo = score_param.target(process.schedule, None, x1, torch.zeros(4096)).abs().mean()
    hi = score_param.target(process.schedule, None, x1, torch.ones(4096)).abs().mean()
    assert lo / hi > 1000

    # b^2 weighting flattens it: w * (s - (-x1/b))^2 == (b s + x1)^2,
    # i.e. exactly eps-matching, whose target is x1 at every noise level.
    eps_param = EpsParametrization()
    for t_val in [0.0, 0.5, 1.0]:
        t = torch.full((4096,), t_val)
        weight = process.schedule.b(t) ** 2
        score_residual = (
            weight * (score_param.target(process.schedule, None, x1, t)) ** 2
        )
        eps_residual = eps_param.target(process.schedule, None, x1, t) ** 2
        assert torch.allclose(score_residual, eps_residual, rtol=1e-4)
