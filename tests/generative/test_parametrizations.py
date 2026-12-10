import pytest
import torch

from schnetpack import properties
from schnetpack.generative import (
    VE,
    VP,
    BatchOTCoupling,
    CategoricalNoising,
    Coupling,
    EpsParametrization,
    FlowMatching,
    GaussianInterpolant,
    GaussianPrior,
    HarmonicPrior,
    IdentityCoupling,
    Interpolant,
    MaskNoising,
    OTCoupling,
    Parametrization,
    PCVarianceCoupling,
    PeriodicGaussianInterpolant,
    PeriodicInterpolant,
    PermutationCoupling,
    PseudoForceParametrization,
    ScoreParametrization,
    SNRWeight,
    Variable,
    VELinear,
    VelocityParametrization,
    VPCosine,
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


@pytest.fixture(params=[VP, VE, VELinear], ids=lambda c: c.__name__)
def process_cls(request):
    return request.param


@pytest.fixture
def process(process_cls):
    schedule = VE(2e-4, 1.0) if process_cls is VE else process_cls()
    return GaussianInterpolant(schedule)


def endpoints(process, n=64):
    """A data/noise pair placed at an interior time, in float64."""
    torch.manual_seed(0)
    x0 = torch.randn(n, 3, dtype=torch.float64)
    x1 = torch.randn(n, 3, dtype=torch.float64)
    lo, hi = process.schedule.t_min, process.schedule.t_max
    t = torch.linspace(
        lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), n, dtype=torch.float64
    )
    return x0, x1, t


# --- priors and couplings: who declares what ------------------------------ #


def test_priors_declare_their_endpoint_law():
    # The prior owns "what x1 is": whether it is isotropic Gaussian, and its
    # scale. This is what gates the score/noise targets.
    assert GaussianPrior().gaussian
    assert GaussianPrior(std=50.0).std == pytest.approx(50.0)


def test_gaussian_prior_draws_at_the_declared_scale():
    torch.manual_seed(0)
    x1 = GaussianPrior(std=50.0)({properties.R: torch.randn(4096, 3)})[properties.R]
    assert x1.shape == (4096, 3)
    assert x1.std().item() == pytest.approx(50.0, rel=0.05)


def test_couplings_declare_marginal_and_conditional_facts_separately():
    # Two declarations, two facts. Re-ordering leaves x1's *marginal*
    # untouched (gates the derived sampling prior); only a pairing that never
    # looks at the values leaves the *conditional* p(x1|x0) untouched (gates
    # the Gaussian kernel). The assignment couplings preserve the first and
    # break the second.
    assert IdentityCoupling.preserves_marginal
    assert PermutationCoupling.preserves_marginal
    assert OTCoupling.preserves_marginal
    assert BatchOTCoupling.preserves_marginal
    assert not PCVarianceCoupling.preserves_marginal

    assert IdentityCoupling.independent_pairs
    assert not PermutationCoupling.independent_pairs
    assert not OTCoupling.independent_pairs
    assert not BatchOTCoupling.independent_pairs
    assert not PCVarianceCoupling.independent_pairs


def test_identity_coupling_leaves_endpoints_untouched():
    x0 = torch.randn(8, 3)
    x1 = torch.randn(8, 3)
    out0, out1 = IdentityCoupling().pair(x0, x1)
    assert torch.equal(out0, x0)
    assert torch.equal(out1, x1)


def test_permutation_coupling_is_a_pure_reordering():
    # It must return exactly the same multiset of endpoints, only reassigned.
    torch.manual_seed(0)
    x0 = torch.randn(16, 3)
    x1 = torch.randn(16, 3)
    _, paired = PermutationCoupling().pair(x0, x1)
    # every row of the output is a row of the input
    assert paired.shape == x1.shape
    sorted_in = x1[x1[:, 0].argsort()]
    sorted_out = paired[paired[:, 0].argsort()]
    assert torch.allclose(sorted_in, sorted_out)


def test_permutation_coupling_stays_inside_its_groups():
    # Atoms may only trade endpoints with atoms of the same element in the same
    # molecule: two molecules of C2H2, laid out as one collated batch.
    torch.manual_seed(0)
    idx_m = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    Z = torch.tensor([6, 6, 1, 1, 6, 6, 1, 1])
    groups = torch.stack([idx_m, Z], dim=-1)
    x0 = torch.randn(8, 3)
    x1 = torch.randn(8, 3)

    _, paired = PermutationCoupling().pair(x0, x1, groups)

    # every endpoint landed on a row it was interchangeable with
    src = torch.tensor([int((x1 == row).all(-1).nonzero()[0]) for row in paired])
    assert torch.equal(idx_m[src], idx_m), "endpoint crossed a molecule boundary"
    assert torch.equal(Z[src], Z), "endpoint crossed an element boundary"
    assert sorted(src.tolist()) == list(range(8)), "not a permutation"


def test_permutation_groups_can_only_lengthen_transport():
    # Restricting the assignment cannot beat the unrestricted optimum.
    torch.manual_seed(1)
    x0, x1 = torch.randn(12, 3), torch.randn(12, 3)
    groups = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    _, free = PermutationCoupling().pair(x0, x1)
    _, blocked = PermutationCoupling().pair(x0, x1, groups)
    assert (x0 - blocked).norm(dim=-1).sum() >= (x0 - free).norm(dim=-1).sum() - 1e-6


def test_single_row_groups_are_the_identity():
    # A block of one has nothing to trade with.
    x0, x1 = torch.randn(5, 3), torch.randn(5, 3)
    _, paired = PermutationCoupling().pair(x0, x1, torch.arange(5))
    assert torch.equal(paired, x1)


def test_groups_must_cover_every_row():
    with pytest.raises(ValueError, match="covers 3 rows but the batch has 5"):
        PermutationCoupling().pair(torch.randn(5, 3), torch.randn(5, 3), torch.zeros(3))


def test_identity_coupling_accepts_groups():
    x0, x1 = torch.randn(4, 3), torch.randn(4, 3)
    out0, out1 = IdentityCoupling().pair(x0, x1, torch.tensor([0, 0, 1, 1]))
    assert torch.equal(out0, x0) and torch.equal(out1, x1)


def test_pc_variance_coupling_refuses_groups():
    # It rescales one cloud's ellipsoid; per-element blocks are the wrong unit.
    with pytest.raises(NotImplementedError, match="no grouped form"):
        PCVarianceCoupling().pair(
            torch.randn(4, 3), torch.randn(4, 3), torch.tensor([0, 0, 1, 1])
        )


def test_couplings_never_draw():
    # A custom coupling must opt in to preserving the marginal explicitly.
    class Undeclared(Coupling):
        def pair(self, x0, x1):
            return x0, x1

    assert not Undeclared.preserves_marginal
    assert not Undeclared.independent_pairs


def test_coupling_is_abstract():
    with pytest.raises(TypeError):
        Coupling()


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
        Interpolant(VP(), prior=HarmonicPrior()),
        Interpolant(VP(), prior=GaussianPrior(std=2.0)),
        Interpolant(VE(0.01, 3.0), prior=GaussianPrior(std=1.0)),
        PeriodicInterpolant(FlowMatching()),
        MaskNoising(VPCosine()),
        CategoricalNoising(VPCosine()),
    ],
    ids=[
        "repaired",
        "harmonic-prior",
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


def test_target_round_trips_to_the_score(process, parametrization):
    # Regressing a parametrization's target and converting back must land on
    # the same score, whatever the head predicts.
    x0, x1, t = endpoints(process)
    x_t = process.interpolate(x0, x1, t)

    target = parametrization.target(process.schedule, x0, x1, t)
    score = parametrization.to_score(process.schedule, target, x_t, t)

    expected = -x1 / expand_t(process.schedule.b(t), x1)
    assert torch.allclose(score, expected, rtol=1e-6, atol=1e-8)


def test_target_round_trips_to_the_velocity(process, parametrization):
    x0, x1, t = endpoints(process)
    x_t = process.interpolate(x0, x1, t)

    target = parametrization.target(process.schedule, x0, x1, t)
    velocity = parametrization.to_velocity(process.schedule, target, x_t, t)

    expected = VelocityParametrization().target(process.schedule, x0, x1, t)
    assert torch.allclose(velocity, expected, rtol=1e-6, atol=1e-8)


def test_target_round_trips_to_x0(process, parametrization):
    x0, x1, t = endpoints(process)
    x_t = process.interpolate(x0, x1, t)

    target = parametrization.target(process.schedule, x0, x1, t)
    x0_hat = parametrization.to_x0(process.schedule, target, x_t, t)

    assert torch.allclose(x0_hat, x0, rtol=1e-5, atol=1e-7)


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


def test_parametrizations_agree_on_every_field(process):
    # All five heads, each fed its own target, must describe one and the same
    # process.
    x0, x1, t = endpoints(process)
    x_t = process.interpolate(x0, x1, t)

    fields = {}
    for cls in PARAM_CLASSES:
        p = cls()
        target = p.target(process.schedule, x0, x1, t)
        fields[cls.__name__] = (
            p.to_score(process.schedule, target, x_t, t),
            p.to_velocity(process.schedule, target, x_t, t),
            p.to_x0(process.schedule, target, x_t, t),
        )

    ref_score, ref_velocity, ref_x0 = fields["ScoreParametrization"]
    for name, (score, velocity, x0_hat) in fields.items():
        assert torch.allclose(score, ref_score, rtol=1e-5, atol=1e-7), name
        assert torch.allclose(velocity, ref_velocity, rtol=1e-5, atol=1e-7), name
        assert torch.allclose(x0_hat, ref_x0, rtol=1e-5, atol=1e-7), name


def test_scaled_endpoint_keeps_all_fields_consistent(process_cls):
    # The prior owns the endpoint scale: with x1 = s * eps and the process
    # declaring std = s, all parametrizations must still describe one and the
    # same process, and its score must be the true conditional score
    # -(x_t - a x0) / sigma^2 with sigma = b * s.
    s = 7.5
    if process_cls is VP:
        pytest.skip("VP's endpoint is a fixed unit Gaussian")
    if process_cls is VE:
        process = GaussianInterpolant(VE(2e-4 * s, s))
    else:
        process = GaussianInterpolant(process_cls(sigma_max=s), prior=GaussianPrior(s))
    torch.manual_seed(0)
    x0 = torch.randn(64, 3, dtype=torch.float64)
    x1 = s * torch.randn(64, 3, dtype=torch.float64)
    lo, hi = process.schedule.t_min, process.schedule.t_max
    t = torch.linspace(
        lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), 64, dtype=torch.float64
    )
    x_t = process.interpolate(x0, x1, t)

    fields = {}
    for cls in PARAM_CLASSES:
        p = cls()
        target = p.target(process.schedule, x0, x1, t)
        fields[cls.__name__] = (
            p.to_score(process.schedule, target, x_t, t),
            p.to_velocity(process.schedule, target, x_t, t),
            p.to_x0(process.schedule, target, x_t, t),
        )

    ref_score, ref_velocity, ref_x0 = fields["ScoreParametrization"]
    for name, (score, velocity, x0_hat) in fields.items():
        assert torch.allclose(score, ref_score, rtol=1e-5, atol=1e-7), name
        assert torch.allclose(velocity, ref_velocity, rtol=1e-5, atol=1e-7), name
        assert torch.allclose(x0_hat, ref_x0, rtol=1e-5, atol=1e-7), name

    a = expand_t(process.schedule.a(t), x0)
    sigma = expand_t(process.schedule.b(t) * s, x0)
    assert torch.allclose(ref_score, -(x_t - a * x0) / sigma**2, rtol=1e-6)
    assert torch.allclose(ref_x0, x0, rtol=1e-5, atol=1e-6)

    # the eps head regresses unit noise at any endpoint scale
    eps_target = EpsParametrization().target(process.schedule, x0, x1, t)
    assert torch.allclose(eps_target, x1 / s)


# --- direct routes -------------------------------------------------------- #


def test_velocity_parametrization_returns_its_output_untouched():
    # The whole point: no conversion, hence nothing to go singular.
    process = Interpolant(FlowMatching())
    p = VelocityParametrization()
    output = torch.randn(8, 3)
    x_t = torch.randn(8, 3)
    t = torch.full((8,), 0.5)
    assert torch.equal(p.to_velocity(process.schedule, output, x_t, t), output)


def test_x0_parametrization_returns_its_output_untouched():
    process = GaussianInterpolant(VP())
    p = X0Parametrization()
    output = torch.randn(8, 3)
    x_t = torch.randn(8, 3)
    t = torch.full((8,), 0.5)
    assert torch.equal(p.to_x0(process.schedule, output, x_t, t), output)


def test_eps_parametrization_returns_its_noise_untouched():
    p = EpsParametrization()
    output = torch.randn(8, 3)
    x_t = torch.randn(8, 3)
    t = torch.full((8,), 0.5)
    assert torch.equal(p.to_noise(VP(), output, x_t, t), output)


def test_clamped_snr_weight_on_ve_is_min_of_one_and_inverse_variance():
    # on VE, SNR = 1 / sigma^2; max_weight=1 clamps it to min(1, 1 / sigma^2)
    schedule = VELinear(sigma_max=30.0, t_min=0.0)
    t = torch.tensor([0.001, 0.01, 1.0 / 30.0, 0.1, 1.0], dtype=torch.float64)
    sigma = 30.0 * t
    weight = SNRWeight(max_weight=1.0)(schedule, t, None)
    torch.testing.assert_close(weight, (1.0 / sigma**2).clamp(max=1.0))
    torch.testing.assert_close(SNRWeight()(schedule, t, None), 1.0 / sigma**2)


def test_pseudo_force_parametrization_returns_its_output_untouched():
    p = PseudoForceParametrization()
    output = torch.randn(8, 3)
    x_t = torch.randn(8, 3)
    t = torch.full((8,), 0.5)
    assert torch.equal(p.to_pseudo_force(VP(), output, x_t, t), output)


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


# --- shapes --------------------------------------------------------------- #


def test_fields_broadcast_over_per_sample_times(process, parametrization):
    x0 = torch.randn(8, 5, 3)
    x1 = torch.randn(8, 5, 3)
    lo, hi = process.schedule.t_min, process.schedule.t_max
    t = torch.linspace(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), 8)
    x_t = process.interpolate(x0, x1, t)

    target = parametrization.target(process.schedule, x0, x1, t)
    assert target.shape == x0.shape
    assert parametrization.to_score(process.schedule, target, x_t, t).shape == x0.shape
    assert (
        parametrization.to_velocity(process.schedule, target, x_t, t).shape == x0.shape
    )
    assert parametrization.to_x0(process.schedule, target, x_t, t).shape == x0.shape


def test_ve_score_target_spans_orders_of_magnitude():
    # Why VE + ScoreParametrization wants weight=b^2: the -x1/b target
    # grows like 1/b, so an unweighted L2 is dominated by the low-noise end
    # and the model never learns the rest. Documented on VE.
    torch.manual_seed(0)
    process = GaussianInterpolant(VE(2e-4, 1.0))
    x1 = torch.randn(4096, 1)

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
