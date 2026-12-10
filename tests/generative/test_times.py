import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from schnetpack import properties
from schnetpack.generative import (
    VE,
    AdaptiveTimes,
    Diffuse,
    FlowMatching,
    GaussianInterpolant,
    IndependentTimes,
    Interpolant,
    InverseSigmoidSNR,
    LogNormalTimes,
    NormalTimes,
    PseudoForceParametrization,
    UniformTimes,
    Variable,
    VELinear,
    VPCosine,
)


@pytest.fixture
def ve():
    return GaussianInterpolant(VE(sigma_min=0.05, sigma_max=30.0))


@pytest.mark.parametrize(
    "sampler, args",
    [
        (UniformTimes, {}),
        (NormalTimes, {"mean": 0.5, "std": 0.2}),
        (LogNormalTimes, {"mean": -1.0, "std": 1.0}),
        (AdaptiveTimes, {}),
    ],
)
def test_time_samplers_take_the_noising_by_keyword(sampler, args):
    noising = GaussianInterpolant(VELinear(sigma_max=30.0))
    times = sampler(noising=noising, **args)

    assert (times.t_min, times.t_max) == (
        noising.schedule.t_min,
        noising.schedule.t_max,
    )


# --- UniformTimes -------------------------------------------------------- #


def test_uniform_times_can_widen_the_range(ve):
    t = UniformTimes(ve, t_min=0.0, t_max=0.5)(5000)
    assert t.min() >= 0.0 and t.max() <= 0.5
    assert t.mean() == pytest.approx(0.25, abs=0.02)


# --- NormalTimes and LogNormalTimes ------------------------------------ #


def truncated_moments(mean, std, lo, hi):
    """Mean and standard deviation of N(mean, std^2) truncated to [lo, hi]."""
    a, b = (lo - mean) / std, (hi - mean) / std

    def pdf(z):
        return 0.0 if math.isinf(z) else math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    def zpdf(z):
        return 0.0 if math.isinf(z) else z * pdf(z)

    mass = 0.5 * math.erfc(-b / math.sqrt(2)) - 0.5 * math.erfc(-a / math.sqrt(2))
    shift = (pdf(a) - pdf(b)) / mass
    var = std**2 * (1 + (zpdf(a) - zpdf(b)) / mass - shift**2)
    return mean + std * shift, math.sqrt(var)


def test_normal_times_is_the_truncated_normal(ve):
    """Both ends of the time range cut into this law; the draws follow it."""
    torch.manual_seed(0)
    t = NormalTimes(ve, mean=0.3, std=0.25)(400_000).double()
    mean, std = truncated_moments(0.3, 0.25, 0.0, 1.0)
    assert t.min() >= 0.0 and t.max() <= 1.0
    assert float(t.mean()) == pytest.approx(mean, abs=0.003)
    assert float(t.std()) == pytest.approx(std, abs=0.003)


def test_lognormal_times_is_the_truncated_log_normal():
    process = GaussianInterpolant(VELinear(sigma_max=30.0, t_min=1e-3))
    torch.manual_seed(0)
    log_t = LogNormalTimes(process, mean=-3.0, std=1.2)(400_000).double().log()
    mean, std = truncated_moments(-3.0, 1.2, math.log(1e-3), 0.0)
    assert float(log_t.mean()) == pytest.approx(mean, abs=0.005)
    assert float(log_t.std()) == pytest.approx(std, abs=0.005)


def test_lognormal_times_on_velinear_is_the_edm_sigma_density():
    """sigma proportional to t: log sigma ~ N(-0.7, 1.2^2) up to sigma_max, GPFF's
    training law, from mean = -0.7 - log(sigma_max / t_max)."""
    process = GaussianInterpolant(VELinear(sigma_max=30.0, t_min=0.0))
    torch.manual_seed(0)
    t = LogNormalTimes(process, mean=-0.7 - math.log(30.0), std=1.2)(400_000)
    log_sigma = process.schedule.sigma(t.double()).log()
    mean, std = truncated_moments(-0.7, 1.2, -math.inf, math.log(30.0))
    assert float(log_sigma.max()) <= math.log(30.0) + 1e-6
    assert float(log_sigma.mean()) == pytest.approx(mean, abs=0.005)
    assert float(log_sigma.std()) == pytest.approx(std, abs=0.005)


def test_lognormal_times_concentrate_where_uniform_does_not():
    """The reason to use them: most draws in the band that decides geometry."""
    process = GaussianInterpolant(VELinear(sigma_max=30.0, t_min=0.0))
    torch.manual_seed(0)
    sigma = process.schedule.sigma
    gpff = sigma(LogNormalTimes(process, -0.7 - math.log(30.0), 1.2)(50_000))
    uniform = sigma(UniformTimes(process)(50_000))
    assert (gpff < 1.0).float().mean() > 0.7
    assert (uniform < 1.0).float().mean() < 0.05


def test_truncation_does_not_pile_mass_on_the_bounds(ve):
    """Draws past a bound are redrawn inside, not clamped onto it."""
    torch.manual_seed(0)
    t = NormalTimes(ve, mean=0.9, std=0.3, t_max=0.95)(20_000)
    assert t.max() <= 0.95
    assert ((t - 0.95).abs() < 1e-6).float().mean() == 0.0


class _CountOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("cls", [NormalTimes, LogNormalTimes])
def test_a_draw_is_a_few_operations_whatever_its_size(ve, cls):
    """One draw, not a search: on the GPU each operation is a kernel launch."""
    sampler = cls(ve, mean=-1.0 if cls is LogNormalTimes else 0.4, std=0.5)
    counts = []
    for n in (10, 10_000):
        with _CountOps() as ops:
            sampler(n)
        counts.append(ops.n)
    assert counts[0] == counts[1] <= 12


def test_an_impossible_range_raises(ve):
    with pytest.raises(RuntimeError, match="almost never lands"):
        NormalTimes(ve, mean=5.0, std=0.1)(64)


@pytest.mark.parametrize("cls", [NormalTimes, LogNormalTimes])
def test_bad_arguments_are_rejected(ve, cls):
    with pytest.raises(ValueError, match="std must be positive"):
        cls(ve, mean=0.0, std=0.0)
    with pytest.raises(ValueError, match="empty time range"):
        cls(ve, mean=0.0, std=1.0, t_min=0.6, t_max=0.4)


def test_lognormal_times_need_a_positive_t_max(ve):
    with pytest.raises(ValueError, match="t_max > 0"):
        LogNormalTimes(ve, mean=0.0, std=1.0, t_min=-1.0, t_max=0.0)


# --- AdaptiveTimes -------------------------------------------------------- #

AXES = [
    (GaussianInterpolant(VELinear(sigma_max=30.0, t_min=0.0)), dict(t_min=1e-3)),
    (GaussianInterpolant(VPCosine()), dict(t_max=0.999)),
    (Interpolant(FlowMatching()), {}),
]


@pytest.mark.parametrize("process, ends", AXES)
def test_adaptive_times_start_uniform_on_the_noise_axis(process, ends):
    sampler = AdaptiveTimes(process, n_bins=8, **ends)
    torch.manual_seed(0)
    t = sampler(200_000)
    # float32 times: the ends up to rounding
    assert sampler.t_min - 1e-6 <= float(t.min())
    assert float(t.max()) <= sampler.t_max + 1e-6
    # u = ln(b / a) is uniform between its ends
    u = sampler.u(t)
    width = sampler.u_max - sampler.u_min
    assert float(u.mean()) == pytest.approx(sampler.u_min + width / 2, abs=0.01 * width)
    assert float(u.std()) == pytest.approx(width / math.sqrt(12), rel=0.01)
    assert sampler.cell_index(sampler.centres()).tolist() == list(range(8))


def test_adaptive_times_on_velinear_are_uniform_in_log_sigma():
    process = GaussianInterpolant(VELinear(sigma_max=30.0, t_min=0.0))
    sampler = AdaptiveTimes(process, n_bins=4, t_min=1e-4)
    assert sampler.u_min == pytest.approx(math.log(1e-4))
    assert sampler.u_max == pytest.approx(0.0)
    # the bins are equal steps of ln t: 1e-4 ... 1e-3 ... 1e-2 ... 1e-1 ... 1
    t = torch.tensor([0.0, 5e-5, 5e-4, 5e-3, 5e-2, 0.5, 2.0])
    assert sampler.cell_index(t).tolist() == [-1, -1, 0, 1, 2, 3, -1]


def test_adaptive_times_draw_the_set_density(ve):
    sampler = AdaptiveTimes(ve, n_bins=8)
    probs = torch.tensor([0.0, 1.0, 2.0, 0.0, 4.0, 0.0, 0.0, 1.0])
    sampler.set_probs(probs)
    assert torch.allclose(sampler.probs, probs.double() / 8.0)
    torch.manual_seed(0)
    counts = torch.bincount(sampler.cell_index(sampler(400_000)), minlength=8)
    assert torch.allclose(counts.double() / 400_000, sampler.probs, atol=3e-3)
    for bad in (
        torch.ones(4),
        -torch.ones(8),
        torch.zeros(8),
        torch.ones(8) * math.nan,
    ):
        with pytest.raises(ValueError, match="8 probabilities"):
            sampler.set_probs(bad)


def test_adaptive_times_can_start_normal_on_the_axis():
    """On VELinear the axis is ln t: the log-normal of LogNormalTimes."""
    process = GaussianInterpolant(VELinear(sigma_max=30.0, t_min=0.0))
    mean, std = -0.7 - math.log(30.0), 1.2
    sampler = AdaptiveTimes(process, n_bins=64, t_min=1e-4, mean=mean, std=std)
    torch.manual_seed(0)
    log_t = sampler(400_000).double().log()
    reference = LogNormalTimes(process, mean=mean, std=std, t_min=1e-4)(400_000)
    reference = reference.double().log()
    assert float(log_t.mean()) == pytest.approx(float(reference.mean()), abs=0.01)
    assert float(log_t.std()) == pytest.approx(float(reference.std()), abs=0.01)


def test_the_float32_ends_of_the_axis_are_inside():
    sampler = AdaptiveTimes(GaussianInterpolant(VPCosine()), n_bins=8, t_max=0.999)
    ends = torch.tensor([sampler.t_min, sampler.t_max], dtype=torch.float32)
    assert sampler.cell_index(ends).tolist() == [0, 7]
    assert sampler.position(torch.tensor([0.5])).item() == pytest.approx(
        float(
            (sampler.u(torch.tensor([0.5])) - sampler.u_min)
            / (sampler.u_max - sampler.u_min)
            * 8
        )
    )
    assert sampler.position(torch.tensor([0.9995, 1e-4])).isnan().all()


def test_even_times_fill_every_bin_alike_whatever_the_density(ve):
    sampler = AdaptiveTimes(ve, n_bins=8)
    sampler.set_probs(torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0]))
    torch.manual_seed(0)
    t = sampler.even_times(40)
    assert torch.bincount(sampler.cell_index(t), minlength=8).tolist() == [5] * 8
    assert not torch.equal(t, t.sort().values)  # in random order


def test_adaptive_times_need_a_finite_axis():
    with pytest.raises(ValueError, match="give t_min and t_max"):
        AdaptiveTimes(GaussianInterpolant(VELinear(sigma_max=30.0, t_min=0.0)))
    with pytest.raises(ValueError, match="give t_min and t_max"):
        AdaptiveTimes(GaussianInterpolant(VPCosine()))
    exploding = GaussianInterpolant(InverseSigmoidSNR(variance="exploding"))
    with pytest.raises(ValueError, match="give t_min and t_max"):
        AdaptiveTimes(exploding, t_max=1.0)  # b(1) = inf


def test_adaptive_times_take_a_schedule_of_many_decades():
    # b(t_min) = 2.5e-10: small, but neither 0 nor infinite
    schedule = InverseSigmoidSNR(eta=1.6, variance="exploding")
    sampler = AdaptiveTimes(GaussianInterpolant(schedule))
    assert sampler.u_min == pytest.approx(-22.1, abs=0.05)
    assert sampler.u_max == pytest.approx(0.0, abs=0.05)


def test_an_adaptive_draw_is_a_few_operations_whatever_its_size(ve):
    sampler = AdaptiveTimes(ve)
    counts = []
    for n in (8, 4096):
        with _CountOps() as ops:
            sampler(n)
        counts.append(ops.n)
    assert counts[0] == counts[1] <= 24


# --- integration with the consumers -------------------------------------- #


def test_diffuse_accepts_a_time_sampler(ve):
    """The transform route: one time per structure, drawn from our density."""
    sampler = NormalTimes(ve, mean=0.4, std=0.1)
    v = Variable(
        "positions", properties.R, "atom", ve, PseudoForceParametrization(), "y"
    )
    diffuse = Diffuse([v], t_sampler=sampler)

    torch.manual_seed(0)
    times = []
    for _ in range(400):
        out = diffuse({properties.R: torch.randn(7, 3)})
        assert out["t"].shape == (7,)
        assert torch.allclose(out["t"], out["t"][0])  # one time per structure
        times.append(out["t"][0])

    assert float(torch.stack(times).mean()) == pytest.approx(0.4, abs=0.02)


# --- one time per variable ----------------------------------------------- #


def test_independent_times_draw_one_column_per_sampler(ve):
    sampler = IndependentTimes([UniformTimes(ve, t_max=0.1), UniformTimes(ve)])
    torch.manual_seed(0)
    t = sampler(10_000)
    assert t.shape == (10_000, 2)
    assert float(t[:, 0].max()) <= 0.1 < float(t[:, 1].max())
    # independent draws: no correlation between the columns
    assert abs(float(torch.corrcoef(t.T)[0, 1])) < 0.05
