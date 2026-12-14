"""
Schedules: how fast a structure moves from the data at t = 0 to the prior.

A :class:`Schedule` defines a(t) and b(t) directly and works with any prior
(flow matching). A :class:`GaussianSchedule` defines a(t) and the noise level
sigma(t) for a Gaussian prior N(0, sigma_max^2 I) (diffusion); its b is the
normalized noise level sigma / sigma_max, so it is also a plain
:class:`Schedule`. Time derivatives default to autograd and may be overridden
analytically. Theory and the catalog: :doc:`/generative/theory/schedules`.
"""

import abc
import math
from collections.abc import Callable

import torch

__all__ = [
    "Schedule",
    "GaussianSchedule",
    "FlowMatching",
    "VP",
    "VE",
    "VELinear",
    "VPCosine",
    "VPFlowMatching",
    "SNRSchedule",
    "GeometricSNR",
    "InverseSigmoidSNR",
    "LinearNoiseSNR",
]


def _time_derivative(
    fn: Callable[[torch.Tensor], torch.Tensor], t: torch.Tensor
) -> torch.Tensor:
    """
    d fn / dt by autograd, returned as a plain tensor without a graph.

    Assumes ``fn`` is elementwise in t (the gradient of ``fn(t).sum()`` is
    then the per-sample derivative). Works under ``torch.no_grad()``. A
    schedule with learnable parameters gets no gradient through this and
    should override the derivative analytically.
    """
    with torch.enable_grad():
        t_ = t.detach().clone().requires_grad_(True)
        y = fn(t_)
        if not y.requires_grad:
            # constant schedule: no graph at all
            return torch.zeros_like(t)
        (grad,) = torch.autograd.grad(y.sum(), t_, allow_unused=True)
    return torch.zeros_like(t) if grad is None else grad


class Schedule(abc.ABC):
    """
    Schedule x_t = a(t) x0 + b(t) x1 on [t_min, t_max], for any prior.

    Design: :ref:`design-schedule`.

    a(0) = 1, b(0) = 0, b(1) = 1, and a b' - a' b > 0 so the structure gets
    noisier with t.
    """

    def __init__(self, t_min: float, t_max: float):
        """
        Args:
            t_min: smallest usable path time
            t_max: largest usable path time, where the prior is drawn
        """
        self.t_min = t_min
        self.t_max = t_max

    @abc.abstractmethod
    def a(self, t: torch.Tensor) -> torch.Tensor:
        """Data coefficient a(t), shaped like t."""
        raise NotImplementedError

    @abc.abstractmethod
    def b(self, t: torch.Tensor) -> torch.Tensor:
        """Prior coefficient b(t), shaped like t."""
        raise NotImplementedError

    def a_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Time derivative of :meth:`a` (autograd unless overridden)."""
        return _time_derivative(self.a, t)

    def b_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Time derivative of :meth:`b` (autograd unless overridden)."""
        return _time_derivative(self.b, t)

    def log_a_dot(self, t: torch.Tensor) -> torch.Tensor:
        """
        d/dt log a(t) = a_dot / a, the drift f of the SDE chart.

        Override with the closed form where one exists: it is usually
        division-free and stays finite where a underflows to zero.
        """
        return _time_derivative(lambda s: torch.log(self.a(s)), t)


class GaussianSchedule(Schedule):
    """
    Schedule x_t = a(t) x0 + sigma(t) eps for a Gaussian prior N(0, sigma_max^2 I).

    A subclass defines (:meth:`a`, :meth:`sigma`); b = sigma / sigma_max is
    derived.
    """

    def __init__(self, sigma_max: float, t_min: float, t_max: float):
        """
        Args:
            sigma_max: noise level at t = 1, the std of the prior
            t_min: smallest usable path time
            t_max: largest usable path time, where the prior is drawn
        """
        super().__init__(t_min=t_min, t_max=t_max)
        self.sigma_max = sigma_max

    @abc.abstractmethod
    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        """Noise level sigma(t), shaped like t."""
        raise NotImplementedError

    def sigma_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Time derivative of :meth:`sigma` (autograd unless overridden)."""
        return _time_derivative(self.sigma, t)

    def b(self, t: torch.Tensor) -> torch.Tensor:
        """Normalized noise level sigma(t) / sigma_max."""
        return self.sigma(t) / self.sigma_max

    def b_dot(self, t: torch.Tensor) -> torch.Tensor:
        return self.sigma_dot(t) / self.sigma_max


class FlowMatching(Schedule):
    """
    Linear schedule of flow matching / rectified flow: a = 1 - t, b = t.

    With a Gaussian prior, g^2 = 2t / (1 - t) diverges at t = 1, so ``t_max``
    defaults just below 1; pure-ODE sampling (eta2 = 0) may use
    ``t_max=1.0``.
    """

    def __init__(self, t_min: float = 1e-3, t_max: float = 1.0 - 1e-3):
        """
        Args:
            t_min: smallest usable time; b -> 0 as t -> 0
            t_max: largest usable time; keep < 1 for stochastic sampling
        """
        super().__init__(t_min=t_min, t_max=t_max)

    def a(self, t):
        return 1.0 - t

    def b(self, t):
        return t

    def a_dot(self, t):
        return -torch.ones_like(t)

    def b_dot(self, t):
        return torch.ones_like(t)

    def log_a_dot(self, t):
        return -1.0 / (1.0 - t)


class VP(GaussianSchedule):
    """
    Variance-preserving schedule (continuous-time DDPM) with linear beta.

    a = exp(-1/2 int_0^t beta), sigma = sqrt(1 - a^2), sigma_max = 1;
    f = -beta/2, g^2 = beta. Suits unit-variance data.
    """

    def __init__(
        self,
        beta_min: float = 0.1,
        beta_max: float = 20.0,
        t_min: float = 1e-3,
        t_max: float = 1.0,
    ):
        """
        Args:
            beta_min: beta(0)
            beta_max: beta(t_max)
            t_min: smallest usable time; the score diverges as t -> 0
            t_max: largest usable time
        """
        super().__init__(sigma_max=1.0, t_min=t_min, t_max=t_max)
        self.beta_min = beta_min
        self.beta_max = beta_max

    def beta(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta_min + (t / self.t_max) * (self.beta_max - self.beta_min)

    def _log_a(self, t: torch.Tensor) -> torch.Tensor:
        int_beta = (
            self.beta_min * t
            + 0.5 * (self.beta_max - self.beta_min) * t**2 / self.t_max
        )
        return -0.5 * int_beta

    def a(self, t):
        return torch.exp(self._log_a(t))

    def a_dot(self, t):
        return -0.5 * self.beta(t) * self.a(t)

    def log_a_dot(self, t):
        # d/dt (-1/2 int beta) -- the textbook f, exact and division-free
        return -0.5 * self.beta(t)

    def sigma(self, t):
        # sqrt(-expm1(2 log a)) rather than sqrt(1 - a^2): at small t
        # a^2 is within an ulp of 1 and the naive form loses every digit.
        return torch.sqrt(-torch.expm1(2.0 * self._log_a(t)))

    def sigma_dot(self, t):
        # d/dt sqrt(1 - a^2) = -a a' / sigma
        a = self.a(t)
        return -a * self.a_dot(t) / torch.clamp(self.sigma(t), min=1e-12)


class VE(GaussianSchedule):
    """
    Variance-exploding schedule with geometric noise (score matching / SMLD).

    a = 1, sigma(t) = sigma_min^(1 - t/t_max) sigma_max^(t/t_max), so
    b(t) = (sigma_min / sigma_max)^(1 - t/t_max).

    sigma_max must match the data scale (rule of thumb: the largest pairwise
    distance in the dataset); a mismatch degrades samples without raising.
    A score head on this schedule wants
    ``weight=lambda schedule, t, x_t: schedule.sigma(t)**2`` on its
    :class:`~schnetpack.generative.variables.Variable`.
    """

    def __init__(
        self,
        sigma_min: float,
        sigma_max: float,
        t_min: float = 0.0,
        t_max: float = 1.0,
    ):
        """
        Args:
            sigma_min: noise level at t = 0
            sigma_max: noise level at t_max, and the prior's std
            t_min: smallest usable time (sigma(0) > 0, so 0 is fine)
            t_max: largest usable time
        """
        super().__init__(sigma_max=sigma_max, t_min=t_min, t_max=t_max)
        self.sigma_min = sigma_min

    def a(self, t):
        return torch.ones_like(t)

    def a_dot(self, t):
        return torch.zeros_like(t)

    def log_a_dot(self, t):
        return torch.zeros_like(t)  # a == 1

    def sigma(self, t):
        return self.sigma_max * (self.sigma_min / self.sigma_max) ** (
            1.0 - t / self.t_max
        )

    def sigma_dot(self, t):
        return self.sigma(t) * math.log(self.sigma_max / self.sigma_min) / self.t_max


class VELinear(GaussianSchedule):
    """
    Variance-exploding schedule with linear noise: a = 1,
    sigma(t) = sigma_max t / t_max (the EDM geometry of Karras et al. 2022).
    See :class:`VE` for the geometric ramp.
    """

    def __init__(
        self,
        sigma_max: float = 1.0,
        t_min: float = 1e-3,
        t_max: float = 1.0,
    ):
        """
        Args:
            sigma_max: noise level at t_max, and the prior's std
            t_min: smallest usable time; sigma -> 0 as t -> 0
            t_max: largest usable time, where sigma reaches sigma_max
        """
        super().__init__(sigma_max=sigma_max, t_min=t_min, t_max=t_max)

    def a(self, t):
        return torch.ones_like(t)

    def a_dot(self, t):
        return torch.zeros_like(t)

    def log_a_dot(self, t):
        return torch.zeros_like(t)  # a == 1

    def sigma(self, t):
        return self.sigma_max * t / self.t_max

    def sigma_dot(self, t):
        return torch.full_like(t, self.sigma_max / self.t_max)


class VPCosine(GaussianSchedule):
    """
    Variance-preserving schedule with cosine noise (Nichol & Dhariwal 2021),

        a(t) = cos(pi/2 (t + kappa) / (1 + kappa)) / cos(pi/2 kappa / (1 + kappa)),

    sigma = sqrt(1 - a^2) and sigma_max = 1. a(1) = 0, so the prior is
    reached exactly at t = 1; t_max stays below it by default, since the SDE
    drift d log a / dt diverges where a = 0 (Nichol & Dhariwal clip the end of
    the schedule for the same reason). GEODE noises its cell parameters on it with
    kappa = 0.008; at t = 1/1000 that gives 1 - a^2 = 4.1e-5, its first
    discrete step.
    """

    def __init__(
        self, kappa: float = 0.008, t_min: float = 1e-3, t_max: float = 1.0 - 1e-3
    ):
        """
        Args:
            kappa: offset that keeps sigma away from 0 at small t
            t_min: smallest usable time; the score diverges as t -> 0
            t_max: largest usable time; a(1) = 0, where an SDE step diverges
        """
        super().__init__(sigma_max=1.0, t_min=t_min, t_max=t_max)
        self.kappa = kappa
        self.phase_0 = 0.5 * math.pi * kappa / (1.0 + kappa)

    def phase(self, t: torch.Tensor) -> torch.Tensor:
        return 0.5 * math.pi * (t + self.kappa) / (1.0 + self.kappa)

    def a(self, t):
        return torch.cos(self.phase(t)) / math.cos(self.phase_0)

    def a_dot(self, t):
        rate = 0.5 * math.pi / (1.0 + self.kappa)
        return -rate * torch.sin(self.phase(t)) / math.cos(self.phase_0)

    def log_a_dot(self, t):
        # d/dt log cos(phase); infinite at t = 1, where a = 0
        return -0.5 * math.pi / (1.0 + self.kappa) * torch.tan(self.phase(t))

    def sigma(self, t):
        # 1 - a^2 = (cos^2 p0 - cos^2 p) / cos^2 p0 = sin(p - p0) sin(p + p0) / cos^2 p0,
        # which keeps its digits at small t where a^2 is within an ulp of 1
        p = self.phase(t)
        one_minus_a2 = (
            torch.sin(p - self.phase_0)
            * torch.sin(p + self.phase_0)
            / math.cos(self.phase_0) ** 2
        )
        return torch.sqrt(torch.clamp(one_minus_a2, min=0.0))

    def sigma_dot(self, t):
        # d/dt sqrt(1 - a^2) = -a a' / sigma
        return -self.a(t) * self.a_dot(t) / torch.clamp(self.sigma(t), min=1e-12)


class VPFlowMatching(GaussianSchedule):
    """
    The straight path of :class:`FlowMatching` scaled to a^2 + sigma^2 = 1,

        a = (1 - t) / n,   sigma = t / n,   n = sqrt((1 - t)^2 + t^2),

    with sigma_max = 1. a / sigma = (1 - t) / t is that of flow matching, so a
    loss weight a^2 / sigma^2 is the same on both, but the variable keeps the
    data's spread instead of shrinking towards the prior's mean (by up to
    1 / sqrt(2) at t = 1/2 on the straight path). A head that predicts the
    clean value as a correction of x_t, such as the strain of
    :class:`~schnetpack.model.CellDeformation`, has the target
    (x_t - x0) / b = x1 - ((1 - a) / b) x0: (1 - a) / b is 1 at every t on the
    straight path and goes to 0 with t here.
    """

    def __init__(self, t_min: float = 1e-3, t_max: float = 1.0 - 1e-3):
        """
        Args:
            t_min: smallest usable time; sigma -> 0 as t -> 0
            t_max: largest usable time; a(1) = 0, where an SDE step diverges
        """
        super().__init__(sigma_max=1.0, t_min=t_min, t_max=t_max)

    @staticmethod
    def norm(t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((1.0 - t) ** 2 + t**2)

    def a(self, t):
        return (1.0 - t) / self.norm(t)

    def a_dot(self, t):
        return -t / self.norm(t) ** 3

    def log_a_dot(self, t):
        # infinite at t = 1, where a = 0
        return -t / ((1.0 - t) * self.norm(t) ** 2)

    def sigma(self, t):
        return t / self.norm(t)

    def sigma_dot(self, t):
        return (1.0 - t) / self.norm(t) ** 3


class SNRSchedule(GaussianSchedule):
    """
    Schedule given by the signal-to-noise ratio and the total variance of x_t
    (Kahouli et al. 2025, arXiv:2502.08598) instead of by a(t) and sigma(t).

    The signal-to-noise ratio of a variable whose data have the size ``scale``
    is

        snr(t) = a(t) scale / sigma(t) = ratio * profile(t),

    with a profile that falls with t and that a subclass defines by its
    logarithm (:meth:`log_profile`). The total variance a^2 scale^2 + sigma^2
    decides between the two types:

    - ``variance="preserving"``: it stays scale^2,
      a = snr / sqrt(1 + snr^2), sigma = scale / sqrt(1 + snr^2), and the
      prior is N(0, scale^2 I). x_t keeps the size of the data at every t.
    - ``variance="exploding"``: a = 1, sigma = scale / snr, and the prior is
      N(0, sigma(t_max)^2 I). Only scale / ratio enters.

    Both types with the same profile, scale and ratio have the same snr(t) and
    differ only in the size of x_t. The data are not rescaled: ``scale`` is in
    their units, the root mean square of an entry about the prior's mean 0
    (the standard deviation of a coordinate of centered positions;
    1 / sqrt(K) for one-hot vectors of K classes). Where the prior's std is
    fixed to another number (a standardized cell with a unit prior), ``scale``
    is that number and the size of the data goes into ``ratio``.

    Variables that are noised at one shared time and whose schedules have the
    same profile (class and parameters, and ``t_max`` where the profile reads
    it: :class:`GeometricSNR`, :class:`LinearNoiseSNR`) keep the fixed
    ratio ``ratio_1 / ratio_2`` of their signal-to-noise ratios at every
    time, in training and in sampling: atom types at ``ratio=0.1`` have a
    tenth of the signal-to-noise ratio of positions at ``ratio=1.0``, so they
    lose their signal earlier. No variable waits
    for another, so the profile has to span all of them: ``ratio`` times the
    profile must be large enough at ``t_min`` for the variable with the
    smallest ratio to be clean, and small enough at ``t_max`` for the one with
    the largest ratio to have reached its prior (:meth:`log_snr` gives both).

    A network that reads the time is tied to the profile it was trained on.
    The derivatives are not finite where the signal-to-noise ratio is 0 or
    infinite, so time grids stay inside [t_min, t_max].

    A subclass sets its own parameters before it calls ``__init__`` here,
    which evaluates the profile at ``t_max``.
    """

    def __init__(
        self,
        scale: float,
        ratio: float,
        variance: str,
        t_min: float,
        t_max: float,
    ):
        """
        Args:
            scale: size of the variable's data (root mean square of an entry),
                in their units
            ratio: the signal-to-noise ratio over the profile
            variance: "preserving" or "exploding"
            t_min: smallest usable path time
            t_max: largest usable path time, where the prior is drawn

        Raises:
            ValueError: if ``variance`` is neither type, ``scale`` or
                ``ratio`` is not positive, or the type is exploding and the
                signal-to-noise ratio at ``t_max`` is 0 or infinite.
        """
        if variance not in ("preserving", "exploding"):
            raise ValueError(
                f'variance must be "preserving" or "exploding", got {variance!r}'
            )
        if scale <= 0.0 or ratio <= 0.0:
            raise ValueError(
                f"scale and ratio must be positive, got {scale} and {ratio}"
            )
        self.scale, self.ratio = scale, ratio
        self.preserving = variance == "preserving"
        sigma_max = scale
        if not self.preserving:
            end = torch.tensor(t_max, dtype=torch.float64)
            log_snr = math.log(ratio) + float(self.log_profile(end))
            if not math.isfinite(log_snr):
                raise ValueError(
                    f"the signal-to-noise ratio at t_max = {t_max} is 0 or "
                    "infinite, so an exploding schedule has no prior: give a "
                    "t_max inside the profile's range"
                )
            sigma_max = scale * math.exp(-log_snr)
        super().__init__(sigma_max=sigma_max, t_min=t_min, t_max=t_max)

    @abc.abstractmethod
    def log_profile(self, t: torch.Tensor) -> torch.Tensor:
        """Log of the profile of the signal-to-noise ratio, shaped like t."""
        raise NotImplementedError

    def log_profile_dot(self, t: torch.Tensor) -> torch.Tensor:
        """Time derivative of :meth:`log_profile` (autograd unless overridden)."""
        return _time_derivative(self.log_profile, t)

    def log_snr(self, t: torch.Tensor) -> torch.Tensor:
        """Log of the signal-to-noise ratio a scale / sigma, shaped like t."""
        return self.log_profile(t) + math.log(self.ratio)

    def a(self, t):
        if not self.preserving:
            return torch.ones_like(t)
        # snr / sqrt(1 + snr^2), finite where the snr is 0 or infinite
        return torch.sqrt(torch.sigmoid(2.0 * self.log_snr(t)))

    def sigma(self, t):
        if not self.preserving:
            return self.scale * torch.exp(-self.log_snr(t))
        return self.scale * torch.sqrt(torch.sigmoid(-2.0 * self.log_snr(t)))

    def log_a_dot(self, t):
        if not self.preserving:
            return torch.zeros_like(t)
        # d/dt log a = (1 - a^2) d/dt log snr
        return torch.sigmoid(-2.0 * self.log_snr(t)) * self.log_profile_dot(t)

    def a_dot(self, t):
        return self.a(t) * self.log_a_dot(t)

    def sigma_dot(self, t):
        # d/dt log sigma = -a^2 d/dt log snr
        rate = -self.log_profile_dot(t)
        if self.preserving:
            rate = rate * torch.sigmoid(2.0 * self.log_snr(t))
        return self.sigma(t) * rate


class GeometricSNR(SNRSchedule):
    """
    Signal-to-noise ratio that falls geometrically, from ``snr_max`` at t = 0
    to ``snr_min`` at t_max (times ``ratio``).

    ``variance="exploding"`` is the geometric noise of :class:`VE` with
    sigma_min = scale / (ratio snr_max) and
    sigma_max = scale / (ratio snr_min); ``"preserving"`` is the same
    signal-to-noise ratio at the data's variance.
    """

    def __init__(
        self,
        snr_max: float,
        snr_min: float,
        scale: float = 1.0,
        ratio: float = 1.0,
        variance: str = "preserving",
        t_min: float = 0.0,
        t_max: float = 1.0,
    ):
        """
        Args:
            snr_max: profile at t = 0
            snr_min: profile at t_max
            scale: size of the variable's data, in their units
            ratio: the signal-to-noise ratio over the profile
            variance: "preserving" or "exploding"
            t_min: smallest usable time (the snr at 0 is finite, so 0 is fine)
            t_max: largest usable time
        """
        if not 0.0 < snr_min < snr_max:
            raise ValueError(f"need 0 < snr_min < snr_max, got {snr_min}, {snr_max}")
        self.log_snr_max = math.log(snr_max)
        self.rate = (math.log(snr_min) - math.log(snr_max)) / t_max
        super().__init__(scale, ratio, variance, t_min=t_min, t_max=t_max)

    def log_profile(self, t):
        return self.log_snr_max + self.rate * t

    def log_profile_dot(self, t):
        return torch.full_like(t, self.rate)


class InverseSigmoidSNR(SNRSchedule):
    """
    Signal-to-noise ratio exp(kappa) ((1 - t) / t)^eta (times ``ratio``): the
    inverse-sigmoid profile of Kahouli et al. (2025), which falls fast at both
    ends. ``eta`` sets the steepness and ``kappa`` shifts the profile; the
    ends of the range, t_min > 0 and t_max < 1, set the largest and the
    smallest signal-to-noise ratio.

    With ``variance="preserving"`` this is their VP-ISSNR schedule; at eta = 1
    and kappa = 0 it has the signal-to-noise ratio (1 - t) / t of
    :class:`FlowMatching` and equals :class:`VPFlowMatching` inside (0, 1).
    The profile (the snr at ``ratio=1``) reaches the value p at
    t = 1 / (1 + (p exp(-kappa))^(1 / eta)).
    A sampling grid starts at ``t_max``, not at 1.
    """

    def __init__(
        self,
        eta: float = 1.0,
        kappa: float = 0.0,
        scale: float = 1.0,
        ratio: float = 1.0,
        variance: str = "preserving",
        t_min: float = 1e-3,
        t_max: float = 1.0 - 1e-3,
    ):
        """
        Args:
            eta: steepness, above 0
            kappa: log of the profile at t = 1/2
            scale: size of the variable's data, in their units
            ratio: the signal-to-noise ratio over the profile
            variance: "preserving" or "exploding"
            t_min: smallest usable time; the snr is infinite at 0
            t_max: largest usable time; the snr is 0 at 1
        """
        if eta <= 0.0:
            raise ValueError(f"eta must be positive, got {eta}")
        self.eta, self.kappa = eta, kappa
        super().__init__(scale, ratio, variance, t_min=t_min, t_max=t_max)

    def log_profile(self, t):
        return self.kappa + self.eta * (torch.log1p(-t) - torch.log(t))

    def log_profile_dot(self, t):
        return -self.eta / (t * (1.0 - t))


class LinearNoiseSNR(SNRSchedule):
    """
    Signal-to-noise ratio snr_min t_max / t (times ``ratio``): the noise over
    the signal grows linearly with t.

    ``variance="exploding"`` is :class:`VELinear` with
    sigma_max = scale / (ratio snr_min); ``"preserving"`` is the same
    signal-to-noise ratio at the data's variance.
    """

    def __init__(
        self,
        snr_min: float,
        scale: float = 1.0,
        ratio: float = 1.0,
        variance: str = "preserving",
        t_min: float = 1e-3,
        t_max: float = 1.0,
    ):
        """
        Args:
            snr_min: profile at t_max
            scale: size of the variable's data, in their units
            ratio: the signal-to-noise ratio over the profile
            variance: "preserving" or "exploding"
            t_min: smallest usable time; the snr is infinite at 0
            t_max: largest usable time
        """
        if snr_min <= 0.0:
            raise ValueError(f"snr_min must be positive, got {snr_min}")
        self.log_snr_min_t = math.log(snr_min * t_max)
        super().__init__(scale, ratio, variance, t_min=t_min, t_max=t_max)

    def log_profile(self, t):
        return self.log_snr_min_t - torch.log(t)

    def log_profile_dot(self, t):
        return -1.0 / t
