"""
Time samplers: where along the path training draws its times.

The schedule fixes what sigma(t) is; the time sampler fixes where the model
spends its capacity. :class:`~schnetpack.generative.transforms.Diffuse` takes
the density as a plain ``(n, device) -> (n,)`` hook, so any callable works. The
densities are stated in t; the noise levels they train on follow from the
schedule's sigma(t). Use: :doc:`/reference/generation`; theory:
:doc:`/generative/theory/time`.
"""

import abc
import math
from collections.abc import Sequence

import torch

from schnetpack.generative.noising import Interpolant

__all__ = [
    "TimeSampler",
    "UniformTimes",
    "NormalTimes",
    "LogNormalTimes",
    "AdaptiveTimes",
    "IndependentTimes",
    "PathTimes",
]


class TimeSampler(abc.ABC):
    """Draws training times.

    Design: :ref:`design-timesampler`.
    """

    @abc.abstractmethod
    def __call__(self, n: int, device: torch.device | None = None) -> torch.Tensor:
        """
        Args:
            n: number of times to draw (one per structure in ``Diffuse``)
            device: device to draw on

        Returns:
            Times of shape (n,), within the process's [t_min, t_max]: one time
            shared by all variables. A sampler of one time per variable
            (:class:`IndependentTimes`, :class:`PathTimes`) returns
            (n, n_variables).
        """
        raise NotImplementedError


class UniformTimes(TimeSampler):
    """
    Uniform on [t_min, t_max]: the default, as an object.

    The process's range stops short of t = 0 because the score target
    diverges there; for noise, x0 and pseudo-force heads ``t_min=0.0`` is
    fine.
    """

    def __init__(
        self,
        process: Interpolant,
        t_min: float | None = None,
        t_max: float | None = None,
    ):
        """
        Args:
            process: process whose time range to draw from
            t_min: override the process's own lower end
            t_max: override the process's own upper end
        """
        self.t_min = process.schedule.t_min if t_min is None else t_min
        self.t_max = process.schedule.t_max if t_max is None else t_max

    def __call__(self, n, device=None):
        return self.t_min + (self.t_max - self.t_min) * torch.rand(n, device=device)


def _bounds(process: Interpolant, t_min, t_max) -> tuple[float, float]:
    """The process's time range, or the given ends."""
    t_min = process.schedule.t_min if t_min is None else t_min
    t_max = process.schedule.t_max if t_max is None else t_max
    if t_min >= t_max:
        raise ValueError(f"empty time range [{t_min}, {t_max}]")
    return t_min, t_max


def _truncated_normal(n: int, device, mean: float, std: float, lo: float, hi: float):
    """
    Draws of N(mean, std^2) truncated to [lo, hi], in float64, by the inverse
    CDF: the distribution that redrawing every miss gives, with a fixed number of
    operations and no host sync (so it can run inside a CUDA graph).
    """

    def cdf(x: float) -> float:
        return 0.5 * math.erfc(-(x - mean) / (std * math.sqrt(2.0)))

    c_lo, c_hi = cdf(lo), cdf(hi)
    if c_hi - c_lo < 1e-6:
        raise RuntimeError(
            f"N({mean:g}, {std:g}^2) almost never lands in [{lo:g}, {hi:g}]: "
            "check the mean against the time range"
        )
    u = c_lo + (c_hi - c_lo) * torch.rand(n, device=device, dtype=torch.float64)
    return (mean + std * torch.special.ndtri(u)).clamp(lo, hi)  # rounding at the ends


class NormalTimes(TimeSampler):
    """
    Normal in t, t ~ N(mean, std^2), truncated to [t_min, t_max].

    The noise levels it trains on are the schedule's sigma(t) at these times;
    on :class:`~schnetpack.generative.schedules.VE`, where log sigma is affine
    in t, that is a log-normal density in sigma.
    """

    def __init__(
        self,
        process: Interpolant,
        mean: float,
        std: float,
        t_min: float | None = None,
        t_max: float | None = None,
    ):
        """
        Args:
            process: process whose time range bounds the draws
            mean: mean of t
            std: standard deviation of t
            t_min: override the process's own lower end
            t_max: override the process's own upper end
        """
        if std <= 0.0:
            raise ValueError(f"std must be positive, got {std}")
        self.mean, self.std = mean, std
        self.t_min, self.t_max = _bounds(process, t_min, t_max)

    def __call__(self, n, device=None):
        t = _truncated_normal(n, device, self.mean, self.std, self.t_min, self.t_max)
        return t.to(torch.get_default_dtype())


class LogNormalTimes(TimeSampler):
    """
    Log-normal in t, log t ~ N(mean, std^2), truncated to [t_min, t_max].

    On a schedule whose noise level is proportional to t, such as
    :class:`~schnetpack.generative.schedules.VELinear` (EDM's, where sigma = t),
    this is the log-normal noise density of EDM (Karras et al. 2022) and GPFF:
    log sigma ~ N(m, s^2) is ``mean = m - log(sigma_max / t_max)``, ``std = s``.
    GPFF's (m, s) = (-0.7, 1.2) on ``VELinear(sigma_max=30.0)`` is
    ``mean = -0.7 - log(30)``.
    """

    def __init__(
        self,
        process: Interpolant,
        mean: float,
        std: float,
        t_min: float | None = None,
        t_max: float | None = None,
    ):
        """
        Args:
            process: process whose time range bounds the draws
            mean: mean of log t
            std: standard deviation of log t
            t_min: override the process's own lower end (0 is allowed)
            t_max: override the process's own upper end
        """
        if std <= 0.0:
            raise ValueError(f"std must be positive, got {std}")
        self.mean, self.std = mean, std
        self.t_min, self.t_max = _bounds(process, t_min, t_max)
        if self.t_max <= 0.0:
            raise ValueError(f"log-normal times need t_max > 0, got {self.t_max}")

    def __call__(self, n, device=None):
        lo = math.log(self.t_min) if self.t_min > 0.0 else -math.inf
        z = _truncated_normal(n, device, self.mean, self.std, lo, math.log(self.t_max))
        return z.exp().clamp(self.t_min, self.t_max).to(torch.get_default_dtype())


class AdaptiveTimes(TimeSampler):
    """
    A density that training sets: constant in each of ``n_bins`` equal bins of the
    noise axis u = ln(b(t) / a(t)), the log of the noise-to-signal ratio of
    x_t = a x0 + b x1. u is ln t on
    :class:`~schnetpack.generative.schedules.VELinear`, ln sigma up to a constant
    on every variance-exploding schedule and the logit of t in flow matching, so
    one density on u means the same on each of them.

    It starts uniform on the axis, or normal with ``mean`` and ``std`` (on VELinear
    the log-normal of :class:`LogNormalTimes` with that mean and std, and the same
    family on every other schedule). :class:`~schnetpack.lightning.AdaptTimes` sets
    it from the validation loss after every validation pass (:meth:`set_probs`).
    """

    def __init__(
        self,
        process: Interpolant,
        n_bins: int = 32,
        t_min: float | None = None,
        t_max: float | None = None,
        mean: float | None = None,
        std: float = 1.0,
    ):
        """
        Args:
            process: process whose schedule gives the axis
            n_bins: bins of the axis
            t_min: lower end of the axis (default: the process's own); the
                noise-to-signal ratio there must not be 0, so a schedule that
                starts at t = 0 needs it, e.g. the first time of the sampling grid
            t_max: upper end of the axis (default: the process's own); a schedule
                with a(t_max) = 0 needs it
            mean: start from the normal density of u with this mean (default:
                uniform)
            std: its standard deviation
        """
        self.schedule = process.schedule
        self.n_bins = n_bins
        self.t_min, self.t_max = _bounds(process, t_min, t_max)
        ends = torch.tensor([self.t_min, self.t_max], dtype=torch.float64)
        self.u_min, self.u_max = self.u(ends).tolist()
        # the noise at t_min and the signal at t_max, which may be 0 up to rounding
        if min(float(self.schedule.b(ends)[0]), float(self.schedule.a(ends)[1])) < 1e-9:
            raise ValueError(
                f"the noise-to-signal ratio is 0 or infinite at an end of "
                f"[{self.t_min}, {self.t_max}]: give t_min and t_max inside it"
            )
        # t at equal steps of u, by bisection (u grows with t); draws interpolate
        u = torch.linspace(self.u_min, self.u_max, 64 * n_bins + 1, dtype=torch.float64)
        lo, hi = torch.full_like(u, self.t_min), torch.full_like(u, self.t_max)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self.u(mid) < u
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        self._table = 0.5 * (lo + hi)
        self._probs = torch.full((n_bins,), 1.0 / n_bins, dtype=torch.float64)
        if mean is not None:
            u = (
                self.u_min
                + (self.u_max - self.u_min)
                * (torch.arange(n_bins, dtype=torch.float64) + 0.5)
                / n_bins
            )
            self.set_probs(torch.exp(-0.5 * ((u - mean) / std) ** 2))

    def u(self, t: torch.Tensor) -> torch.Tensor:
        """The axis ln(b / a) at the times t, in float64."""
        t = t.to(torch.float64)
        return torch.log(self.schedule.b(t) / self.schedule.a(t))

    @property
    def probs(self) -> torch.Tensor:
        """The probability of each bin, on the CPU."""
        return self._probs.cpu()

    def set_probs(self, probs: torch.Tensor) -> None:
        """Set the probability of each bin (normalized here)."""
        probs = probs.detach().to(self._probs)
        total = float(probs.sum())
        if (
            probs.shape != (self.n_bins,)
            or not bool((probs >= 0).all())
            or not 0.0 < total < math.inf
        ):
            raise ValueError(
                f"need {self.n_bins} probabilities >= 0 with a finite sum above 0"
            )
        self._probs = probs / total

    def centres(self) -> torch.Tensor:
        """The time at the middle of each bin (on the axis)."""
        return self._table[32::64].cpu()

    def position(self, t: torch.Tensor) -> torch.Tensor:
        """Where each time lies on the axis, in bins (bin k is [k, k + 1)), in
        float64; NaN outside [t_min, t_max] (up to float32 rounding)."""
        t = t.to(torch.float64)
        inside = (t >= self.t_min * (1.0 - 1e-6)) & (t <= self.t_max * (1.0 + 1e-6))
        u = self.u(t.clamp(self.t_min, self.t_max))
        x = (u - self.u_min) / (self.u_max - self.u_min) * self.n_bins
        return torch.where(inside, x.clamp(0.0, self.n_bins), torch.nan)

    def cell_index(self, t: torch.Tensor) -> torch.Tensor:
        """The bin of each time; -1 outside the axis."""
        x = torch.nan_to_num(self.position(t), nan=-1.0)
        return x.floor().clamp(max=self.n_bins - 1).long()

    def _times(self, q: torch.Tensor) -> torch.Tensor:
        """The times at the fractions q of the axis."""
        if self._table.device != q.device:
            self._table, self._probs = (
                self._table.to(q.device),
                self._probs.to(q.device),
            )
        x = q.clamp(0.0, 1.0) * (self._table.shape[0] - 1)
        i = x.floor().long().clamp(max=self._table.shape[0] - 2)
        t = torch.lerp(self._table[i], self._table[i + 1], x - i)
        return t.to(torch.get_default_dtype()).clamp(self.t_min, self.t_max)

    def __call__(self, n, device=None):
        r = torch.rand(n, device=device, dtype=torch.float64)
        if self._probs.device != r.device:
            self._probs = self._probs.to(r.device)
        k = torch.multinomial(self._probs, n, replacement=True)
        return self._times((k + r) / self.n_bins)

    def even_times(self, n: int, device: torch.device | None = None) -> torch.Tensor:
        """
        One time in each of n equal steps of the axis, in random order: every bin
        gets the same number, whatever the density. For validation, whose loss
        then does not depend on the density training draws from.
        """
        r = torch.rand(n, device=device, dtype=torch.float64)
        return self._times((torch.randperm(n, device=r.device) + r) / n)


class IndependentTimes(TimeSampler):
    """
    One time per variable, each drawn from its own sampler, independently:
    column k of the result comes from the k-th sampler, for the k-th variable
    of :class:`~schnetpack.generative.transforms.Diffuse`. A model trained on
    them has seen every combination of noise levels, so it can be sampled with
    a time grid per variable.
    """

    def __init__(self, samplers: Sequence[TimeSampler]):
        """
        Args:
            samplers: one sampler of a shared time per variable, in the order
                of the variables
        """
        self.samplers = list(samplers)

    def __call__(self, n, device=None):
        return torch.stack([sampler(n, device) for sampler in self.samplers], dim=1)


class PathTimes(TimeSampler):
    """
    One time per variable from one draw per structure: column k is the drawn
    time times ``factors[k]``, at most 1. On schedules with sigma = sigma_max t
    (:class:`~schnetpack.generative.VELinear`) the noise levels of the
    variables keep fixed ratios until one reaches its largest, so the variables
    are trained on one path through their noise levels.

    TODO: a path couples the noise levels sigma of the variables. A sampler
    that matches their signal-to-noise ratios instead, which also accounts for
    the scale of each variable's data, may replace this class.
    """

    def __init__(self, sampler: TimeSampler, factors: Sequence[float]):
        """
        Args:
            sampler: draws the time that is scaled
            factors: one factor per variable, in the order of the variables
        """
        self.sampler, self.factors = sampler, list(factors)

    def __call__(self, n, device=None):
        t = self.sampler(n, device)
        return (t[:, None] * t.new_tensor(self.factors)).clamp(max=1.0)
