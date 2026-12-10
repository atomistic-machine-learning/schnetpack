"""
Noising: how every noisy sample is paired with a clean structure.

Three levels, each a special case of the previous one:

- :class:`ForwardNoising`: any pairs (x0, x_noisy). Trains the denoiser
  (an x0 head).
- :class:`Interpolant`: x_t = a(t) x0 + b(t) x1 with x1 drawn from a
  :class:`~schnetpack.generative.priors.Prior`, (x0, x1) paired by a
  :class:`~schnetpack.generative.couplings.Coupling` and (a, b) given by a
  :class:`~schnetpack.generative.schedules.Schedule`. Adds the velocity and
  the pseudo force, whose targets read x1.
- :class:`GaussianInterpolant`: x_t = a(t) x0 + sigma(t) eps with a Gaussian
  prior and independent coupling. Adds the noise and the score.

:class:`PeriodicGaussianInterpolant` is a Gaussian interpolant of positions
in a cell, wrapped into it; :class:`PeriodicInterpolant` moves them to a
uniform draw in the cell (flow matching). :class:`MaskNoising` masks discrete atom types. It has a schedule and a prior
but no interpolation, so it stays on the first level: its only field is the
denoiser p(z0 | z_t).

Theory: :doc:`/generative/theory/noising`.
"""

import abc
import math
from collections.abc import Sequence

import torch

from schnetpack import properties
from schnetpack.generative.couplings import Coupling, IdentityCoupling
from schnetpack.generative.priors import (
    MASK,
    CategoricalPrior,
    GaussianPrior,
    MaskPrior,
    Prior,
    UniformCellPrior,
    uniform_base,
)
from schnetpack.generative.schedules import GaussianSchedule, Schedule
from schnetpack.utils.cell import atom_cells, minimum_image, structure_index, wrap

__all__ = [
    "expand_t",
    "ForwardNoising",
    "Interpolant",
    "GaussianInterpolant",
    "PeriodicGaussianInterpolant",
    "PeriodicInterpolant",
    "MaskNoising",
    "CategoricalNoising",
]


def expand_t(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Right-pad a per-sample time tensor so it broadcasts against sample data.

    Args:
        t: scalar (0-dim) or per-sample tensor of shape (n_samples,)
        x: data tensor of shape (n_samples, ...)
    """
    if t.dim() == 0:
        return t
    return t.reshape(t.shape[0], *([1] * (x.dim() - 1)))


class ForwardNoising(abc.ABC):
    """
    General noising: draws a noisy sample for each clean sample.

    It returns no endpoint x1, so only an x0 head (the denoiser) trains on
    it. :class:`~schnetpack.generative.transforms.Diffuse` reads the time
    range from its ``schedule`` attribute and passes the times to
    :meth:`perturb`.
    """

    @abc.abstractmethod
    def perturb(
        self,
        x0: torch.Tensor,
        t: torch.Tensor | None = None,
        batch=None,
        groups: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Draw a noisy sample for each clean sample.

        Args:
            x0: data batch, shape (n_samples, ...)
            t: noise times, per-sample or scalar, for noisings that use them
            batch: the batch x0 was taken from, for noisings that need the
                layout
            groups: per-row labels restricting which rows may be paired

        Returns:
            (x_noisy, x0, x1, t): the noisy batch, the (possibly re-paired)
            clean batch, the prior endpoint and the times; x1 and t are
            None for noisings that have none.
        """
        raise NotImplementedError


class Interpolant(ForwardNoising):
    """
    Interpolant x_t = a(t) x0 + b(t) x1.

    The schedule gives (a, b), their time derivatives and the time range
    [t_min, t_max]; the prior draws x1 and the coupling pairs (x0, x1).
    """

    def __init__(
        self,
        schedule: Schedule,
        prior: Prior | None = None,
        coupling: Coupling | None = None,
    ):
        """
        Args:
            schedule: the schedule a(t), b(t)
            prior: distribution of the x1 endpoint (default: unit Gaussian)
            coupling: how endpoint batches are paired (default: independent)
        """
        self.schedule = schedule
        self.prior = prior if prior is not None else GaussianPrior(std=1.0)
        self.coupling = coupling if coupling is not None else IdentityCoupling()

    # -- noising ---------------------------------------------------------- #

    def interpolate(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Place a sample on the path: x_t = a x0 + b x1.

        Args:
            x0: data endpoint, shape (n_samples, ...)
            x1: prior endpoint, shaped like x0
            t: path time, per-sample or scalar
        """
        return (
            expand_t(self.schedule.a(t), x0) * x0
            + expand_t(self.schedule.b(t), x1) * x1
        )

    def perturb(self, x0, t=None, batch=None, groups=None):
        """
        Draw endpoints, pair them and place them on the path.

        Args:
            x0: data batch, shape (n_samples, ...)
            t: path times, per-sample or scalar; drawn from
                :meth:`sample_t` if not given
            batch: the batch x0 was taken from, handed to the prior's
                :meth:`~schnetpack.generative.priors.Prior.draw` (with x0
                as the template) so it can read the layout
            groups: per-row labels restricting which rows the coupling may
                exchange endpoints between; see
                :meth:`~schnetpack.generative.couplings.Coupling.pair`

        Returns:
            (x_t, x0, x1, t): the perturbed batch, the (possibly re-paired)
            endpoints and the times.
        """
        batch = {} if batch is None else batch
        x1 = self.prior.draw(batch, like=x0)
        x0, x1 = self.coupling.pair(x0, x1, groups)
        if t is None:
            t = self.sample_t(x0.shape[0], x0.device).to(x0.dtype)
        return self.interpolate(x0, x1, t), x0, x1, t

    def sample_t(self, n: int, device: torch.device | None = None) -> torch.Tensor:
        """
        Default training-time density: uniform on [t_min, t_max].

        Other densities enter through the ``t_sampler`` hook of
        :class:`~schnetpack.generative.transforms.Diffuse`.
        """
        t_min, t_max = self.schedule.t_min, self.schedule.t_max
        return t_min + (t_max - t_min) * torch.rand(n, device=device)

    # -- sampling ----------------------------------------------------------#

    def sampling_prior(self) -> Prior:
        """
        Start distribution of the reverse process: the training prior itself.

        Raises:
            ValueError: if the coupling changes x1's marginal, in which case
                there is no data-free start and the sampler needs an
                explicit :class:`~schnetpack.generative.priors.Prior`.
        """
        if self.coupling.preserves_marginal:
            return self.prior
        raise ValueError(
            f"{type(self.coupling).__name__} reshapes x1's marginal from the "
            "data, so there is no data-free distribution to start sampling "
            "from. Pass an explicit Prior to the sampler — one matching the "
            "statistics this coupling trained under."
        )


class GaussianInterpolant(Interpolant):
    """
    Gaussian interpolant x_t = a(t) x0 + sigma(t) eps, eps ~ N(0, I).

    The prior is N(0, sigma_max^2 I) and the coupling is independent, so the
    conditional law p(x_t | x0) = N(a x0, sigma^2 I) is Gaussian. The
    schedule is a :class:`~schnetpack.generative.schedules.GaussianSchedule`,
    which defines sigma and derives b = sigma / sigma_max.
    """

    def __init__(self, schedule: GaussianSchedule, prior: Prior | None = None):
        """
        Args:
            schedule: the Gaussian schedule a(t), sigma(t)
            prior: Gaussian distribution of the x1 endpoint (default:
                N(0, sigma_max^2 I) with the schedule's sigma_max)

        Raises:
            TypeError: if the schedule is not a GaussianSchedule.
            ValueError: if the prior is not Gaussian, has no declared std,
                or its std differs from the schedule's sigma_max.
        """
        if not isinstance(schedule, GaussianSchedule):
            raise TypeError(
                f"GaussianInterpolant needs a GaussianSchedule, which defines "
                f"sigma(t); got {type(schedule).__name__}. Use an Interpolant "
                "for a plain schedule."
            )
        if prior is None:
            prior = GaussianPrior(std=schedule.sigma_max)
        if not prior.gaussian or prior.std is None:
            raise ValueError(
                f"{type(prior).__name__} is not an isotropic Gaussian with a "
                "declared std (prior.gaussian, prior.std), so x_t given x0 is "
                "not Gaussian. Use an Interpolant for a non-Gaussian prior."
            )
        if not math.isclose(prior.std, schedule.sigma_max):
            raise ValueError(
                f"The prior's std ({prior.std}) must equal the schedule's "
                f"sigma_max ({schedule.sigma_max})."
            )
        super().__init__(schedule, prior=prior, coupling=IdentityCoupling())


class PeriodicGaussianInterpolant(GaussianInterpolant):
    """
    Variance-exploding noise on Cartesian positions in a periodic cell,

        x_t = wrap(x0 + sigma(t) eps),

    wrapped into each structure's cell (GEODE's Eq. 13). x0 is what the
    positions hold when they are noised: after the cell variable's write, the
    clean fractional coordinates in the noisy cell.

    :meth:`perturb` returns the effective endpoint, the expectation of x1
    over the lattice images that lead from x0 to the wrapped x_t,

        x1 = sigma_max / sigma sum_n w_n (d + n L),
        w_n ~ exp(-norm(d + n L)^2 / (2 sigma^2)),

    with d the shortest displacement, over n in [-n_images, n_images]^3. Every
    target is linear in x1, so the eps target becomes GEODE's wrapped-normal
    one (its Eq. 6) and the eps, score and x0 conversions stay as they are.
    Theory: :doc:`/generative/theory/variables`, "Periodic positions".

    The noise shifts all atoms of a structure by its mean, and a network that
    sees relative positions cannot tell that shift. With ``center_target`` the
    mean over each structure's atoms is taken out of the effective endpoint, and
    so out of every target: for the eps target at small noise, eps minus its mean
    over the structure. The noisy positions and the best translation-invariant
    network stay the same; the part of the loss that no such network can reduce
    (3 / n_atoms per structure for the eps target) is gone.
    """

    def __init__(
        self,
        schedule: GaussianSchedule,
        n_images: int = 3,
        center_target: bool = False,
    ):
        """
        Args:
            schedule: a variance-exploding schedule, a(t) = 1
            n_images: the image box spans this many cells on every side
            center_target: take each structure's mean out of the effective
                endpoint

        Raises:
            ValueError: if the schedule contracts towards an origin
                (a != 1): a crystal has none.
        """
        ts = torch.linspace(schedule.t_min, schedule.t_max, 5, dtype=torch.float64)
        if not torch.all(schedule.a(ts) == 1.0):
            raise ValueError(
                "periodic positions have no origin to contract towards: use a "
                "variance-exploding schedule, a(t) = 1"
            )
        super().__init__(
            schedule, prior=GaussianPrior(std=schedule.sigma_max, centered=False)
        )
        r = torch.arange(-n_images, n_images + 1)
        self.images = torch.cartesian_prod(r, r, r)  # (K, 3) cell shifts
        self.center_target = center_target

    def perturb(self, x0, t=None, batch=None, groups=None):
        """
        Noise the positions in their cell and wrap them into it.

        Args:
            x0: positions, shape (n_atoms, 3)
            t: times, per atom or scalar; drawn if not given
            batch: the batch x0 was taken from; its cell is read
            groups: unused, the coupling is independent

        Returns:
            (x_t, x0, x1, t) with x_t wrapped and x1 the effective endpoint.
        """
        if batch is None or properties.cell not in batch:
            raise KeyError("periodic positions are noised in the batch's cell")
        x_t, x0, _, t = super().perturb(x0, t, batch)
        cells = atom_cells(batch)
        x_t = wrap(x_t, cells)
        x1 = self.effective_x1(x_t, x0, cells, t)
        if self.center_target:
            x1 = GaussianPrior.center(x1, structure_index(batch))
        return x_t, x0, x1, t

    def effective_x1(
        self, x_t: torch.Tensor, x0: torch.Tensor, cells: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        E[x1 | x0, x_t] over the lattice images.

        Args:
            x_t: wrapped noisy positions, (n_atoms, 3)
            x0: clean positions, (n_atoms, 3)
            cells: each atom's cell, (n_atoms, 3, 3)
            t: times, per atom or scalar
        """
        sigma = expand_t(self.schedule.sigma(t), x_t)
        d = minimum_image(x_t - x0, cells)
        shifts = self.images.to(d) @ cells  # (n_atoms, K, 3)
        d = d.unsqueeze(1) + shifts
        w = torch.softmax(-(d**2).sum(-1) / (2.0 * sigma**2), dim=-1)
        return self.schedule.sigma_max * (w.unsqueeze(-1) * d).sum(1) / sigma

    def sampling_prior(self) -> Prior:
        """Uniform in the cell: the wrapped Gaussian at sigma_max."""
        return UniformCellPrior()


class PeriodicInterpolant(Interpolant):
    """
    Interpolant of positions in a periodic cell, from the data to a point
    drawn uniformly in the cell. The path is the straight line in fractional
    coordinates (the geodesic of the flat torus, as in FlowMM [#flowmm1]_):

        x_t = wrap(x0 + b(t) d),    d = minimum_image(x1 - x0).

    The positions are Cartesian; the cell is read from the batch, so a cell
    noised before the positions is the cell they move in. The schedule has
    a + b = 1 (flow matching), for which the path does not depend on the
    origin. The endpoint returned is x0 + d, the image of x1 next to x0, so
    every target is that of the unwrapped pair: a velocity head regresses
    b'(t) d.

    With ``center_target`` the mean of d over each structure's atoms is taken
    out of the endpoint, as in :class:`PeriodicGaussianInterpolant`: a network
    that sees relative positions cannot tell a shift of all atoms.

    References:

    .. [#flowmm1] Miller, Chen, Sriram, Wood:
       FlowMM: Generating Materials with Riemannian Flow Matching.
       ICML 2024.
    """

    def __init__(self, schedule: Schedule, center_target: bool = False):
        """
        Args:
            schedule: a schedule with a(t) + b(t) = 1, e.g.
                :class:`~schnetpack.generative.schedules.FlowMatching`
            center_target: take each structure's mean out of the endpoint

        Raises:
            ValueError: if a + b is not 1: the path would depend on the
                origin, and a crystal has none.
        """
        ts = torch.linspace(schedule.t_min, schedule.t_max, 5, dtype=torch.float64)
        if not torch.allclose(schedule.a(ts) + schedule.b(ts), torch.ones_like(ts)):
            raise ValueError(
                "periodic positions have no origin: use a schedule with "
                "a(t) + b(t) = 1, e.g. FlowMatching"
            )
        super().__init__(schedule, prior=UniformCellPrior())
        self.center_target = center_target

    def perturb(self, x0, t=None, batch=None, groups=None):
        """
        Move the positions towards a uniform draw in their cell and wrap them.

        Args:
            x0: positions, shape (n_atoms, 3)
            t: times, per atom or scalar; drawn if not given
            batch: the batch x0 was taken from; its cell is read
            groups: unused, the coupling is independent

        Returns:
            (x_t, x0, x1, t) with x_t wrapped and x1 the image of the draw
            next to x0.
        """
        if batch is None or properties.cell not in batch:
            raise KeyError("periodic positions are noised in the batch's cell")
        if t is None:
            t = self.sample_t(x0.shape[0], x0.device).to(x0.dtype)
        cells = atom_cells(batch)
        d = minimum_image(self.prior.draw(batch, like=x0) - x0, cells)
        x_t = wrap(x0 + expand_t(self.schedule.b(t), x0) * d, cells)
        if self.center_target:
            d = GaussianPrior.center(d, structure_index(batch))
        return x_t, x0, x0 + d, t


def _check_keep_ends_near_zero(schedule: Schedule, cls: type) -> None:
    """Raise unless a(t_max), the share of types a discrete noising keeps at
    the start of sampling, is at most 0.01."""
    a_end = float(schedule.a(torch.tensor(schedule.t_max, dtype=torch.float64)))
    if a_end > 0.01:
        raise ValueError(
            f"{cls.__name__} keeps a share a(t_max) = {a_end:.3g} of the types "
            "at t_max, where sampling starts from no information; use a "
            "schedule whose a(t) falls to 0, e.g. FlowMatching"
        )


class MaskNoising(ForwardNoising):
    """
    Absorbing-state masking of atom types (D3PM): each atom keeps its type
    with probability a(t) and is masked (:data:`~schnetpack.generative.priors.MASK`)
    otherwise, independently of the other atoms. With
    :class:`~schnetpack.generative.schedules.FlowMatching`, a = 1 - t, every
    atom is masked at t = 1, the start of sampling.

    There is no interpolation between x0 and x1, so this is not an
    :class:`Interpolant`: only the ancestral update can step it, by
    unmasking. Theory: :doc:`/generative/theory/variables`, "Atom types".
    """

    def __init__(self, schedule: Schedule):
        """
        Args:
            schedule: its a(t) is the probability to keep a type, falling
                from 1 at t = 0 to 0 at t = 1

        Raises:
            ValueError: if a(t_max) exceeds 0.01.
        """
        _check_keep_ends_near_zero(schedule, type(self))
        self.schedule = schedule
        self.prior = MaskPrior()

    def perturb(self, x0, t=None, batch=None, groups=None):
        """
        Mask each type with probability 1 - a(t).

        Args:
            x0: clean types, shape (n_atoms,)
            t: times, per atom or scalar; drawn uniformly on the schedule's
                range if not given
            batch: unused
            groups: unused

        Returns:
            (z_t, x0, None, t)
        """
        if t is None:
            t_min, t_max = self.schedule.t_min, self.schedule.t_max
            t = t_min + (t_max - t_min) * torch.rand(x0.shape[0], device=x0.device)
        keep = torch.rand(x0.shape, device=x0.device) < expand_t(self.schedule.a(t), x0)
        return torch.where(keep, x0, torch.full_like(x0, MASK)), x0, None, t

    def sampling_prior(self) -> Prior:
        """Every atom masked."""
        return self.prior


class CategoricalNoising(ForwardNoising):
    """
    Non-absorbing categorical noise on atom types (D3PM with a uniform or a
    data-marginal base): each atom keeps its type with probability a(t) and is
    otherwise redrawn from the base distribution ``base``, independently of the
    other atoms. At t = 1 (a = 0) every type is a fresh draw from the base, the
    start of sampling (:class:`~schnetpack.generative.priors.CategoricalPrior`).

    This is the kernel the leading 3D-molecule models use for types (uniform in
    Megalodon, data-marginal in MiDi/EQGAT-diff), where the absorbing mask of
    :class:`MaskNoising` is replaced by a real type. Like it, there is no x0/x1
    interpolation, so it is not an :class:`Interpolant`: an
    :class:`~schnetpack.dynamics.sample.sampler.AncestralUpdate` steps it with
    the categorical posterior. Pair it with a
    :class:`~schnetpack.generative.parametrizations.CategoricalParametrization`.
    """

    def __init__(self, schedule: Schedule, base: Sequence[float] | None = None):
        """
        Args:
            schedule: its a(t) is the probability to keep a type, falling from
                1 at t = 0 to 0 at t = 1
            base: probability per class the noise draws from (default: uniform
                over the classes, :data:`~schnetpack.generative.priors.MASK`
                excluded); see :func:`~schnetpack.generative.priors.uniform_base`,
                or the training types' frequencies for the data's marginal

        Raises:
            ValueError: if a(t_max) exceeds 0.01.
        """
        _check_keep_ends_near_zero(schedule, type(self))
        self.schedule = schedule
        self.prior = CategoricalPrior(base if base is not None else uniform_base())
        self.base = self.prior.base

    def perturb(self, x0, t=None, batch=None, groups=None):
        """
        Keep each type with probability a(t), else redraw it from the base.

        Args:
            x0: clean types, shape (n_atoms,)
            t: times, per atom or scalar; drawn uniformly on the schedule's
                range if not given
            batch: unused
            groups: unused

        Returns:
            (z_t, x0, None, t)
        """
        if t is None:
            t_min, t_max = self.schedule.t_min, self.schedule.t_max
            t = t_min + (t_max - t_min) * torch.rand(x0.shape[0], device=x0.device)
        probs = self.base.to(device=x0.device).expand(x0.shape[0], -1)
        drawn = torch.multinomial(probs, 1).squeeze(-1).to(x0.dtype)
        keep = torch.rand(x0.shape, device=x0.device) < expand_t(self.schedule.a(t), x0)
        return torch.where(keep, x0, drawn), x0, None, t

    def sampling_prior(self) -> Prior:
        """Every atom drawn from the base distribution."""
        return self.prior
