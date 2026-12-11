"""A view, a schedule, a parametrization, a loss weight and a time sampler of your
own, put into one Variable and noised by Diffuse."""

import torch

from schnetpack import properties
from schnetpack.generative import (
    Diffuse,
    GaussianInterpolant,
    GaussianSchedule,
    Parametrization,
    SNRSchedule,
    TimeSampler,
    Variable,
    VariableOutput,
    VELinear,
    View,
    expand_t,
)


class ScaledPositions(View):
    """The positions divided by `scale`."""

    def __init__(self, scale: float):
        self.scale = scale

    def read(self, batch):
        return batch[properties.R] / self.scale

    def write(self, batch, x):
        return {**batch, properties.R: x * self.scale}


class PolynomialSNR(SNRSchedule):
    """The signal-to-noise ratio a / sigma of a = 1 - t^power, sigma^2 = 1 - a^2."""

    def __init__(
        self,
        power: float = 2.0,
        scale: float = 1.0,
        ratio: float = 1.0,
        variance: str = "preserving",
        t_min: float = 1e-3,
        t_max: float = 1.0 - 1e-3,
    ):
        self.power = power  # set first: the base class evaluates the profile
        super().__init__(scale, ratio, variance, t_min=t_min, t_max=t_max)

    def log_profile(self, t):
        s = t**self.power
        return torch.log1p(-s) - 0.5 * torch.log(s * (2.0 - s))


class VParametrization(Parametrization):
    """The head predicts v = a eps - sigma x0 on a schedule with a^2 + sigma^2 = 1."""

    def validate(self, noising):
        schedule = noising.schedule
        if not isinstance(schedule, GaussianSchedule):
            raise TypeError("VParametrization needs a GaussianSchedule")
        t = torch.linspace(schedule.t_min, schedule.t_max, 5, dtype=torch.float64)
        total = schedule.a(t) ** 2 + schedule.sigma(t) ** 2
        if not torch.allclose(total, torch.ones_like(t)):
            raise ValueError("VParametrization needs a^2 + sigma^2 = 1")

    def target(self, schedule, x0, x1, t, x_t=None):
        a, sigma = expand_t(schedule.a(t), x0), expand_t(schedule.sigma(t), x0)
        return a * x1 / schedule.sigma_max - sigma * x0

    def to_x0(self, schedule, output, x_t, t):
        a, sigma = expand_t(schedule.a(t), x_t), expand_t(schedule.sigma(t), x_t)
        return a * x_t - sigma * output

    def to_score(self, schedule, output, x_t, t):
        a, sigma = expand_t(schedule.a(t), x_t), expand_t(schedule.sigma(t), x_t)
        return -(sigma * x_t + a * output) / sigma


def capped_snr(schedule, t, x_t, cap: float = 5.0):
    """Loss weight per row: min(snr^2, cap) / (snr^2 + 1) with snr = a / sigma."""
    snr2 = (schedule.a(t) / schedule.sigma(t)) ** 2
    return snr2.clamp(max=cap) / (snr2 + 1.0)


class LogitNormalTimes(TimeSampler):
    """The logit of the place of t in [t_min, t_max] is N(mean, std^2)."""

    def __init__(self, process, mean: float = 0.0, std: float = 1.0):
        self.t_min, self.t_max = process.schedule.t_min, process.schedule.t_max
        self.mean, self.std = mean, std

    def __call__(self, n, device=None):
        place = torch.sigmoid(self.mean + self.std * torch.randn(n, device=device))
        return self.t_min + (self.t_max - self.t_min) * place


# The parts in one variable. A variable checks its parts when it is built.
noising = GaussianInterpolant(PolynomialSNR(power=2.0))
positions = Variable(
    name="positions",
    view=ScaledPositions(scale=1.5),
    per="atom",
    noising=noising,
    parametrization=VParametrization(),
    output_key="v_pred",
    weight=capped_snr,
)
try:
    Variable(
        name="positions",
        view=properties.R,
        per="atom",
        noising=GaussianInterpolant(VELinear(sigma_max=10.0)),
        parametrization=VParametrization(),
        output_key="v_pred",
    )
except ValueError as error:
    print("on VELinear:", error)

# Diffuse noises a batch of three structures and writes label, weight and times.
torch.manual_seed(0)
n_atoms = torch.tensor([5, 7, 9])
idx_m = torch.repeat_interleave(torch.arange(3), n_atoms)
R = 1.5 * torch.randn(21, 3)
R = R - torch.stack([R[idx_m == m].mean(0) for m in range(3)])[idx_m]  # centered
clean = {
    properties.n_atoms: n_atoms,
    properties.idx_m: idx_m,
    properties.Z: torch.full((21,), 6),
    properties.R: R,
}
diffuse = Diffuse([positions], t_sampler=LogitNormalTimes(noising, mean=-0.5))
batch = diffuse(dict(clean))
print("written:", sorted(set(batch) - set(clean)))
print("t per structure:", [round(t, 3) for t in batch["t_structure"].tolist()])

# The schedule is the one it was written for, and a head that returns the label
# gives back x0 and the score of the noise that was added.
schedule, t = noising.schedule, batch[positions.time_key]
x0, x_t, label = positions.read(clean), positions.read(batch), batch["label_positions"]
a, sigma = schedule.a(t)[:, None], schedule.sigma(t)[:, None]
assert torch.allclose(schedule.a(t.double()), 1.0 - t.double() ** 2)
parametrization = positions.parametrization
assert torch.allclose(parametrization.to_x0(schedule, label, x_t, t), x0, atol=1e-5)
score = -(x_t - a * x0) / sigma**2
assert torch.allclose(
    parametrization.to_score(schedule, label, x_t, t), score, rtol=1e-3, atol=1e-3
)

# The loss of a head that predicts 0: VariableOutput averages over the three
# components of a row, Variable.loss sums over them.
pred = {"v_pred": torch.zeros_like(label)}
loss = float(VariableOutput(positions).calculate_loss(pred, batch))
summed = float(positions.loss(pred, batch))
print(f"VariableOutput: {loss:.4f}  Variable.loss: {summed:.4f}")
assert abs(summed - 3.0 * loss) < 1e-5
