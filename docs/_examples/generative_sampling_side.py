"""An update, a time grid and an integrator of your own, run in one Sampler on a
model whose probability-flow ODE has a known solution."""

import math

import torch

from schnetpack import properties
from schnetpack.dynamics import (
    Euler,
    FieldCalculator,
    Heun,
    Integrator,
    ODEUpdate,
    RedrawUpdate,
    Sampler,
    TimeGrid,
    Update,
)
from schnetpack.generative import (
    EpsParametrization,
    GaussianInterpolant,
    GaussianPrior,
    Variable,
    VELinear,
    expand_t,
)


class DDIMUpdate(Update):
    """The deterministic DDIM step on the denoised x0, in one stage at t."""

    def check(self):
        if not isinstance(self.variable.noising, GaussianInterpolant):
            raise TypeError("DDIMUpdate steps a Gaussian interpolant")

    def field(self, batch, outputs, t):
        v = self.variable
        x0 = v.parametrization.to_x0(
            v.noising.schedule, self.head(outputs), v.read(batch), t
        )
        return self.guide(batch, x0)

    def stage(self, stage, batch, outputs, t_stage, start, t, t_next, data):
        schedule = self.variable.noising.schedule
        x, x0 = self.variable.read(batch), self.field(batch, outputs, t)
        eps = (x - schedule.a(t) * x0) / schedule.sigma(t)
        x_new = schedule.a(t_next) * x0 + schedule.sigma(t_next) * eps
        return self.variable.write(batch, x_new), x_new


class LogGrid(TimeGrid):
    """Times evenly spaced in ln t from t_start down to t_end > 0."""

    def __call__(self, n_steps, dtype=None, device=None):
        t = torch.linspace(
            math.log(self.t_start), math.log(self.t_end), n_steps + 1
        ).exp()
        return t.to(dtype=dtype, device=device)


class Midpoint(Integrator):
    """Two stages: the drift at t, then the drift at the middle of the step."""

    n_stages = 2
    nodes = (0.0, 0.5)

    def point(self, stage, x, t, t_next, drifts):
        if stage == 0:
            return x, t
        half = 0.5 * (t_next - t)
        return x + drifts[0] * expand_t(half, x), t + half

    def combine(self, x, t, t_next, drifts):
        return x + drifts[1] * expand_t(t_next - t, x)


# A variable and a model with a known answer: for data x0 ~ N(0, s^2) the
# expected noise is eps = sigma x_t / (s^2 + sigma^2), and the probability-flow
# ODE keeps x / sqrt(s^2 + sigma^2) constant.
S, SIGMA_MAX, T_END, N_STEPS = 0.5, 10.0, 1e-2, 16
schedule = VELinear(sigma_max=SIGMA_MAX, t_min=T_END)
noising = GaussianInterpolant(
    schedule, prior=GaussianPrior(std=SIGMA_MAX, centered=False)
)
positions = Variable(
    name="positions",
    view=properties.R,
    per="atom",
    noising=noising,
    parametrization=EpsParametrization(),
    output_key="eps_pred",
)


def model(batch):
    sigma = schedule.sigma(batch[properties.t])[:, None]
    return {"eps_pred": sigma * batch[properties.R] / (S**2 + sigma**2)}


def spread(t):
    return math.sqrt(S**2 + (SIGMA_MAX * t) ** 2)


torch.manual_seed(0)
n_atoms = torch.tensor([5, 7, 9])
start = {
    properties.n_atoms: n_atoms,
    properties.idx_m: torch.repeat_interleave(torch.arange(3), n_atoms),
    properties.Z: torch.full((21,), 6),
}
start[properties.R] = noising.sampling_prior().draw(start)
exact = start[properties.R] * spread(T_END) / spread(1.0)

grid = LogGrid(t_start=1.0, t_end=T_END)
print("grid:", [round(t, 4) for t in grid(4).tolist()])
updates = {
    "Euler": ODEUpdate(positions, integrator=Euler()),
    "Heun": ODEUpdate(positions, integrator=Heun()),
    "Midpoint": ODEUpdate(positions, integrator=Midpoint()),
    "DDIMUpdate": DDIMUpdate(positions),
    "RedrawUpdate, rate 0": RedrawUpdate(positions, rate=0.0),
}
error = {}
for name, update in updates.items():
    sampler = Sampler(FieldCalculator(model), [update], start=[positions], grid=grid)
    final = sampler.run(start, n_steps=N_STEPS)[properties.R]
    error[name] = float((final - exact).abs().max() / exact.abs().max())
    calls = N_STEPS * sampler.n_stages
    print(f"{name:21s} model calls {calls:3d}  error {error[name]:.1e}")

assert error["Midpoint"] < 0.1 * error["Euler"]
assert abs(error["DDIMUpdate"] - error["RedrawUpdate, rate 0"]) < 1e-6
