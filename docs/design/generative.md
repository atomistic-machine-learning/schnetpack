# Generative models: how they are built and the contract of each part

This page is for readers who do methods research on noising, schedules,
parametrizations, training times or sampler steps. It says how the generative part of
SchNetPack is built and what a class of your own has to provide in each place. You need
[A generative model part by part](../examples/generative_model.py), which builds one
model from the shipped classes. Derivations are on the
[theory pages](../generative/overview.md); this page gives the code contract of each
concept. The classes that ship for each concept are the tables of
[Reference: Generation](../reference/generation.md).

The listings are taken from two files, `docs/_examples/generative_training_side.py` and
`docs/_examples/generative_sampling_side.py`. The docs build does not run them; the
test suite does.

## How it is built

### One variable, defined once

A **variable** is one generated quantity of a structure: the positions, the atom types
or the cell. Its **head** is the output module of the model that predicts it.
{class}`~schnetpack.generative.Variable` is a dataclass with these parts:

- `name` names the variable's batch keys (`label_<name>`, `weight_<name>`, `t_<name>`).
- `view` says where the variable lives in the batch: a [View](#view), or a batch key
  such as `_positions`, which stands for the {class}`~schnetpack.generative.KeyView` of
  that key.
- `per` is `"atom"` or `"structure"`: the variable has one row per atom or one row per
  structure.
- `noising` is a [ForwardNoising](#forwardnoising) with its schedule, prior and
  coupling.
- `parametrization` is a [Parametrization](#parametrization): what the head predicts.
- `output_key` is the model output that holds the head.
- `weight` is an optional [loss weight](#loss-weight).

`Variable` is not subclassed: a new kind of variable is a `Variable` with parts of your
own. It checks its parts when it is built: the parametrization validates the schedule,
the prior has to draw its rows as `per` says, and a centered prior is refused for a
variable with one row per structure.

Training and sampling use the same variables. Five entries of an experiment file carry
a generative model. The variables are written once, in `generative:`, and `Diffuse` and
`VariableOutput` take them from there by interpolation (`${generative.positions}`):

| Config entry | Holds | Job |
|---|---|---|
| `generative:` | one {class}`~schnetpack.generative.Variable` per generated quantity | defines the variables once; saved with the model for `spk sample` |
| `data.batch_transforms` | {class}`~schnetpack.generative.Diffuse` | noises every batch and writes labels, loss weights and times |
| `task.outputs` | one {class}`~schnetpack.generative.VariableOutput` per variable | fits the variable's head to its label |
| `model.output_modules` | a time input and one head per variable | predicts the field |
| `sample:` | updates, grid and numbers of steps | the defaults of `spk sample` for this model |

### From training to samples

1. **Noise and label.** {class}`~schnetpack.generative.Diffuse`, a batch transform,
   draws the times of a batch from its [TimeSampler](#timesampler). For every variable
   in turn it reads $x_0$ through the view, calls `noising.perturb`, writes $x_t$ back
   through the view, and writes the label `parametrization.target(schedule, x0, x1, t, x_t=x_t)`,
   the loss weight and the times into the batch. Each variable sees the structure the
   variables before it left. The keys are listed in
   [Batch keys and units](../reference/batch_keys.md#dynamics-and-generative-models).
2. **Fit the head.** The network is an ordinary model that reads the time per atom from
   the batch and has one head per variable.
   {class}`~schnetpack.generative.VariableOutput` turns a variable into a
   {class}`~schnetpack.objectives.ModelOutput`, so
   {class}`~schnetpack.lightning.AtomisticTask` or a plain PyTorch loop trains it like
   any other output.
3. **Model folder.** `spk train` writes the `generative:` and `sample:` blocks,
   resolved, into `hyperparameters.json` of the model folder; from Python, set
   `task.model_blocks` to them as plain dicts. `spk sample` builds every entry of
   `generative:` again. The block therefore holds only variables and the objects they
   share, and a class of your own that is named in it takes numbers, strings, lists or
   objects built the same way in its constructor.
4. **Sample.** A {class}`~schnetpack.dynamics.Sampler` draws every variable from
   `noising.sampling_prior()`, writes it through the view, and steps all variables
   along a time grid with one [Update](#update) per variable.

### The loss

`VariableOutput` has the one definition of a variable's training loss,

$$
L=\lambda\,\frac{1}{R\,C}\sum_{r}w_r\,\lVert\hat y_r-y_r\rVert^2 ,
$$

with the head $\hat y$, the label $y$, the weight per row $w_r$ (`weight_<name>`), $R$
rows with $C$ components each, and $\lambda$ the output's `loss_weight`. On a padded
batch `Diffuse` sets the weight of padding rows to 0, and $R$ counts the real rows. A
parametrization with a method `loss(prediction, label, weight)` replaces the squared
error by it; {class}`~schnetpack.generative.LogitsParametrization` does so with a
cross-entropy.

In a loop without Lightning, call `VariableOutput.calculate_loss(pred, batch)` on the
noised batch. `Variable.loss(outputs, batch)` is
{func}`~schnetpack.generative.weighted_squared_error`, which sums over the components
of a row instead of averaging, so it is $C$ times larger.

### One sampler step

The `Sampler` is a {class}`~schnetpack.dynamics.Dynamics`, the loop that molecular
dynamics and relaxation also run on ([Dynamics](dynamics.py)). A **stage** is one model
call inside a step. A run of `n_steps` steps, with $t$ the time of every variable:

```text
batch = calculator.prepare(batch)             # device and dtype, once per run
times = grid(n_steps)                         # n_steps + 1 times
for i in range(n_steps):
    t, t_next = times[i], times[i + 1]
    batch = hooks.before_step(batch)
    start = point = batch
    for stage, node in enumerate(nodes):      # nodes: fractions of the step
        point = with_times(point, t + node * (t_next - t))
        outputs = calculator(point)           # one model call per stage
        for update in updates:                # those that have this stage
            point, kept[update][stage] = update.stage(stage, point, outputs, ...)
    batch = start
    for update in updates:                    # in list order
        batch = update.combine(batch, kept[update])   # write the new value
    batch = with_times(batch, t_next)
    for round in range(corrector_steps):      # only with correctors
        outputs = calculator(batch)
        for corrector in correctors:
            batch = corrector.correct(batch, outputs, t_next)
    batch = hooks.after_step(batch)
```

`with_times` writes the time of every variable as the model reads it. With one grid
per variable, `t` and `t_next` are one time per variable. The rules behind this loop
(one model call per stage, an update draws once, the order of the writes) are derived
in [Several variables, section 3](../generative/theory/variables.md#3-sampling).

## Concepts and classes

Each concept of the theory is one base class, or a plain callable. The sections of this
page state the contracts.

| Concept | Symbol | Base class | Contract | Theory |
|---|---|---|---|---|
| place in the structure | $x$ | {class}`~schnetpack.generative.View` | [View](#view) | [several variables §1](../generative/theory/variables.md#1-variables) |
| prior | $\rho_1$ | {class}`~schnetpack.generative.Prior` | [Prior](#prior) | [noising §2](../generative/theory/noising.md#2-interpolant) |
| coupling | $\nu$ | {class}`~schnetpack.generative.Coupling` | [Coupling](#coupling) | [noising §2](../generative/theory/noising.md#2-interpolant) |
| noising | $x_t$ | {class}`~schnetpack.generative.ForwardNoising` | [ForwardNoising](#forwardnoising) | [noising](../generative/theory/noising.md) |
| schedule | $a(t)$, $b(t)$ | {class}`~schnetpack.generative.Schedule` | [Schedule](#schedule) | [schedules](../generative/theory/schedules.md) |
| parametrization | $\phi$ | {class}`~schnetpack.generative.Parametrization` | [Parametrization](#parametrization) | [parametrizations §2](../generative/theory/parametrizations.md#2-hierarchy) |
| loss weight | $w(t)$ | a callable | [Loss weight](#loss-weight) | [parametrizations §7](../generative/theory/parametrizations.md#7-loss-weighting) |
| training times | | {class}`~schnetpack.generative.TimeSampler` | [TimeSampler](#timesampler) | [time §4](../generative/theory/time.md#4-training-times) |
| sampler step | $X_t$, $h$ | {class}`~schnetpack.dynamics.Update` | [Update](#update) | [several variables §3.1](../generative/theory/variables.md#31-updates) |
| time grid | $t_{\max}\dots t_{\min}$ | {class}`~schnetpack.dynamics.TimeGrid` | [TimeGrid](#timegrid) | [generation §2.3](../generative/theory/generation.md#23-time-grid) |
| integrator | | {class}`~schnetpack.dynamics.Integrator` | [Integrator](#integrator) | [generation §2.1](../generative/theory/generation.md#21-ode-sampling) |
| reverse SDE | $f$, $g$, $\gamma$ | {class}`~schnetpack.generative.SDE`, {class}`~schnetpack.generative.ReverseSDE` | [SDE and ReverseSDE](#sde-and-reversesde) | [generation §2.2](../generative/theory/generation.md#22-sde-sampling) |
| guidance | | {class}`~schnetpack.dynamics.Guidance` | [Dynamics, section Guidance](dynamics.py#guidance) | [generation §3](../generative/theory/generation.md#3-constraints-and-guidance) |

## Conventions

- **Time.** $t=0$ is the data and $t=1$ the prior. A schedule owns the range
  `[t_min, t_max]` it can be evaluated on. `Diffuse` draws on the range all its
  schedules share. A time grid states its own `t_start` and `t_end`, by default 1 and
  0; without a grid the `Sampler` runs evenly from the smallest `t_max` to the largest
  `t_min` of the schedules.
- **Rows.** A variable's state is a tensor with one row per atom or per structure, as
  `per` says. Times reach `perturb`, the label and the loss weight with one entry per
  row, shape `(n_rows,)`; schedule methods return tensors shaped like `t`, and
  {func}`~schnetpack.generative.expand_t` pads them to broadcast against the rows. An
  update gets its times as 0-dim tensors.
- **What `perturb` returns.** `(x_t, x0, x1, t)`: the noisy rows, the clean rows as they
  were paired (a coupling may reorder them), the prior endpoint the label is computed
  from, and the times. `x1` is None for a noising without an endpoint, such as
  {class}`~schnetpack.generative.MaskNoising`.
- **One time or one per variable.** A time sampler returns shape `(n,)`, one time per
  structure for all variables, or `(n, n_variables)`, a column per variable in the
  order of `Diffuse`'s variables. Three things change with a column per variable:
  `Diffuse` writes only `t_<name>` and no shared `t` or `t_structure`; the model needs
  one time input per variable; and the `Sampler` takes a dict of grids by variable
  name, all with the same number of steps. The callbacks of this page work on a shared
  time only.
- **Order of the variables.** In `Diffuse` and in the sampler's `start` the cell comes
  first. Its view moves the atoms with the cell, so the positions are noised in the
  noisy cell, and the prior of periodic positions places the atoms in the cell that was
  drawn before. The updates write their new values in list order.
- **Through the view.** The batch holds only the structure. Code that reads or sets a
  variable's state calls `variable.read(batch)` and `variable.write(batch, x)`, not a
  batch key.

## Training side

(design-view)=
### View

A {class}`~schnetpack.generative.View` reads the variable's state from the batch and
writes a new state back. `Diffuse`, every update and the sampler's start call it.
`read(batch)` returns a tensor with one row per atom or per structure. `write(batch, x)`
returns a copy of the batch with `x` as the state, together with everything that has to
follow it, so that `read(write(batch, x))` is `x`.
{class}`~schnetpack.generative.CellParameters`, for example, moves the atoms with the
cell. A view of positions in units of a length, so that the data has about unit spread
on a variance-preserving schedule:

```{literalinclude} ../_examples/generative_training_side.py
:pyobject: ScaledPositions
```

Theory: [several variables §1](../generative/theory/variables.md#1-variables).

(design-prior)=
### Prior

A {class}`~schnetpack.generative.Prior` draws the endpoint $x_1$. An interpolant calls
`draw(batch, like=x0)` for every training batch, and the sampler calls
`draw(batch)` for the start of a run. Calling the prior on a batch returns a copy with
its `keys` redrawn and the endpoint under `key`; `draw` returns the endpoint alone. A
draw may read the layout of the batch (`_idx_m`, `_n_atoms`) and the atom types, never
the data values it replaces.

The attribute `gaussian` declares draws of independent isotropic Gaussian noise of
scale `std`. {class}`~schnetpack.generative.GaussianInterpolant`, the noising of noise
and score heads, takes only such a prior, with `std` equal to the schedule's
`sigma_max`. Leave `gaussian` False for any other prior, so that the combination raises
instead of training to the wrong target. `per` says whether a draw has one row per atom
or per structure. A prior with a method `noise_like(x, batch)` also draws the unit
noise of a reverse step, as {class}`~schnetpack.generative.GaussianPrior` does to keep
centered positions centered; without the method the updates use `torch.randn_like`.

Theory: [noising §2](../generative/theory/noising.md#2-interpolant).

(design-coupling)=
### Coupling

A {class}`~schnetpack.generative.Coupling` re-pairs a batch of data `x0` with a batch
of prior draws `x1`. {class}`~schnetpack.generative.Interpolant` calls
`pair(x0, x1, groups)`, which returns both, shaped as given, and exchanges rows only
within the groups of `groups`. `Diffuse` passes the molecule index and the atom types
of a per-atom variable (`group_keys`).

A coupling declares two attributes. With `preserves_marginal` the draws keep the
prior's distribution, so `sampling_prior()` returns the training prior. Without it
`sampling_prior()` raises: draw the start yourself and call `Sampler.run`.
A coupling that pairs by the values needs a velocity, $x_0$ or pseudo-force head:
`GaussianInterpolant` always uses the independent
{class}`~schnetpack.generative.IdentityCoupling`.

Theory: [noising §2](../generative/theory/noising.md#2-interpolant).

(design-forwardnoising)=
### ForwardNoising

A {class}`~schnetpack.generative.ForwardNoising` draws a noisy sample for each clean
one. `Diffuse` calls `perturb(x0, t=t, batch=batch, groups=groups)` once per variable
and batch, with one time per row, and expects the tuple of the
[conventions](#conventions). Three more members are read:

- `schedule`, by `Diffuse` (its `t_min` and `t_max`), by the parametrization and by the
  updates;
- `sampling_prior()`, by the sampler, for the start of a run;
- `prior`, by the updates, for the noise of a step.

Most new noisings are a subclass one level down.
{class}`~schnetpack.generative.Interpolant` is $x_t=a(t)\,x_0+b(t)\,x_1$ with any
schedule, prior and coupling; override `interpolate` or `perturb` for another path, as
{class}`~schnetpack.generative.PeriodicInterpolant` does with the shortest way in a
cell. `GaussianInterpolant` fixes a Gaussian prior and independent pairs, which the
score and the noise need. `MaskNoising` is the shipped example of a noising without an
interpolation: it has a schedule and a prior, `perturb` returns `x1 = None`, and only
{class}`~schnetpack.dynamics.AncestralUpdate` knows how to step it. An update decides
by the class of the noising whether it can step a variable ([Update](#update)).

Theory: [noising](../generative/theory/noising.md).

(design-schedule)=
### Schedule

A {class}`~schnetpack.generative.Schedule` gives $a(t)$ and $b(t)$ on `[t_min, t_max]`.
The noising, the parametrization, the loss weight and the updates call it. The methods
take and return tensors shaped like `t`. There are three classes to subclass:

- `Schedule`: define `a(t)` and `b(t)`, for any prior.
- {class}`~schnetpack.generative.GaussianSchedule`: define `a(t)` and the noise level
  `sigma(t)`, and pass `sigma_max` to the constructor; $b=\sigma/\sigma_{\max}$ follows.
- {class}`~schnetpack.generative.SNRSchedule`: define `log_profile(t)`, the logarithm
  of the profile of the signal-to-noise ratio $a\,\text{scale}/\sigma$. Both variance
  types, the data's `scale` and the `ratio` between variables come with the base class.

The time derivatives (`a_dot`, `b_dot`, `sigma_dot`, `log_a_dot`, `log_profile_dot`)
default to autograd; override them with the closed form where one exists. A schedule
of the third kind, for $a=1-t^p$ on a variance-preserving path:

```{literalinclude} ../_examples/generative_training_side.py
:pyobject: PolynomialSNR
```

Theory: [schedules](../generative/theory/schedules.md), and
[§2.4](../generative/theory/schedules.md#24-schedules-from-a-signal-to-noise-profile)
for the signal-to-noise form.

(design-parametrization)=
### Parametrization

A {class}`~schnetpack.generative.Parametrization` says what the head predicts. It holds
no state of the path: every method takes the schedule. `Diffuse` calls `target` for the
label, and an update calls one conversion to get the field it steps on.

- `target(schedule, x0, x1, t, x_t=None)` returns the label, shaped like the rows;
  `x1` is None for a noising without an endpoint, and `x_t` is the noisy sample.
- `to_score(schedule, output, x_t, t)` is the one conversion a subclass must write. The
  base class derives `to_x0`, `to_velocity`, `to_noise` and `to_pseudo_force` from it.
  Override a conversion that the head gives more directly: the route through the score
  divides by $a$ or $\sigma$ and can be singular where the direct one is exact.
- `validate(noising)` raises unless the target has a meaning on the noising;
  `Variable` calls it when it is built.
- `velocity_needs_chart` is True when `to_velocity` goes through the score and so
  through $f$ and $g$ of a Gaussian schedule. Set it to False for a head that gives the
  velocity without them; {class}`~schnetpack.dynamics.ODEUpdate` then steps the
  variable on any interpolant.
- `loss(prediction, label, weight)` is optional and replaces the squared error
  ([The loss](#the-loss)).

A head that predicts $v=a\,\epsilon-\sigma\,x_0$ on a schedule with $a^2+\sigma^2=1$.
Both $x_0$ and $\epsilon$ follow from it without a division, so `to_x0` is written
directly:

```{literalinclude} ../_examples/generative_training_side.py
:pyobject: VParametrization
```

Theory: [parametrizations §2](../generative/theory/parametrizations.md#2-hierarchy).

### Loss weight

The `weight` of a `Variable` is any callable `(schedule, t, x_t) -> weight`, with `t`
and the result of shape `(n_rows,)`. `Diffuse` calls it after noising and writes the
result under `weight_<name>`; None weighs every row 1. The weight
$\min(a^2/\sigma^2,c)/(a^2/\sigma^2+1)$, which stays bounded at both ends of the
path:

```{literalinclude} ../_examples/generative_training_side.py
:pyobject: capped_snr
```

Theory: [parametrizations §7](../generative/theory/parametrizations.md#7-loss-weighting).

(design-timesampler)=
### TimeSampler

A {class}`~schnetpack.generative.TimeSampler` draws the training times. `Diffuse` calls
`t_sampler(n, device)` once per batch, with `n` the number of structures, and accepts
any callable. The result has shape `(n,)` or `(n, n_variables)`
([conventions](#conventions)) and lies within the time range of the schedules. Without
a sampler, `Diffuse` draws uniformly on that range. A sampler states its density in
$t$; the noise levels follow from the schedule. With `task.cuda_graph=true` a draw has
to be a fixed sequence of tensor operations, without `.item()` or a loop that redraws
misses. A sampler of your own:

```{literalinclude} ../_examples/generative_training_side.py
:pyobject: LogitNormalTimes
```

**A density that training sets.** {class}`~schnetpack.generative.AdaptiveTimes` holds
one probability per bin of the noise axis $u=\ln(b/a)$ and exposes `probs`,
`set_probs(probs)`, `position(t)` (where a time lies on the axis, in bins) and
`even_times(n, device)` (one time in each of `n` equal steps of the axis). Two
callbacks drive it. {class}`~schnetpack.lightning.LossPerTime` bins the validation loss
on such an axis and logs it; it works with any sampler.
{class}`~schnetpack.lightning.AdaptTimes` needs an `AdaptiveTimes` as the `t_sampler`
of the `Diffuse`, makes validation draw `even_times`, and sets the probabilities after
every validation pass. For a rule of your own, subclass `AdaptTimes` and override
`use(trainer, pl_module, measured)`: `measured` holds the tensors `losses`, `baseline`,
`power`, `spread` and `rows`, each of shape `(n_outputs, n_bins)`. The method calls
`self.axis.set_probs(probs)` and returns a dict of further entries for the log file.

**What is measured.** Per variable and bin $k$, over the validation rows whose time
falls in the bin:

- $L_k$ (`losses`): the loss of [The loss](#the-loss) on these rows.
- $B_k$ (`baseline`): the loss of the best linear model of the bin,
  $\hat y=(c_0+c_1d)\,(x_t-\bar x)$, with $d$ the place of the row inside the bin and
  $\bar x$ the mean of a structure's atoms (nothing is subtracted from a variable with
  one row per structure). $c_0$ and $c_1$ are fitted in closed form on the same rows;
  when all rows of a bin have one time, $c_0$ alone. A network at $B_k$ has learned no
  more than the spread of the data.
- $P_k$ (`power`): the weighted mean square of the label.
- `spread`: the mean square of $x_t-\bar x$. `AdaptTimes` fits the spread of the data
  $V$ and of the prior $S$ to it over all bins, as $a^2V+b^2S$, and weighs a bin by
  $w_k=\sqrt{b^2S/(a^2V+b^2S)}$ at its centre: the square root of the noise's share
  in the spread of $x_t$.

The rules that turn these into probabilities, and their keys, are in
[Reference: Generation](../reference/generation.md#adaptivetimes-and-the-adapt_times-callback).
Theory: [time §4](../generative/theory/time.md#4-training-times), which describes the
baseline with one gain per bin; the code fits the two coefficients above.

`Diffuse(context_key=...)` holds marked atoms at $x_0$ with loss weight 0, so the model
learns to generate the rest around them
([Reference: Generation](../reference/generation.md#parametrizations-time-input-and-loss-weights),
Diffuse).

### The parts in one variable

The rest of the file puts the five parts above into one `Variable`, noises a batch and
checks the conversions:

```{literalinclude} ../_examples/generative_training_side.py
:start-at: "# The parts in one variable"
```

It prints:

```text
on VELinear: VParametrization needs a^2 + sigma^2 = 1
written: ['label_positions', 't', 't_positions', 't_structure', 'weight_positions']
t per structure: [0.146, 0.382, 0.595]
VariableOutput: 0.3386  Variable.loss: 1.0158
```

## Sampling side

(design-update)=
### Update

An {class}`~schnetpack.dynamics.Update` steps one variable on one field of it. The
`Sampler` checks every update when it is built and calls it at every stage of a step
([One sampler step](#one-sampler-step)).

- `n_stages` and `nodes`: how many model calls the update needs per step and where
  they lie, as fractions of the step. The default is one stage at $t$.
- `check()` raises unless the update can step its variable's noising.
- `field(batch, outputs, t)` returns the field the update steps on. It reads the raw
  head with `head(outputs)`, converts it with the variable's parametrization and adds
  the guidance with `guide(batch, field)`.
- `stage(stage, batch, outputs, t_stage, start, t, t_next, data)` moves the variable to
  its next stage point and returns `(batch, kept)`. `data` holds what the earlier
  stages of this step kept. At its last stage the update draws the new value, noise
  included, writes it, and returns it as `kept`.
- `combine(batch, data)` writes that value into the batch at the end of the step. The
  base class does this.

Every update takes `guidance`, a list of terms added to its field as they are; the
term's contract and the field of each shipped update are in
[Dynamics, section Guidance](dynamics.py#guidance). The smallest update of your own has one
stage. This one is the deterministic step on $\hat x_0$, the same step as
{class}`~schnetpack.dynamics.RedrawUpdate` with `rate=0`:

```{literalinclude} ../_examples/generative_sampling_side.py
:pyobject: DDIMUpdate
```

With several variables all updates must place a stage at the same fraction of the
step, and an update that has run out of stages sits at `t_next`. A one-stage update
therefore runs next to {class}`~schnetpack.dynamics.Heun` (stages at 0 and 1) and not
next to the midpoint rule below (0 and 0.5); the sampler raises when it is built.

An update that integrates a drift subclasses {class}`~schnetpack.dynamics.DriftUpdate`
and gives `field`, `drift(x, t, field)` and `diffusion(t)`; the integrator then sets
its stages. Its `check` asks for a Gaussian interpolant unless you override it.

A {class}`~schnetpack.dynamics.LangevinCorrector` is not one of the `updates`. Pass it
as `Sampler(..., correctors=[LangevinCorrector(positions)], corrector_steps=1)`: after
every step, each round calls the model once more at the time just reached and moves
the variable along the score, with fresh noise. It needs a Gaussian interpolant.

Theory: [several variables §3](../generative/theory/variables.md#3-sampling).

(design-timegrid)=
### TimeGrid

A {class}`~schnetpack.dynamics.TimeGrid` places the steps. The sampler calls
`grid(n_steps, dtype=..., device=...)` once per run and expects `n_steps + 1` monotone
times from `t_start` to `t_end`, the two attributes the base class sets. The sampler
reads `t_end` when it is built: a masked variable has to be sampled down to its
schedule's `t_min`, or some atoms stay masked. A grid evenly spaced in $\ln t$, which
is evenly spaced in $\ln\sigma$ on a schedule with $\sigma\propto t$:

```{literalinclude} ../_examples/generative_sampling_side.py
:pyobject: LogGrid
```

Theory: [generation §2.3](../generative/theory/generation.md#23-time-grid).

(design-integrator)=
### Integrator

An {class}`~schnetpack.dynamics.Integrator` is the step rule of an
{class}`~schnetpack.dynamics.ODEUpdate` or {class}`~schnetpack.dynamics.SDEUpdate`. It
never calls the model and adds no noise.

- `n_stages` and `nodes`: the number of drift evaluations per step and their times as
  fractions of the step.
- `point(stage, x, t, t_next, drifts)` returns the state at which the drift of `stage`
  is evaluated, and its time, from the drifts of the stages before. The time has to be
  the one `nodes` names, since the sampler takes the stage times from `nodes`.
- `combine(x, t, t_next, drifts)` returns the state at `t_next` from all drifts.

The explicit midpoint rule:

```{literalinclude} ../_examples/generative_sampling_side.py
:pyobject: Midpoint
```

Theory: [generation §2.1](../generative/theory/generation.md#21-ode-sampling).

### SDE and ReverseSDE

{class}`~schnetpack.generative.SDE` is the pair $f$, $g$ of a Gaussian schedule:
`f(t)` is $\tfrac{d}{dt}\ln a$ and `g2(t)` is $2\sigma(\dot\sigma-f\sigma)$. The
parametrizations use it to convert between score and velocity.
{class}`~schnetpack.generative.ReverseSDE`, built with `SDE.reverse(schedule, eta2)`,
holds the coefficients of the reverse family: `drift(x, t, score)` and `diffusion(t)`,
which is None at `eta2=0`. It takes the score as an argument and never calls a model;
`SDEUpdate` supplies the score. Both are plain classes without a base class. To
integrate another reverse process, write a `DriftUpdate` with your own `drift` and
`diffusion` ([Update](#update)).

Theory: [generation §2.2](../generative/theory/generation.md#22-sde-sampling).

### The three parts in one sampler

The rest of the file runs the update, the grid and the integrator on a model with a
known answer. For data $x_0\sim\mathcal N(0,s^2)$ the expected noise is
$\sigma x_t/(s^2+\sigma^2)$, and the probability-flow ODE keeps
$x/\sqrt{s^2+\sigma^2}$ constant, so the error of every step rule can be read off. The
model is a function `batch -> outputs`, which is all a
{class}`~schnetpack.dynamics.FieldCalculator` needs:

```{literalinclude} ../_examples/generative_sampling_side.py
:start-at: "# A variable and a model with a known answer"
```

It prints the largest error of a coordinate, relative to the largest coordinate, after
16 steps:

```text
grid: [1.0, 0.3162, 0.1, 0.0316, 0.01]
Euler                 model calls  16  error 6.7e-02
Heun                  model calls  32  error 1.1e-02
Midpoint              model calls  32  error 4.9e-04
DDIMUpdate            model calls  16  error 6.7e-02
RedrawUpdate, rate 0  model calls  16  error 6.7e-02
```

The config line that names a class of your own is on
[Your own configs](../examples/own_configs.md); the three commands that train, sample
and score the model are on
[Generate molecules with the preset](../examples/generate_molecules.md).
