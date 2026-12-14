# Generation reference: classes, settings and the keys of spk sample and spk evaluate

This page lists what ships for generative models: the classes for each part of a
generated variable, the settings of the training times and of the sampler, and the keys
of `spk sample` and `spk evaluate`. A *variable* is one generated quantity of a
structure: the positions, the atom types or the cell. A generative model is trained
with `spk train`, whose keys are in [Reference: Training](training.md). The three
commands are shown in use on
[Generate molecules with the preset](../examples/generate_molecules.md), the blocks of
an experiment file on
[A generative model part by part](../examples/generative_model.py), and how the parts
are built on [Generative models](../design/generative.md).

## The `qm9_diffusion` preset

`spk train experiment=qm9_diffusion` trains a model that generates the positions of a
QM9 molecule from its atom types. `configs/experiment/qm9_diffusion.yaml` sets:

| Part | Setting |
|---|---|
| generated variable | the positions, one row per atom, centered by geometry ({class}`~schnetpack.transform.SubtractCenterOfGeometry`) |
| noising | {class}`~schnetpack.generative.GaussianInterpolant` on {class}`~schnetpack.generative.VELinear` with `sigma_max: 30.0`, `t_min: 0.0`: $x_t=x_0+\sigma\epsilon$ with $\sigma=30\,t$ Å |
| prior | {class}`~schnetpack.generative.GaussianPrior` with `std: 30.0` (Å) |
| parametrization | {class}`~schnetpack.generative.EpsParametrization`: the head `eps_pred` predicts the noise $\epsilon$ |
| training times | {class}`~schnetpack.generative.LogNormalTimes` with `mean: -4.101197327`, `std: 1.2`: $\ln\sigma\sim\mathcal N(-0.7,\,1.2^2)$ |
| neighbors | {class}`~schnetpack.transform.AllToAllNeighborList`: every pair of a molecule; the cutoff of 150 Å (5 `sigma_max`) spans the noised molecule |
| model | PaiNN with 4 interactions, 256 features, 600 radial basis functions and `norm_epsilon: 1.0`; {class}`~schnetpack.model.TimeConditioning`; an {class}`~schnetpack.model.AtomwiseVector` head with 3 layers |
| training | batch size 256, learning rate `1e-4`, `task.grad_clip: 1.0`, `task.skip_loss_above: 1000.0` |
| sampling | {class}`~schnetpack.dynamics.AncestralUpdate` on a {class}`~schnetpack.dynamics.KarrasGrid` with `t_min: 0.0003333333333333333` ($\sigma=0.01$ Å) and `rho: 5.0`, `n_steps: [64]` |

The five entries of an experiment file that carry these settings (`generative:`,
`data.batch_transforms`, `task.outputs`, `model.output_modules`, `sample:`) are
explained on
[Generative models](../design/generative.md#one-variable-defined-once).

## Variables that ship

A {class}`~schnetpack.generative.Variable` takes `name`, `view`, `per` (`"atom"` or
`"structure"`), `noising`, `parametrization`, `output_key` and an optional `weight`.
The combinations that ship:

| Variable | View | Noising | Parametrization | Head | Loss weight | Update |
|---|---|---|---|---|---|---|
| positions of a molecule | the batch key `_positions` | {class}`~schnetpack.generative.GaussianInterpolant` | eps, score, x0, velocity or pseudo force | {class}`~schnetpack.model.AtomwiseVector` | optional | any |
| positions of a molecule, with a coupling that re-pairs or a prior that is not an isotropic Gaussian | the batch key `_positions` | {class}`~schnetpack.generative.Interpolant` | velocity, x0 or pseudo force | {class}`~schnetpack.model.AtomwiseVector` | optional | ODE (velocity, x0), redraw |
| atom types, masked | the batch key `_atomic_numbers` | {class}`~schnetpack.generative.MaskNoising` | {class}`~schnetpack.generative.LogitsParametrization` | {class}`~schnetpack.model.Atomwise` per atom | {class}`~schnetpack.generative.MaskedTypeWeight` | ancestral |
| atom types, redrawn | the batch key `_atomic_numbers` | {class}`~schnetpack.generative.CategoricalNoising` | {class}`~schnetpack.generative.CategoricalParametrization` | {class}`~schnetpack.model.Atomwise` per atom | optional | ancestral |
| positions of a crystal | {class}`~schnetpack.generative.PeriodicPositions` | {class}`~schnetpack.generative.PeriodicGaussianInterpolant` | eps, score or x0 | {class}`~schnetpack.model.AtomwiseVector` | optional | any |
| positions of a crystal, flow matching | {class}`~schnetpack.generative.PeriodicPositions` | {class}`~schnetpack.generative.PeriodicInterpolant` | velocity or x0 | {class}`~schnetpack.model.AtomwiseVector` | optional | ODE, redraw |
| cell, any representation | {class}`~schnetpack.generative.CellParameters` | {class}`~schnetpack.generative.GaussianInterpolant` on {class}`~schnetpack.generative.VPCosine` | {class}`~schnetpack.generative.X0Parametrization` | {class}`~schnetpack.model.PairwiseTensor`, then {class}`~schnetpack.model.CellDeformation` | {class}`~schnetpack.generative.SNRWeight` | ancestral |
| cell, SO3net with `lmax >= 2` | {class}`~schnetpack.generative.CellParameters` | as above | {class}`~schnetpack.generative.X0Parametrization` | {class}`~schnetpack.model.AtomwiseTensor`, then {class}`~schnetpack.model.CellDeformation` | {class}`~schnetpack.generative.SNRWeight` | ancestral |

- A batch key as `view` stands for its {class}`~schnetpack.generative.KeyView`.
  {class}`~schnetpack.generative.PeriodicPositions` writes the positions wrapped into the
  cell. {class}`~schnetpack.generative.CellParameters` holds the cell as six
  standardized parameters; its arguments `length`, `angle`, `var_length` and
  `var_angle` come from {func}`~schnetpack.utils.cell.cell_statistics`, and the
  variances are divided by `shrink` (default 64).
- The type head is an {class}`~schnetpack.model.Atomwise` with `aggregation_mode=None`,
  `n_out` equal to the parametrization's `n_classes` (default 101) and
  `per_atom_output_key` equal to its `output_key`. The class index is the atomic
  number. A masked atom has the type 0 ({data}`~schnetpack.generative.MASK`).
- {class}`~schnetpack.model.PairwiseTensor` reads the strain from the directions
  between neighbors and needs scalar features only.
  {class}`~schnetpack.model.AtomwiseTensor` reads it from $l=2$ features. Both start at
  zero, so an untrained model returns the cell it was given.
  {class}`~schnetpack.model.CellDeformation` takes the cell's view, `strain_key` and
  `output_key`. With a `schedule` it multiplies the strain by $b(t)$ and reads the time
  under `time_key` (default `t`).
- The cell's prior is a
  `GaussianPrior(std=1.0, centered=False, key=<a key the batch does not hold>, per="structure", dim=6)`.
- With several variables the cell comes first in `Diffuse` and in the sampler's
  `start`; the reason is on
  [Generative models](../design/generative.md#conventions).

Theory: [several variables §4 and §5](../generative/theory/variables.md#4-atom-types).

## Noising, schedule, prior and coupling

| Slot | Symbol | Classes | Theory |
|---|---|---|---|
| noising | $x_t$ | {class}`~schnetpack.generative.Interpolant`, {class}`~schnetpack.generative.GaussianInterpolant`, {class}`~schnetpack.generative.PeriodicGaussianInterpolant`, {class}`~schnetpack.generative.PeriodicInterpolant`, {class}`~schnetpack.generative.MaskNoising`, {class}`~schnetpack.generative.CategoricalNoising` | [noising](../generative/theory/noising.md); [variables §4.1](../generative/theory/variables.md#41-masking), [§5.4](../generative/theory/variables.md#54-periodic-positions) |
| schedule | $a(t)$, $b(t)$ | {class}`~schnetpack.generative.FlowMatching`, {class}`~schnetpack.generative.VP`, {class}`~schnetpack.generative.VPCosine`, {class}`~schnetpack.generative.VPFlowMatching`, {class}`~schnetpack.generative.VE`, {class}`~schnetpack.generative.VELinear`, {class}`~schnetpack.generative.GeometricSNR`, {class}`~schnetpack.generative.InverseSigmoidSNR`, {class}`~schnetpack.generative.LinearNoiseSNR` | [schedules](../generative/theory/schedules.md) |
| prior | $\rho_1$ | {class}`~schnetpack.generative.GaussianPrior`, {class}`~schnetpack.generative.HarmonicPrior`, {class}`~schnetpack.generative.UniformCellPrior`, {class}`~schnetpack.generative.MaskPrior`, {class}`~schnetpack.generative.CategoricalPrior` | [noising §2](../generative/theory/noising.md#2-interpolant) |
| coupling | $\nu$ | {class}`~schnetpack.generative.IdentityCoupling` (default), {class}`~schnetpack.generative.PermutationCoupling`, {class}`~schnetpack.generative.OTCoupling`, {class}`~schnetpack.generative.BatchOTCoupling`, {class}`~schnetpack.generative.PCVarianceCoupling` | [noising §2](../generative/theory/noising.md#2-interpolant) |

The formulas of the schedules are in the
[summary of the schedules](../generative/theory/schedules.md#3-summary) and, for the
three classes given by a signal-to-noise ratio, in
[schedules §2.4](../generative/theory/schedules.md#24-schedules-from-a-signal-to-noise-profile).
All but `FlowMatching` are *Gaussian schedules*: they define a noise level $\sigma(t)$.

Which parts go together:

- {class}`~schnetpack.generative.GaussianInterpolant` takes a Gaussian schedule and a
  Gaussian prior whose `std` is the schedule's `sigma_max`; without a prior it makes
  that one. Its coupling is always `IdentityCoupling`.
- {class}`~schnetpack.generative.Interpolant` takes any schedule, prior (default: a
  unit `GaussianPrior`) and coupling.
- A coupling that pairs data and prior by their values (`PermutationCoupling`,
  `OTCoupling`, `BatchOTCoupling`, `PCVarianceCoupling`) and a prior that is not an
  isotropic Gaussian (`HarmonicPrior`) need the plain `Interpolant` with a velocity, x0
  or pseudo-force head.
- {class}`~schnetpack.generative.PeriodicGaussianInterpolant` takes a schedule with
  $a=1$ (`VE`, `VELinear`, an SNR schedule with `variance="exploding"`), `n_images=3`
  and `center_target=False`. {class}`~schnetpack.generative.PeriodicInterpolant` takes
  a schedule with $a+b=1$ (`FlowMatching`) and `center_target=False`. Sampling of both
  starts from `UniformCellPrior`, which reads the cell.
- {class}`~schnetpack.generative.MaskNoising` takes a schedule whose $a(t)$ is the
  probability that an atom keeps its type. Sampling starts from `MaskPrior`: every atom
  masked.
- {class}`~schnetpack.generative.CategoricalNoising` takes the same kind of schedule
  and `base`, one probability per class. An atom that does not keep its type gets one
  drawn from `base`, and sampling starts from `CategoricalPrior(base)`. The default
  `base` is {func}`~schnetpack.generative.uniform_base`: uniform over 101 classes
  without the type 0.
- {class}`~schnetpack.generative.GaussianPrior` takes `std=1.0`, `centered=True`,
  `segment_key`, `key`, `per` and `dim`. A centered prior needs centered data
  ({class}`~schnetpack.transform.SubtractCenterOfGeometry`); a variable with one row
  per structure needs `centered=False`.
- {class}`~schnetpack.generative.HarmonicPrior` takes `alpha=1.0`, `edge_keys` (default:
  the neighbor list's `_idx_i`, `_idx_j`) and `dim=3`. It draws positions that keep
  neighbors close, so the batch must hold a neighbor list before the prior is drawn.
  Its draws are centered.
- {class}`~schnetpack.generative.OTCoupling` runs on one structure, so with it
  `Diffuse` stands among the dataset's transforms.
  {class}`~schnetpack.generative.BatchOTCoupling` runs on a collated batch; with
  `Diffuse(group_keys=["_idx_m"])` it reassigns over all atoms of a molecule instead of
  within each element, and with `minibatch=True` molecules of equal size also exchange
  their prior draws. `PCVarianceCoupling` needs `Diffuse(group_keys=None)`.
  `PermutationCoupling` and the two OT couplings need SciPy.

## Parametrizations, time input and loss weights

The parametrization fixes what the head is fit to and which updates can sample it.
With the [update table](#updates) this is the statement of which noising,
parametrization and update work together.

| Parametrization | Head predicts | Needs | Updates |
|---|---|---|---|
| {class}`~schnetpack.generative.EpsParametrization` | the noise $\epsilon$ | a Gaussian interpolant | all |
| {class}`~schnetpack.generative.ScoreParametrization` | the score | a Gaussian interpolant | all |
| {class}`~schnetpack.generative.X0Parametrization` | the clean value $x_0$ | any interpolant | ODE and redraw; SDE and ancestral on a Gaussian interpolant |
| {class}`~schnetpack.generative.VelocityParametrization` | the velocity | any interpolant | ODE and redraw; SDE and ancestral on a Gaussian interpolant |
| {class}`~schnetpack.generative.PseudoForceParametrization` | $F=2(x_0-x_t)$ | any interpolant | {class}`~schnetpack.dynamics.DirectDenoising`; redraw on any interpolant; the other updates on a Gaussian interpolant |
| {class}`~schnetpack.generative.LogitsParametrization` | logits of the clean atom type, `n_classes=101` | `MaskNoising` | ancestral (unmasking) |
| {class}`~schnetpack.generative.CategoricalParametrization` | logits of the clean atom type, `n_classes=101` | `CategoricalNoising` | ancestral (the categorical posterior) |

Theory: [parametrizations §2](../generative/theory/parametrizations.md#2-hierarchy).

**Time input.** A time-aware model reads the time per atom from the batch, under `t`
for a shared time and under `t_<name>` with one time per variable. A time-agnostic
model, such as a pseudo-force model for `DirectDenoising`, has none
([time §2](../generative/theory/time.md#2-time-agnostic-models)).

| Module | Where it goes | Seen by | Arguments |
|---|---|---|---|
| {class}`~schnetpack.model.TimeConditioning` | `model.output_modules`, before the heads | the heads that read the scalar features | `n_atom_basis`, `condition_key="t"` |
| {class}`~schnetpack.nn.TimeEmbedding` | `electronic_embeddings` of SchNet, PaiNN or SO3net | the interactions and every head | `num_features`, `key="t"` |

**Loss weight.** The variable's `weight` is the $w(t)$ of
[parametrizations §7](../generative/theory/parametrizations.md#7-loss-weighting).

| Weight | Value per row | Use |
|---|---|---|
| none | 1 | noise heads, whose target has unit size at every time |
| {class}`~schnetpack.generative.SNRWeight` | $a^2/\sigma^2$, at most `max_weight` (default: no bound) | x0 heads, which then have the loss of a noise head; with `max_weight=1.0` on a variance-exploding schedule the weight $\min(1,1/\sigma^2)$ of a pseudo-force head |
| {class}`~schnetpack.generative.MaskedTypeWeight` | 0 on revealed atoms; $-a'(t)/\big(T\,(1-a(t))\big)+\lambda_{\mathrm{ce}}$ on masked ones, with `n_steps=1000` ($T$) and `lambda_ce=0.005` | masked atom types; on `FlowMatching` the first term is $1/(T\,t)$, and the schedule's `t_min` is set to $1/T$ |

{class}`~schnetpack.generative.VariableOutput` takes `variable`, `loss_weight=1.0` and
`metrics`; how it forms the loss is on
[Generative models](../design/generative.md#the-loss).

**Diffuse.** {class}`~schnetpack.generative.Diffuse` noises every variable and writes
the labels, weights and times ([Batch keys and units](batch_keys.md)). Where it goes:

- In a config, `Diffuse` needs `_convert_: all`, because OmegaConf cannot hold a
  `Variable`.
- `Diffuse` does not center the structure. With a centered prior,
  {class}`~schnetpack.transform.SubtractCenterOfGeometry` stands among the dataset's
  transforms.
- A neighbor list has to see the noisy structure.
  {class}`~schnetpack.transform.AllToAllNeighborList` does not depend on the positions
  and can stay among the dataset's transforms. A neighbor list with a cutoff goes after
  `Diffuse`, as {class}`~schnetpack.transform.BatchCutoffNeighborList` among the batch
  transforms.
- With `data.cache=true` the dataset's transforms run once, when the cache is made, so
  `Diffuse` stands among `data.batch_transforms`, where it draws new noise for every
  batch. Padding rows get weight 0.
- `context_key` names a boolean batch entry per atom that marks context atoms, such as
  a pocket or a fragment. These atoms keep their clean value and get loss weight 0, so
  the model learns to generate the rest around them. It applies to per-atom variables.
  Only the generated atoms get a prior draw, and a coupling pairs them among
  themselves. With a centered prior, `Diffuse` first shifts the structure so that the
  clean centre of the generated atoms is the origin; their noised centre stays there
  on every schedule.
- At sampling the hook {class}`~schnetpack.dynamics.FreezeScaffold` holds the context
  at its reference values, and the prior takes
  `GaussianPrior(fixed_key=properties.fixed_atoms)`: it draws only the free atoms and
  centres the start and every step's noise over them. Give the reference in the frame
  where the origin is the centre the generated atoms should have, for example the
  pocket shifted by minus the centre of its binding site.

## Training times

`Diffuse` draws one time per structure from its `t_sampler`. Without one, the time is
uniform on the range that all schedules cover. The densities are stated in $t$; the
noise levels follow from the schedule. Theory:
[time §4](../generative/theory/time.md#4-training-times).

### Fixed densities

| Class | Density | Arguments |
|---|---|---|
| {class}`~schnetpack.generative.UniformTimes` | uniform in $t$ | `process`, `t_min`, `t_max` |
| {class}`~schnetpack.generative.NormalTimes` | $t\sim\mathcal N(m,s^2)$, truncated to $[t_{\min},t_{\max}]$ | `process`, `mean`, `std`, `t_min`, `t_max` |
| {class}`~schnetpack.generative.LogNormalTimes` | $\ln t\sim\mathcal N(m,s^2)$, truncated | `process`, `mean`, `std`, `t_min`, `t_max` |

`process` is the variable's noising; `t_min` and `t_max` default to its schedule's.
On a schedule with $\sigma=\sigma_{\max}t$ (`VELinear`), `LogNormalTimes` is the
log-normal noise density of EDM (Karras et al. 2022): $\ln\sigma\sim\mathcal N(m,s^2)$
is `mean` $=m-\ln\sigma_{\max}$ and `std` $=s$. The preset's $(m,s)=(-0.7,1.2)$ at
$\sigma_{\max}=30$ Å is `mean: -4.101197327`. On `VE`, where $\ln\sigma$ is affine in
$t$, `NormalTimes` is a log-normal density in $\sigma$.

### AdaptiveTimes and the `adapt_times` callback

{class}`~schnetpack.generative.AdaptiveTimes` is a density that training sets. It is
constant in each of `n_bins` equal bins of the noise axis

$$
u(t)=\ln\frac{b(t)}{a(t)},
$$

the log of the noise-to-signal ratio: $\ln t$ on `VELinear`, $\ln\sigma$ up to a
constant on every variance-exploding schedule, the logit of $t$ in flow matching.

| Argument | Default | Meaning |
|---|---|---|
| `process` | | the noising whose schedule gives the axis |
| `n_bins` | 32 | bins of the axis |
| `t_min`, `t_max` | the schedule's | ends of the axis. The ratio must be finite and above 0 at both: a schedule with $\sigma(t_{\min})=0$, such as `VELinear(t_min=0.0)`, needs a `t_min` above it, e.g. the `t_min` of the sampling grid, and one with $a(t_{\max})=0$ needs a `t_max` below it |
| `mean`, `std` | `None`, 1.0 | start from the normal density on the axis with this mean and standard deviation; without `mean`, from the uniform one |

The callback {class}`~schnetpack.lightning.AdaptTimes` sets the density after every
validation pass. `+callbacks=adapt_times` adds it; its keys
(`configs/callbacks/adapt_times.yaml`):

| Key | Default | Meaning |
|---|---|---|
| `rule` | `sym` | how a bin's probability follows from the validation loss: `gap`, `sym`, `half`, `loss` or `progress` |
| `floor` | 0.1 | share of the probability spread evenly over the axis |
| `fit` | `null` | `normal`: replace the rule's density by the normal density on the axis with its mean and spread |

The density goes into the `t_sampler` of `Diffuse`, for the preset
`data.batch_transforms.0.t_sampler._target_=schnetpack.generative.AdaptiveTimes` with
`+data.batch_transforms.0.t_sampler.t_min=` the grid's `t_min`.

With this callback, validation and testing draw one time per structure in equal steps
of the axis, so every bin gets the same number of structures. With the data module's
`val_seed` (default 0) the noise is the same in every pass. The callback measures, per
bin $k$:

- $L_k$: the network's loss;
- $B_k$: the loss of the best linear model of the bin,
  $\hat y=(c_0+c_1d)(x_t-\bar x)$;
- $P_k$: the mean square of the label;
- $w_k$: the square root of the noise's share in the spread of $x_t$, between 0 and 1.

What they measure is on
[Generative models](../design/generative.md#timesampler). The rules are written for a
noise label and give each bin a value $s_k$:

| Rule | $s_k$ | Draws go where |
|---|---|---|
| `gap` | $w_k(B_k-L_k)/P_k$ | the network is ahead of the linear model |
| `sym` | $w_k\min(\lvert B_k-L_k\rvert,P_k)/P_k$ | the network is ahead of the linear model or behind it, which is an error that can certainly be removed |
| `half` | $w_kL_k(1-L_k/B_k)/P_k$ | the network is ahead and still has an error |
| `loss` | $L_k/P_k$ | the loss is high |
| `progress` | $w_k$ times the decrease of $L_k$ per factor $e$ of validation passes, over the last half of the passes, divided by $P_k$ | the loss still falls |

Negative values are set to 0, and the values of several outputs are added. With $T$ the
integral of $s$ over the axis, $K$ the number of bins, $f$ the `floor` and $q=0.005$
(`AdaptTimes.QUIET`), the bin probabilities are

$$
\rho=(1-f)\,\frac{T}{T+q},\qquad p_k=\rho\,\frac{s_k}{\sum_j s_j}+\frac{1-\rho}{K}.
$$

A pass with a loss that is not finite leaves the density as it is.

In tests on one variable (the positions of small QM9 molecules, up to three seeds, runs
not converged), rule `gap` reached the validity of the hand-tuned log-normal on a
variance-exploding and on a variance-preserving schedule with no setting changed
between them, and rule `loss` and uniform times stayed clearly below. The statement
covers rule `gap`, not the default `sym`.

**Output.** Every pass appends one JSON line to `time_sampler.jsonl` in the run folder:
`epoch`, `step`, `t` (the bin centres), `variables`, per output and bin `losses`,
`baseline`, `power`, `spread`, `rows` and `weight`, and the new `probs`. The density is
saved in the checkpoint, so a continued run goes on with it.

**Limits.**

- `AdaptTimes` needs exactly one `Diffuse` among the data module's batch transforms,
  with an `AdaptiveTimes` as its `t_sampler`, and one shared time for all variables.
- Only heads with a squared error are binned. A variable with a loss of its own (atom
  types) is refused.
- An output of the task that trains no variable of the `Diffuse` is refused.
- The validation set has to fill every bin: a bin without rows gets only the share
  spread evenly over the axis.

### One time per variable

A time sampler that returns one column per variable gives each variable its own time.

| Class | Times | Arguments |
|---|---|---|
| {class}`~schnetpack.generative.IndependentTimes` | each variable from its own sampler, independently | `samplers`, one per variable, in the order of `Diffuse`'s variables |

The model then reads `t_<name>`, and the sampler takes one grid per variable
(`sample.grids`); the three changes are listed under
[Conventions](../design/generative.md#conventions), a config is on
[Conditional generation, atom types and crystals](../examples/conditional_generation.md).
`AdaptTimes` and `LossPerTime` work on a shared time only. Theory:
[time §5](../generative/theory/time.md#5-one-time-per-variable).

## Callbacks of generative training

Added to the default callbacks with `+callbacks=<name>`
([Reference: Training](training.md)). The callback `adapt_times` is described
[above](#adaptivetimes-and-the-adapt_times-callback).

| Name | Class | Keys (defaults) | Logs | Writes |
|---|---|---|---|---|
| `loss_per_time` | {class}`~schnetpack.lightning.LossPerTime` | `n_bins: 32`, `t_min: 1e-3`, `t_max: 1.0`, `even_times: false` | a figure of the loss over $t$ per validation pass, to TensorBoard (under Images) or Weights & Biases | `loss_per_time.jsonl` |
| `sample_validity` | {class}`~schnetpack.lightning.SampleValidity` | `every_n_epochs: 100`, `n_samples: 1000`, `n_steps: null`, `seed: 0` | `validity_<n>steps`, `uniqueness_<n>steps` | |

`loss_per_time`
: After every validation pass, the loss of every generative output in `n_bins` bins of
  the noise axis $u$ from `t_min` to `t_max`, with the baseline, power and spread of
  each bin as defined above. Rows outside the axis are left out. With
  `even_times: true`, validation and testing draw their times in equal steps of the
  axis instead of from the training density. With `even_times: false`, the bins
  weighted by their rows give back `val_loss`. A line of `loss_per_time.jsonl` holds
  `epoch`, `step`, `t`, `variables`, `losses`, `baseline`, `power`, `spread` and
  `rows`. The figure needs matplotlib. The limits are those of `AdaptTimes`, except
  that any time sampler serves.

`sample_validity`
: After the validation of every `every_n_epochs` epochs, samples `n_samples` molecules
  per entry of `n_steps` (default: the run's `sample.n_steps`) and scores them as
  `spk evaluate` does. It samples with the settings of `spk sample` and the run's
  `sample:` block, from the compositions of the validation split, with the model as
  validation sees it (the averaged weights, if there are any). `seed` gives the same
  compositions and noise at every evaluation. It needs RDKit and scores molecules only.

## spk sample

```bash
spk sample model_dir=<model folder or run folder>
```

Samples structures with a generative model and writes one ASE db per number of steps.
The model folder must hold a `generative:` block, which `spk train` saves with every
generative model. The model runs on the GPU when there is one. The config file is
`configs/sample.yaml`. The settings under `sample:` come from three places, each over
the one before:

1. the `sample:` block of `configs/sample.yaml`;
2. the model's saved `sample:` block, from its experiment;
3. the `sample.*` keys of the command line.

| Key | Default | Meaning |
|---|---|---|
| `model_dir` | `???` | a model folder, or a run folder of `spk train` (its `best_model` is used) |
| `db` | `null` | an ASE db whose compositions (atom types and numbers of atoms) are sampled; default: the run's test split |
| `data_dir` | `null` | the folder of the run's data, if it moved since training |
| `out` | `null` | default: `<run>/samples` for a run folder, `./samples` for a model folder |
| `sample.n_samples` | `1000` | structures per db |
| `sample.n_steps` | `[100]` | numbers of steps; one db per entry |
| `sample.batch_size` | `1000` | structures per model call |
| `sample.seed` | `null` | default: the run's training seed; required for a model folder |
| `sample.compile` | `false` | run the model as one compiled graph ([Reference: Dynamics](dynamics.md)) |
| `sample.condition` | `null` | values written into every structure, by batch key, see [Conditioning and guidance](#conditioning-and-guidance) |
| `sample.cfg_scale` | `0.0` | scale of the classifier-free guidance |
| `sample.updates` | `{positions: AncestralUpdate}` | one [update](#updates) per variable of the `generative:` block, by its key, each a partial Hydra target (`_partial_: true`) with a `guidance:` list. The variables are drawn from their priors in this order |
| `sample.grid` | `KarrasGrid` with `t_min: 1e-3`, `rho: 7.0` | the [time grid](#time-grids) of all variables |
| `sample.grids` | `null` | one grid per variable, by its key, in place of `sample.grid` |
| `sample.structure_transforms` | `[AllToAllNeighborList, CastTo32]` | transforms of every batch of compositions; all pairs suit a model whose cutoff spans the molecule |

**Writes** `<out>/steps<N>_seed<S>.db` for every `N` in `sample.n_steps`. A row is one
structure with its atomic numbers, positions, cell and periodic boundary conditions.
The metadata of the db (`ase.db.connect(path).metadata`) holds:

| Entry | Content |
|---|---|
| `model` | the path of the model |
| `n_samples`, `n_steps`, `seed`, `batch_size`, `compile` | as used for this db |
| `seconds`, `seconds_first_batch` | the sampling time of all batches and of the first, which includes the compilation when `compile` is on |
| `gpu` | the GPU's name, or `cpu` |
| `sample` | the settings used |
| `variables` | the `generative:` entries of the sampled variables |

**Limits.**

- A model folder has neither a split nor a seed: give `db=` and `sample.seed=`.
- The compositions come from `db=` or the test split
  ({class}`~schnetpack.dynamics.DatasetStructures`). Drawing them from statistics
  ({class}`~schnetpack.dynamics.StatisticsStructures`) is Python only.
- The neighbor list is built once, by `sample.structure_transforms`, before the priors
  are drawn. A model with a cutoff neighbor list or a moving cell needs it rebuilt at
  every model call, which is Python only (`FieldCalculator(neighbor_list=...)`).
- An update takes guidance terms. Hooks and Langevin correctors are Python only.
- The command runs the {class}`~schnetpack.dynamics.Sampler`, not
  [`DirectDenoising`](#directdenoising).

## Sampler settings

A {class}`~schnetpack.dynamics.Sampler` takes:

| Argument | Meaning |
|---|---|
| `calculator` | a {class}`~schnetpack.dynamics.FieldCalculator`: calls the model once per stage, with the current time. It takes `cfg_scale`, `condition_keys` and the arguments of every calculator, `neighbor_list`, `device`, `dtype` and `compile` ([Reference: Dynamics](dynamics.md)) |
| `updates` | one update per variable; the new values are written in this order |
| `start` | the variables, in the order their priors are drawn |
| `grid` | one {class}`~schnetpack.dynamics.TimeGrid` for all variables, or a dict of one per variable by its name; default: a `UniformGrid` from the smallest `t_max` to the largest `t_min` of the schedules |
| `structures` | the provider of the starting structures |
| `hooks` | run around every step |
| `correctors`, `corrector_steps` | {class}`~schnetpack.dynamics.LangevinCorrector` objects, each run `corrector_steps` times (default 1) after every step |

`sample(n_samples, n_steps)` draws the starting structures and every variable from its
prior and runs the grid. `sample_batches(n_samples, n_steps, batch_size)` yields one
finished batch after another. `run(batch, n_steps)` runs the grid on given structures
whose variables are at the grid's first time.

### Updates

| Update | Steps on | Needs | Arguments |
|---|---|---|---|
| {class}`~schnetpack.dynamics.SDEUpdate` | the score | a Gaussian interpolant | `eta2=1.0`: 1 the reverse SDE, 0 the probability-flow ODE; `integrator` |
| {class}`~schnetpack.dynamics.ODEUpdate` | the velocity | an interpolant; a Gaussian one unless the head is a velocity or x0 head | `integrator` |
| {class}`~schnetpack.dynamics.AncestralUpdate` | the denoised $x_0$, or the type probabilities $p(z_0\mid z_t)$ | a Gaussian interpolant (the exact posterior), `MaskNoising` (unmasking) or `CategoricalNoising` (the categorical posterior) | `noise="posterior"` or `"reverse_diffusion"`, Gaussian only; `excluded`: atom types never drawn, masked types only |
| {class}`~schnetpack.dynamics.RedrawUpdate` | the denoised $x_0$ | any interpolant | `rate`: how fast the implied prior draw is renewed; 0 adds no noise |
| {class}`~schnetpack.dynamics.LangevinCorrector` | the score, at a fixed time | a Gaussian interpolant | `snr=0.16`, which sets the step size. A corrector, not an update: it goes into `correctors`, for a variable that also has an update, and every round is one more model call per step |

Every update takes `guidance`, a list of terms added to the field it steps on. With
several variables, the stages of all updates must fall at the same times; the sampler
checks this when it is built. The `eta2` of `SDEUpdate` is the $\gamma^2$ of
[generation §2.2](../generative/theory/generation.md#22-sde-sampling). Theory:
[several variables §3.1](../generative/theory/variables.md#31-updates).

In `sample.updates` an update is a partial Hydra target. The probability-flow ODE with
Heun steps in place of the default ancestral update:

```bash
spk sample model_dir=<run folder> \
    sample.updates.positions._target_=schnetpack.dynamics.SDEUpdate \
    +sample.updates.positions.eta2=0.0 \
    '+sample.updates.positions.integrator={_target_: schnetpack.dynamics.Heun}'
```

### Integrators

`SDEUpdate` and `ODEUpdate` take an `integrator`.

| Integrator | Model calls per step | Step |
|---|---|---|
| {class}`~schnetpack.dynamics.Euler` (default) | 1 | $x\leftarrow x+d_0\,\Delta t$; with the update's noise, Euler–Maruyama |
| {class}`~schnetpack.dynamics.Heun` | 2 | the Euler point at the next time, then $x\leftarrow x+\tfrac12(d_0+d_1)\,\Delta t$; without noise the sampler of EDM |

With `Heun` on the positions and masked atom types beside them, the second model call
of a step already sees the types revealed in that step, so the joint step is first
order ([variables §3.5](../generative/theory/variables.md#35-order-of-accuracy)).
Theory: [generation §2.1](../generative/theory/generation.md#21-ode-sampling).

### Time grids

A grid built for `n_steps` has `n_steps + 1` times.

| Grid | Times | Arguments |
|---|---|---|
| {class}`~schnetpack.dynamics.UniformGrid` | evenly spaced from `t_start` to `t_end` | `t_start=1.0`, `t_end=0.0` |
| {class}`~schnetpack.dynamics.KarrasGrid` | `n_steps` times evenly spaced in $t^{1/\rho}$ from `t_start` down to `t_min`, then `t_end`: the steps get shorter toward the clean end | `t_min`, `rho=7.0`, `t_start=1.0`, `t_end=0.0` |
| {class}`~schnetpack.dynamics.ListGrid` | a table of times, interpolated linearly over the fraction of the steps taken | `times` |

On a schedule with $\sigma=\sigma_{\max}t$, `KarrasGrid` is the noise-level grid of
Karras et al. (2022). A masked variable must be sampled down to its schedule's `t_min`,
or some atoms stay masked; the sampler refuses a grid that ends above it. Theory:
[generation §2.3](../generative/theory/generation.md#23-time-grid).

### Starting structures

{class}`~schnetpack.dynamics.DatasetStructures` and
{class}`~schnetpack.dynamics.StatisticsStructures` are listed in
[Reference: Dynamics](dynamics.md). For generation:
`StatisticsStructures.from_dataset(dataset, atom_types=False)` draws no types, for a
model that generates them, and `pbc=True` gives periodic structures without a cell, for
a model that generates it. `StatisticsStructures` runs no transforms, so the calculator
builds the neighbor list (`FieldCalculator(model, neighbor_list=...)`).

### Partial denoising

A grid with `t_start` below 1 refines given structures: noise them to `t_start`, then
run the rest of the grid. Here `positions` is the model's variable and `structures` a
`DatasetStructures` with centered structures and a neighbor list:

```python
t_start = 0.1  # sigma = 3 Å on sigma = 30 t
batch = structures(16)
x_t = positions.noising.perturb(positions.read(batch), t=torch.tensor(t_start), batch=batch)[0]
batch = positions.write(batch, x_t)
sampler = Sampler(
    FieldCalculator(model), [AncestralUpdate(positions)], start=[positions],
    grid=KarrasGrid(t_min=0.01 / 30.0, rho=5.0, t_start=t_start),
)
batch = sampler.run(batch, n_steps=32)
```

### DirectDenoising

{class}`~schnetpack.dynamics.DirectDenoising` generates without a time grid, with a
time-agnostic pseudo-force model. It repeats $x\leftarrow x+\tfrac12F(x)$ until the
largest pseudo force is below `fmax` (in Å) or `n_steps` are done
([generation §1](../generative/theory/generation.md#1-optimization)). The calculator
shows the model the time 0 and reads the head under `force_key`, the variable's
`output_key`. Without a `prior`, the given structures are relaxed as they are. Its
other settings are those of the optimizers in [Reference: Dynamics](dynamics.md). Here
`model` is a pseudo-force model and `positions` its variable, with the head
`pseudo_force_pred`:

```python
denoiser = DirectDenoising(
    ForceCalculator(model, kind="pseudo", force_key="pseudo_force_pred"),
    structures=structures,
    prior=positions.noising.sampling_prior(),
    fmax=0.01,
)
batch = denoiser.sample(n_samples=500, n_steps=64)
```

## Conditioning and guidance

| Way | Needs | Acts in |
|---|---|---|
| classifier-free guidance | one model trained with a condition that is dropped for a share of the training structures | the calculator, which mixes the conditional and the unconditional head |
| classifier guidance | a second model that predicts the property on noised structures | a guidance term on an update, added to the field it steps on |

| Class | Where it goes | Arguments |
|---|---|---|
| {class}`~schnetpack.nn.ConditionEmbedding` | `electronic_embeddings` of SchNet, PaiNN or SO3net | `property_key`, `num_features`, `mean=0.0`, `std=1.0`: mean and standard deviation of the condition over the training data. One scalar per structure; NaN means no condition |
| {class}`~schnetpack.generative.DropCondition` | `data.batch_transforms` | `key`, `p`: the condition of a structure is replaced by NaN with probability `p` |
| {class}`~schnetpack.dynamics.FieldCalculator` | the sampler's calculator | `cfg_scale=0.0`, `condition_keys=()` |
| {class}`~schnetpack.dynamics.ClassifierGuidance` | the `guidance` list of an update | `model`, `output_key`, `target_key`, `weight=1.0` |

**Classifier-free guidance.** With a `cfg_scale` $w$ other than 0, the calculator calls
the model a second time with the conditions set to NaN and mixes every head of the two
calls with the weights $1+w$ and $-w$, the formula of
[generation §3.3](../generative/theory/generation.md#33-classifier-free-guidance).
The two weights add up to 1, so an eps, score, x0 or velocity head gives the same mix
after conversion. For the logits of masked atom types the mix is
$p_{\text{cond}}^{1+w}/p_{\text{uncond}}^{w}$, normalized. In `spk sample`:

- `sample.condition` holds values written into every structure, by batch key, e.g.
  `'sample.condition={gap: 4.8}'`. The command finds the model's conditions from its
  `ConditionEmbedding` modules and sets a condition that is not given to NaN.
- `sample.cfg_scale` is $w$. A value other than 0 on a model without a
  `ConditionEmbedding` is an error.

**Classifier guidance.** The update adds `weight` times the term of
{class}`~schnetpack.dynamics.ClassifierGuidance`
([generation §3.2](../generative/theory/generation.md#32-guidance)) to the field it
steps on, as it is. On the score of an `SDEUpdate` the weight is the guidance strength
over the variance of the likelihood, in one over the squared unit of the property. The
field of each update is the column "Steps on" of the [update table](#updates); the rule
for every kind of driver is on
[Dynamics, section Guidance](../design/dynamics.py#guidance). In `spk sample` the term
goes into the `guidance:` list of an entry of `sample.updates` and its target into
`sample.condition`; the property model it needs and the command are on
[Conditional generation, atom types and crystals](../examples/conditional_generation.md#a-target-property-from-a-second-model-classifier-guidance).

**Restraints and scaffolds.** {class}`~schnetpack.dynamics.HarmonicRestraint` is a
guidance term and {class}`~schnetpack.dynamics.FreezeScaffold` a hook; both are listed
in [Reference: Dynamics](dynamics.md).

## spk evaluate and metrics

```bash
spk evaluate 'dbs=<run>/samples/*.db'
```

Scores generated structures with the metrics of
{mod}`schnetpack.generative.validation`. A db whose first structure is periodic is
scored as crystals, any other as molecules. Patterns are expanded by the command; quote
them so that the shell leaves them alone. The config file is `configs/evaluate.yaml`.

| Scored | Needs |
|---|---|
| molecules | RDKit: `pip install "schnetpack[rdkit]"` |
| {func}`~schnetpack.generative.posebusters_valid` | also PoseBusters: `pip install posebusters` |
| crystals | pymatgen and SMACT: `pip install "schnetpack[crystals]"` |

### Metrics

| Metric | Per | Function | `spk evaluate` |
|---|---|---|---|
| **Molecules** | | | |
| validity: RDKit assigns bonds at charge 0, no atom keeps a radical electron, one fragment | molecule | {func}`~schnetpack.generative.molecule_smiles` (None if invalid) | yes |
| uniqueness: share of distinct canonical SMILES among the valid molecules | set | {func}`~schnetpack.generative.uniqueness` | yes |
| novelty: share of the valid molecules whose SMILES is not among known ones | set | {func}`~schnetpack.generative.novelty` | Python only |
| PoseBusters checks of the molecule with RDKit's bonds | molecule | {func}`~schnetpack.generative.posebusters_valid` | Python only |
| diversity: mean Tanimoto similarity of all pairs of valid molecules (low is diverse) | set | {func}`~schnetpack.generative.mean_tanimoto_similarity` | Python only |
| elongation: the largest distance between two atoms | molecule | {func}`~schnetpack.generative.elongation` | Python only |
| Jensen-Shannon divergence between two distributions of a property, e.g. the elongation | set | {func}`~schnetpack.generative.js_divergence` | Python only |
| **Crystals** | | | |
| structural validity: no two atoms closer than 0.5 Å, a cell volume of at least 0.1 Å³ | crystal | {func}`~schnetpack.generative.structure_valid` | yes |
| compositional validity: a charge-neutral assignment of oxidation states that respects the electronegativities (SMACT) | crystal | {func}`~schnetpack.generative.composition_valid` | yes |
| uniqueness: the first of each set of matching crystals | set | {func}`~schnetpack.generative.unique_crystals` | yes |
| novelty: no match among known crystals | set | {func}`~schnetpack.generative.novel_crystals` | with `known=` |
| relaxation: displacement of the atoms in a relaxation (RMSD) | crystal | {func}`~schnetpack.generative.relaxation_rmsd` | with `calculator=` |
| energy gap: energy per atom released in the relaxation; mean force on an atom before it | crystal | from the relaxation | with `calculator=` |
| near a minimum: moves less than `near_minimum_rmsd` and changes its energy by less than `near_minimum_energy` in the relaxation | set | from the above | with `calculator=` |
| crystal structure prediction: match rate and RMSE against the true crystal of each composition | crystal | {func}`~schnetpack.generative.match_rms` | with `truth=` |
| energy above the convex hull of reference phases | crystal | {func}`~schnetpack.generative.energy_above_hull`, {func}`~schnetpack.generative.hull_reference` | with `calculator=` and `hull=` |
| stability (at most `stable_below` above the hull) and S.U.N. (stable, unique and novel) | set | from the above | with `hull=` (S.U.N. also `known=`) |

The molecule metrics follow Hessmann et al., arXiv:2605.19050 (2026), the crystal
metrics MatterGen (Zeni et al., Nature 639, 624, 2025). Two crystals are the same if
{class}`~schnetpack.generative.DisorderedMatcher` fits them: it compares crystals of
one reduced formula with pymatgen's `StructureMatcher` and, failing that, lets elements
of similar radius and electronegativity share their sites, so that two orderings of one
alloy count as one structure. In Python, `unique_crystals` and `novel_crystals` take
any object with a `fit(structure, other)` method on pymatgen structures as `matcher`.

Notes on the functions:

- The metrics take ASE `Atoms`, e.g. the rows of a db of `spk sample` or the result of
  {func}`~schnetpack.interfaces.ase_interface.batch_to_atoms`.
- Novelty, uniqueness and diversity of molecules are computed over the valid molecules
  only. They are NaN when there are none (diversity: fewer than two). The diversity is
  quadratic in the number of molecules.
- {func}`~schnetpack.generative.js_divergence` is in bits, between 0 and 1, from
  histograms on 100 edges over the range of both samples.
- {func}`~schnetpack.generative.composition_valid` takes `oxidation_states`, SMACT's
  list of allowed states (`"icsd24"` by default; `"smact14"` is the one CDVAE's code
  used). {func}`~schnetpack.generative.structure_valid` takes `min_distance`.
- The reference of the hull has to hold every element as a phase of its own, and its
  energies have to come from the method that relaxed the crystals.

### Keys

| Key | Default | Meaning |
|---|---|---|
| `dbs` | `???` | an ASE db, a pattern, or a list of them |
| `timeout` | `5` | molecules: seconds RDKit may take to assign the bonds of one molecule, which otherwise counts as invalid; `0` is no limit |
| `known` | `null` | crystals: an ASE db of known crystals, for the novelty |
| `split` | `null` | crystals: a run's `split.npz`; only the train and validation rows of `known` count |
| `calculator` | `null` | crystals: a {class}`~schnetpack.dynamics.ForceCalculator` with a `stress_key`, as a Hydra target. The structurally valid crystals are relaxed with {class}`~schnetpack.dynamics.LBFGS` (`relax_cell=True`), cell and positions, before they are scored |
| `batch_size` | `256` | crystals relaxed together |
| `fmax` | `0.05` | eV/Å: a crystal counts as converged when its largest force, the cell's included, is below it |
| `steps` | `500` | step limit of a relaxation batch |
| `hull` | `null` | crystals: an ASE db of reference phases, with energies at the calculator's level of theory; needs `calculator` |
| `hull_energy` | `energy` | name of the total energy (eV) in the `hull` db |
| `stable_below` | `0.1` | eV per atom above the hull that still counts as stable |
| `near_minimum_rmsd` | `0.1` | Å: a relaxed crystal is near a minimum when it moved less than this |
| `near_minimum_energy` | `0.03` | eV per atom: and its energy changed by less than this, either way |
| `truth` | `null` | crystal structure prediction: an ASE db of the true crystals. Adds the match rate and RMSE |

`configs/evaluate.yaml` holds a `calculator` line with a neighbor list and a device;
the commands for crystals are on
[Conditional generation, atom types and crystals](../examples/conditional_generation.md).

### What it writes

`eval.json` next to each db, with one entry per db, named after it; a later run
replaces the entry of the same name. The command prints one line per db. With a
`calculator`, the relaxed crystals go to `relaxed/<db name>.db` beside the db, with
their energies before and after (`data["energy_generated"]`, `data["energy"]`), the
forces before (`data["forces_generated"]`, eV/Å), `converged` and `generated_id`, the
row of the generated crystal.

| Entry of `eval.json` | Molecules | Crystals |
|---|---|---|
| `n` | yes | yes |
| `n_valid`, `n_unique`, `validity`, `uniqueness`, `rdkit` (version) | yes | |
| `structure_validity`, `composition_validity`, `validity` (both), `uniqueness`, `scored` (`generated` or `relaxed`) | | yes |
| `novelty`, `novel_unique` | | with `known` |
| `n_compositions`, `match_rate`, `match_rmse` | | with `truth` |
| `n_relaxed`, `n_converged`, `rmsd` (mean, Å), `energy_gap` (mean energy per atom released, eV), `force_generated` (mean force on an atom before the relaxation, eV/Å), `near_minimum` (share) | | with `calculator` |
| `energy_above_hull` (mean, eV per atom), `stability` | | with `hull` |
| `sun` | | with `hull` and `known` |
| `pymatgen`, `smact` (versions) | | yes |
| `seconds` | yes | yes |

Every crystal share is of all crystals of the db: one that is structurally invalid,
before or after its relaxation, counts as neither unique, novel nor stable. With a
`calculator`, uniqueness, novelty and stability are those of the relaxed crystals.

**Crystal structure prediction.** Every generated row names its true crystal by
`source_idx`, its 0-based index in the `truth` db (ASE row id minus 1). A pair is
compared with pymatgen's `StructureMatcher` at DiffCSP's tolerances: 0.3 for the cell
lengths, 0.5 for the sites and 10 degrees. With one sample per composition, a pair is
compared only if both crystals are valid. With several, only the samples have to be
valid; the composition matches if one of them does, at the smallest distance.
`match_rate` is the share of the sampled compositions that match, `match_rmse` the mean
distance of the matches in units of the cube root of the volume per atom.

**During training.** The callback
[`sample_validity`](#callbacks-of-generative-training) logs validity and uniqueness of
molecules while a model trains.
