# Theory of generative models

Nothing on these pages is needed to train a generative model or to sample structures from it; [Generate molecules with the preset](../examples/generate_molecules.md) does both with what ships. The pages derive the method behind {mod}`schnetpack.generative`: how a structure is noised, which fields a network can learn from noisy structures, how the schedule and the time enter, and how a learned field generates new structures. A model can generate the positions of the atoms, their types and the cell of a crystal, alone or together. This page explains the ideas in brief and collects the [notation](#notation); the [six theory pages](#4-the-theory-pages) derive them in full.

Diffusion-based generative models learn to undo a noising process. A neural network is trained on pairs of clean structures $x_0$, drawn from the data distribution $\rho_0$, and noisy structures $x_t$ derived from them. Generation runs the noising backwards: it starts from a sample $x_1$ of a prior distribution $\rho_1$, which is easy to sample, and follows the learned field to a clean structure.

Noisy structures can come from many sources. We mainly use an **interpolant** between a data sample $x_0$ and a prior sample $x_1$,

$$
x_t=a(t)\,x_0+b(t)\,x_1 ,
$$

where the schedule $a(t)$, $b(t)$ sets how fast the structure is noised. The network learns a **field** $\phi$: given a noisy structure $x_t$ and, optionally, its time $t$, it returns a direction that guides $x_t$ toward a clean structure. The noising process decides which fields can be learned, and the choice among them is the parametrization. To generate, we draw structures from the prior and move them with the field, step by step, until they are clean.

**Conventions.** A structure is a vector $x\in\mathbb R^d$. Time runs over $t\in[0,1]$, with **$t=0$ data and $t=1$ prior**, so generation runs from $t=1$ down to $t=0$. A dot is a time derivative, a hat a network estimate, a star a regression target.

---

## 1 Training

Training starts with the [noising process](theory/noising.md). We choose a prior $\rho_1$, a [coupling](theory/noising.md#2-interpolant) $\nu$ that pairs data samples with prior samples, and a [schedule](theory/schedules.md) $a(t)$, $b(t)$. The common choice is a [Gaussian prior](theory/noising.md#3-gaussian-interpolant) $x_1=\sigma_{\max}\epsilon$ with $\epsilon\sim\mathcal N(0,I)$, drawn independently of $x_0$; the noise level along the path is then $\sigma(t)=\sigma_{\max}b(t)$.

Next we choose the **[parametrization](theory/parametrizations.md)**, i.e. the field $\phi$ the network learns, together with its regression target $\phi^\star$. The noising restricts the choice. The pseudo force only needs pairs of clean and noisy structures, the velocity needs an interpolant, and noise and score need a Gaussian prior with independent coupling:

| Field $\phi$ | Target $\phi^\star$ | Requires |
|---|---|---|
| pseudo force $F$ | $2(x_0-x_t)$ | any noising |
| velocity $v$ | $\dot a\,x_0+\dot b\,x_1$ | interpolant |
| noise $\bar\epsilon$ | $\epsilon$ | Gaussian prior, independent coupling |
| score $s$ | $-\epsilon/\sigma$ | Gaussian prior, independent coupling |

We also choose whether the network sees the time. A **[time-aware](theory/time.md)** model $\hat\phi(t,x)$ is told how noisy its input is; a **time-agnostic** model $\hat\phi(x)$ has to infer it from the structure.

Each training step draws a data sample $x_0\sim\rho_0$, a time $t$ from a training distribution and a prior sample $x_1$ from the coupling, forms $x_t$ and computes the target $\phi^\star$. The network is fit with the loss

$$
\mathcal L=\mathbb E\,w(t)\,\big\lVert\hat\phi(t,x_t)-\phi^\star\big\rVert^2 ,
$$

where the optional loss weight $w(t)\ge0$ normalizes the magnitude of the target, which for most fields changes strongly with the noise level. The same noisy structure can arise from many clean ones, so the target is itself noisy, and the network learns its conditional mean $\phi(t,x)=\mathbb E[\phi^\star\mid x_t=x]$.

---

## 2 Structure generation

Once the field model is trained, it can generate new structures. Generation starts from structures $x_1\sim\rho_1$, usually drawn from the prior used in training, and moves them step by step with the field until they are clean. There are three approaches, described in [generation](theory/generation.md):

| Approach     | Field            | Noising                              | Model                                           | Result                |
| ------------ | ---------------- | ------------------------------------ | ----------------------------------------------- | --------------------- |
| Optimization | pseudo force $F$ | any                                  | time-agnostic                                   | relaxed structures    |
| ODE sampling | velocity $v$     | interpolant                          | time-aware or time-agnostic | samples from $\rho_0$ |
| SDE sampling | score $s$        | Gaussian prior, independent coupling | time-aware or time-agnostic | samples from $\rho_0$ |

**Sampling** runs the path backwards on a time grid from $t=1$ to $t=0$. An ODE sampler follows the velocity, e.g. with the Euler step $x\leftarrow x-h\,\hat v(t,x)$ of size $h$; an SDE sampler follows the score and adds fresh noise in every step. With an exact field and small steps, both return samples from the data distribution $\rho_0$. **Optimization** has no time grid. It repeats $x\leftarrow x+\tfrac12\hat F(x)$, a jump to the model's estimate of the clean structure, until the force is small. It returns structures the model considers clean, close to the most likely structures of the data, but not samples from $\rho_0$.

Which approaches are available is decided in training. Every parametrization converts into the fields its noising allows, so with a Gaussian prior and independent coupling a velocity model can also drive the SDE, and a score model the ODE. For sampling, the model can be time-aware or time-agnostic. Optimization does not follow a schedule, so the time of the current structure is unknown and time-aware models cannot be used. Since a time-agnostic model does not rely on a given time, it can also start from structures other than prior samples, e.g. perturbed versions of known structures.

Generation can also be [steered](theory/generation.md#3-constraints-and-guidance). Constraints restrict it, e.g. to keep part of a structure fixed, and conditioning guides it toward structures with desired properties.

---

## 3 Validation

Generated structures are scored against what makes a structure plausible: for molecules, whether bonds can be assigned to them and how many distinct molecules they are; for crystals, whether atoms keep their distance, whether the composition can be charge balanced, and how far the relaxed crystal lies above the convex hull. The metrics are listed in the [generation reference](../reference/generation.md); [Generate molecules with the preset](../examples/generate_molecules.md) computes the two molecule metrics for a trained model.


---

## 4 The theory pages

The six pages derive what sections 1 to 3 state. Read them in this order:

1. [Noising](theory/noising.md): how noisy structures are paired with clean ones, on three levels: any noising process, the interpolant and the Gaussian interpolant. Each level allows more fields.
2. [Parametrizations](theory/parametrizations.md): the field the network predicts (pseudo force, velocity, noise or score), what each requires of the noising, how one converts into another, and the loss weight.
3. [Schedules](theory/schedules.md): the common choices of $a(t)$, $b(t)$ in flow matching and diffusion models, each with the class that implements it.
4. [Time](theory/time.md): models with and without a time input, the times training draws, and one time per variable.
5. [Generation](theory/generation.md): optimization, ODE and SDE sampling, the time grid, constraints and guidance.
6. [Several variables](theory/variables.md): positions, atom types and a cell noised and sampled together, with the masking of atom types and the periodic positions of a crystal.

The classes behind each concept are in the concept table of [Generative models](../design/generative.md).

```{toctree}
:hidden:

theory/noising
theory/parametrizations
theory/schedules
theory/time
theory/generation
theory/variables
```

---

## Notation

**Distributions and samples**

| Symbol | Meaning | Defined in |
|---|---|---|
| $\rho_0$, $x_0$ | data distribution, data sample | [noising](theory/noising.md) |
| $\rho_1$, $x_1$ | prior, prior sample | [noising §2](theory/noising.md#2-interpolant) |
| $\nu$ | coupling: joint distribution of $(x_0,x_1)$ with marginals $\rho_0$, $\rho_1$ | [noising §2](theory/noising.md#2-interpolant) |
| $\tilde x$ | noisy sample of a general noising process | [noising §1](theory/noising.md#1-noising-process) |
| $x_t$, $\rho_t$ | noisy sample at time $t$, its marginal distribution | [noising §2](theory/noising.md#2-interpolant) |

**Interpolant and schedule**

| Symbol | Meaning | Defined in |
|---|---|---|
| $a(t)$, $b(t)$ | interpolant coefficients, $x_t=a\,x_0+b\,x_1$, with $a(0)=b(1)=1$, $b(0)=0$ | [noising §2](theory/noising.md#2-interpolant) |
| $D(t)$ | $a\dot b-\dot a\,b>0$ | [noising §2](theory/noising.md#2-interpolant) |
| $\epsilon$, $\sigma_{\max}$ | unit Gaussian noise and prior width, $x_1=\sigma_{\max}\epsilon$ (Gaussian level) | [noising §3](theory/noising.md#3-gaussian-interpolant) |
| $\sigma(t)$ | noise level $\sigma_{\max}\,b(t)$ (Gaussian level) | [noising §3](theory/noising.md#3-gaussian-interpolant) |
| $f(t)$, $g^2(t)$ | drift $\dot a/a$ and diffusion $2\sigma_{\max}\sigma D/a$ (Gaussian level) | [parametrizations §4](theory/parametrizations.md#4-velocity) |
| $\mathrm{SNR}(t)$, $\lambda(t)$ | signal-to-noise ratio $a^2/\sigma^2$ and its logarithm | [schedules §2](theory/schedules.md#2-schedules-for-gaussian-interpolants) |
| $\mathrm{TV}(t)$ | total variance $a^2+\sigma^2$ | [schedules §2](theory/schedules.md#2-schedules-for-gaussian-interpolants) |

**Fields**

| Symbol | Meaning | Defined in |
|---|---|---|
| $\eta_0(t,x)$ | denoiser $\mathbb E[x_0\mid x_t=x]$ | [noising §1](theory/noising.md#1-noising-process) |
| $F(t,x)$ | pseudo force $2(\eta_0-x)$ | [noising §1](theory/noising.md#1-noising-process) |
| $v(t,x)$ | velocity $\mathbb E[\dot x_t\mid x_t=x]$ | [noising §2](theory/noising.md#2-interpolant) |
| $s(t,x)$ | score $\nabla_x\log\rho_t(x)$ | [noising §3](theory/noising.md#3-gaussian-interpolant) |
| $\bar\epsilon(t,x)$ | expected noise $\mathbb E[\epsilon\mid x_t=x]$ | [noising §3](theory/noising.md#3-gaussian-interpolant) |

**Training**

| Symbol | Meaning | Defined in |
|---|---|---|
| $\phi$ | the field the network learns, one of $F$, $v$, $\bar\epsilon$, $s$ | [parametrizations §1](theory/parametrizations.md#1-training) |
| $\phi^\star$, $\hat\phi$ | regression target, network output | [parametrizations §1](theory/parametrizations.md#1-training) |
| $w(t)$ | loss weight, normalizes the target magnitude | [parametrizations §1](theory/parametrizations.md#1-training) |
| $\hat t(x)$ | time predictor | [time §2.1](theory/time.md#21-explicit-time-estimation) |

**Generation**

| Symbol | Meaning | Defined in |
|---|---|---|
| $X_t$ | sampler iterate | [generation §2](theory/generation.md#2-sampling) |
| $h$ | sampler time step, one step goes from $t$ to $t-h$ | [generation §2](theory/generation.md#2-sampling) |
| $t_{\min}$, $t_{\max}$ | ends of the sampling time grid | [generation §2.3](theory/generation.md#23-time-grid) |
| $\gamma$ | stochasticity of the reverse SDE | [generation §2.2](theory/generation.md#22-sde-sampling) |
| $\kappa$ | optimizer step size | [generation §1](theory/generation.md#1-optimization) |
| $F_{\max}$, $n_{\text{steps}}$ | optimizer stopping threshold and step limit | [generation §1](theory/generation.md#1-optimization) |
