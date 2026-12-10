# Time

The fields of an interpolant depend on time, $\phi(t,x)$. A model can receive the time as an input or not. This choice decides which generation methods the model can drive and from which structures generation can start. §4 and §5 treat the other side of time: which times training draws, and whether several variables share one. Notation follows the [overview](../overview.md#notation).

| Model                                      | Network         | Optimization | Sampling |
| ------------------------------------------ | --------------- | ------------ | -------- |
| [time-aware](#1-time-aware-models)       | $\hat\phi(t,x)$ | no           | yes      |
| [time-agnostic](#2-time-agnostic-models) | $\hat\phi(x)$   | yes          | yes      |

---

## 1 Time-aware models

A time-aware model $\hat\phi(t,x)$ is told how noisy its input is and learns the field $\phi(t,x)=\mathbb E[\phi^\star\mid x_t=x]$ at every time. During sampling, the time comes from the sampler's time grid.

The model is trained only on pairs $(t,x_t)$ from the noising, so it is reliable only where $x$ is a typical noisy structure at time $t$. Generation therefore has to start from the prior, or from structures whose time is known. Optimization follows no schedule, so the time of the current structure is unknown and time-aware models cannot be used.

---

## 2 Time-agnostic models

A time-agnostic model does not receive the time during inference from outside. It infers the noise level from the structure, either explicitly with a time predictor or implicitly inside the network.

### 2.1 Explicit time estimation

A time predictor $\hat t(x)$ estimates the time of a structure, and its estimate is passed as the time input of the field model, $\hat\phi(\hat t(x),x)$. The combination is time-agnostic. In practice, both share one representation $h(x)$ with two output heads: the time head predicts $\hat t$ from $h$, and the field head takes $h$ and $\hat t$. Both are trained jointly on the noising pairs,

$$
\mathcal L=\mathbb E\Big[(1-\lambda)\,w(t)\,\big\lVert\hat\phi\big(\hat t(x_t),x_t\big)-\phi^\star\big\rVert^2+\lambda\,\big(\hat t(x_t)-t\big)^2\Big],
$$

with $\lambda=0.1$ in MoreRed [1]. The field loss also trains the time head, since its gradient passes through $\hat t$.

### 2.2 Implicit time estimation

The network $\hat\phi(x)$ only sees the structure. Trained on the same pairs as a time-aware model, it learns the conditional mean over all times,

$$
\phi(x)=\mathbb E[\phi^\star\mid x_t=x]=\mathbb E\big[\phi(t,x)\mid x_t=x\big],
$$

i.e. the field averaged over the times that could have produced $x$, weighted by the training distribution of $t$ [2].

In theory, every field can be learned this way, as in blind denoising [2]. In practice, sampling quality suffers: removing the time input from a diffusion model strongly reduces the validity of the generated structures [3]. Fields whose magnitude scales with the noise level, and exploding schedules, are different: the noise level, and with it the time, is encoded in the magnitude of the structure and of the prediction. GPFF, for example, uses a VE schedule and the pseudo force, whose target is $-2\sigma\epsilon$. It estimates the noise level from the variance present in the structure, and therefore also in the prediction [3],

$$
\hat\sigma=\tfrac12\operatorname{std}\big(\hat F(x)\big),
$$

the standard deviation over the $d$ components of $\hat F$.

---

## 3 Time in generation

**Optimization** needs a time-agnostic model, since it has no time to give.

**Sampling** steps on a time grid, and the conversions to the velocity and the score use $a(t)$ and $b(t)$ of the current time. A time-aware model gets the grid time as input. A time-agnostic model ignores it, and the sampler uses the grid time only for the step and the conversion. With a time predictor, the sampler can also use $\hat t(x)$ instead of the grid time.

**Starting structures.** A time-agnostic model does not rely on a given time, so generation can start from structures other than prior samples, e.g. perturbed versions of known structures. A time predictor or the pseudo-force magnitude then gives the time at which sampling starts [1, 3].

---

## 4 Training times

Training draws a time for every structure from a **training density** $p(t)$, and the density decides how often each noise level is trained. With an unweighted loss it is also a loss weighting: the expected loss is $\int p(t)\,L(t)\,dt$, with $L(t)$ the loss at time $t$, so a time drawn twice as often counts twice [4]. In expectation only the product of the density and the loss weight $w(t)$ enters. The density also decides which noisy structures the network sees at all, the weight only how much each one counts.

**The noise axis.** A density stated in $t$ means different noise levels on different schedules. The axis

$$
u(t)=\ln\frac{b(t)}{a(t)},
$$

the log of the noise-to-signal ratio, removes the schedule: it is $\ln\sigma$ up to a constant on a VE schedule, $\ln t$ when $\sigma=\sigma_{\max}t$, and the logit of $t$ for the linear schedule $a=1-t$, $b=t$. A density stated on $u$ means the same noise levels on each of them. The log-normal density of the noise level, $\ln\sigma\sim\mathcal N(m,s^2)$, used by EDM [5] and GPFF [3], is a normal density on $u$ on a VE schedule.

**A density set from the validation loss.** A fixed density has to be tuned by hand per dataset and schedule. An adaptive density cuts the axis into $K$ equal bins with a probability $p_k$ each, draws a bin and then a point inside it uniformly in $u$, and sets the probabilities from the validation loss after every validation pass. Per bin, validation measures

- $L_k$, the network's error of the noise,
- $B_k$, the error of the best linear denoiser of the bin, $\hat\epsilon=g\,(x_t-\bar x)$ with a gain $g$ fitted per bin and $\bar x$ the center of the structure,
- $P_k$, the mean square of the noise, so that $L_k/P_k=1$ means nothing is predicted.

$B_k-L_k$ is the part of the denoising that needs the network: at high noise the linear denoiser is about as good as any, and the gap closes. The gap is weighted by how far an error of the noise moves the structure, the noise's share of the spread of $x_t$,

$$
w_k=\frac{\sigma}{\sqrt{a^2\sigma_{\text{data}}^2+\sigma^2}},
$$

which is small at low noise, where an error barely moves an atom. Two rules give the value of a bin,

$$
s_k^{\text{gap}}=w_k\,\frac{(B_k-L_k)_+}{P_k},\qquad
s_k^{\text{sym}}=w_k\,\frac{\min\big(\lvert B_k-L_k\rvert,\;P_k\big)}{P_k}.
$$

Rule gap draws where the network is ahead of the linear denoiser; rule sym also where it is behind it, where a lower error is certainly reachable. A fixed share of the probability is spread evenly over the axis, so that no noise level is left untrained, and the rest follows the rule. More draws in a bin lower $L_k$ there, which widens the gap and brings more draws. The loop is bounded, since $B_k-L_k\le B_k$. Kingma and Gao [4] adapt an importance sampler over noise levels to equalize the weighted loss; EDM placed its log-normal by hand on the dip of a loss curve against the linear denoiser [5]. How to train with a fixed or an adaptive density is described in [training times](../../reference/generation.md#training-times).

---

## 5 One time per variable

A structure with several [variables](variables.md), such as positions, atom types and a cell, can be noised at one time for all of them or at one time per variable,

$$
x^{(k)}_{t_k}=a_k(t_k)\,x^{(k)}_0+b_k(t_k)\,x^{(k)}_1 ,
$$

with a network that reads every time, $\hat\phi_k\big(t_1,\dots,t_M,\,x^{(1)}_{t_1},\dots,x^{(M)}_{t_M}\big)$. The times of a training structure can be coupled in three ways:

| Coupling | Draws per structure | Where the training structures lie in the space of noise levels |
|---|---|---|
| shared time | 1 | on one curve: each schedule turns the one $t$ into its own noise level |
| one path | 1 | on one chosen curve: the other times are computed from the drawn one, e.g. $t_k=\min(1,c_k\,t)$ |
| independent | one per variable | everywhere: every combination occurs, e.g. clean positions with noisy types, and the reverse |

**Sampling is always coupled.** No time is random at sampling: the sampler walks down one time grid per variable, so the structure moves along one curve through the noise levels, and the grids decide in which order the variables are resolved. A model trained with a shared time or on one path has seen one curve and is reliable along it; sampling it along another curve asks for combinations of noise levels it never saw. A model trained with independent times has seen every combination, so the curve can be chosen after training, at the cost of spreading its training draws over the whole space instead of one curve. Separate times per modality are used for image and text [6], for protein sequence and structure [7], and for the tokens of a sequence [8]. The training and sampling side in the library is described in [training times](../../reference/generation.md#training-times) and [sampling](../../examples/conditional_generation.md#one-time-per-variable).

---

## References

1. Kahouli, Hessmann, Müller, Nakajima, Gugler, Gebauer (2024). *Molecular Relaxation by Reverse Diffusion with Time Step Prediction.* Machine Learning: Science and Technology 5, 035038. arXiv:2404.10935.
2. Sun, Jiang, Zhao, He (2025). *Is Noise Conditioning Necessary for Denoising Generative Models?* ICML. arXiv:2502.13129.
3. Hessmann, Kahouli, Gugler, Plainer, Noé, Müller, Gebauer (2026). *Generative Pseudo-Force Fields for Molecular Generation.* arXiv:2605.19050.
4. Kingma, Gao (2023). *Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation.* NeurIPS. arXiv:2303.00848.
5. Karras, Aittala, Aila, Laine (2022). *Elucidating the Design Space of Diffusion-Based Generative Models.* NeurIPS. arXiv:2206.00364.
6. Bao et al. (2023). *One Transformer Fits All Distributions in Multi-Modal Diffusion at Scale.* ICML. arXiv:2303.06555.
7. Campbell, Yim, Barzilay, Rainforth, Jaakkola (2024). *Generative Flows on Discrete State-Spaces: Enabling Multimodal Flows with Applications to Protein Co-Design.* ICML. arXiv:2402.04997.
8. Chen et al. (2024). *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion.* NeurIPS. arXiv:2407.01392.
