"""
Masked atom types: the masking, the logits head read as p(z0 | z_t), its
loss and weight, and a Diffuse batch at t = 1 as the sampling start.
"""

import pytest
import torch

from schnetpack import properties
from schnetpack.dynamics import AncestralUpdate, FieldCalculator, Sampler
from schnetpack.generative import (
    MASK,
    VE,
    CategoricalNoising,
    CategoricalParametrization,
    Diffuse,
    EpsParametrization,
    FlowMatching,
    GaussianInterpolant,
    GaussianPrior,
    LinearNoiseSNR,
    LogitsParametrization,
    MaskedTypeWeight,
    MaskNoising,
    MaskPrior,
    Variable,
    uniform_base,
)

T = 1000
N_CLASSES = 10


def types(n_classes=N_CLASSES):
    return Variable(
        name="types",
        view=properties.Z,
        per="atom",
        noising=MaskNoising(FlowMatching(t_min=1.0 / T, t_max=1.0)),
        parametrization=LogitsParametrization(n_classes=n_classes),
        weight=MaskedTypeWeight(n_steps=T),
        output_key="type_logits",
    )


def positions():
    return Variable(
        name="positions",
        view=properties.R,
        per="atom",
        noising=GaussianInterpolant(
            VE(sigma_min=0.01, sigma_max=10.0), prior=GaussianPrior(std=10.0)
        ),
        parametrization=EpsParametrization(),
        output_key="eps_R",
    )


# --- masking ------------------------------------------------------------------ #


@pytest.mark.parametrize("t", [0.1, 0.5, 0.9])
def test_masking_masks_a_fraction_t_and_keeps_the_rest(t):
    torch.manual_seed(0)
    z0 = torch.randint(1, N_CLASSES, (20000,))
    z_t, x0, x1, t_out = MaskNoising(FlowMatching()).perturb(
        z0, torch.full((20000,), t)
    )
    masked = z_t == MASK
    assert masked.float().mean().item() == pytest.approx(t, abs=0.015)
    assert torch.equal(z_t[~masked], z0[~masked])
    assert torch.equal(x0, z0) and x1 is None
    assert torch.equal(t_out, torch.full((20000,), t))


def test_masking_ends_at_every_atom_masked():
    z0 = torch.randint(1, N_CLASSES, (50,))
    z_t, *_ = MaskNoising(FlowMatching(t_max=1.0)).perturb(z0, torch.ones(50))
    assert (z_t == MASK).all()


def test_the_mask_prior_masks_every_atom():
    batch = {properties.Z: torch.tensor([1, 6, 8])}
    assert MaskPrior()(batch)[properties.Z].tolist() == [MASK] * 3
    batch = {properties.n_atoms: torch.tensor([2, 3])}
    z = MaskPrior()(batch)[properties.Z]
    assert z.dtype == torch.long and z.tolist() == [MASK] * 5
    assert MaskNoising(FlowMatching()).sampling_prior().key == properties.Z


# --- the logits head and its weight ---------------------------------------------- #


def test_the_weight_is_zero_on_revealed_atoms_and_one_step_kl_on_masked():
    weight = MaskedTypeWeight(n_steps=T, lambda_ce=0.005)
    t = torch.tensor([0.5, 0.5, 0.01, 1.0], dtype=torch.float64)
    z_t = torch.tensor([3, MASK, MASK, MASK])
    w = weight(FlowMatching(), t, z_t)
    assert w[0] == 0.0
    assert torch.allclose(w[1:], 1.0 / (T * t[1:]) + 0.005)


def test_x0_is_one_hot_on_revealed_atoms_and_never_mask():
    torch.manual_seed(0)
    param = LogitsParametrization(N_CLASSES)
    logits = torch.randn(4, N_CLASSES)
    logits[:, MASK] = 50.0  # ignored: no clean type is masked
    z_t = torch.tensor([MASK, 4, MASK, 7])
    probs = param.to_x0(FlowMatching(), logits, z_t, torch.full((4,), 0.5))
    assert torch.allclose(probs.sum(-1), torch.ones(4))
    assert (probs[:, MASK] == 0).all()
    assert torch.equal(probs[1], torch.eye(N_CLASSES)[4])
    assert torch.equal(probs[3], torch.eye(N_CLASSES)[7])
    expected = logits[0, 1:].softmax(-1)
    assert torch.allclose(probs[0, 1:], expected)


def test_the_loss_averages_the_weighted_ce_over_the_counted_atoms():
    torch.manual_seed(0)
    param = LogitsParametrization(N_CLASSES)
    logits = torch.randn(4, N_CLASSES)
    label = torch.tensor([2, 3, 4, 5])
    weight = torch.tensor([0.0, 2.0, 0.5, 0.0])
    log_p = logits[:, 1:].log_softmax(-1)  # MASK left out
    ce = -log_p[torch.arange(4), label - 1]
    expected = (2.0 * ce[1] + 0.5 * ce[2]) / 2
    assert torch.allclose(param.loss(logits, label, weight), expected)
    # nothing counted: zero, not nan
    assert param.loss(logits, label, torch.zeros(4)) == 0.0


def test_a_masked_type_has_no_score():
    param = LogitsParametrization(N_CLASSES)
    z_t = torch.tensor([MASK, 2])
    with pytest.raises(TypeError, match="no score"):
        param.to_score(FlowMatching(), torch.zeros(2, N_CLASSES), z_t, torch.ones(2))
    with pytest.raises(TypeError, match="no score"):
        param.to_pseudo_force(
            FlowMatching(), torch.zeros(2, N_CLASSES), z_t, torch.ones(2)
        )


def test_an_ancestral_update_reads_the_logits_as_x0():
    update = AncestralUpdate(types())
    batch = {properties.Z: torch.tensor([MASK, 5, MASK])}
    outputs = {"type_logits": torch.zeros(3, N_CLASSES)}
    probs = update.field(batch, outputs, torch.tensor(1.0))
    uniform = torch.full((N_CLASSES - 1,), 1.0 / (N_CLASSES - 1))
    assert torch.allclose(probs[0, 1:], uniform)
    assert probs[1, 5] == 1.0


# --- Diffuse ------------------------------------------------------------------------ #


def structure(n_atoms=6):
    return {
        properties.Z: torch.randint(1, N_CLASSES, (n_atoms,)),
        properties.R: torch.randn(n_atoms, 3, dtype=torch.float64),
        properties.n_atoms: torch.tensor([n_atoms]),
    }


def test_diffuse_writes_label_and_weight_of_the_types():
    torch.manual_seed(0)
    inputs = structure()
    z0 = inputs[properties.Z].clone()
    out = Diffuse([types(), positions()], t_sampler=lambda n, d: torch.full((n,), 0.5))(
        inputs
    )
    masked = out[properties.Z] == MASK
    assert torch.equal(out["label_types"], z0)
    assert torch.equal(out["weight_types"] > 0, masked)
    assert out[properties.t].shape == (6,)
    assert torch.equal(out[properties.Z][~masked], z0[~masked])


@pytest.mark.parametrize("collated", [False, True], ids=["structure", "batch"])
def test_the_types_weight_takes_the_positions_dtype(collated):
    inputs = structure()
    if collated:
        inputs[properties.n_atoms] = torch.tensor([2, 4])
        inputs[properties.idx_m] = torch.tensor([0, 0, 1, 1, 1, 1])
    out = Diffuse([types(), positions()])(inputs)
    assert out["weight_types"].dtype == torch.float64
    assert out["weight_positions"].dtype == torch.float64


def test_a_padding_atom_gets_weight_0_and_no_nan_gradient_where_a_rounds_to_1():
    # float32 a(1e-7) rounds to 1, so the weight is inf; the padding atom
    # (Z = 0 reads as MASK) must still get 0, not inf * 0 = nan
    v = Variable(
        name="types",
        view=properties.Z,
        per="atom",
        noising=MaskNoising(LinearNoiseSNR(snr_min=0.005, t_min=0.0)),
        parametrization=LogitsParametrization(n_classes=N_CLASSES),
        weight=MaskedTypeWeight(),
        output_key="type_logits",
    )
    batch = {
        properties.Z: torch.tensor([1, 6, 0]),
        properties.n_atoms: torch.tensor([3]),
        properties.idx_m: torch.tensor([0, 0, 0]),
        properties.atom_mask: torch.tensor([True, True, False]),
    }
    out = Diffuse([v], t_sampler=lambda n, d: torch.full((n,), 1e-7))(batch)
    assert out["weight_types"][2] == 0
    logits = torch.randn(3, N_CLASSES, requires_grad=True)
    v.loss({"type_logits": logits}, out).backward()
    assert logits.grad.isfinite().all()


def test_at_t_1_a_diffuse_batch_matches_the_sampling_start():
    torch.manual_seed(0)
    t_types, t_pos = types(), positions()
    out = Diffuse([t_types, t_pos], t_sampler=lambda n, d: torch.ones(n))(
        structure(400)
    )
    start = {properties.n_atoms: torch.tensor([400])}
    for v in (t_types, t_pos):
        start = v.noising.sampling_prior()(start)
    assert (out[properties.Z] == MASK).all()
    assert torch.equal(out[properties.Z], start[properties.Z])
    # x0 + sigma_max eps with |x0| ~ 1 is close to the centered prior's spread
    assert out[properties.R].std().item() == pytest.approx(10.0, rel=0.1)
    assert start[properties.R].std().item() == pytest.approx(10.0, rel=0.1)


def test_the_types_loss_runs_through_the_variable():
    torch.manual_seed(0)
    v = types()
    out = Diffuse([v], t_sampler=lambda n, d: torch.full((n,), 0.7))(structure(50))
    logits = torch.randn(50, N_CLASSES, requires_grad=True)
    loss = v.loss({"type_logits": logits}, out)
    loss.backward()
    revealed = out[properties.Z] != MASK
    assert loss.item() > 0
    assert (logits.grad[revealed] == 0).all()
    assert (logits.grad[~revealed] != 0).any()


# --- non-absorbing categorical types: parametrization and posterior -------- #


def test_categorical_parametrization_denoiser_and_loss():
    from schnetpack.generative import CategoricalParametrization

    p = CategoricalParametrization(n_classes=N_CLASSES)
    logits = torch.randn(7, N_CLASSES)
    probs = p.to_x0(None, logits, None, None)
    assert torch.allclose(probs, logits.softmax(-1))  # plain softmax, no MASK masking
    # a confident head on the clean type has near-zero cross-entropy
    label = torch.randint(0, N_CLASSES, (7,))
    confident = torch.full((7, N_CLASSES), -20.0)
    confident[torch.arange(7), label] = 20.0
    loss = p.loss(confident, label, torch.ones(7))
    assert loss < 1e-6


def test_categorical_posterior_recovers_a_confident_denoiser():
    from schnetpack.generative import (
        CategoricalNoising,
        CategoricalParametrization,
        uniform_base,
    )

    noising = CategoricalNoising(
        FlowMatching(1.0 / T, 1.0), base=uniform_base(N_CLASSES)
    )
    v = Variable(
        name="types",
        view=properties.Z,
        per="atom",
        noising=noising,
        parametrization=CategoricalParametrization(N_CLASSES),
        output_key="type_logits",
    )
    update = AncestralUpdate(v)
    update.check()  # categorical noising is accepted
    z0 = torch.tensor([1, 2, 3, 4, 5])
    logits = torch.full((5, N_CLASSES), -20.0)
    logits[torch.arange(5), z0] = 20.0
    probs = v.parametrization.to_x0(None, logits, None, None)
    z_s = update.categorical(
        z0.clone(), probs, t=torch.tensor(0.1), s=torch.tensor(1.0 / T)
    )
    assert torch.equal(z_s, z0)  # a confident denoiser near t_min returns z0


def test_categorical_noising_rejects_reverse_diffusion_noise():
    from schnetpack.generative import (
        CategoricalNoising,
        CategoricalParametrization,
        uniform_base,
    )

    v = Variable(
        name="types",
        view=properties.Z,
        per="atom",
        noising=CategoricalNoising(
            FlowMatching(1.0 / T, 1.0), base=uniform_base(N_CLASSES)
        ),
        parametrization=CategoricalParametrization(N_CLASSES),
        output_key="type_logits",
    )
    with pytest.raises(ValueError, match="no Gaussian noise"):
        AncestralUpdate(v, noise="reverse_diffusion").check()


def test_a_discrete_head_needs_its_noising():
    # Logits read a masked type and treat every unmasked atom as known; on
    # categorical noise no atom is masked, so the network was ignored. The
    # categorical head on masked types is refused for symmetry.
    from schnetpack.generative import (
        CategoricalNoising,
        CategoricalParametrization,
        uniform_base,
    )

    masked = MaskNoising(FlowMatching(1.0 / T, 1.0))
    categorical = CategoricalNoising(
        FlowMatching(1.0 / T, 1.0), uniform_base(N_CLASSES)
    )
    with pytest.raises(TypeError, match="needs a MaskNoising"):
        Variable(
            "types",
            properties.Z,
            "atom",
            categorical,
            LogitsParametrization(N_CLASSES),
            "y",
        )
    with pytest.raises(TypeError, match="needs a CategoricalNoising"):
        Variable(
            "types",
            properties.Z,
            "atom",
            masked,
            CategoricalParametrization(N_CLASSES),
            "y",
        )
    Variable(
        "types", properties.Z, "atom", masked, LogitsParametrization(N_CLASSES), "y"
    )
    Variable(
        "types",
        properties.Z,
        "atom",
        categorical,
        CategoricalParametrization(N_CLASSES),
        "y",
    )


@pytest.mark.parametrize("noising", ["mask", "categorical"])
def test_a_discrete_noising_needs_a_keep_probability_that_falls_to_zero(noising):
    # On VE (a = 1) a discrete noising never changed a type, while sampling
    # starts from all-MASK or the base: the model never saw its start. The
    # tolerance on a(t_max) is 0.01, which admits VP (0.0066) and
    # FlowMatching(t_max=0.999) (0.001).
    from schnetpack.generative import VP, CategoricalNoising

    cls = MaskNoising if noising == "mask" else CategoricalNoising
    with pytest.raises(ValueError, match=r"a\(t_max\)"):
        cls(VE(0.01, 1.0))
    cls(FlowMatching())
    cls(VP())


# --- non-absorbing categorical types: sampling ---------------------------- #


def categorical_types(t_min):
    return Variable(
        "types",
        properties.Z,
        "atom",
        CategoricalNoising(FlowMatching(t_min, 1.0), uniform_base(N_CLASSES)),
        CategoricalParametrization(N_CLASSES),
        "type_logits",
    )


def sample_categorical(v, logits, n_steps):
    """Run a Sampler from the base with a head that returns ``logits``."""
    n = logits.shape[0]
    batch = {
        properties.Z: torch.zeros(n, dtype=torch.long),
        properties.idx_m: torch.zeros(n, dtype=torch.long),
        properties.n_atoms: torch.tensor([n]),
    }
    sampler = Sampler(
        FieldCalculator(lambda batch: {"type_logits": logits}),
        [AncestralUpdate(v)],
        [v],
    )
    return sampler.run(sampler._start_from(batch), n_steps)[properties.Z]


@pytest.mark.parametrize("seed", range(5))
def test_categorical_sampling_never_draws_a_class_outside_the_base(seed):
    # Zero logits put 1 / N_CLASSES on MASK, which the uniform base excludes.
    # A type drawn as MASK is absorbing under the posterior (A = a e_MASK,
    # <A, pi> = 0), so the next step divided 0 by 0 and multinomial raised.
    torch.manual_seed(seed)
    z = sample_categorical(categorical_types(1.0 / T), torch.zeros(60, N_CLASSES), 20)
    assert (z != MASK).all()


def test_a_categorical_chain_ends_at_the_denoisers_types():
    # A perfect denoiser over a grid that ends at t_min = 1e-2: the chain
    # ended at z_{t_min}, which still carries the corruption of that level
    # (about 0.9 % of the types wrong). The last step now draws z0.
    torch.manual_seed(0)
    z0 = torch.randint(1, N_CLASSES, (2000,))
    logits = torch.full((2000, N_CLASSES), -20.0)
    logits[torch.arange(2000), z0] = 20.0
    z = sample_categorical(categorical_types(1e-2), logits, 20)
    assert torch.equal(z, z0)
