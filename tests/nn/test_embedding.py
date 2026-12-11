import pytest
import torch
from ase.build import molecule

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.nn import ConditionEmbedding, NuclearEmbedding
from schnetpack.nn.embedding import electron_config


def layout():
    """Two structures with 3 and 5 atoms."""
    n_atoms = torch.tensor([3, 5])
    return {
        properties.n_atoms: n_atoms,
        properties.idx_m: torch.repeat_interleave(torch.arange(2), n_atoms),
    }


def test_the_standardized_condition_and_its_flag_reach_every_atom():
    module = ConditionEmbedding("gap", 16, mean=6.0, std=2.0)
    out = module(None, {**layout(), "gap": torch.tensor([7.0, 3.0])})
    expected = module.linear(torch.tensor([[0.5, 1.0], [-1.5, 1.0]]))
    assert out.shape == (8, 16)
    torch.testing.assert_close(out[:3], expected[0].expand(3, 16))
    torch.testing.assert_close(out[3:], expected[1].expand(5, 16))


def test_nan_is_no_condition():
    module = ConditionEmbedding("gap", 16, mean=6.0, std=2.0)
    out = module(None, {**layout(), "gap": torch.tensor([7.0, float("nan")])})
    assert torch.isfinite(out).all()
    # value 0 and flag 0: the bias alone, which no given value produces
    torch.testing.assert_close(out[3:], module.linear.bias.expand(5, 16))
    torch.testing.assert_close(
        out[:3], module.linear(torch.tensor([0.5, 1.0])).expand(3, 16)
    )


def conditioned_painn():
    return spk.model.PaiNN(
        n_atom_basis=16,
        n_interactions=2,
        radial_basis=spk.nn.GaussianRBF(n_rbf=8, cutoff=5.0),
        cutoff_fn=spk.nn.CosineCutoff(5.0),
        electronic_embeddings=[ConditionEmbedding("gap", 16, mean=6.0, std=2.0)],
    )


def molecules():
    """Ethanol and water."""
    converter = spk.interfaces.AtomsConverter(
        neighbor_list=trn.MatScipyNeighborList(cutoff=5.0), dtype=torch.float32
    )
    return converter([molecule("CH3CH2OH"), molecule("H2O")])


def test_a_representation_sees_the_condition_of_each_structure():
    torch.manual_seed(0)
    painn = conditioned_painn()
    inputs = spk.model.PairwiseDistances()(molecules())

    def features(gap):
        return painn({**inputs, "gap": torch.tensor(gap)})["scalar_representation"]

    reference = features([7.0, 3.0])
    water_changed = features([7.0, 4.0])
    ethanol_dropped = features([float("nan"), 3.0])
    ethanol = inputs[properties.idx_m] == 0
    torch.testing.assert_close(water_changed[ethanol], reference[ethanol])
    assert not torch.allclose(water_changed[~ethanol], reference[~ethanol])
    torch.testing.assert_close(ethanol_dropped[~ethanol], reference[~ethanol])
    assert not torch.allclose(ethanol_dropped[ethanol], reference[ethanol])
    assert torch.isfinite(ethanol_dropped).all()


def test_a_conditioned_model_is_saved_and_loaded(tmp_path):
    torch.manual_seed(0)
    model = spk.model.NeuralNetworkPotential(
        representation=conditioned_painn(),
        input_modules=[spk.model.PairwiseDistances()],
        output_modules=[spk.model.AtomwiseVector(n_in=16, output_key="eps_pred")],
    ).eval()
    inputs = {**molecules(), "gap": torch.tensor([7.0, float("nan")])}
    expected = model(dict(inputs))["eps_pred"]

    spk.save_model(model, str(tmp_path / "model"))
    loaded = spk.load_model(str(tmp_path / "model"))

    embedding = loaded.representation.electronic_embeddings[0]
    assert (embedding.mean, embedding.std) == (6.0, 2.0)
    torch.testing.assert_close(loaded(dict(inputs))["eps_pred"], expected)


@pytest.mark.parametrize("max_z", [10, 101])
def test_a_nuclear_embedding_has_max_z_rows(max_z):
    embedding = NuclearEmbedding(max_z=max_z, num_features=8, zero_init=False)
    assert embedding(torch.tensor([1, 6, max_z - 1])).shape == (3, 8)
    with pytest.raises(ValueError, match="at most 101"):
        NuclearEmbedding(max_z=102, num_features=8)


def test_uranium_has_one_6d_and_three_5f_valence_electrons():
    # the last two columns are the valence d and f electrons: U is [Rn] 5f3 6d1
    # 7s2, between Pa (5f2 6d1) and Np (5f4 6d1)
    pa, u, np_ = electron_config[91], electron_config[92], electron_config[93]
    assert pa[-2] == u[-2] == np_[-2]
    assert pa[-1] < u[-1] < np_[-1]


def test_painn_takes_the_embedding_at_its_2x_position():
    # the 2.x positional order: ..., shared_filters, epsilon, nuclear_embedding
    embedding = NuclearEmbedding(max_z=10, num_features=16)
    radial, cutoff = spk.nn.GaussianRBF(8, 5.0), spk.nn.CosineCutoff(5.0)
    args = (16, 1, radial, cutoff, torch.nn.functional.silu, False, False, 1e-8)
    painn = spk.model.PaiNN(*args, embedding)
    assert painn.embedding is embedding
    assert painn.norm_epsilon == 0.0
