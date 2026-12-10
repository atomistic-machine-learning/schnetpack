import copy

import numpy as np
import pytest
import torch
from ase.build import molecule

import schnetpack as spk
from schnetpack.data.loader import _atoms_collate_fn


def test_strain(environment_periodic):
    cutoff, props, neighbors = environment_periodic
    props.update(neighbors)
    batch = _atoms_collate_fn([props, props])
    strained_batch = spk.model.Strain()(batch)
    assert np.allclose(
        batch[spk.properties.offsets].detach().numpy(),
        strained_batch[spk.properties.offsets].detach().numpy(),
    )


def _response_model(map_properties):
    torch.manual_seed(0)
    representation = spk.model.PaiNN(
        n_atom_basis=8,
        n_interactions=1,
        radial_basis=spk.nn.GaussianRBF(n_rbf=5, cutoff=5.0),
        cutoff_fn=spk.nn.CosineCutoff(5.0),
    )
    return spk.model.NeuralNetworkPotential(
        representation=representation,
        input_modules=[spk.model.PairwiseDistances()],
        output_modules=[
            spk.model.Atomwise(n_in=8, output_key="energy"),
            spk.model.Response(
                "energy", [spk.properties.forces], map_properties=map_properties
            ),
        ],
    )


def test_response_returns_renamed_properties():
    converter = spk.interfaces.AtomsConverter(
        neighbor_list=spk.transform.ASENeighborList(cutoff=5.0)
    )
    inputs = converter(molecule("H2O"))

    renamed = _response_model({spk.properties.forces: "my_forces"})(dict(inputs))
    plain = _response_model(None)(dict(inputs))

    assert set(renamed) == {"energy", "my_forces"}
    torch.testing.assert_close(renamed["my_forces"], plain[spk.properties.forces])


def test_response_leaves_the_property_map_of_the_caller_alone():
    map_properties = {spk.properties.forces: "my_forces"}
    spk.model.Response(
        "energy",
        [spk.properties.forces, spk.properties.hessian],
        map_properties=map_properties,
    )
    assert map_properties == {spk.properties.forces: "my_forces"}


@pytest.mark.parametrize("response_cls", [spk.model.Forces, spk.model.Response])
def test_stress_mixed_cell_handedness(response_cls):
    positions = torch.tensor(
        [[0.2, -0.1, 0.4], [1.0, 0.6, -0.2], [0.1, 0.2, 0.3], [1.2, 0.0, 1.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    # the second cell is left-handed (its first two vectors are swapped)
    cells = torch.tensor(
        [
            [[4.0, 0.0, 0.0], [0.3, 5.0, 0.0], [0.2, 0.4, 6.0]],
            [[0.3, 5.0, 0.0], [4.0, 0.0, 0.0], [0.2, 0.4, 12.0]],
        ],
        dtype=torch.float64,
    )
    inputs = {
        spk.properties.R: positions,
        spk.properties.cell: cells,
        spk.properties.idx_m: torch.tensor([0, 0, 1, 1]),
        spk.properties.idx_i: torch.tensor([0, 2]),
        spk.properties.idx_j: torch.tensor([1, 3]),
        spk.properties.offsets: torch.zeros(2, 3, dtype=torch.float64),
    }
    inputs = spk.model.Strain()(inputs)
    inputs = spk.model.PairwiseDistances()(inputs)
    spring_constant = 1.7
    inputs[spk.properties.energy] = (
        0.5 * spring_constant * inputs[spk.properties.Rij].square().sum(dim=-1)
    )
    response = (
        response_cls(calc_stress=True)
        if response_cls is spk.model.Forces
        else response_cls(
            spk.properties.energy, [spk.properties.forces, spk.properties.stress]
        )
    )
    result = response(inputs)
    # A harmonic pair has virial k r r^T, normalized by the physical volume.
    displacement = positions[torch.tensor([1, 3])] - positions[torch.tensor([0, 2])]
    volumes = torch.tensor([120.0, 240.0], dtype=torch.float64)
    expected_stress = (
        spring_constant
        * displacement[:, :, None]
        * displacement[:, None, :]
        / volumes[:, None, None]
    )
    expected_forces = torch.stack(
        (
            spring_constant * displacement,
            -spring_constant * displacement,
        ),
        dim=1,
    ).reshape(4, 3)
    torch.testing.assert_close(result[spk.properties.stress], expected_stress)
    torch.testing.assert_close(result[spk.properties.forces], expected_forces)
    # torchmetrics flattens predictions with view(-1)
    assert result[spk.properties.stress].is_contiguous()


@pytest.mark.parametrize("response_cls", [spk.model.Forces, spk.model.Response])
def test_activated_stress_is_written_under_the_given_key(response_cls):
    from ase.build import bulk

    import schnetpack.transform as trn
    from schnetpack.model.utils import activate_model_stress

    torch.manual_seed(0)
    response = (
        response_cls()
        if response_cls is spk.model.Forces
        else response_cls(spk.properties.energy, [spk.properties.forces])
    )
    model = spk.model.NeuralNetworkPotential(
        representation=spk.model.SchNet(
            n_atom_basis=8,
            n_interactions=1,
            radial_basis=spk.nn.GaussianRBF(n_rbf=8, cutoff=4.0),
            cutoff_fn=spk.nn.CosineCutoff(4.0),
        ),
        input_modules=[spk.model.PairwiseDistances()],
        output_modules=[spk.model.Atomwise(n_in=8, output_key="energy"), response],
    )
    reference = activate_model_stress(copy.deepcopy(model), spk.properties.stress)
    model = activate_model_stress(model, "my_stress")
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.05, seed=1)
    batch = spk.interfaces.AtomsConverter(trn.ASENeighborList(cutoff=4.0))(atoms)

    out = model(dict(batch))

    assert "my_stress" in model.model_outputs
    torch.testing.assert_close(
        out["my_stress"], reference(dict(batch))[spk.properties.stress]
    )


@pytest.mark.parametrize(
    "cls, extra",
    [
        (spk.model.SchNet, {}),
        (spk.model.PaiNN, {}),
        (spk.model.SO3net, {"lmax": 1}),
        (spk.model.FieldSchNet, {}),
    ],
)
def test_representations_require_a_cutoff_fn(cls, extra):
    rbf = spk.nn.GaussianRBF(n_rbf=5, cutoff=5.0)
    with pytest.raises(TypeError, match="required positional argument: 'cutoff_fn'"):
        cls(n_atom_basis=8, n_interactions=1, radial_basis=rbf, **extra)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_field_schnet_runs_in_the_dtype_of_its_weights(dtype):
    from schnetpack.interfaces import AtomsConverter
    from schnetpack.transform import MatScipyNeighborList

    response = [spk.properties.forces, spk.properties.dipole_moment]
    net = spk.model.FieldSchNet(
        n_atom_basis=8,
        n_interactions=1,
        radial_basis=spk.nn.GaussianRBF(n_rbf=5, cutoff=5.0),
        cutoff_fn=spk.nn.CosineCutoff(5.0),
        response_properties=response,
    ).to(dtype)
    batch = AtomsConverter(MatScipyNeighborList(cutoff=5.0))(molecule("H2O"))
    batch = {k: v.to(dtype) if v.is_floating_point() else v for k, v in batch.items()}
    for module in (
        spk.model.PairwiseDistances(),
        spk.model.StaticExternalFields(response_properties=response),
    ):
        batch = module(batch)
    assert net(batch)["scalar_representation"].dtype == dtype
