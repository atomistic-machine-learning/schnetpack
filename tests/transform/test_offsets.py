import pytest
import torch

import schnetpack.properties as structure
from schnetpack.transform import AddOffsets, RemoveOffsets


@pytest.fixture
def dummy_inputs():
    """C2H, C4H2 and CH4 with energies 83, 166 and 50."""
    n_atoms = torch.tensor([3, 6, 5])
    energies = torch.tensor([83.0, 166.0, 50.0])
    return {
        structure.Z: torch.tensor([6, 6, 1] + [6, 6, 6, 6, 1, 1] + [6, 1, 1, 1, 1]),
        structure.n_atoms: n_atoms,
        structure.idx_m: torch.repeat_interleave(torch.arange(3), n_atoms),
        "energy": energies,
        "energy_per_atom": energies / n_atoms,
    }


@pytest.fixture
def atomrefs_tensor():
    """H = 2 eV, C = 40 eV, all others 0 (zmax = 100)."""
    atomrefs = torch.zeros(100)
    atomrefs[1], atomrefs[6] = 2.0, 40.0
    return atomrefs


def molecules(inputs):
    """Each molecule of the batch as a batch of one."""
    out = []
    for m, n in enumerate(inputs[structure.n_atoms]):
        out.append(
            {
                structure.Z: inputs[structure.Z][inputs[structure.idx_m] == m],
                structure.n_atoms: n[None],
                structure.idx_m: torch.zeros(int(n), dtype=torch.long),
                "energy": inputs["energy"][m : m + 1].clone(),
                "energy_per_atom": inputs["energy_per_atom"][m : m + 1].clone(),
            }
        )
    return out


@pytest.mark.parametrize(
    "prop, mean, use_atomrefs, expected",
    [
        ("energy", 0.355, True, [-0.065, -0.13, 0.225]),
        ("energy", 21.77, False, [17.69, 35.33, -58.88]),
        ("energy", None, True, [1.01, 2.02, 2.0]),
        ("energy_per_atom", 0.355, True, [-0.022, -0.022, 0.045]),
        ("energy_per_atom", 21.77, False, [5.89, 5.89, -11.77]),
        ("energy_per_atom", None, True, [0.33, 0.33, 0.4]),
    ],
)
def test_offsets_are_removed_per_molecule_and_added_back(
    dummy_inputs, atomrefs_tensor, prop, mean, use_atomrefs, expected
):
    """RemoveOffsets runs on single molecules, as in the data pipeline; AddOffsets
    on the batch and on single molecules gives the labels back."""
    options = dict(
        property_mean=None if mean is None else torch.tensor([mean]),
        atomrefs=atomrefs_tensor if use_atomrefs else None,
        is_extensive=prop == "energy",
    )
    remove = RemoveOffsets(
        prop, remove_mean=mean is not None, remove_atomrefs=use_atomrefs, **options
    )
    add = AddOffsets(
        prop, add_mean=mean is not None, add_atomrefs=use_atomrefs, **options
    )

    removed = [remove(molecule) for molecule in molecules(dummy_inputs)]
    values = torch.cat([molecule[prop] for molecule in removed])
    assert torch.allclose(values, torch.tensor(expected), atol=1e-1)

    batch = add({**dummy_inputs, prop: values})
    torch.testing.assert_close(batch[prop], dummy_inputs[prop])
    restored = torch.cat([add(dict(molecule))[prop] for molecule in removed])
    torch.testing.assert_close(restored, dummy_inputs[prop])


# === The size of the atomref table ===
class ShortTable:
    """A stats source whose atomrefs end at oxygen, as MD17's do."""

    def __init__(self, atomrefs):
        self.atomrefs = atomrefs

    def get_atomrefs(self, prop, *args, **kwargs):
        return {prop: self.atomrefs}


@pytest.mark.parametrize("cls", [AddOffsets, RemoveOffsets])
def test_atomrefs_from_the_data_are_padded_to_zmax(cls, dummy_inputs):
    """The table keeps the size the transform was built with, whatever length the
    data's atomrefs have, so that a model built again has the same buffers."""
    atomrefs = torch.arange(9, dtype=torch.float64)
    key = "add_atomrefs" if cls is AddOffsets else "remove_atomrefs"
    transform = cls("energy", **{key: True})
    transform.initialize(ShortTable(atomrefs))

    assert transform.atomref.shape == (100,)
    assert transform.atomref.dtype == torch.float64
    assert torch.equal(transform.atomref[:9], atomrefs)
    assert not transform.atomref[9:].any()

    # 2 C + 1 H, 4 C + 2 H, 1 C + 4 H with a reference of 6 per C and 1 per H
    sign = 1 if cls is AddOffsets else -1
    expected = dummy_inputs["energy"] + sign * torch.tensor([13.0, 26.0, 10.0])
    assert torch.allclose(transform(dummy_inputs)["energy"], expected)


def test_atomrefs_beyond_zmax_are_refused():
    transform = AddOffsets("energy", add_atomrefs=True, zmax=8)
    with pytest.raises(ValueError, match="build it with a larger zmax"):
        transform.initialize(ShortTable(torch.arange(9.0)))
    # zeros beyond the table are dropped
    transform.initialize(ShortTable(torch.tensor([0.0, 1.0, 0.0, 0.0] + 6 * [0.0])))
    assert transform.atomref.shape == (8,)


@pytest.mark.parametrize("cls", [AddOffsets, RemoveOffsets])
def test_an_atomic_number_beyond_the_table_is_an_error(cls, dummy_inputs):
    key = "add_atomrefs" if cls is AddOffsets else "remove_atomrefs"
    transform = cls("energy", **{key: True})
    transform.initialize(ShortTable(torch.arange(9.0)))
    dummy_inputs[structure.Z][0] = 100
    with pytest.raises(IndexError):
        transform(dummy_inputs)
