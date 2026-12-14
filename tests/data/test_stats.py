"""
Unit tests for the explicit-indices interface of the statistics functions.

`calculate_stats` and `estimate_atomrefs` accept the dataset plus an explicit
index list and must compute on the raw data — regardless of any transforms or
split label attached to the dataset they are handed.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

import schnetpack.properties as structure
from schnetpack.data import (
    ASEAtomsData,
    calculate_stats,
    estimate_atomrefs,
    fit_atomrefs,
    structure_stats,
)
from schnetpack.transform import RemoveOffsets

from .conftest import ENERGY


def _shift_transform(offset):
    """A self-contained transform that shifts the energy on every access."""
    return RemoveOffsets(
        ENERGY,
        remove_mean=True,
        is_extensive=True,
        property_mean=torch.tensor([offset]),
    )


def _transformed_view(datapath):
    """A dataset view with both plain and split-specific transforms attached."""
    base = ASEAtomsData(
        datapath,
        transforms=[_shift_transform(100.0)],
        train_transforms=[_shift_transform(200.0)],
    )
    return base.subset(list(range(len(base))), split="train")


def _manual_per_atom_mean(datapath, indices):
    raw = ASEAtomsData(datapath)
    per_atom = [raw[i][ENERGY] / raw[i][structure.n_atoms] for i in indices]
    return torch.cat(per_atom).mean()


def test_calculate_stats_with_indices_yields_raw_statistics(stats_dbpath):
    view = _transformed_view(stats_dbpath)
    indices = list(range(10))

    mean, _std = calculate_stats(view, divide_by_atoms={ENERGY: True}, indices=indices)[
        ENERGY
    ]

    expected = _manual_per_atom_mean(stats_dbpath, indices)
    expected_all = _manual_per_atom_mean(stats_dbpath, range(len(view)))
    assert not torch.allclose(expected, expected_all)  # indices must matter
    assert torch.allclose(mean.double(), expected.double())


def test_estimate_atomrefs_with_indices_yields_raw_estimates(stats_dbpath):
    view = _transformed_view(stats_dbpath)
    indices = list(range(10))

    atomrefs = estimate_atomrefs(view, is_extensive={ENERGY: True}, indices=indices)[
        ENERGY
    ]

    raw_subset = ASEAtomsData(stats_dbpath).subset(indices)
    expected = estimate_atomrefs(raw_subset, is_extensive={ENERGY: True})[ENERGY]

    assert torch.count_nonzero(expected) > 0
    assert torch.allclose(atomrefs, expected)


ETHANOL = [1] * 6 + [6] * 2 + [8]
ASPIRIN = [1] * 8 + [6] * 9 + [8] * 4


def _flat(molecules, y):
    """y, n_atoms, owner, Z of structures given by their atomic numbers."""
    n_atoms = torch.tensor([len(m) for m in molecules])
    owner = torch.repeat_interleave(torch.arange(len(molecules)), n_atoms)
    Z = torch.tensor([z for m in molecules for z in m])
    return y, n_atoms, owner, Z


def test_atomrefs_of_few_compositions_are_refused():
    """One molecule's frames (or fewer molecules than elements) do not determine
    one value per element: the fit says so instead of a singular-matrix error."""
    for molecules in ([ETHANOL] * 20, [ETHANOL] * 10 + [ASPIRIN] * 10):
        y = -1000.0 * torch.tensor([len(m) for m in molecules], dtype=torch.float64)
        with pytest.raises(ValueError, match="fewer compositions than elements"):
            fit_atomrefs(*_flat(molecules, y), is_extensive=True)


def test_estimate_atomrefs_of_one_element(tmp_path):
    """The db route fits one element as the cache route does (it raised in
    linalg.inv on a squeezed count matrix)."""
    path = str(tmp_path / "si.db")
    db = ASEAtomsData.create(
        path, distance_unit="Ang", property_unit_dict={ENERGY: "eV"}
    )
    sizes = [2, 8, 16]
    atoms = [Atoms(numbers=[14] * n, positions=np.random.rand(n, 3)) for n in sizes]
    energies = [-5.4 * n + 0.01 * k for k, n in enumerate(sizes)]
    db.add_systems([{ENERGY: np.array([e])} for e in energies], atoms)

    ref = estimate_atomrefs(ASEAtomsData(path), {ENERGY: True})[ENERGY]
    expected = fit_atomrefs(
        *_flat([[14] * n for n in sizes], torch.tensor(energies, dtype=torch.float64)),
        is_extensive=True,
    )
    assert ref.dtype == torch.float64
    torch.testing.assert_close(ref, expected)


def test_atomrefs_of_an_intensive_property_fit_its_mean_reference(tmp_path):
    """An energy per atom is the mean of its atoms' references, as RemoveOffsets
    removes them for is_extensive=False: the fit recovers them from the type
    fractions, and the statistics of what is left are 0 on both routes."""
    ref = torch.zeros(100, dtype=torch.float64)
    ref[[1, 6, 8]] = torch.tensor([-0.5, -38.0, -75.0], dtype=torch.float64)
    molecules = [ETHANOL, ASPIRIN, [1, 1, 8], [6, 8, 8], [1] * 4 + [6]]
    flat = _flat(molecules, torch.zeros(len(molecules), dtype=torch.float64))
    n_atoms, owner, Z = flat[1:]
    y = torch.zeros_like(flat[0]).index_add_(0, owner, ref[Z]) / n_atoms

    fitted = fit_atomrefs(y, n_atoms, owner, Z, is_extensive=False)
    torch.testing.assert_close(fitted, ref)
    mean, std = structure_stats(y, n_atoms, owner, Z, False, fitted)
    assert abs(mean) < 1e-9 and std < 1e-9

    path = str(tmp_path / "per_atom.db")
    db = ASEAtomsData.create(
        path, distance_unit="Ang", property_unit_dict={ENERGY: "eV"}
    )
    atoms = [Atoms(numbers=m, positions=np.random.rand(len(m), 3)) for m in molecules]
    db.add_systems([{ENERGY: np.array([float(e)])} for e in y], atoms)
    data = ASEAtomsData(path)
    torch.testing.assert_close(estimate_atomrefs(data, {ENERGY: False})[ENERGY], ref)
    mean, std = calculate_stats(data, {ENERGY: False}, atomref={ENERGY: ref})[ENERGY]
    assert abs(mean) < 1e-9 and std < 1e-9


def test_the_statistics_passes_leave_the_global_generator_untouched(stats_dbpath):
    # a run that computes the statistics and one that reads them from a file
    # draw the same seeds after
    data = ASEAtomsData(stats_dbpath)
    state = torch.random.get_rng_state()
    calculate_stats(data, divide_by_atoms={ENERGY: True}, indices=list(range(10)))
    estimate_atomrefs(data, is_extensive={ENERGY: True}, indices=list(range(10)))
    assert torch.equal(state, torch.random.get_rng_state())
