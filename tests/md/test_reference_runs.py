"""Today's md reproduces its reference runs, so the files of tests/testdata/md_reference
hold what md does (see reference_runs.py)."""

import numpy as np
import pytest
import torch
from ase.build import molecule

from schnetpack import properties

from .reference_runs import CASES, HarmonicPairs, load, run_md


@pytest.mark.parametrize("name", sorted(CASES))
def test_md_reproduces_its_reference_run(name):
    case, frames = load(name)
    assert case == CASES[name]

    rerun = run_md(case, frames)

    assert rerun.keys() == frames.keys()
    for key, expected in frames.items():
        np.testing.assert_allclose(
            rerun[key], expected, rtol=1e-10, atol=1e-10, err_msg=key
        )


def test_harmonic_pairs_forces_are_minus_the_gradient_of_its_energy():
    atoms = molecule("CH3OH")
    model = HarmonicPairs(atoms.positions, k=20.0)
    positions = torch.tensor(np.tile(atoms.positions, (2, 1)))
    positions = positions + 0.05 * torch.randn(positions.shape, dtype=torch.float64)
    positions.requires_grad_()

    outputs = model({properties.R: positions})
    (gradient,) = torch.autograd.grad(outputs[properties.energy].sum(), positions)

    assert outputs[properties.energy].shape == (2,)
    torch.testing.assert_close(outputs[properties.forces], -gradient)
