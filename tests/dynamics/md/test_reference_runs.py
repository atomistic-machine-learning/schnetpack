"""
MolecularDynamics reproduces the reference runs of today's md (tests/md/reference_runs.py)
for the classical cases: positions, momenta, cells and energies of every recorded frame.
"""

import numpy as np
import pytest

from tests.dynamics.md.reference_cases import run_port
from tests.md.reference_runs import CASES, load

CLASSICAL = sorted(
    name
    for name, case in CASES.items()
    if case["n_beads"] == 1 and case["barostat"] is None
)


@pytest.mark.parametrize("name", CLASSICAL)
def test_port_reproduces_the_md_reference_run(name):
    case, frames = load(name)

    port = run_port(case, frames)

    for key, reference in frames.items():
        np.testing.assert_allclose(
            port[key], reference, rtol=0, atol=1e-10, err_msg=key
        )
