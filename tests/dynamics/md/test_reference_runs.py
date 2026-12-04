"""
MolecularDynamics reproduces the reference runs of today's md (tests/md/reference_runs.py),
classical and ring polymer, at constant volume and pressure: positions, momenta, cells and
energies of every recorded frame. argon_rpmd_npt is left out: md's PILE barostat drifts the
centroid with the momentum it has already scaled, and the port reproduces
argon_rpmd_npt_exact_drift, md with the exact drift, instead.
"""

import numpy as np
import pytest

from tests.dynamics.md.reference_cases import run_port
from tests.md.reference_runs import CASES, load

PORTED = sorted(name for name in CASES if name != "argon_rpmd_npt")


@pytest.mark.parametrize("name", PORTED)
def test_port_reproduces_the_md_reference_run(name):
    case, frames = load(name)

    port = run_port(case, frames)

    for key, reference in frames.items():
        np.testing.assert_allclose(
            port[key], reference, rtol=0, atol=1e-10, err_msg=key
        )
