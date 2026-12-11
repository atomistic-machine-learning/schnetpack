import pytest
import torch

import schnetpack as spk
from schnetpack import properties


def test_lj_parameters_are_sigma_and_four_epsilon():
    model = spk.model.LJModel(
        r_equilibrium=1.0, well_depth=4.0, cutoff=5.0, healing_length=0.5
    ).double()

    f64 = torch.float64

    def dimer(r):
        return {
            properties.Z: torch.tensor([18, 18]),
            properties.R: torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], dtype=f64),
            properties.idx_i: torch.tensor([0, 1]),
            properties.idx_j: torch.tensor([1, 0]),
            properties.offsets: torch.zeros(2, 3, dtype=f64),
            properties.idx_m: torch.tensor([0, 0]),
            properties.n_atoms: torch.tensor([2]),
            properties.cell: torch.zeros(1, 3, 3, dtype=f64),
        }

    # zero at sigma, the minimum of depth epsilon = well_depth / 4 at 2^(1/6) sigma
    assert model(dimer(1.0))[properties.energy].item() == pytest.approx(0, abs=1e-12)
    out = model(dimer(2 ** (1 / 6)))
    assert out[properties.energy].item() == pytest.approx(-1.0, rel=1e-9)
    assert out[properties.forces].abs().max().item() == pytest.approx(0, abs=1e-9)
