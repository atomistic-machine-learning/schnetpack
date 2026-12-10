import importlib.util
import warnings

import numpy as np
import pytest
import torch
from ase.build import bulk, molecule

import schnetpack as spk
from schnetpack.generative import VP, GaussianInterpolant


@pytest.fixture
def four_atoms():
    props = {
        spk.properties.Z: torch.tensor([6, 2, 1, 7]),
        spk.properties.R: torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]],
            dtype=torch.float64,
        ),
        spk.properties.cell: torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
        ),
        spk.properties.pbc: torch.tensor([False, False, False]),
        spk.properties.n_atoms: torch.tensor([4]),
    }
    return props


@pytest.fixture
def single_atom():
    props = {
        spk.properties.Z: torch.tensor([6]),
        spk.properties.R: torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
        spk.properties.cell: torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
        ),
        spk.properties.pbc: torch.tensor([False, False, False]),
        spk.properties.n_atoms: torch.tensor([1]),
    }
    return props


ARGON = torch.tensor(
    [
        [1.84754, 3.18883, 2.880695],
        [5.15246, 1.49962, 4.044905],
        [3.97963, 4.41599, 5.774175],
        [4.59112, 4.64244, 1.673055],
        [2.16638, 1.35756, 6.326945],
    ],
    dtype=torch.float64,
)


def argon(pbc, cutoff=5.0):
    """Argon gas in a 7 x 6 x 8 Angstrom box and its pairs within ``cutoff``, found
    by brute force over the 27 nearest images, all that 5 Angstrom reach here."""
    cell = torch.diag(torch.tensor([7.0, 6.0, 8.0], dtype=torch.float64))
    props = {
        spk.properties.Z: torch.full((5,), 18),
        spk.properties.R: ARGON,
        spk.properties.cell: cell[None],
        spk.properties.pbc: torch.tensor([pbc] * 3),
        spk.properties.n_atoms: torch.tensor([5]),
    }
    shifts = (
        torch.cartesian_prod(*[torch.arange(-1.0, 2.0)] * 3)
        if pbc
        else torch.zeros(1, 3)
    )
    offsets = shifts.double() @ cell
    rij = ARGON[None, :, None] + offsets[None, None] - ARGON[:, None, None]
    distances = rij.norm(dim=-1)
    i, j, s = ((distances > 0) & (distances < cutoff)).nonzero(as_tuple=True)
    neighbors = {
        spk.properties.idx_i: i,
        spk.properties.idx_j: j,
        spk.properties.offsets: offsets[s],
        spk.properties.Rij: rij[i, j, s],
    }
    return cutoff, props, neighbors


@pytest.fixture
def environment_periodic():
    return argon(pbc=True)


@pytest.fixture(params=[False, True], ids=["nonperiodic", "periodic"])
def environment(request):
    return argon(pbc=request.param)


@pytest.fixture
def vp():
    return GaussianInterpolant(VP())


# MACE-OFF, exported by schnetpack.interfaces.mace_interface
@pytest.fixture(scope="session")
def mace_off_archive():
    """MACE-OFF23 medium as a torch.export archive in the interface's cache;
    the first run downloads the weights. Skipped without mace-torch."""
    if importlib.util.find_spec("mace") is None:
        pytest.skip("needs mace-torch: pip install 'schnetpack[mace]'")
    from schnetpack.interfaces.mace_interface import export_mace_off

    return export_mace_off("medium")


def mace_off_structures():
    """Rattled ethanol, and ethanol in a cell smaller than twice the cutoff:
    pairs between images."""
    ethanol = molecule("CH3CH2OH")
    ethanol.rattle(0.05, seed=0)
    periodic = molecule("CH3CH2OH")
    periodic.rattle(0.05, seed=1)
    periodic.cell = [6.0, 6.5, 7.0]
    periodic.pbc = True
    periodic.center()
    return {"ethanol": ethanol, "ethanol_periodic": periodic}


@pytest.fixture(scope="session")
def mace_off_reference(mace_off_archive):
    """MACE's own energies and forces (eV, eV/Å) on :func:`mace_off_structures`,
    from eager MACE-OFF23 medium, as ``(name, atoms, energy, forces)``."""
    # import mace sets this on its first import only, and the interface has
    # undone it; e3nn's constants and MACE's pickled models need it to load
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        patch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        warnings.filterwarnings(
            "ignore", "Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected"
        )
        from mace.calculators import mace_off

        calc = mace_off(model="medium", default_dtype="float64", device="cpu")

    reference = []
    for name, atoms in mace_off_structures().items():
        atoms.calc = calc
        energy, forces = atoms.get_potential_energy(), atoms.get_forces()
        atoms.calc = None
        reference.append((name, atoms, energy, forces))
    return reference


# MACE-MP, exported by schnetpack.interfaces.mace_interface
@pytest.fixture(scope="session")
def mace_mp_archive():
    """MACE-MP-0b3 medium as a torch.export archive in the interface's cache;
    the first run downloads the weights. Skipped without mace-torch."""
    if importlib.util.find_spec("mace") is None:
        pytest.skip("needs mace-torch: pip install 'schnetpack[mace]'")
    from schnetpack.interfaces.mace_interface import export_mace_mp

    return export_mace_mp("medium-0b3")


def mace_mp_structures():
    """Strained and rattled crystals: silicon and rock salt in their primitive
    cells, smaller than the cutoff, and eight atoms of hcp titanium."""
    rng = np.random.default_rng(0)
    structures = {
        "Si": bulk("Si", "diamond", a=5.43),
        "NaCl": bulk("NaCl", "rocksalt", a=5.64),
        "Ti": bulk("Ti", "hcp", a=2.95, c=4.68).repeat((2, 2, 1)),
    }
    for atoms in structures.values():
        strain = np.eye(3) + 0.04 * rng.normal(size=(3, 3))
        atoms.set_cell(atoms.cell @ strain, scale_atoms=True)
        atoms.rattle(0.05, seed=1)
    return structures


@pytest.fixture(scope="session")
def mace_mp_reference(mace_mp_archive):
    """MACE's own energies, forces and stresses (eV, eV/Å, eV/Å³ as a 3 x 3
    matrix) on :func:`mace_mp_structures`, from eager MACE-MP-0b3 medium, as
    ``(name, atoms, energy, forces, stress)``."""
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        patch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        warnings.filterwarnings(
            "ignore", "Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected"
        )
        from mace.calculators import mace_mp

        calc = mace_mp(model="medium-0b3", default_dtype="float64", device="cpu")

    reference = []
    for name, atoms in mace_mp_structures().items():
        atoms.calc = calc
        energy, forces = atoms.get_potential_energy(), atoms.get_forces()
        stress = atoms.get_stress(voigt=False)
        atoms.calc = None
        reference.append((name, atoms, energy, forces, stress))
    return reference
