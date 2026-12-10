import pathlib
import shutil

import numpy as np

from schnetpack import properties
from schnetpack.data import ASEAtomsData
from schnetpack.interfaces.orca import (
    OrcaHessianFileParser,
    OrcaMainFileParser,
    OrcaParser,
)

# SchNetPack 1's ORCA test data (tests/data at git 5fc74ae2^): an H2O2 output with
# forces, dipole, polarizability and shielding, its Hessian file and the targets
ORCA_DATA = pathlib.Path(__file__).parents[1] / "testdata" / "orca"

OUT = """\
                                 * O   R   C   A *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.000000
  H      0.960000    0.000000    0.000000
  H     -0.240000    0.930000    0.000000

----------------------------
CARTESIAN COORDINATES (A.U.)
----------------------------
-------------------------   --------------------
FINAL SINGLE POINT ENERGY       -76.123456789
-------------------------   --------------------

                             ****ORCA TERMINATED NORMALLY****
TOTAL RUN TIME: 0 days 0 hours 0 minutes 1 seconds 0 msec
"""

HESSIAN = """\
$orca_hessian_file

$dipole_derivatives
9
     0.1  0.0  0.0
     0.0  0.2  0.0
     0.0  0.0  0.3
     0.4  0.0  0.0
     0.0  0.5  0.0
     0.0  0.0  0.6
     0.7  0.0  0.0
     0.0  0.8  0.0
     0.0  0.0  0.9
#
$end
"""

HESSIAN_WITHOUT_THE_BLOCK = """\
$orca_hessian_file

$end
"""


def test_a_molecule_whose_hessian_file_lacks_a_block_is_skipped(tmp_path):
    for name, hessian in (("a", HESSIAN), ("b", HESSIAN_WITHOUT_THE_BLOCK)):
        (tmp_path / f"{name}.out").write_text(OUT)
        (tmp_path / f"{name}.oinp.hess").write_text(hessian)
    parser = OrcaParser(
        str(tmp_path / "data.db"),
        target_properties=["energy", "dipole_derivatives"],
        distance_unit="Bohr",
    )

    parser.parse_data([str(tmp_path / "a.out"), str(tmp_path / "b.out")])

    data = ASEAtomsData(str(tmp_path / "data.db"))
    assert len(data) == 1
    assert tuple(data[0]["dipole_derivatives"].shape) == (3, 3, 3)


def orca_targets(name: str) -> dict:
    """SchNetPack 1's targets; the shielding at twice its value, since ac438715
    ("Fixed NMR ppm to atomic units conversion") set ppm2au = 2 / (alpha^2 1e6)."""
    with np.load(ORCA_DATA / f"test_orca_{name}_targets.npz") as f:
        targets = dict(f)
    if properties.shielding in targets:
        targets[properties.shielding] = 2.0 * targets[properties.shielding]
    return targets


def test_main_file_parser_reads_an_orca_output():
    parser = OrcaMainFileParser()
    parser.parse_file(str(ORCA_DATA / "test_orca.log"))
    results = parser.get_parsed()
    symbols, positions = results.pop("atoms")
    targets = orca_targets("main")

    assert symbols.tolist() == ["H", "O", "O", "H"]
    np.testing.assert_allclose(positions, targets.pop(properties.R))
    assert np.array_equal(symbols, targets.pop(properties.Z))
    assert set(results) == set(targets)
    for key, target in targets.items():
        np.testing.assert_allclose(results[key], target, err_msg=key)


def test_hessian_file_parser_reads_an_orca_hessian():
    parser = OrcaHessianFileParser()
    parser.parse_file(str(ORCA_DATA / "test_orca.oinp.hess"))
    results = parser.get_parsed()
    targets = orca_targets("hessian")

    assert results[properties.hessian].shape == (12, 12)
    assert results[properties.dipole_derivatives].shape == (12, 3)
    assert results[properties.polarizability_derivatives].shape == (12, 6)
    for key, target in targets.items():
        np.testing.assert_allclose(results[key], target, err_msg=key)


def test_orca_parser_writes_a_database(tmp_path):
    for name in ("test_orca.log", "test_orca.oinp.hess"):
        shutil.copy(ORCA_DATA / name, tmp_path / name)
    names = (
        OrcaMainFileParser.target_properties + OrcaHessianFileParser.target_properties
    )
    parser = OrcaParser(
        str(tmp_path / "orca.db"),
        target_properties=[name for name in names if name != "atoms"],
    )

    parser.parse_data([str(tmp_path / "test_orca.log")])

    assert len(parser.atomsdata) == 1
    row = parser.atomsdata[0]
    main, hessian = orca_targets("main"), orca_targets("hessian")
    assert row[properties.Z].tolist() == [1, 8, 8, 1]
    np.testing.assert_allclose(row[properties.R], main[properties.R])
    assert tuple(row[properties.dipole_moment].shape) == (1, 3)
    assert tuple(row[properties.dipole_derivatives].shape) == (4, 3, 3)
    assert tuple(row[properties.polarizability_derivatives].shape) == (4, 3, 3, 3)
    # per atom and displacement: the Cartesian dipole, and the polarizability from
    # its components xx, xy, xz, yy, yz, zz
    xx, xy, xz, yy, yz, zz = np.moveaxis(
        hessian.pop(properties.polarizability_derivatives).reshape(4, 3, 6), -1, 0
    )
    expected = {
        **{key: main[key] for key in main if key not in (properties.Z, properties.R)},
        **hessian,
        properties.dipole_derivatives: hessian[properties.dipole_derivatives].reshape(
            4, 3, 3
        ),
        properties.polarizability_derivatives: np.stack(
            [
                np.stack([xx, xy, xz], -1),
                np.stack([xy, yy, yz], -1),
                np.stack([xz, yz, zz], -1),
            ],
            -2,
        ),
    }
    assert set(expected) == set(parser.all_properties)
    for key, target in expected.items():
        value = row[key].numpy()
        np.testing.assert_allclose(value.reshape(target.shape), target, err_msg=key)
