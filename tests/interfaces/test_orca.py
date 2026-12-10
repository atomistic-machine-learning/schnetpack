from schnetpack.data import ASEAtomsData
from schnetpack.interfaces.orca import OrcaParser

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
