import csv
import io
import json
import os
import tarfile

import numpy as np
import pytest
from ase import Atoms
from ase.db import connect
from ase.units import GPa

from schnetpack.data import (
    ASEAtomsData,
    AtomsDataError,
    GroupSplit,
    SubsamplePartitions,
)
from schnetpack.data.splitting import random_split
from schnetpack.datasets import MD17, MP20, QM7X, QM9, GEOMDrugs, MPTraj, rMD17
from schnetpack.datasets.download import md5sum
from schnetpack.datasets.mptraj import iter_json_object
from schnetpack.lightning import AtomsDataModule


@pytest.mark.parametrize(
    "dataset_cls, path, kwargs",
    [
        (QM9, "../testdata/test_qm9.db", {"remove_uncharacterized": True}),
        pytest.param(
            MD17,
            "../testdata/tmp/test_md17.db",
            {"molecule": "uracil"},
            marks=[pytest.mark.download, pytest.mark.slow],
        ),
    ],
    ids=["qm9", "md17"],
)
def test_dataset_splits(dataset_cls, path, kwargs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = dataset_cls(os.path.join(os.path.dirname(__file__), path), **kwargs)
    dm = AtomsDataModule(
        dataset,
        num_train=10,
        num_val=5,
        num_test=5,
        batch_size=5,
        split_file=str(tmp_path / "split.npz"),
    )
    dm.setup()
    assert len(dm.train_dataset) == 10
    assert len(dm.val_dataset) == 5
    assert len(dm.test_dataset) == 5

    assert len(list(dm.train_dataloader())) == 2
    assert len(list(dm.val_dataloader())) == 1
    assert len(list(dm.test_dataloader())) == 1


@pytest.fixture
def test_rmd17_path():
    path = os.path.join(os.path.dirname(__file__), "../testdata/tmp/test_rmd17.db")
    return path


@pytest.mark.download
@pytest.mark.slow
def test_rmd17(test_rmd17_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = rMD17(test_rmd17_path, molecule="uracil")
    md17 = AtomsDataModule(
        dataset,
        num_train=950,
        num_val=50,
        num_test=1000,
        batch_size=5,
        split_file=str(tmp_path / "split.npz"),
    )
    md17.setup()
    assert len(md17.train_dataset) == 950
    assert len(md17.val_dataset) == 50
    assert len(md17.test_dataset) == 1000

    train_idx = md17.train_dataset.subset_idx
    val_idx = md17.val_dataset.subset_idx
    test_idx = md17.test_dataset.subset_idx
    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(np.intersect1d(train_idx, test_idx)) == 0
    assert len(np.intersect1d(val_idx, test_idx)) == 0


def _mptrj_frame(rng, elements, magmom=True):
    """One MPtrj frame: a pymatgen Structure dict plus VASP labels."""
    n = len(elements)
    cell = np.diag(rng.uniform(3.0, 5.0, 3)) + rng.uniform(-0.3, 0.3, (3, 3))
    stress = rng.normal(size=(3, 3))
    return {
        "structure": {
            "@module": "pymatgen.core.structure",
            "@class": "Structure",
            "lattice": {"matrix": cell.tolist()},
            "sites": [
                {
                    "species": [{"element": el, "occu": 1}],
                    "abc": rng.random(3).tolist(),
                    "properties": {},
                    "label": el,
                }
                for el in elements
            ],
        },
        "uncorrected_total_energy": float(rng.normal()),
        "corrected_total_energy": float(rng.normal()),
        "force": rng.normal(size=(n, 3)).tolist(),
        "stress": (stress + stress.T).tolist(),
        "magmom": rng.normal(size=n).tolist() if magmom else None,
        "bandgap": 0.0,
    }


@pytest.fixture
def mptrj_raw(tmp_path):
    """A small MPtrj JSON: material id -> frame id -> frame."""
    rng = np.random.default_rng(0)
    raw = {
        f"mp-{i}": {
            f"{i}-0-{j}": _mptrj_frame(rng, ["Fe", "O", "O"][: 1 + i % 3], j % 2 == 0)
            for j in range(1 + i % 4)
        }
        for i in range(8)
    }
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with open(raw_dir / MPTraj.json_file, "w") as f:
        json.dump(raw, f, indent=1)
    return raw, raw_dir


def test_iter_json_object_across_chunks(mptrj_raw):
    raw, raw_dir = mptrj_raw
    # chunks much smaller than one value: every value needs several refills
    items = list(iter_json_object(str(raw_dir / MPTraj.json_file), chunk_size=64))
    assert items == list(raw.items())


def test_mptraj(mptrj_raw, tmp_path, monkeypatch):
    raw, raw_dir = mptrj_raw
    monkeypatch.setattr(MPTraj, "json_md5", md5sum(str(raw_dir / MPTraj.json_file)))
    monkeypatch.setattr(MPTraj, "url", "http://unused")

    dataset = MPTraj(str(tmp_path / "mptraj.db"), raw_data_path=str(raw_dir))

    frames = [
        (mp_id, frame_id, frame)
        for mp_id, material in raw.items()
        for frame_id, frame in material.items()
    ]
    assert len(dataset) == len(frames)
    assert dataset.metadata["groups_ids"]["material_idx"] == [
        i for i, material in enumerate(raw.values()) for _ in material
    ]

    for idx, (mp_id, frame_id, frame) in enumerate(frames):
        row = dataset[idx]
        cell = np.array(frame["structure"]["lattice"]["matrix"])
        abc = np.array([site["abc"] for site in frame["structure"]["sites"]])
        np.testing.assert_allclose(row["_positions"].numpy(), abc @ cell)
        np.testing.assert_allclose(row["_cell"].numpy()[0], cell)
        assert row["_pbc"].all()
        assert row["energy"].item() == pytest.approx(frame["corrected_total_energy"])
        assert row["uncorrected_energy"].item() == pytest.approx(
            frame["uncorrected_total_energy"]
        )
        np.testing.assert_allclose(row["forces"].numpy(), frame["force"])
        # VASP kbar (positive under compression) -> eV/Ang^3 (ASE sign)
        np.testing.assert_allclose(
            row["stress"].numpy()[0], -0.1 * GPa * np.array(frame["stress"])
        )
        if frame["magmom"] is None:
            assert row["magmoms"].isnan().all()
        else:
            np.testing.assert_allclose(row["magmoms"].numpy(), frame["magmom"])

        kvp = connect(dataset.datapath).get(idx + 1).key_value_pairs
        assert kvp == {"material_id": mp_id, "frame_id": frame_id}

    # the frames of one material end up in one split
    train, val, test = GroupSplit("material_idx").split(dataset, 4, 2, None)
    groups = np.array(dataset.metadata["groups_ids"]["material_idx"])
    assert sorted(train + val + test) == list(range(len(dataset)))
    for a, b in [(train, val), (train, test), (val, test)]:
        assert not set(groups[a]) & set(groups[b])


def _geom_molecule(rng, numbers, n_conformers):
    """One GEOM molecule: its conformers in the order of the file, not of energy."""
    energies = -50.0 + rng.random(n_conformers)
    return {
        "conformers": [
            {
                "xyz": np.column_stack(
                    [numbers, rng.normal(size=(len(numbers), 3))]
                ).tolist(),
                "geom_id": int(rng.integers(10**8)),
                "set": i + 1,
                "degeneracy": 1,
                "totalenergy": float(energy),
                "relativeenergy": float(627.5 * (energy - energies.min())),
                "boltzmannweight": float(rng.random()),
                "conformerweights": [0.5],
            }
            for i, energy in enumerate(energies)
        ],
        "totalconfs": n_conformers,
        "charge": 0,
        "datasets": ["plpro"],
    }


@pytest.fixture
def geom_raw(tmp_path):
    """A small drugs_crude.msgpack.tar.gz: a sequence of maps SMILES -> molecule."""
    msgpack = pytest.importorskip("msgpack")
    rng = np.random.default_rng(0)
    raw = {
        "C" * (i + 1): _geom_molecule(rng, [6.0] * (i + 1) + [1.0] * (2 * i + 4), n)
        for i, n in enumerate([4, 1, 6, 3, 2])
    }
    items = list(raw.items())
    payload = msgpack.packb(dict(items[:3])) + msgpack.packb(dict(items[3:]))
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    info = tarfile.TarInfo("drugs_crude.msgpack")
    info.size = len(payload)
    with tarfile.open(raw_dir / GEOMDrugs.tar_file, "w:gz") as tar:
        tar.addfile(info, io.BytesIO(payload))
    return raw, raw_dir


@pytest.mark.parametrize("num_conformers", [None, 3])
def test_geom_drugs(geom_raw, num_conformers, tmp_path, monkeypatch):
    raw, raw_dir = geom_raw
    monkeypatch.setattr(GEOMDrugs, "tar_md5", md5sum(str(raw_dir / GEOMDrugs.tar_file)))
    monkeypatch.setattr(GEOMDrugs, "url", "http://unused")

    datapath = str(tmp_path / "geom_drugs.db")
    dataset = GEOMDrugs(
        datapath, num_conformers=num_conformers, raw_data_path=str(raw_dir)
    )

    # the lowest-energy conformers of each molecule, sorted by energy
    conformers = [
        (idx, smiles, conformer)
        for idx, (smiles, molecule) in enumerate(raw.items())
        for conformer in sorted(molecule["conformers"], key=lambda c: c["totalenergy"])[
            :num_conformers
        ]
    ]
    assert len(dataset) == (16 if num_conformers is None else 12)
    assert len(dataset) == len(conformers)
    assert dataset.metadata["groups_ids"]["molecule_idx"] == [
        idx for idx, _, _ in conformers
    ]

    for idx, (_, smiles, conformer) in enumerate(conformers):
        row = dataset[idx]
        xyz = np.array(conformer["xyz"])
        assert row["_atomic_numbers"].tolist() == xyz[:, 0].tolist()
        np.testing.assert_array_equal(row["_positions"].numpy(), xyz[:, 1:])
        assert not row["_pbc"].any()
        assert row["energy"].item() == conformer["totalenergy"]
        assert row["relative_energy"].item() == conformer["relativeenergy"]
        assert row["boltzmann_weight"].item() == conformer["boltzmannweight"]

        kvp = connect(dataset.datapath).get(idx + 1).key_value_pairs
        assert kvp == {"smiles": smiles, "geom_id": conformer["geom_id"]}

    # the conformers of one molecule end up in one split
    train, val, test = GroupSplit("molecule_idx").split(dataset, 3, 1, None)
    groups = np.array(dataset.metadata["groups_ids"]["molecule_idx"])
    assert sorted(train + val + test) == list(range(len(dataset)))
    for a, b in [(train, val), (train, test), (val, test)]:
        assert not set(groups[a]) & set(groups[b])

    # a database built with another selection is not reused silently
    with pytest.raises(AtomsDataError, match="num_conformers"):
        GEOMDrugs(datapath, num_conformers=1)


def _mp20_cif(cellpar, symbols, frac):
    """A crystal as pymatgen writes it in the MP-20 CSV files: P1, every site listed."""
    a, b, c, alpha, beta, gamma = cellpar
    sites = "\n".join(
        f"  {el}  {el}{i}  1  {x:.8f}  {y:.8f}  {z:.8f}  1"
        for i, (el, (x, y, z)) in enumerate(zip(symbols, frac))
    )
    return f"""# generated using pymatgen
data_X
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   {a:.8f}
_cell_length_b   {b:.8f}
_cell_length_c   {c:.8f}
_cell_angle_alpha   {alpha:.8f}
_cell_angle_beta   {beta:.8f}
_cell_angle_gamma   {gamma:.8f}
_symmetry_Int_Tables_number   1
loop_
 _symmetry_equiv_pos_site_id
 _symmetry_equiv_pos_as_xyz
  1  'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_symmetry_multiplicity
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
{sites}
"""


@pytest.fixture
def mp20_raw(tmp_path):
    """MP-20's three CSV files with 3, 2 and 1 crystals."""
    rng = np.random.default_rng(0)
    header = [
        "",
        "material_id",
        "formation_energy_per_atom",
        "band_gap",
        "pretty_formula",
        "e_above_hull",
        "elements",
        "cif",
        "spacegroup.number",
    ]
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    records = {}
    for split, n in [("train", 3), ("val", 2), ("test", 1)]:
        records[split] = []
        for i in range(n):
            symbols = ["Ga", "Te", "O", "Li"][: 1 + (len(records[split]) + n) % 4]
            frac = rng.random((len(symbols), 3)).round(6)
            frac[0] = [1 / 3, 0.66657, 0.25]  # read as written, not rounded to 2/3
            record = {
                "material_id": f"mp-{split}{i}",
                "cellpar": np.concatenate(
                    [3 + 4 * rng.random(3), 60 + 60 * rng.random(3)]
                ),
                "symbols": symbols,
                "frac": frac.round(8),
                "formation_energy_per_atom": float(rng.normal()),
                "band_gap": float(rng.random()),
                "e_above_hull": float(rng.random() / 10),
            }
            records[split].append(record)
        with open(raw_dir / f"{split}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i, r in enumerate(records[split]):
                writer.writerow(
                    [
                        i,
                        r["material_id"],
                        repr(r["formation_energy_per_atom"]),
                        repr(r["band_gap"]),
                        "".join(r["symbols"]),
                        repr(r["e_above_hull"]),
                        str(sorted(set(r["symbols"]))),
                        _mp20_cif(r["cellpar"], r["symbols"], r["frac"]),
                        1,
                    ]
                )
    return records, raw_dir


def test_mp20(mp20_raw, tmp_path, monkeypatch):
    records, raw_dir = mp20_raw
    md5 = {split: md5sum(str(raw_dir / f"{split}.csv")) for split in MP20.md5}
    monkeypatch.setattr(MP20, "md5", md5)
    monkeypatch.setattr(MP20, "url", "http://unused/{split}.csv")

    dataset = MP20(str(tmp_path / "mp20.db"), raw_data_path=str(raw_dir))

    rows = [r for split in ["train", "val", "test"] for r in records[split]]
    assert len(dataset) == len(rows)
    assert dataset.metadata["splits"] == {
        "train": [[0, 1, 2]],
        "val": [[3, 4]],
        "test": [[5]],
    }
    for idx, r in enumerate(rows):
        atoms = connect(dataset.datapath).get(idx + 1).toatoms()
        assert atoms.get_chemical_symbols() == r["symbols"]
        assert atoms.pbc.all()
        np.testing.assert_allclose(
            atoms.cell.cellpar(), r["cellpar"].round(8), atol=1e-6
        )
        np.testing.assert_allclose(
            atoms.get_scaled_positions(wrap=False), r["frac"], atol=1e-8
        )
        row = dataset[idx]
        np.testing.assert_allclose(row["_positions"].numpy(), atoms.positions)
        for key in MP20._native_property_units():
            assert row[key].item() == r[key]
        kvp = connect(dataset.datapath).get(idx + 1).key_value_pairs
        assert kvp == {"material_id": r["material_id"]}

    # the published split, as the data config selects it
    train, val, test = SubsamplePartitions(["train", "val", "test"]).split(
        dataset, 3, 2, None
    )
    assert (sorted(train), sorted(val), test) == ([0, 1, 2], [3, 4], [5])


@pytest.mark.parametrize("sizes", [(50, 10, None), (15, 10, None), (0.8, 0.3, None)])
def test_random_split_refuses_more_than_the_dataset(sizes):
    """Sizes that need more structures than the dataset holds raise, instead of
    cutting the later partitions short."""
    with pytest.raises(ValueError, match="dataset holds 20"):
        random_split(20, *sizes)


def test_random_split_fills_the_rest():
    """The undefined partition gets the rest, also when that is nothing."""
    assert [len(p) for p in random_split(20, 15, 5, None)] == [15, 5, 0]
    assert [len(p) for p in random_split(20, 0.5, 0.25, None)] == [10, 5, 5]


def test_random_split_takes_float_sizes():
    """A float 1.0 is the whole dataset, a whole float is a count, and numpy
    fractions stay fractions; every index is an int."""
    assert [len(p) for p in random_split(20, 1.0, None)] == [20, 0]
    assert [len(p) for p in random_split(20, 10.0, 5, None)] == [10, 5, 5]
    parts = random_split(20, np.float32(0.5), None)
    assert [len(p) for p in parts] == [10, 10]
    assert all(isinstance(i, int) for p in parts for i in p)


def test_qm7x_property_names_are_distinct():
    """Each property needs its own name. Otherwise the property tables collapse and
    one property silently loads the data of another."""
    names = [
        QM7X.forces,
        QM7X.energy,
        QM7X.Eat,
        QM7X.EPBE0,
        QM7X.EMBD,
        QM7X.FPBE0,
        QM7X.FMBD,
        QM7X.RMSD,
    ]
    assert len(set(names)) == len(names)
    assert set(QM7X._native_property_units()) == set(names)
    assert set(QM7X.property_dataset_keys) == set(names)
    assert QM7X.property_dataset_keys[QM7X.FPBE0] == "pbe0FOR"
    assert QM7X.property_dataset_keys[QM7X.FMBD] == "vdwFOR"


@pytest.mark.parametrize(
    "name",
    [
        "ASEAtomsData",
        "AtomsCache",
        "AtomsLoader",
        "RandomSplit",
        "calculate_stats",
    ],
)
def test_datasets_still_pass_on_the_data_api(name):
    """Older releases exported all of schnetpack.data from schnetpack.datasets."""
    import schnetpack as spk

    assert getattr(spk.datasets, name) is getattr(spk.data, name)


def test_datasets_still_pass_on_the_deprecated_datamodule():
    import schnetpack as spk
    from schnetpack.lightning import AtomsDataModule

    with pytest.warns(DeprecationWarning, match="moved to"):
        assert spk.datasets.AtomsDataModule is AtomsDataModule


def test_qm7x_interrupted_extraction_leaves_no_partial_file(tmp_path, monkeypatch):
    """A partial file under the target name would be reused by later runs."""
    import lzma

    import schnetpack.datasets.qm7x as qm7x_module

    content = bytes(range(256)) * 4096
    source = tmp_path / "1000.xz"
    with lzma.open(source, "wb") as f:
        f.write(content)
    target = tmp_path / "1000.hdf5"

    def interrupted_copy(fin, fout):
        fout.write(fin.read(1000))
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(qm7x_module.shutil, "copyfileobj", interrupted_copy)
        with pytest.raises(KeyboardInterrupt):
            qm7x_module.extract_xz(str(source), str(target))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1000.xz"]

    qm7x_module.extract_xz(str(source), str(target))
    assert target.read_bytes() == content


def test_subsample_partitions_on_a_view_returns_positions_in_the_view(tmp_path):
    """The partitions hold db rows; on a view the split gives positions in the
    view, as the data module reads them."""
    path = str(tmp_path / "rows.db")
    db = ASEAtomsData.create(path, distance_unit="Ang", property_unit_dict={})
    db.add_systems([{}] * 12, [Atoms("H")] * 12)
    db.update_metadata(
        splits={"train": [[0, 1, 2, 3, 4, 5]], "val": [[6, 7]], "test": [[8, 9]]}
    )
    view = ASEAtomsData(path, subset_idx=list(range(1, 12)))
    parts = SubsamplePartitions(["train", "val", "test"]).split(view, None, None, None)
    assert [sorted(view.subset_idx[i] for i in p) for p in parts] == [
        [1, 2, 3, 4, 5],
        [6, 7],
        [8, 9],
    ]


def test_qm9_units_convert(tmp_path):
    """QM9's Bohr units ('a0') convert; units ase.units lacks raise a ValueError
    naming them instead of an AttributeError."""
    import ase.units

    path = str(tmp_path / "qm9.db")
    ASEAtomsData.create(
        path, distance_unit="Ang", property_unit_dict=QM9._native_property_units()
    )
    data = ASEAtomsData(path, property_units={QM9.alpha: "Ang Ang Ang"})
    assert data.conversions[QM9.alpha] == pytest.approx(ase.units.Bohr**3)
    with pytest.raises(ValueError, match="GHz"):
        ASEAtomsData(path, property_units={QM9.A: "MHz"})


@pytest.fixture
def bot_check_url():
    """A local server that answers like figshare's bot check: 202, text/html and
    an empty body."""
    import http.server
    import threading

    class BotCheck(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(202)
            self.send_header("Content-Type", "text/html; charset=UTF-8")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), BotCheck)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


def test_dataset_downloads_refuse_a_bot_check_page(
    bot_check_url, tmp_path, monkeypatch
):
    """QM9 kept figshare's empty bot-check page as the downloaded file."""
    monkeypatch.setattr(QM9, "base_urls", [bot_check_url])
    with pytest.raises(AtomsDataError, match="202"):
        QM9.__new__(QM9)._download_file("3195395", str(tmp_path / "atomrefs.txt"))

    archive = rMD17.__new__(rMD17)
    archive.download_urls = [bot_check_url + "rmd17.tar.bz2"]
    with pytest.raises(AtomsDataError, match="empty"):
        archive._download_archive(str(tmp_path / "rmd17.tar.bz2"))


def test_qm9_download_reads_the_property_names_once(tmp_path, monkeypatch):
    """The parse read the db metadata once per molecule (~93 s over QM9)."""
    import shutil
    import tarfile

    from schnetpack.data import atoms as atoms_module

    raw = tmp_path / "raw"
    (raw / "xyz").mkdir(parents=True)
    values = " ".join(str(1.0 + k) for k in range(15))
    for i in (1, 2):
        (raw / "xyz" / f"dsgdb9nsd_{i:06d}.xyz").write_text(
            f"2\ngdb {i} {values}\nH 0.0 0.0 0.0 0.0\nH 0.0 0.0 0.74 0.0\n"
            "1.0 1.0\nH\nH\n"
        )
    with tarfile.open(raw / "gdb9.tar.gz", "w:gz") as tar:
        for f in sorted((raw / "xyz").iterdir()):
            tar.add(f, arcname=f.name)
    (raw / "atomrefs.txt").write_text(
        "\n" * 5 + "".join(f"{e} " + " 0.0" * 7 + "\n" for e in "HCNOF")
    )
    (raw / "uncharacterized.txt").write_text("\n" * 9 + "\n")
    files = {
        QM9.file_ids["data"]: "gdb9.tar.gz",
        QM9.file_ids["atomrefs"]: "atomrefs.txt",
        QM9.file_ids["uncharacterized"]: "uncharacterized.txt",
    }
    monkeypatch.setattr(
        QM9,
        "_download_file",
        lambda self, file_id, dest: shutil.copy(raw / files[file_id], dest),
    )
    reads = []
    names = atoms_module.ASEAtomsData.available_properties.fget
    monkeypatch.setattr(
        atoms_module.ASEAtomsData,
        "available_properties",
        property(lambda self: reads.append(1) or names(self)),
    )

    data = QM9(str(tmp_path / "qm9.db"), remove_uncharacterized=True)
    assert len(reads) <= 1
    assert data[1][QM9.U0].item() == 11.0  # the 11th value: U0


def test_qm7x_skips_the_listed_duplicates(tmp_path, monkeypatch):
    """The duplicates are looked up once per conformer (4.2 M times): a set, not
    a list of 1900 ids."""
    import h5py

    from schnetpack.datasets import qm7x as qm7x_module

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "DupMols.dat").write_text("Geom-m1-i1-c1-opt\n")
    path = raw / "1000.hdf5"
    with h5py.File(path, "w") as f:
        for name in ("Geom-m1-i1-c1-opt", "Geom-m1-i1-c1-d1", "Geom-m2-i1-c1-opt"):
            mol = name.split("-")[1]
            conf = f.require_group(mol).create_group(name)
            conf["atXYZ"] = np.zeros((1, 3))
            conf["atNUM"] = np.array([1])
            for key in QM7X.property_dataset_keys.values():
                conf[key] = np.zeros(1)
    monkeypatch.setattr(QM7X, "_download_data", lambda self, tar_dir: [str(path)])
    monkeypatch.setattr(qm7x_module, "download_and_check", lambda *args: None)

    data = QM7X(str(tmp_path / "qm7x.db"), raw_data_path=str(raw))
    assert len(data) == 1
    assert isinstance(data.duplicates_ids, set)


def test_the_materials_project_config_opens_an_existing_db_without_a_key(tmp_path):
    import hydra
    from ase import Atoms
    from hydra import compose, initialize_config_dir

    import schnetpack
    import schnetpack.cli  # noqa: F401  (the config resolvers)

    with connect(tmp_path / "materials_project.db") as db:
        db.write(
            Atoms("Si2", positions=[[0, 0, 0], [1.3] * 3], cell=[5] * 3, pbc=True),
            data={"formation_energy_per_atom": [0.1]},
        )
        db.metadata = {
            "_property_unit_dict": {"formation_energy_per_atom": "eV"},
            "_distance_unit": "Ang",
        }
    config_dir = os.path.join(os.path.dirname(schnetpack.__file__), "configs")
    with initialize_config_dir(config_dir, version_base="1.2"):
        config = compose(
            "train", overrides=["data=materials_project", f"run.data_dir={tmp_path}"]
        )

    assert len(hydra.utils.instantiate(config.data.dataset)) == 1


def test_rmd17_does_not_reuse_md17s_free_atom_energies():
    # rMD17 is PBE/def2-SVP, MD17 FHI-aims PBE: one table cannot hold both
    from schnetpack.datasets.md17 import GDML_ATOMREFS
    from schnetpack.datasets.rmd17 import rMD17

    assert GDML_ATOMREFS not in rMD17._atomrefs.values()
