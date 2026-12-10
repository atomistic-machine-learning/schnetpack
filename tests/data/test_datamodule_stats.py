"""
Tests for the datamodule's statistics plumbing: the train-partition
fingerprint and the on-disk statistics cache derived from the split file.
"""

import os

import numpy as np
import pytest
import torch
from ase import Atoms

import schnetpack.data.provider
import schnetpack.units
from schnetpack.data import (
    ASEAtomsData,
    GroupSplit,
    calculate_stats,
    estimate_atomrefs,
)
from schnetpack.data.provider import StatsAtomrefProvider
from schnetpack.lightning import AtomsDataModule

from .conftest import ENERGY, H_ATOMREF


def _make_dm(datapath, split_file, num_train=10, **kwargs):
    return AtomsDataModule(
        ASEAtomsData(datapath),
        batch_size=5,
        num_train=num_train,
        num_val=5,
        split_file=str(split_file),
        num_workers=0,
        **kwargs,
    )


def _count_stats_calls(monkeypatch):
    calls = []

    def counting_calculate_stats(*args, **kwargs):
        calls.append(1)
        return calculate_stats(*args, **kwargs)

    monkeypatch.setattr(
        schnetpack.data.provider, "calculate_stats", counting_calculate_stats
    )
    return calls


def _count_atomref_calls(monkeypatch):
    calls = []

    def counting_estimate_atomrefs(*args, **kwargs):
        calls.append(1)
        return estimate_atomrefs(*args, **kwargs)

    monkeypatch.setattr(
        schnetpack.data.provider, "estimate_atomrefs", counting_estimate_atomrefs
    )
    return calls


def test_train_fingerprint_is_deterministic_across_create_and_load(
    stats_dbpath, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    split_file = tmp_path / "split.npz"

    dm_create = _make_dm(stats_dbpath, split_file)
    dm_create.setup()

    dm_load = _make_dm(stats_dbpath, split_file)
    dm_load.setup()

    assert isinstance(dm_create.train_fingerprint, str)
    assert len(dm_create.train_fingerprint) > 0
    assert dm_load.train_fingerprint == dm_create.train_fingerprint


def test_train_fingerprint_changes_with_partition(stats_dbpath, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    dm_a = _make_dm(stats_dbpath, tmp_path / "split_a.npz", num_train=10)
    dm_a.setup()
    dm_b = _make_dm(stats_dbpath, tmp_path / "split_b.npz", num_train=12)
    dm_b.setup()

    assert dm_a.train_fingerprint != dm_b.train_fingerprint


def test_second_datamodule_reads_stats_from_disk(stats_dbpath, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = _count_stats_calls(monkeypatch)
    split_file = tmp_path / "split.npz"

    dm_first = _make_dm(stats_dbpath, split_file)
    dm_first.setup()
    first = dm_first.get_stats(ENERGY, True, False)
    assert len(calls) == 1

    dm_second = _make_dm(stats_dbpath, split_file)
    dm_second.setup()
    second = dm_second.get_stats(ENERGY, True, False)

    assert len(calls) == 1  # read from disk, not recomputed
    assert second[0] == first[0]
    assert second[1] == first[1]


def test_stats_file_written_next_to_split_file(stats_dbpath, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dm = _make_dm(stats_dbpath, tmp_path / "split.npz")
    dm.setup()
    dm.get_stats(ENERGY, True, False)

    assert os.path.exists(tmp_path / "split_stats.npz")


def test_split_lock_is_written_next_to_split_file(stats_dbpath, tmp_path, monkeypatch):
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dm = _make_dm(stats_dbpath, data_dir / "split.npz")
    dm.setup()
    dm.get_stats(ENERGY, True, False)

    assert os.path.exists(data_dir / ".splitting.lock")
    assert "splitting.lock" not in os.listdir(data_dir)
    assert os.listdir(workdir) == []


def test_the_cache_lock_is_hidden(stats_dbpath, tmp_path):
    dm = _make_dm(
        stats_dbpath, tmp_path / "split.npz", cache=True, cache_dir=tmp_path / "cache"
    )
    dm.setup()
    assert os.path.exists(tmp_path / ".cache.lock")
    assert "cache.lock" not in os.listdir(tmp_path)


def test_fingerprint_mismatch_triggers_recompute(stats_dbpath, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = _count_stats_calls(monkeypatch)
    stats_file = str(tmp_path / "stats.npz")
    dataset = ASEAtomsData(stats_dbpath)

    provider_a = StatsAtomrefProvider(dataset, list(range(10)), stats_file=stats_file)
    provider_a.get_stats(ENERGY, True, False)
    assert len(calls) == 1

    # same partition: served from disk
    provider_same = StatsAtomrefProvider(
        dataset, list(range(10)), stats_file=stats_file
    )
    provider_same.get_stats(ENERGY, True, False)
    assert len(calls) == 1

    # different partition: stored entries are invalid, recompute
    provider_b = StatsAtomrefProvider(dataset, list(range(12)), stats_file=stats_file)
    provider_b.get_stats(ENERGY, True, False)
    assert len(calls) == 2


def test_stats_file_without_npz_extension_is_read_back(
    stats_dbpath, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    calls = _count_stats_calls(monkeypatch)
    stats_file = str(tmp_path / "mystats")  # np.savez appends ".npz"
    dataset = ASEAtomsData(stats_dbpath)

    provider_a = StatsAtomrefProvider(dataset, list(range(10)), stats_file=stats_file)
    provider_a.get_stats(ENERGY, True, False)
    assert len(calls) == 1

    provider_b = StatsAtomrefProvider(dataset, list(range(10)), stats_file=stats_file)
    provider_b.get_stats(ENERGY, True, False)
    assert len(calls) == 1  # read from disk, not recomputed


def test_regenerated_split_invalidates_persisted_stats(
    stats_dbpath, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    calls = _count_stats_calls(monkeypatch)
    split_file = tmp_path / "split.npz"

    dm_first = _make_dm(stats_dbpath, split_file, num_train=10)
    dm_first.setup()
    dm_first.get_stats(ENERGY, True, False)
    assert len(calls) == 1

    # regenerate the split: same files, different train partition
    os.remove(split_file)
    dm_new = _make_dm(stats_dbpath, split_file, num_train=12)
    dm_new.setup()
    dm_new.get_stats(ENERGY, True, False)
    assert len(calls) == 2  # stored stats belong to the old partition


def test_corrupt_stats_file_is_ignored_and_rewritten(
    stats_dbpath, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    calls = _count_stats_calls(monkeypatch)
    stats_file = tmp_path / "stats.npz"
    stats_file.write_bytes(b"not an npz file")  # e.g. a crash mid-write

    provider = StatsAtomrefProvider(
        ASEAtomsData(stats_dbpath), list(range(10)), stats_file=str(stats_file)
    )
    provider.get_stats(ENERGY, True, False)
    assert len(calls) == 1  # computed despite the unreadable file

    # the file was rewritten: a second provider reads instead of recomputes
    provider_second = StatsAtomrefProvider(
        ASEAtomsData(stats_dbpath), list(range(10)), stats_file=str(stats_file)
    )
    provider_second.get_stats(ENERGY, True, False)
    assert len(calls) == 1


def test_stats_file_none_disables_persistence(stats_dbpath, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = _count_stats_calls(monkeypatch)
    split_file = tmp_path / "split.npz"

    dm_first = _make_dm(stats_dbpath, split_file, stats_file=None)
    dm_first.setup()
    dm_first.get_stats(ENERGY, True, False)

    assert not os.path.exists(tmp_path / "split_stats.npz")

    dm_second = _make_dm(stats_dbpath, split_file, stats_file=None)
    dm_second.setup()
    dm_second.get_stats(ENERGY, True, False)
    assert len(calls) == 2  # nothing persisted, so it recomputes


def test_second_datamodule_reads_estimated_atomrefs_from_disk(
    stats_dbpath, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    calls = _count_atomref_calls(monkeypatch)
    split_file = tmp_path / "split.npz"

    dm_first = _make_dm(stats_dbpath, split_file)
    dm_first.setup()
    first = dm_first.get_atomrefs(ENERGY, True)[ENERGY]
    assert len(calls) == 1

    dm_second = _make_dm(stats_dbpath, split_file)
    dm_second.setup()
    second = dm_second.get_atomrefs(ENERGY, True)[ENERGY]

    assert len(calls) == 1  # read from disk, not re-estimated
    assert torch.equal(second, first)


def test_dataset_atomrefs_are_never_persisted(
    stats_dbpath_with_atomrefs, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    calls = _count_atomref_calls(monkeypatch)

    dm = _make_dm(stats_dbpath_with_atomrefs, tmp_path / "split.npz")
    dm.setup()
    refs = dm.get_atomrefs(ENERGY, True)[ENERGY]

    assert refs[1] == H_ATOMREF
    assert len(calls) == 0
    # dataset-provided atomrefs live in the DB metadata; nothing to persist
    assert not os.path.exists(tmp_path / "split_stats.npz")


@pytest.mark.parametrize("num_train, num_val", [(0.6, 0.2), (4, 2)])
def test_group_split_through_the_data_module(tmp_path, num_train, num_val):
    """GroupSplit counts groups: fractions are fractions of the groups, and a
    second data module on the split file it wrote sets up (resume, DDP ranks)."""
    sizes = [1, 2, 3, 4, 5, 6, 1, 2, 3, 8]  # 10 groups, 35 structures
    gid = [g for g, n in enumerate(sizes) for _ in range(n)]
    db = ASEAtomsData.create(
        str(tmp_path / "groups.db"), distance_unit="Ang", property_unit_dict={}
    )
    db.add_systems([{}] * len(gid), [Atoms("H", positions=[[0, 0, 0]])] * len(gid))
    db.update_metadata(groups_ids={"gid": gid})

    def setup():
        dm = AtomsDataModule(
            ASEAtomsData(str(tmp_path / "groups.db")),
            batch_size=5,
            num_train=num_train,
            num_val=num_val,
            splitting=GroupSplit("gid"),
            split_file=str(tmp_path / "split.npz"),
            stats_file=None,
            num_workers=0,
        )
        dm.setup()
        return dm

    dm = setup()
    groups = np.array(gid)
    parts = [set(groups[dm.train_idx]), set(groups[dm.val_idx])]
    assert [len(p) for p in parts] == ([6, 2] if num_train == 0.6 else [4, 2])
    assert not parts[0] & parts[1] and not parts[0] & set(groups[dm.test_idx])
    assert setup().train_idx == dm.train_idx


def test_a_random_split_fraction_counts_structures(stats_dbpath, tmp_path):
    dm = _make_dm(stats_dbpath, tmp_path / "split.npz", num_train=0.6)
    dm.setup()
    assert len(dm.train_idx) == 12
    dm = _make_dm(stats_dbpath, tmp_path / "split.npz", num_train=0.6)
    dm.setup()
    assert len(dm.train_idx) == 12


def test_persisted_stats_follow_the_units_and_the_db(stats_dbpath, tmp_path):
    """A run that reuses a split file reads the db in other units, or another db
    of the same length: the persisted statistics are not reused."""
    split = tmp_path / "split.npz"
    dm1 = _make_dm(stats_dbpath, split)
    dm1.setup()
    m1 = dm1.get_stats(ENERGY, True, False)[0]

    dm2 = AtomsDataModule(
        ASEAtomsData(stats_dbpath, property_units={ENERGY: "kcal/mol"}),
        batch_size=5,
        num_train=10,
        num_val=5,
        split_file=str(split),
        num_workers=0,
    )
    dm2.setup()
    assert dm2.train_fingerprint != dm1.train_fingerprint
    torch.testing.assert_close(
        dm2.get_stats(ENERGY, True, False)[0],
        m1 * schnetpack.units.convert_units("eV", "kcal/mol"),
    )

    other = str(tmp_path / "other.db")
    db = ASEAtomsData.create(
        other, distance_unit="Ang", property_unit_dict={ENERGY: "eV"}
    )
    rows = [ASEAtomsData(stats_dbpath)[i] for i in range(20)]
    db.add_systems(
        [{ENERGY: (r[ENERGY] + 1.0).numpy()} for r in rows],
        [
            Atoms(
                numbers=r["_atomic_numbers"].numpy(), positions=r["_positions"].numpy()
            )
            for r in rows
        ],
    )
    dm3 = _make_dm(other, split)
    dm3.setup()
    expected = calculate_stats(
        ASEAtomsData(other), {ENERGY: True}, indices=dm3.train_idx
    )[ENERGY][0]
    torch.testing.assert_close(dm3.get_stats(ENERGY, True, False)[0], expected.double())
