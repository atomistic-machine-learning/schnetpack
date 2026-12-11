"""
StatsAtomrefProvider's storage of computed entries, and the datamodule's
pass-through to it. Its statistics on the raw train data are checked through
the transforms it initializes (test_transform_init, test_stats_e2e).
"""

import numpy as np
import pytest

from schnetpack.data import ASEAtomsData
from schnetpack.data.provider import StatsAtomrefProvider

from .conftest import ENERGY

TRAIN_IDX = list(range(10))


def test_datamodule_get_atomrefs_passes_estimate_through(
    stats_dbpath, tmp_path, monkeypatch
):
    from schnetpack.lightning import AtomsDataModule

    monkeypatch.chdir(tmp_path)
    dm = AtomsDataModule(
        ASEAtomsData(stats_dbpath),
        batch_size=5,
        num_train=10,
        num_val=5,
        num_test=5,
        split_file=str(tmp_path / "split.npz"),
        num_workers=0,
    )
    dm.setup()

    with pytest.raises(RuntimeError, match=ENERGY):
        dm.get_atomrefs(ENERGY, True, estimate=False)


def test_other_stats_sources_store_entries_through_the_provider(stats_dbpath, tmp_path):
    """An entry is computed once per train partition and then read back, also
    by another provider on the same stats file (a rerun, another rank)."""
    stats_file = str(tmp_path / "split_stats.npz")
    calls = []

    def compute():
        calls.append(1)
        return np.array([1.5, -2.0])

    providers = [
        StatsAtomrefProvider(ASEAtomsData(stats_dbpath), TRAIN_IDX, stats_file)
        for _ in range(2)
    ]
    values = [p.read_or_compute("teacher:abc:stats", compute) for p in providers]

    assert len(calls) == 1
    for value in values:
        np.testing.assert_array_equal(value, [1.5, -2.0])
