"""``schnetpack.train`` forwards the names that moved to ``schnetpack.lightning``."""

import pytest

import schnetpack.lightning
import schnetpack.train


def test_a_moved_name_warns_and_an_unknown_name_raises():
    with pytest.warns(DeprecationWarning, match="schnetpack.lightning.ModelCheckpoint"):
        moved = schnetpack.train.ModelCheckpoint
    assert moved is schnetpack.lightning.ModelCheckpoint
    with pytest.raises(AttributeError, match="no_such_name"):
        _ = schnetpack.train.no_such_name
