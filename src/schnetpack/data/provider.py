from __future__ import annotations

import hashlib
import json
import os
import zipfile
from collections.abc import Callable

import numpy as np
import torch

from schnetpack import properties
from schnetpack.data.atoms import ASEAtomsData
from schnetpack.data.cache import AtomsCache
from schnetpack.data.splitting import splitting_lock
from schnetpack.data.stats import (
    calculate_stats,
    estimate_atomrefs,
    fit_atomrefs,
    structure_stats,
)

__all__ = ["StatsAtomrefProvider", "ArrayStats", "train_partition_fingerprint"]


def train_partition_fingerprint(dataset: ASEAtomsData, train_idx: list[int]) -> str:
    """
    Short deterministic fingerprint of a train partition.

    Statistics are a pure function of the database, the units it is read in and
    the train partition; the fingerprint keys persisted statistics to them. The
    database counts by its absolute path, so a db rewritten in place at the same
    path keeps the old entries. The rows are sorted first — permutations of the
    same partition yield the same statistics.

    Args:
        dataset: the dataset the indices point into
        train_idx: positions in ``dataset`` of the training structures
    """
    rows = [int(i) for i in train_idx]
    if dataset.subset_idx is not None:
        rows = [int(dataset.subset_idx[i]) for i in rows]
    payload = json.dumps(
        [
            os.path.abspath(os.fspath(dataset.datapath)),
            dataset.units,
            len(dataset),
            sorted(rows),
        ]
    ).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


class StatsAtomrefProvider:
    """
    Compute and cache statistics and atom references of the training data.

    Statistics are a pure function of the base dataset and the train index
    list: the stats functions build their own raw (transform-free) view from
    the explicit indices, so the provider may be queried at any time — even
    after the dataset has its transforms attached — without ever computing
    on transformed data.

    With a stats file set, computed values are persisted to disk, keyed by
    the train-partition fingerprint (the db's path, its units and the training
    rows): reruns and additional DDP ranks read instead of recompute. A None stats file disables persistence.
    """

    def __init__(
        self,
        dataset: ASEAtomsData,
        train_idx: list[int],
        stats_file: str | None = None,
        fingerprint: str | None = None,
    ) -> None:
        self.dataset = dataset
        self.train_idx = list(train_idx)
        self.train_atomrefs = getattr(dataset, "atomrefs", None)
        # np.savez appends ".npz" to paths missing it; normalize up front so
        # the read path (which checks the verbatim path) finds what was
        # written.
        if stats_file is not None and not stats_file.endswith(".npz"):
            stats_file += ".npz"
        self.stats_file = stats_file
        self.fingerprint = fingerprint or train_partition_fingerprint(
            dataset, self.train_idx
        )

        self._stats_cache: dict[
            tuple[str, bool, bool], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._atomref_cache: dict[tuple[str, bool], torch.Tensor] = {}

    # ---------- disk persistence ----------

    def _load_valid_entries(self) -> dict[str, np.ndarray]:
        """Stored entries, or {} if absent, unreadable, or another partition's."""
        if not os.path.exists(self.stats_file):
            return {}
        try:
            with np.load(self.stats_file) as data:
                entries = dict(data)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            # An unreadable cache file (e.g. left by a crash mid-write) must
            # never break setup — recompute and overwrite it instead.
            return {}
        if str(entries.pop("fingerprint", None)) != self.fingerprint:
            return {}
        return entries

    def read_or_compute(
        self, entry_key: str, compute: Callable[[], np.ndarray]
    ) -> np.ndarray:
        """
        Return the persisted entry, or compute and persist it.

        The lock — the same one that serializes split creation — is held
        across the whole miss → compute → write cycle, so concurrent ranks
        compute each entry at most once. Entries are only valid for this
        train partition. Other setup passes may store their results here
        too, under keys of their own.
        Without a stats file, every call computes.
        """
        if self.stats_file is None:
            return compute()
        with splitting_lock(self.stats_file):
            entries = self._load_valid_entries()
            stored = entries.get(entry_key)
            if stored is not None:
                return stored
            value = compute()
            entries[entry_key] = value
            np.savez(self.stats_file, fingerprint=np.array(self.fingerprint), **entries)
            return value

    # ---------- queries ----------

    def get_stats(
        self, property: str, divide_by_atoms: bool, remove_atomref: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (property, divide_by_atoms, remove_atomref)
        if key in self._stats_cache:
            return self._stats_cache[key]

        def compute() -> np.ndarray:
            atomref = self.train_atomrefs if remove_atomref else None
            mean, std = calculate_stats(
                self.dataset,
                divide_by_atoms={property: divide_by_atoms},
                atomref=atomref,
                indices=self.train_idx,
            )[property]
            return np.array([mean.item(), std.item()], dtype=np.float64)

        stored = self.read_or_compute("stats:" + json.dumps(list(key)), compute)
        stats = (torch.tensor(stored[0]), torch.tensor(stored[1]))

        self._stats_cache[key] = stats
        return stats

    def get_atomrefs(
        self, property: str, is_extensive: bool, estimate: bool = True
    ) -> dict[str, torch.Tensor]:
        # 1) If dataset already has atomrefs for this property, use them directly
        if self.train_atomrefs is not None and property in self.train_atomrefs:
            return {property: self.train_atomrefs[property]}

        if not estimate:
            raise RuntimeError(
                f"The dataset provides no atomrefs for property '{property}' "
                "and atomref estimation is disabled."
            )

        # 2) Otherwise estimate and cache. Only estimated atomrefs are
        # persisted — dataset-provided ones already live in the DB metadata.
        key = (property, is_extensive)
        if key in self._atomref_cache:
            return {property: self._atomref_cache[key]}

        def compute() -> np.ndarray:
            return (
                estimate_atomrefs(
                    self.dataset,
                    is_extensive={property: is_extensive},
                    indices=self.train_idx,
                )[property]
                .detach()
                .cpu()
                .numpy()
            )

        stored = self.read_or_compute("atomrefs:" + json.dumps(list(key)), compute)
        atomref = torch.tensor(stored)

        self._atomref_cache[key] = atomref
        return {property: atomref}


class ArrayStats:
    """
    Statistics and atom references of some structures (the training split) from a
    cache: a stats source (``get_stats``, ``get_atomrefs``) for the transforms and
    the model's postprocessors, as :class:`~schnetpack.data.StatsAtomrefProvider` is
    for the db. No pass over the db (~46 s for QM9); everything in float64. The
    values are those the cache holds, after the dataset's transforms.
    """

    def __init__(
        self,
        cache: AtomsCache,
        indices,
        atomrefs: dict[str, torch.Tensor] | None = None,
    ):
        """
        Args:
            cache: the structures
            indices: positions in the cache, e.g. ``cache.positions(train_view)``
                (of a cache made from the whole dataset: the dataset's indices)
            atomrefs: the atom references (default: the cache's, which are the
                dataset's); properties without one are fitted
        """
        self.cache, self.indices = cache, indices
        self.atomrefs = cache.atomrefs if atomrefs is None else atomrefs

    def get_stats(
        self, property: str, divide_by_atoms: bool, remove_atomref: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        atomref = self.atomrefs.get(property) if remove_atomref else None
        flat = self.cache.read_properties([property], self.indices)
        return structure_stats(
            flat[property],
            flat[properties.n_atoms],
            flat[properties.idx_m],
            flat[properties.Z],
            divide_by_atoms,
            atomref,
        )

    def get_atomrefs(
        self, property: str, is_extensive: bool, estimate: bool = True
    ) -> dict[str, torch.Tensor]:
        if property in self.atomrefs:
            return {property: self.atomrefs[property]}
        if not estimate:
            raise RuntimeError(
                f"The dataset provides no atomrefs for property '{property}' "
                "and atomref estimation is disabled."
            )
        flat = self.cache.read_properties([property], self.indices)
        fitted = fit_atomrefs(
            flat[property],
            flat[properties.n_atoms],
            flat[properties.idx_m],
            flat[properties.Z],
            is_extensive,
        )
        return {property: fitted}
