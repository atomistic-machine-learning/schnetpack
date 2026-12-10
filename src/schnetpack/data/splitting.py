import math
import os

import fasteners
import numpy as np
import torch

__all__ = ["SplittingStrategy", "RandomSplit", "SubsamplePartitions", "GroupSplit"]

# Inter-process lock file serializing split creation and the persisted-stats
# read-modify-write. One shared name: stats writes must take the *same* lock as
# split creation.
SPLITTING_LOCK = "splitting.lock"


def splitting_lock(path: str) -> fasteners.InterProcessLock:
    """
    Inter-process lock for writing the split or stats file at ``path``.

    The lock file sits in the directory of ``path``, so all processes that
    share a split file share the lock, and nothing is written to the working
    directory. The stats file defaults to the directory of the split file, so
    by default split creation and stats writes take the same lock.

    Args:
        path: split or stats file the lock protects
    """
    directory = os.path.dirname(os.path.abspath(path))
    return fasteners.InterProcessLock(os.path.join(directory, SPLITTING_LOCK))


def absolute_split_sizes(
    dsize: int, split_sizes: list[int | float | None]
) -> list[int]:
    """
    Convert partition sizes to numbers of items.

    Args:
        dsize: number of items to split
        split_sizes: size of each partition: a count, or a fraction of ``dsize``
            (a size below 1, or a float 1.0). One size may be None or negative to
            take the rest.
    """
    none_idx = None
    split_sizes = list(split_sizes)
    psum = 0

    for i in range(len(split_sizes)):
        s = split_sizes[i]
        if s is None or s < 0:
            if none_idx is None:
                none_idx = i
            else:
                raise ValueError(
                    f"Only one partition may be undefined (negative or None). "
                    f"Partition sizes: {split_sizes}"
                )
        else:
            if s < 1 or (s == 1 and isinstance(s, (float, np.floating))):
                s = math.floor(s * dsize)
            split_sizes[i] = int(s)
            psum += split_sizes[i]

    if none_idx is not None:
        remaining = dsize - psum
        split_sizes[none_idx] = int(remaining)

    if psum > dsize:
        raise ValueError(
            f"Partition sizes {split_sizes} need {psum} structures, but the dataset "
            f"holds {dsize}."
        )
    return split_sizes


def random_split(dsize: int, *split_sizes: int | float | None) -> list[list[int]]:
    """
    Randomly split the items 0 .. dsize - 1.

    Args:
        dsize: number of items to split
        split_sizes: size of each partition, as in :func:`absolute_split_sizes`

    Returns:
        the items of each partition
    """
    split_sizes = absolute_split_sizes(dsize, split_sizes)
    offsets = torch.cumsum(torch.tensor(split_sizes), dim=0)
    indices = torch.randperm(dsize).tolist()
    partition_sizes_idx = [
        indices[offset - length : offset]
        for offset, length in zip(offsets, split_sizes)
    ]
    return partition_sizes_idx


class SplittingStrategy:
    """
    Base class to implement various data splitting methods.
    """

    def __init__(self):
        pass

    def split(self, dataset, *split_sizes) -> list[list[int]]:
        """
        Args:
            dataset: the dataset to split (an ASEAtomsData)
            split_sizes: size of each partition: a count, or a fraction (a size
                below 1, or a float 1.0). One size may be None or negative to take
                the rest. The strategy decides what it counts (GroupSplit: groups).

        Returns:
            the positions in ``dataset`` of each partition
        """
        raise NotImplementedError


class RandomSplit(SplittingStrategy):
    """
    Splitting strategy that partitions the data randomly into the given sizes
    """

    def split(self, dataset, *split_sizes) -> list[list[int]]:
        dsize = len(dataset)
        partition_sizes_idx = random_split(dsize, *split_sizes)
        return partition_sizes_idx


class SubsamplePartitions(SplittingStrategy):
    """
    Strategy that splits the atoms dataset into predefined partitions as defined in the
    metadata. If the split size is smaller than the predefined partition, a given
    strategy will be used to subsample the partition (default: random).

    An metadata in the atoms dataset might look like this:

    >>> metadata = {
        my_partition_key : {
            "known": [0, 1, 2, 3],
            "test": [5, 6, 7]
        }
     }

    """

    def __init__(
        self,
        split_partition_sources: list[str],
        split_id=0,
        base_splitting: SplittingStrategy | None = None,
        partition_key: str = "splits",
    ):
        """
        Args:
            split_partition_sources: names of partitions in metadata in the order of the
                supplied `split_sizes` in the `split` method. The same source can be
                used for multiple partitions. In that case the given `base_splitting`
                handles distribution the further splitting within each of the sources
                separately.
            split_id: the id of the predefined splitting
            base_splitting: method to subsample each partition
            partition_key: key in the metadata under which teh splitting is stores.
        """
        self.split_partition_sources = split_partition_sources
        self.partition_key = partition_key
        self.split_id = split_id

        self._unique_sources, self._splits_indices = np.unique(
            self.split_partition_sources, return_inverse=True
        )
        self.base_splitting = base_splitting or RandomSplit()

    def split(self, dataset, *split_sizes):
        # A predefined partition must be selected here — dataset-specific
        # fallbacks (e.g. rMD17's random split when no benchmark split is
        # chosen) belong to the dataset (see rMD17Split), not to this generic
        # strategy.
        if self.split_id is None:
            raise ValueError(
                "SubsamplePartitions requires an integer `split_id` selecting "
                "one of the predefined splits."
            )

        if len(split_sizes) != len(self.split_partition_sources):
            raise ValueError(
                f"The number of `split_sizes`({len(split_sizes)}) needs to match the "
                + f"number of `partition_sources`({len(self.split_partition_sources)})."
            )

        split_partition_sizes = {src: [] for src in self.split_partition_sources}
        split_partition_idx = {src: [] for src in self.split_partition_sources}
        for i, split_size, src in zip(
            range(len(split_sizes)), split_sizes, self.split_partition_sources
        ):
            split_partition_sizes[src].append(split_size)
            split_partition_idx[src].append(i)

        partitions = dataset.metadata[self.partition_key]
        # the partitions hold db rows; a view (subset_idx) is split into its
        # positions, keeping the members inside it
        pos = None
        if dataset.subset_idx is not None:
            pos = {int(row): i for i, row in enumerate(dataset.subset_idx)}

        split_indices = [None] * len(split_sizes)
        for src in self._unique_sources:
            partition = partitions[src][self.split_id]
            if pos is not None:
                partition = [pos[row] for row in partition if row in pos]
            partition_split_indices = random_split(
                len(partition), *split_partition_sizes[src]
            )
            for i, split_idx in zip(split_partition_idx[src], partition_split_indices):
                split_indices[i] = np.array(partition)[split_idx].tolist()
        return split_indices


class GroupSplit(SplittingStrategy):
    """
    Strategy that splits the atoms dataset into non-overlapping groups, atoms under the same groups
    (setreoisomers/conformers) will be added to only one of the splits.

    the dictionary of groups is defined in the metadata under the key 'groups_ids' as follows:

    >>> metadata = {
        groups_ids : {
            "smiles_ids": [0, 1, 2, 3],
            "stereo_iso_id": [5, 6, 7],
            ...
        }
     }

    """

    def __init__(
        self,
        splitting_key: str,
        meta_key: str = "groups_ids",
        dataset_ids_key: str | None = None,
    ):
        """
        Args:
            splitting_key: the id's key which will be used for the group splitting.
            meta_key: key in the metadata under which the groups ids and other ids are saved.
            dataset_ids_key: key in the metadata under which the ASE database ids are saved.
        """
        self.splitting_key = splitting_key
        self.meta_key = meta_key
        self.dataset_ids_key = dataset_ids_key

    def split(self, dataset, *split_sizes) -> list[list[int]]:
        md = dataset.metadata

        groups_ids = torch.tensor(md[self.meta_key][self.splitting_key])

        if len(dataset) != len(groups_ids) and dataset.subset_idx is None:
            raise ValueError(
                "The length of the dataset and the length of the groups ids are not equal."
            )

        # if the dataset is a subset of the original dataset, we need to map the groups ids to the subset ids
        if dataset.subset_idx is not None:
            _subset_ids = dataset.subset_idx
        else:
            _subset_ids = torch.arange(len(dataset))

        try:
            groups_ids = groups_ids[_subset_ids]
        except Exception:
            raise ValueError(
                "the subset used of the dataset and the groups ids arrays provided doesn't match."
            ) from None

        # check the split sizes
        unique_groups = torch.unique(groups_ids)
        dsize = len(unique_groups)
        sum_split_sizes = sum([s for s in split_sizes if s is not None and s > 0])

        if sum_split_sizes > dsize:
            raise ValueError(
                f"The sum of the splits sizes '{split_sizes}' should be less than "
                f"the number of available groups '{dsize}'."
            )

        # split the groups
        partitions = random_split(dsize, *split_sizes)
        partitions = [torch.isin(groups_ids, unique_groups[p]) for p in partitions]
        partitions = [(torch.where(p)[0]).tolist() for p in partitions]

        return partitions
