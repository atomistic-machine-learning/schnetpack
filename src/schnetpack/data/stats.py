from typing import Any

import torch
from tqdm import tqdm

import schnetpack.properties as properties
from schnetpack.data.atoms import ASEAtomsData
from schnetpack.data.loader import AtomsLoader

__all__ = ["calculate_stats", "estimate_atomrefs", "structure_stats", "fit_atomrefs"]


def _raw_view(dataset: ASEAtomsData, indices: list[int] | None) -> ASEAtomsData:
    """
    Statistics must always be computed on raw data. Build an index-restricted
    view of the dataset with no transforms and no split label, so that
    whatever view the caller holds (transformed, split-labeled) can never leak
    into statistics computation.
    """
    if indices is None:
        return dataset
    view = dataset.subset(list(indices))
    view.transforms = []
    view.split = None
    return view


def calculate_stats(
    dataset: ASEAtomsData,
    divide_by_atoms: dict[str, bool],
    atomref: dict[str, torch.Tensor] | None = None,
    batch_size: int = 10000,
    # num_workers=0: spawning workers by default breaks on platforms with
    # spawn start method (the dataset holds a DB connection), and stats are a
    # one-off pass anyway.
    num_workers: int = 0,
    loader_kwargs: dict[str, Any] | None = None,
    indices: list[int] | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """
    Use the incremental Welford algorithm described in [h1]_ to accumulate
    the mean and standard deviation over a set of samples.

    References:
    -----------
    .. [h1] https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance

    Args:
        dataset: Dataset used to compute statistics.
        divide_by_atoms: Mapping from property name to bool indicating whether the property
            should be divided by the number of atoms before computing statistics.
        atomref: Optional single-atom reference values to subtract before computing statistics.
        batch_size: Batch size used for the temporary data loader.
        num_workers: Number of workers used by the data loader.
        indices: Optional indices into `dataset` to restrict the computation
            to. When given, statistics are computed on a raw view of these
            entries — any transforms or split label on `dataset` are ignored.

    Returns:
        Mapping from property name to `(mean, std)` tensors.
    """
    # a generator of its own: each pass draws a seed from it, which would
    # advance the global one only in a run that computes the statistics
    loader_kwargs = {"generator": torch.Generator(), **(loader_kwargs or {})}
    dataset = _raw_view(dataset, indices)

    dataloader = AtomsLoader(
        dataset,
        batch_size=batch_size,
        # Shuffling is irrelevant for mean/std over the full dataset; keep
        # iteration deterministic.
        shuffle=False,
        num_workers=num_workers,
        **loader_kwargs,
    )

    property_names = list(divide_by_atoms.keys())
    atomref = atomref or {}
    count = 0
    mean = torch.zeros(len(property_names), dtype=torch.float64)
    M2 = torch.zeros_like(mean)

    for props in tqdm(dataloader, "calculating statistics"):
        sample_values = torch.stack(
            [
                _structure_values(
                    props[p],
                    props[properties.n_atoms],
                    props[properties.idx_m],
                    props[properties.Z],
                    divide_by_atoms[p],
                    atomref.get(p),
                )
                for p in property_names
            ]
        )
        batch_n = sample_values.shape[1]
        new_count = count + batch_n

        sample_mean = torch.mean(sample_values, dim=1)
        sample_m2 = torch.sum((sample_values - sample_mean[:, None]) ** 2, dim=1)

        delta = sample_mean - mean
        mean += delta * batch_n / new_count
        corr = batch_n * count / new_count
        M2 += sample_m2 + delta**2 * corr
        count = new_count

    stddev = torch.sqrt(M2 / count)
    return {pn: (mu, std) for pn, mu, std in zip(property_names, mean, stddev)}


def estimate_atomrefs(
    dataset: ASEAtomsData,
    is_extensive: dict[str, bool],
    z_max: int = 100,
    batch_size: int = 10000,
    # num_workers=0: see calculate_stats — safe, deterministic defaults.
    num_workers: int = 0,
    loader_kwargs: dict[str, Any] | None = None,
    indices: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Atom references of each property by least squares, as :func:`fit_atomrefs` fits
    them (float64).

    Args:
        dataset: Dataset used to estimate atom reference values.
        is_extensive: the properties to fit; extensive ones are fitted on the
            atom-type counts, intensive ones on the fractions
        z_max: Maximum atomic number used to size the atomref tensors.
        batch_size: Batch size used for the temporary data loader.
        num_workers: Number of workers used by the data loader.
        indices: Optional indices into `dataset` to restrict the computation
            to. When given, atomrefs are estimated on a raw view of these
            entries — any transforms or split label on `dataset` are ignored.

    Returns:
        Mapping from property name to estimated atom reference tensor.
    """
    # a generator of its own: each pass draws a seed from it, which would
    # advance the global one only in a run that computes the statistics
    loader_kwargs = {"generator": torch.Generator(), **(loader_kwargs or {})}
    dataset = _raw_view(dataset, indices)

    dataloader = AtomsLoader(
        dataset,
        batch_size=batch_size,
        # Linear regression over all samples — order does not matter, keep
        # iteration deterministic.
        shuffle=False,
        num_workers=num_workers,
        **loader_kwargs,
    )

    property_names = list(is_extensive.keys())
    flat = {key: [] for key in property_names + [properties.n_atoms, properties.Z]}
    owner = []
    n_structures = 0
    for batch in tqdm(dataloader, "estimating atomrefs"):
        for key in flat:
            flat[key].append(batch[key])
        owner.append(batch[properties.idx_m] + n_structures)
        n_structures += len(batch[properties.n_atoms])
    flat = {key: torch.cat(v) for key, v in flat.items()}
    owner = torch.cat(owner)

    return {
        p: fit_atomrefs(
            flat[p],
            flat[properties.n_atoms],
            owner,
            flat[properties.Z],
            is_extensive[p],
            z_max,
        )
        for p in property_names
    }


def _structure_values(y, n_atoms, owner, Z, divide_by_atoms, atomref) -> torch.Tensor:
    """A per-structure property in float64 without its atom references, as
    :class:`~schnetpack.transform.RemoveOffsets` removes them: the values whose mean
    and standard deviation are the statistics. Per atom, ``(y - sum ref) / n``; else
    the property is intensive and loses the mean reference, ``y - sum ref / n``."""
    y = y.double()
    ref = 0.0
    if atomref is not None:
        ref = atomref.to(y.device, torch.float64)[Z]
        ref = torch.zeros_like(y).index_add_(0, owner, ref)
    if divide_by_atoms:
        return (y - ref) / n_atoms
    return y - ref / n_atoms


def _mean_std(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = y.mean()
    return mean.cpu(), ((y - mean) ** 2).mean().sqrt().cpu()


def _type_counts(
    owner: torch.Tensor, Z: torch.Tensor, z_max: int, n_structures: int
) -> torch.Tensor:
    """Atoms of each atomic number in each structure, (structures, z_max), float64."""
    counts = torch.zeros(n_structures, z_max, dtype=torch.float64, device=owner.device)
    return counts.index_put_((owner, Z), counts.new_ones(len(owner)), accumulate=True)


def _solve_atomrefs(XtX: torch.Tensor, Xty: torch.Tensor) -> torch.Tensor:
    """The least-squares references from the normal equations; 0 for absent elements."""
    present = XtX.diagonal() != 0
    A = XtX[present][:, present]
    # rtol: eigenvalues of X^T X below 1e-12 of the largest are rounding noise
    if torch.linalg.matrix_rank(A, rtol=1e-12, hermitian=True) < len(A):
        raise ValueError(
            "The atom-type counts do not determine one reference per element: the "
            "data holds fewer compositions than elements (e.g. one molecule's "
            "frames). Subtract the mean instead (RemoveOffsets(remove_mean=True))."
        )
    out = torch.zeros_like(Xty)
    out[present] = torch.linalg.solve(A, Xty[present])
    return out.cpu()


def structure_stats(
    y: torch.Tensor,
    n_atoms: torch.Tensor,
    owner: torch.Tensor,
    Z: torch.Tensor,
    divide_by_atoms: bool,
    atomref: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Mean and standard deviation of a per-structure property from flat tensors
    (float64, population standard deviation), on the tensors' device.
    :func:`calculate_stats` computes them for a dataset.

    Args:
        y: the property, one value per structure
        n_atoms: atoms per structure
        owner: the structure (0..) of each atom
        Z: the atomic number of each atom
        divide_by_atoms: per atom, divided by the atom count; else the property
            is intensive
        atomref: reference value per atomic number; subtracted summed over the
            atoms, or averaged over them for an intensive property
    """
    return _mean_std(_structure_values(y, n_atoms, owner, Z, divide_by_atoms, atomref))


def fit_atomrefs(
    y: torch.Tensor,
    n_atoms: torch.Tensor,
    owner: torch.Tensor,
    Z: torch.Tensor,
    is_extensive: bool,
    z_max: int = 100,
    chunk: int = 100_000,
) -> torch.Tensor:
    """
    Atom references of a per-structure property by least squares (float64), on the
    tensors' device: over the atom-type counts for an extensive property, over the
    type fractions (counts / atoms) for an intensive one, as
    :class:`~schnetpack.transform.RemoveOffsets` subtracts the mean reference there.
    Raises where they do not determine one value per element, e.g. for a single
    composition.
    :func:`estimate_atomrefs` fits them for a dataset. The normal equations are
    summed over chunks of structures, so the memory does not grow with the
    dataset.

    Args:
        y, n_atoms, owner, Z: as in :func:`structure_stats`; the atoms of a
            structure lie back to back (owner ascending)
        is_extensive: fit on the counts; else on the fractions
        z_max: size of the result
        chunk: structures per chunk

    Returns:
        reference per atomic number, shape (z_max,); 0 for absent elements
    """
    y = y.double()
    XtX = torch.zeros(z_max, z_max, dtype=torch.float64, device=y.device)
    Xty = torch.zeros(z_max, dtype=torch.float64, device=y.device)
    atom_end = torch.cumsum(n_atoms, 0)
    for s in range(0, len(y), chunk):
        e = min(s + chunk, len(y))
        atoms = slice(int(atom_end[s] - n_atoms[s]), int(atom_end[e - 1]))
        X = _type_counts(owner[atoms] - s, Z[atoms], z_max, e - s)
        if not is_extensive:
            X = X / n_atoms[s:e, None]
        XtX += X.T @ X
        Xty += X.T @ y[s:e]
    return _solve_atomrefs(XtX, Xty)
