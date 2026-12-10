import copy
import logging
import os
import shutil

import fasteners
import numpy as np
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list as ase_neighbor_list
from dirsync import sync
from matscipy.neighbours import neighbour_list as msp_neighbor_list
from vesin import NeighborList as vesin_nl

from .base import Transform

__all__ = [
    "AllToAllNeighborList",
    "ASENeighborList",
    "MatScipyNeighborList",
    "VesinNeighborList",
    "TorchNeighborList",
    "CountNeighbors",
    "CollectAtomTriples",
    "CachedNeighborList",
    "NeighborListTransform",
    "NeighborListWrapper",
    "SkinNeighborList",
    "DistillationNeighborList",
    "FilterNeighbors",
    "BatchCutoffNeighborList",
]

import schnetpack as spk
from schnetpack import properties
from schnetpack.model_format import register
from schnetpack.units import convert_units

log = logging.getLogger(__name__)

# ------------------------------------------------------------------------ neighbor lists


@register
class NeighborListTransform(Transform):
    """
    Base class for neighbor lists.
    """

    is_preprocessor: bool = True
    is_postprocessor: bool = False

    def __init__(
        self,
        cutoff: float,
    ):
        """
        Args:
            cutoff: Cutoff radius for neighbor search.
        """
        super().__init__()
        self._cutoff = cutoff

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        Z = inputs[properties.Z]
        R = inputs[properties.R]
        cell = inputs[properties.cell].view(3, 3)
        pbc = inputs[properties.pbc].view(3)

        idx_i, idx_j, offset = self._build_neighbor_list(Z, R, cell, pbc, self._cutoff)
        inputs[properties.idx_i] = idx_i.detach()
        inputs[properties.idx_j] = idx_j.detach()
        inputs[properties.offsets] = offset
        return inputs

    def _build_neighbor_list(
        self,
        Z: torch.Tensor,
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        cutoff: float,
    ):
        """Override with specific neighbor list implementation"""
        raise NotImplementedError

    def _convert_inputs_to_numpy(self, Z, positions, cell, pbc):
        Z_np = Z.detach().cpu().numpy()
        pos_np = positions.detach().cpu().numpy()
        cell_np = cell.detach().cpu().numpy()
        pbc_np_bool = pbc.detach().cpu().numpy()
        return Z_np, pos_np, cell_np, pbc_np_bool


@register
class ASENeighborList(NeighborListTransform):
    """
    Calculate neighbor list using ASE.
    """

    def _build_neighbor_list(self, Z, positions, cell, pbc, cutoff):
        Z_np, pos_np, cell_np, pbc_np_bool = self._convert_inputs_to_numpy(
            Z, positions, cell, pbc
        )
        at = Atoms(numbers=Z_np, positions=pos_np, cell=cell_np, pbc=pbc_np_bool)

        idx_i, idx_j, S = ase_neighbor_list("ijS", at, cutoff, self_interaction=False)
        idx_i = torch.from_numpy(idx_i)
        idx_j = torch.from_numpy(idx_j)
        S = torch.from_numpy(S).to(dtype=positions.dtype)
        offset = torch.mm(S, cell)
        return idx_i, idx_j, offset


@register
class VesinNeighborList(NeighborListTransform):
    """
    Calculate neighbor list using Vesin.
    """

    def _build_neighbor_list(self, Z, positions, cell, pbc, cutoff):
        _, pos_np, cell_np, pbc_np_bool = self._convert_inputs_to_numpy(
            Z, positions, cell, pbc
        )

        device = positions.device
        dtype = positions.dtype

        results = vesin_nl(cutoff=float(cutoff), full_list=True).compute(
            points=pos_np, box=cell_np, periodic=pbc_np_bool, quantities="ijS"
        )
        idx_i = torch.from_numpy(results[0]).to(device).to(torch.long)
        idx_j = torch.from_numpy(results[1]).to(device).to(torch.long)
        S = torch.from_numpy(results[2]).to(dtype=dtype, device=device)
        offsets_cart = S @ cell.to(device)
        return idx_i, idx_j, offsets_cart


@register
class MatScipyNeighborList(NeighborListTransform):
    """
    Neighborlist using the efficient implementation of the Matscipy package

    References:
        https://github.com/libAtoms/matscipy
    """

    def _build_neighbor_list(
        self, Z, positions, cell, pbc, cutoff, eps=1e-6, buffer=1.0
    ):
        Z_np, pos_np, cell_np, pbc_np_bool = self._convert_inputs_to_numpy(
            Z, positions, cell, pbc
        )
        at = Atoms(numbers=Z_np, positions=pos_np, cell=cell_np, pbc=pbc_np_bool)

        # Add cell if none is present (volume = 0)
        if at.cell.volume < eps:
            if at.pbc.any():
                # replacing the cell would discard the periodic lattice vectors
                raise ValueError(
                    "MatScipyNeighborList needs a cell with non-zero volume for "
                    f"periodic systems, but got pbc={at.pbc.tolist()} and cell "
                    f"{at.cell.tolist()}. Set the cell vectors of the non-periodic "
                    "directions (e.g. add vacuum) or use ASENeighborList."
                )
            # max values - min values along xyz augmented by small buffer for stability
            new_cell = np.ptp(at.positions, axis=0) + buffer
            # Set cell and center
            at.set_cell(new_cell, scale_atoms=False)
            at.center()

        # Compute neighborhood
        idx_i, idx_j, S = msp_neighbor_list("ijS", at, cutoff)
        # matscipy also returns shifts along non-periodic directions (for atoms
        # outside the cell), but there are no periodic images along those
        S[:, ~at.pbc] = 0
        idx_i = torch.from_numpy(idx_i).long()
        idx_j = torch.from_numpy(idx_j).long()
        S = torch.from_numpy(S).to(dtype=positions.dtype)
        offset = torch.mm(S, cell)

        return idx_i, idx_j, offset


@register
class TorchNeighborList(NeighborListTransform):
    """
    Environment provider making use of neighbor lists as implemented in TorchAni

    Supports cutoffs and PBCs and can be performed on either CPU or GPU.

    References:
        https://github.com/aiqm/torchani/blob/master/torchani/aev.py
    """

    def _build_neighbor_list(self, Z, positions, cell, pbc, cutoff):
        # Check if shifts are needed for periodic boundary conditions
        if torch.all(pbc == 0):
            shifts = torch.zeros(0, 3, device=cell.device, dtype=torch.long)
            wrap = torch.zeros_like(positions, dtype=torch.long)
        else:
            shifts = self._get_shifts(cell, pbc, cutoff)
            # The shifts only reach far enough for atoms inside the cell, so search on
            # wrapped positions and fold the wrapping back into the offsets below
            wrap = torch.floor(positions.detach() @ torch.linalg.inv(cell)).long()
            wrap = torch.where(pbc, wrap, 0)
            positions = positions - wrap.to(cell.dtype) @ cell
        idx_i, idx_j, offset = self._get_neighbor_pairs(positions, cell, shifts, cutoff)

        # Create bidirectional id arrays, similar to what the ASE neighbor_list returns
        bi_idx_i = torch.cat((idx_i, idx_j), dim=0)
        bi_idx_j = torch.cat((idx_j, idx_i), dim=0)

        # Sort along first dimension (necessary for atom-wise pooling)
        sorted_idx = torch.argsort(bi_idx_i)
        idx_i = bi_idx_i[sorted_idx]
        idx_j = bi_idx_j[sorted_idx]

        bi_offset = torch.cat((-offset, offset), dim=0)
        offset = bi_offset[sorted_idx] + wrap[idx_i] - wrap[idx_j]
        offset = torch.mm(offset.to(cell.dtype), cell)

        return idx_i, idx_j, offset

    def _get_neighbor_pairs(self, positions, cell, shifts, cutoff):
        """Compute pairs of atoms that are neighbors
        Copyright 2018- Xiang Gao and other ANI developers
        (https://github.com/aiqm/torchani/blob/master/torchani/aev.py)
        Arguments:
            positions (:class:`torch.Tensor`): tensor of shape
                (molecules, atoms, 3) for atom coordinates.
            cell (:class:`torch.Tensor`): tensor of shape (3, 3) of the three vectors
                defining unit cell: tensor([[x1, y1, z1], [x2, y2, z2], [x3, y3, z3]])
            shifts (:class:`torch.Tensor`): tensor of shape (?, 3) storing shifts
        """
        num_atoms = positions.shape[0]
        all_atoms = torch.arange(num_atoms, device=cell.device)

        # 1) Central cell
        pi_center, pj_center = torch.combinations(all_atoms).unbind(-1)
        shifts_center = shifts.new_zeros(pi_center.shape[0], 3)

        # 2) cells with shifts
        # shape convention (shift index, molecule index, atom index, 3)
        num_shifts = shifts.shape[0]
        all_shifts = torch.arange(num_shifts, device=cell.device)
        shift_index, pi, pj = torch.cartesian_prod(
            all_shifts, all_atoms, all_atoms
        ).unbind(-1)
        shifts_outside = shifts.index_select(0, shift_index)

        # 3) combine results for all cells
        shifts_all = torch.cat([shifts_center, shifts_outside])
        pi_all = torch.cat([pi_center, pi])
        pj_all = torch.cat([pj_center, pj])

        # 4) Compute shifts and distance vectors
        shift_values = torch.mm(shifts_all.to(cell.dtype), cell)
        Rij_all = positions[pi_all] - positions[pj_all] + shift_values

        # 5) Compute distances, and find all pairs within cutoff
        distances = torch.norm(Rij_all, dim=1)
        in_cutoff = torch.nonzero(distances < cutoff, as_tuple=False)

        # 6) Reduce tensors to relevant components
        pair_index = in_cutoff.view(-1)
        atom_index_i = pi_all[pair_index]
        atom_index_j = pj_all[pair_index]
        offsets = shifts_all[pair_index]

        return atom_index_i, atom_index_j, offsets

    def _get_shifts(self, cell, pbc, cutoff):
        """Compute the shifts of unit cell along the given cell vectors to make it
        large enough to contain all pairs of neighbor atoms with PBC under
        consideration.
        Copyright 2018- Xiang Gao and other ANI developers
        (https://github.com/aiqm/torchani/blob/master/torchani/aev.py)
        Arguments:
            cell (:class:`torch.Tensor`): tensor of shape (3, 3) of the three
            vectors defining unit cell: tensor([[x1, y1, z1], [x2, y2, z2], [x3, y3, z3]])
            pbc (:class:`torch.Tensor`): boolean vector of size 3 storing
                if pbc is enabled for that direction.
        Returns:
            :class:`torch.Tensor`: long tensor of shifts. the center cell and
                symmetric cells are not included.
        """
        reciprocal_cell = cell.inverse().t()
        inverse_lengths = torch.norm(reciprocal_cell, dim=1)

        num_repeats = torch.ceil(cutoff * inverse_lengths).long()
        num_repeats = torch.where(pbc, num_repeats, 0)

        r1 = torch.arange(1, int(num_repeats[0]) + 1, device=cell.device)
        r2 = torch.arange(1, int(num_repeats[1]) + 1, device=cell.device)
        r3 = torch.arange(1, int(num_repeats[2]) + 1, device=cell.device)
        o = torch.zeros(1, dtype=torch.long, device=cell.device)

        return torch.cat(
            [
                torch.cartesian_prod(r1, r2, r3),
                torch.cartesian_prod(r1, r2, o),
                torch.cartesian_prod(r1, r2, -r3),
                torch.cartesian_prod(r1, o, r3),
                torch.cartesian_prod(r1, o, o),
                torch.cartesian_prod(r1, o, -r3),
                torch.cartesian_prod(r1, -r2, r3),
                torch.cartesian_prod(r1, -r2, o),
                torch.cartesian_prod(r1, -r2, -r3),
                torch.cartesian_prod(o, r2, r3),
                torch.cartesian_prod(o, r2, o),
                torch.cartesian_prod(o, r2, -r3),
                torch.cartesian_prod(o, o, r3),
            ]
        )


@register
class AllToAllNeighborList(Transform):
    """
    Every ordered pair (i, j), i != j, is a neighbor — no cutoff, no cell.

    For finite systems whose positions range over the whole schedule of a
    diffusion process: a distance-based list built on x_t at one noise level
    is wrong at another, and with a cutoff chosen to cover the noised scale
    anyway (e.g. GPFF's 5 * sigma_max) the distance search finds all pairs at
    distance-search cost. This transform states that directly. Pairs beyond
    the model's cutoff function contribute zero, so it is numerically
    identical to any distance list whose cutoff the cutoff function covers.

    Periodic systems need a real neighbor list — cells are ignored here and
    offsets are zero.

    On a collated batch (with ``idx_m``) it builds the pairs within every
    structure at once, on the batch's device, in the order and with the keys
    that collating per-structure lists gives. The padding structure of a padded
    batch (``properties.structure_mask``) gets no pairs.
    """

    is_preprocessor: bool = True
    is_postprocessor: bool = False

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if properties.idx_m in inputs:
            return self._batch(inputs)
        n_atoms = inputs[properties.Z].shape[0]
        idx = torch.arange(n_atoms)
        idx_i = idx.repeat_interleave(n_atoms)
        idx_j = idx.repeat(n_atoms)
        keep = idx_i != idx_j
        inputs[properties.idx_i] = idx_i[keep]
        inputs[properties.idx_j] = idx_j[keep]
        inputs[properties.offsets] = torch.zeros(
            (n_atoms * (n_atoms - 1), 3), dtype=inputs[properties.R].dtype
        )
        return inputs

    @staticmethod
    def _batch(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        n_atoms = inputs[properties.n_atoms]
        n = n_atoms
        if properties.structure_mask in inputs:  # no pairs in the padding structure
            n = n * (inputs[properties.structure_mask] > 0).to(n.dtype)
        pairs = n * (n - 1)
        # the structure of every pair, and its place among the structure's pairs
        s = torch.repeat_interleave(torch.arange(n.shape[0], device=n.device), pairs)
        k = torch.arange(s.shape[0], device=n.device) - (pairs.cumsum(0) - pairs)[s]
        # pair k of an n-atom structure: i = k // (n - 1), j the (k % (n - 1))-th
        # atom other than i
        i = torch.div(k, n[s] - 1, rounding_mode="floor")
        j = k - i * (n[s] - 1)
        j = j + (j >= i).to(j.dtype)
        first = (n_atoms.cumsum(0) - n_atoms)[s]
        inputs[properties.idx_i] = first + i
        inputs[properties.idx_j] = first + j
        inputs[properties.lidx_i] = i
        inputs[properties.lidx_j] = j
        inputs[properties.offsets] = torch.zeros(
            (s.shape[0], 3), dtype=inputs[properties.R].dtype, device=n.device
        )
        return inputs


@register
class BatchCutoffNeighborList(Transform):
    """
    All pairs within the cutoff in every structure of a collated batch, periodic
    images included, built on the batch's device.

    For structures whose positions or cells change every time they are drawn
    (noise in generative training): with an :class:`~schnetpack.data.AtomsCache`,
    the noise runs on batches, so the neighbor list is rebuilt for each batch after
    it, among the loader's ``batch_transforms``.

    Brute force: for every structure all atom pairs over the lattice shifts
    n in [-r, r]^3, with r = ceil(cutoff / plane spacing) from its cell (0 in
    directions without periodic boundary conditions), then the pairs within the
    cutoff. The search runs on the positions wrapped into the cell, so atoms
    outside it are found too. The work grows with atoms^2 times shifts per structure, which suits
    the small cells of crystal datasets (MP-20: 1.2 ms per batch of 100 on an
    H200) and molecules; it is not meant for cells of thousands of atoms. Two
    host synchronizations per call (the numbers of candidates and of pairs), so
    it runs before a CUDA graph, not inside one.

    A single structure is a batch of one, so it also runs per structure. On a
    padded batch (``properties.atom_mask``, ``properties.structure_mask``) the
    padding structure gets no pairs, and the pairs are padded to a fixed number,
    ``pair_capacity`` of the batch's atom rows: 1.25 times the pairs of the first
    such batch, in steps of 256, grown (and logged) when a batch has more. The
    padding pairs join the first padding atom with itself beyond the cutoff.
    """

    is_preprocessor: bool = True
    is_postprocessor: bool = False

    def __init__(
        self,
        cutoff: float,
        max_candidates: int = 200_000_000,
        max_neighbors: int | None = None,
    ):
        """
        Args:
            cutoff: cutoff radius
            max_candidates: the most candidate pairs of a batch; more raise an
                error instead of exhausting the memory (a nearly flat cell needs
                many lattice shifts)
            max_neighbors: keep only the nearest so many neighbors of every atom,
                e.g. for the compressed cells a noisy crystal can have. Which of
                several neighbors at the same distance stay is arbitrary, and
                the pairs are no longer symmetric: j can be a neighbor of i
                without i being one of j. None keeps all.
        """
        super().__init__()
        self._cutoff = cutoff
        self.max_candidates = max_candidates
        self.max_neighbors = max_neighbors
        #: padded batches: atom rows -> the pairs they are padded to
        self.pair_capacity: dict[int, int] = {}

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        R = inputs[properties.R]
        device, n_atoms = R.device, inputs[properties.n_atoms]
        cell = inputs[properties.cell].view(-1, 3, 3).to(R.dtype)
        pbc = inputs[properties.pbc].view(-1, 3)
        n = n_atoms
        if properties.structure_mask in inputs:  # no pairs in the padding structure
            n = n * (inputs[properties.structure_mask] > 0).to(n.dtype)
        # lattice shifts per direction: plane spacing = volume / face area
        a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
        faces = torch.stack(
            [
                torch.linalg.cross(b, c),
                torch.linalg.cross(c, a),
                torch.linalg.cross(a, b),
            ],
            dim=1,
        )
        signed_volume = (a * faces[:, 0]).sum(1)
        volume = signed_volume.abs()
        flat = pbc.any(1) & (volume < 1e-6) & (n > 0)
        # the shifts below reach far enough for positions inside the cell: search
        # from the positions wrapped into it along the periodic directions, and
        # fold the wrap into the offsets
        m = torch.repeat_interleave(
            torch.arange(n_atoms.shape[0], device=device),
            n_atoms,
            output_size=R.shape[0],
        )
        with torch.no_grad():  # whole cells: no gradient, and none from a zero cell
            frac = (R[:, None, :] * faces[m]).sum(-1) / signed_volume[m, None]
            wrap = torch.where(pbc[m], torch.floor(frac), torch.zeros_like(frac))
        spacing = volume[:, None] / faces.norm(dim=2).clamp(min=1e-12)
        reps = torch.ceil(self._cutoff / spacing.clamp(min=1e-12))
        reps = torch.where(pbc, reps, torch.zeros_like(reps)).long()
        widths = 2 * reps + 1
        candidates = n * n * widths.prod(1)
        # host sync: the size of the candidate arrays, checked in float, where a
        # nearly flat cell cannot overflow the count
        estimate = (n.double() ** 2 * widths.double().prod(1)).sum()
        n_flat, estimate = torch.stack([flat.sum().double(), estimate]).tolist()
        if n_flat:
            raise ValueError(
                "BatchCutoffNeighborList needs a cell with non-zero volume for a "
                "periodic structure"
            )
        if estimate > self.max_candidates:
            raise RuntimeError(
                f"{estimate:.3g} candidate pairs in one batch (max_candidates = "
                f"{self.max_candidates}): a cell is nearly flat or the batch too large"
            )
        total = int(estimate)
        # candidate k of structure s: lattice shift q, atoms i and j
        s = torch.repeat_interleave(
            torch.arange(n.shape[0], device=device), candidates, output_size=total
        )
        k = (
            torch.arange(total, device=device)
            - (torch.cumsum(candidates, 0) - candidates)[s]
        )
        ns = n[s]
        q = torch.div(k, ns * ns, rounding_mode="floor")
        rem = k - q * ns * ns
        i = torch.div(rem, ns, rounding_mode="floor")
        j = rem - i * ns
        w = widths[s]
        q0 = torch.div(q, w[:, 1] * w[:, 2], rounding_mode="floor")
        q12 = q - q0 * w[:, 1] * w[:, 2]
        q1 = torch.div(q12, w[:, 2], rounding_mode="floor")
        shift = torch.stack([q0, q1, q12 - q1 * w[:, 2]], dim=1) - reps[s]
        first = (torch.cumsum(n_atoms, 0) - n_atoms)[s]
        idx_i, idx_j = first + i, first + j
        shift = shift.to(R.dtype) + wrap[idx_i] - wrap[idx_j]
        offsets = (shift[:, None, :] @ cell[s]).squeeze(1)
        Rij = R[idx_j] - R[idx_i] + offsets
        within = (Rij * Rij).sum(1) < self._cutoff**2
        kept = (within & ((i != j) | (shift != 0).any(1))).nonzero().squeeze(1)
        idx_i, idx_j, offsets = idx_i[kept], idx_j[kept], offsets[kept]
        if self.max_neighbors is not None:
            # the pairs by center and distance, and each pair's rank at its center
            d2 = (Rij * Rij).sum(1)[kept]
            order = torch.argsort(d2, stable=True)
            order = order[torch.argsort(idx_i[order], stable=True)]
            counts = torch.bincount(idx_i, minlength=R.shape[0])
            first_pair = torch.cumsum(counts, 0) - counts
            rank = (
                torch.arange(order.shape[0], device=device) - first_pair[idx_i[order]]
            )
            nearest = order[rank < self.max_neighbors].sort().values
            idx_i, idx_j, offsets = idx_i[nearest], idx_j[nearest], offsets[nearest]
        if properties.atom_mask in inputs:  # a padded batch: pad the pairs too
            rows, n_pairs = R.shape[0], idx_i.shape[0]
            capacity = self.pair_capacity.get(rows, 0)
            if n_pairs > capacity:
                grown = int(-(-1.25 * n_pairs // 256) * 256)
                if capacity:
                    log.info(f"pair capacity grows: {capacity} -> {grown}")
                capacity = self.pair_capacity[rows] = grown
            pad_atom = n_atoms[:-1].sum().reshape(1).expand(capacity - n_pairs)
            pad_offsets = offsets.new_zeros(capacity - n_pairs, 3)
            pad_offsets[:, 0] = self._cutoff + 1.0
            idx_i = torch.cat([idx_i, pad_atom])
            idx_j = torch.cat([idx_j, pad_atom])
            offsets = torch.cat([offsets, pad_offsets])
        inputs[properties.idx_i] = idx_i
        inputs[properties.idx_j] = idx_j
        inputs[properties.offsets] = offsets
        return inputs


# ------------------------------------------------------------------------------ wrappers


@register
class NeighborListWrapper(Transform):
    """
    Base class for transforms that wrap a neighbor list and decide when to (re)build
    it, e.g. by caching it on disk or reusing it while atoms move.
    """

    is_preprocessor: bool = True
    is_postprocessor: bool = False

    def __init__(
        self,
        neighbor_list: Transform,
        nbh_transforms: list[torch.nn.Module] | None = None,
    ):
        """
        Args:
            neighbor_list: the neighbor list to use
            nbh_transforms: transforms for manipulating the neighbor lists
                provided by neighbor_list
        """
        super().__init__()
        self.neighbor_list = neighbor_list
        self.nbh_transforms = nbh_transforms or []

    def _build_neighbors(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Build the neighbor list and apply all nbh_transforms to it."""
        inputs = self.neighbor_list(inputs)
        for nbh_transform in self.nbh_transforms:
            inputs = nbh_transform(inputs)
        return inputs


class CacheException(Exception):
    pass


# not registered: its constructor creates and copies folders, and loading a model
# file must not touch the file system. It is part of the data pipeline, never of a
# saved model.
class CachedNeighborList(NeighborListWrapper):
    """
    Dynamic caching of neighbor lists.
    This wraps a neighbor list and stores the results the first time it is called
    for a dataset entry with the pid provided by AtomsDataset. Particularly,
    for large systems, this speeds up training significantly.

    Note:
        The provided cache location should be unique to the used dataset. Otherwise,
        wrong neighborhoods will be provided. The caching location can be reused
        across multiple runs, by setting `keep_cache=True`.
    """

    def __init__(
        self,
        cache_path: str,
        neighbor_list: Transform,
        nbh_transforms: list[torch.nn.Module] | None = None,
        keep_cache: bool = False,
        cache_workdir: str | None = None,
    ):
        """
        Args:
            cache_path: Path of caching directory.
            neighbor_list: the neighbor list to use
            nbh_transforms: transforms for manipulating the neighbor lists
                provided by neighbor_list; they run on every read, since the cache
                holds the pairs only
            keep_cache: Keep cache at `cache_path` at the end of training, or copy
                built/updated cache there from `cache_workdir` (if set). A pre-existing
                cache at `cache_path` will not be deleted, while a temporary cache
                at `cache_workdir` will always be removed.
            cache_workdir: If this is set, the cache will be build here, e.g. a cluster
                scratch space for faster performance. An existing cache at
                `cache_path` is copied here at the beginning of training, and
                afterwards (if `keep_cache=True`) the final cache is copied back to
                `cache_path`.
        """
        super().__init__(neighbor_list, nbh_transforms)
        self.keep_cache = keep_cache
        self.cache_path = cache_path
        self.cache_workdir = cache_workdir
        self.preexisting_cache = os.path.exists(self.cache_path)

        os.makedirs(cache_path, exist_ok=True)

        if cache_workdir is not None:
            # cache workdir should be empty to avoid loading nbh lists from earlier runs
            if os.path.exists(cache_workdir):
                raise CacheException("The provided `cache_workdir` already exists!")

            # copy existing nbh lists to cache workdir
            if self.preexisting_cache:
                shutil.copytree(cache_path, cache_workdir)
            self.cache_location = cache_workdir
        else:
            # use cache_location to store and load neighborlists
            self.cache_location = cache_path

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        cache_file = os.path.join(
            self.cache_location, f"cache_{inputs[properties.idx][0]}.pt"
        )

        # try to read cached NBL; a missing or unreadable file is checked again
        # under the lock below, so failures here are not reported
        try:
            data = torch.load(cache_file, weights_only=True)
        except Exception:
            data = None

        if data is None:
            # acquire lock for caching
            lock = fasteners.InterProcessLock(
                os.path.join(
                    self.cache_location, f"cache_{inputs[properties.idx][0]}.lock"
                )
            )
            with lock:
                # retry reading, in case other process finished in the meantime
                try:
                    data = torch.load(cache_file, weights_only=True)
                except FileNotFoundError:
                    pass
                except Exception as e:
                    log.warning(
                        "could not read neighbor list cache %s, rebuilding it: %s",
                        cache_file,
                        e,
                    )

                if data is None:
                    # now it is safe to calculate and cache
                    inputs = self.neighbor_list(inputs)
                    data = {
                        properties.idx_i: inputs[properties.idx_i],
                        properties.idx_j: inputs[properties.idx_j],
                        properties.offsets: inputs[properties.offsets],
                    }
                    # write to a temporary file and rename, so that readers
                    # outside the lock never see a partially written cache
                    tmp_file = cache_file + ".tmp"
                    torch.save(data, tmp_file)
                    os.replace(tmp_file, cache_file)

        inputs.update(data)
        for nbh_transform in self.nbh_transforms:
            inputs = nbh_transform(inputs)
        return inputs

    def teardown(self):
        # Deleting the cache is only cleanup: if it fails (e.g. the folder is already
        # gone or not writable), training should still finish, so file system errors
        # are only logged. Any other error points to a bug and is not suppressed.
        if not self.keep_cache and not self.preexisting_cache:
            try:
                shutil.rmtree(self.cache_path)
            except OSError as e:
                log.debug("could not remove cache dir %s: %s", self.cache_path, e)

        if self.cache_workdir is not None:
            if self.keep_cache:
                # dirsync raises ValueError if the workdir is already gone
                try:
                    sync(self.cache_workdir, self.cache_path, "sync")
                except (OSError, ValueError) as e:
                    log.debug("could not sync cache workdir back: %s", e)

            try:
                shutil.rmtree(self.cache_workdir)
            except OSError as e:
                log.debug(
                    "could not remove cache workdir %s: %s", self.cache_workdir, e
                )


@register
class SkinNeighborList(NeighborListWrapper):
    """
    Neighbor list provider utilizing a cutoff skin for computational efficiency. Wrapper
    around neighbor list classes such as, e.g., ASENeighborList. Designed for use cases
    with gradual structural changes such ase MD simulations and structure relaxations.

    Note:
        - Not meant to be used for training, since the shuffling of training data
            results in large structural deviations between subsequent training samples.
        - Not transferable between different molecule conformations or varying atom
            indexing.
    """

    def __init__(
        self,
        neighbor_list: NeighborListTransform,
        nbh_transforms: list[torch.nn.Module] | None = None,
        cutoff_skin: float = 0.3,
    ):
        """
        Args:
            neighbor_list: the neighbor list to use
            nbh_transforms: transforms for manipulating the neighbor lists
                provided by neighbor_list
            cutoff_skin: float
                If no atom has moved more than cutoff_skin/2 since the neighbor list
                has been updated the last time, then the neighbor list is reused.
                This will save some expensive rebuilds of the list.
        """

        # widen a copy: the list given may serve elsewhere at its own cutoff
        neighbor_list = copy.deepcopy(neighbor_list)
        super().__init__(neighbor_list, nbh_transforms)

        self.cutoff = neighbor_list._cutoff
        self.cutoff_skin = cutoff_skin
        neighbor_list._cutoff = self.cutoff + cutoff_skin
        self.distance_calculator = spk.model.PairwiseDistances()
        self.previous_inputs = {}

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        inputs = self._update(inputs)
        inputs = self.distance_calculator(inputs)
        inputs = self._prune(inputs)

        return inputs

    def reset(self):
        self.previous_inputs = {}

    def _prune(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Restrict the cutoff+skin list to the pairs within the actual cutoff.

        Rebinds rather than mutating in place, so the unpruned list that ``_build``
        handed to ``previous_inputs`` -- the one a later step reuses -- stays intact.
        """

        Rij = inputs[properties.Rij]
        idx_i = inputs[properties.idx_i]
        idx_j = inputs[properties.idx_j]
        offsets = inputs[properties.offsets]

        cidx = torch.nonzero(Rij.pow(2).sum(-1) <= self.cutoff**2).squeeze(-1)

        inputs[properties.Rij] = Rij[cidx]
        inputs[properties.idx_i] = idx_i[cidx]
        inputs[properties.idx_j] = idx_j[cidx]
        inputs[properties.offsets] = offsets[cidx]

        return inputs

    def _update(self, inputs):
        """Make sure the list is up-to-date."""

        # get sample index
        sample_idx = inputs[properties.idx].item()

        # check if previous neighbor list exists
        if sample_idx in self.previous_inputs:
            # load previous inputs
            previous_inputs = self.previous_inputs[sample_idx]

            # extract previous structure
            previous_positions = previous_inputs[properties.R]
            previous_cell = previous_inputs[properties.cell].view(3, 3)
            previous_pbc = previous_inputs[properties.pbc]

            # extract current structure
            positions = inputs[properties.R]
            cell = inputs[properties.cell].view(3, 3)
            pbc = inputs[properties.pbc]

            # check if structure change is sufficiently small to reuse previous neighbor list
            if (
                torch.equal(previous_pbc, pbc)
                and torch.allclose(previous_cell, cell)
                and torch.max(
                    torch.sum(torch.square(previous_positions - positions), dim=-1)
                ).item()
                < 0.25 * self.cutoff_skin**2
            ):
                inputs[properties.idx_i] = previous_inputs[properties.idx_i]
                inputs[properties.idx_j] = previous_inputs[properties.idx_j]
                inputs[properties.offsets] = previous_inputs[properties.offsets]

                return inputs

        # build new neighbor list
        inputs = self._build(inputs)
        return inputs

    def _build(self, inputs):
        inputs = self._build_neighbors(inputs)
        sample_idx = inputs[properties.idx].item()
        # copies: a caller that moves the atoms in place (as integrators do) would
        # move the reference too, and the list would never be rebuilt
        stored_inputs = {
            properties.R: inputs[properties.R].detach().clone(),
            properties.cell: inputs[properties.cell].detach().clone(),
            properties.pbc: inputs[properties.pbc],
            properties.idx_i: inputs[properties.idx_i],
            properties.idx_j: inputs[properties.idx_j],
            properties.offsets: inputs[properties.offsets],
        }
        self.previous_inputs.update({sample_idx: stored_inputs})

        return inputs


@register
class DistillationNeighborList(NeighborListWrapper):
    """
    Neighbor list shared by a student and its teacher in distillation.

    Wraps the student's neighbor list and raises its cutoff to the teacher's if
    that is larger, so one list covers both models; each model then prunes it to
    its own cutoff. The teacher's cutoff is converted from the teacher's distance
    unit to the student's before the comparison. The list given is copied, not
    widened in place.
    """

    def __init__(
        self,
        neighbor_list: NeighborListTransform,
        teacher_cutoff: float,
        teacher_distance_unit: str | float,
        student_distance_unit: str | float,
        nbh_transforms: list[torch.nn.Module] | None = None,
    ):
        """
        Args:
            neighbor_list: the student's neighbor list, with the student's
                cutoff in ``student_distance_unit``.
            teacher_cutoff: the teacher's cutoff, in ``teacher_distance_unit``.
            teacher_distance_unit: length unit the teacher works in.
            student_distance_unit: length unit the student works in, which is
                also that of the data.
            nbh_transforms: transforms for manipulating the neighbor lists
                provided by neighbor_list
        """
        neighbor_list = copy.deepcopy(neighbor_list)
        super().__init__(neighbor_list, nbh_transforms)
        self.student_cutoff = neighbor_list._cutoff
        self.teacher_cutoff = teacher_cutoff * convert_units(
            teacher_distance_unit, student_distance_unit
        )
        self.cutoff = max(self.student_cutoff, self.teacher_cutoff)
        neighbor_list._cutoff = self.cutoff

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return self._build_neighbors(inputs)


# ------------------------------------------------------------------------------- helpers


@register
class FilterNeighbors(Transform):
    """
    Filter out all neighbor list indices corresponding to interactions between a set of
    atoms. This set of atoms must be specified in the input data.
    """

    def __init__(self, selection_name: str):
        """
        Args:
            selection_name (str): key in the input data corresponding to the set of
                atoms between which no interactions should be considered.
        """
        self.selection_name = selection_name
        super().__init__()

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        filtered_out_indices = inputs[self.selection_name]

        # filter out pairs where both atoms are contained in filtered_out_indices
        at_i_is_not_filtered_out = torch.isin(
            inputs[properties.idx_i], filtered_out_indices, invert=True
        )
        at_j_is_not_filtered_out = torch.isin(
            inputs[properties.idx_j], filtered_out_indices, invert=True
        )

        mask = at_i_is_not_filtered_out | at_j_is_not_filtered_out

        inputs[properties.idx_i] = inputs[properties.idx_i][mask]
        inputs[properties.idx_j] = inputs[properties.idx_j][mask]
        inputs[properties.offsets] = inputs[properties.offsets][mask]

        return inputs


@register
class CollectAtomTriples(Transform):
    """
    Generate the index tensors for all triples between atoms within the cutoff shell.
    """

    is_preprocessor: bool = True
    is_postprocessor: bool = False

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Using the neighbors contained within the cutoff shell, generate all unique pairs
        of neighbors and convert them to index arrays. Applied to the neighbor arrays,
        these arrays generate the indices involved in the atom triples.

        Example:
            idx_i_triples -> i atom in triple
            idx_j[idx_j_triples] -> j atom in triple
            idx_j[idx_k_triples] -> k atom in triple
            Rij[idx_j_triples] -> Rij vector in triple
            Rij[idx_k_triples] -> Rik vector in triple
        """
        idx_i = inputs[properties.idx_i]
        # the pairs of every center, also from lists that do not group them
        order = torch.argsort(idx_i, stable=True)
        centers, counts = torch.unique_consecutive(idx_i[order], return_counts=True)

        offset = 0
        idx_i_triples = [idx_i.new_zeros(0)]
        idx_jk_triples = [idx_i.new_zeros(0, 2)]
        for center, n in zip(centers.tolist(), counts.tolist()):
            pairs = torch.combinations(order[offset : offset + n], r=2)
            idx_i_triples.append(idx_i.new_full((pairs.shape[0],), center))
            idx_jk_triples.append(pairs)
            offset += n

        idx_jk_triples = torch.cat(idx_jk_triples)
        inputs[properties.idx_i_triples] = torch.cat(idx_i_triples)
        inputs[properties.idx_j_triples] = idx_jk_triples[:, 0]
        inputs[properties.idx_k_triples] = idx_jk_triples[:, 1]
        return inputs


@register
class CountNeighbors(Transform):
    """
    Store the number of neighbors for each atom
    """

    is_preprocessor: bool = True
    is_postprocessor: bool = False

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        # one count per atom, also for atoms without neighbors and unsorted pairs
        inputs[properties.n_nbh] = torch.bincount(
            inputs[properties.idx_i], minlength=inputs[properties.Z].shape[0]
        )
        return inputs
