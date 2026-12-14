"""
Hooks: callbacks around the steps of a
:class:`~schnetpack.dynamics.base.Dynamics` loop.

A hook runs before a step (changing what the model sees) or after it
(changing what the step produced), e.g. :class:`FreezeScaffold` or
:class:`WrapPositions`, or only observes, e.g. :class:`Checkpoint`.
"""

import os

import torch

from schnetpack import properties
from schnetpack.utils.cell import to_cart, to_frac

__all__ = ["Hook", "FreezeScaffold", "WrapPositions", "Checkpoint", "load_checkpoint"]


class Hook:
    """
    Base class of the hooks; every method defaults to doing nothing.

    Design: :ref:`design-hook`.

    ``before_step`` and ``after_step`` receive the current batch, the step
    counter and the number of steps, and return the, possibly new, batch.
    Which keys a hook edits is its own configuration. ``step`` counts
    completed steps: ``before_step`` sees the index of the step about to
    run, ``after_step`` the count including it. Return a new dict rather
    than editing in place.

    ``start`` and ``end`` run once per run, before the first step and after
    the last, also when a driver stops early. They receive the driver, so a
    hook can read its settings (a writer its time step), and the batch, but
    return nothing: they open and close what the hook keeps, such as files.
    """

    def start(self, dynamics, batch) -> None:
        """Called once before the first step of a run."""

    def end(self, dynamics, batch) -> None:
        """Called once after the last step of a run, with the final batch."""

    def before_step(self, batch, step: int, n_steps: int):
        """Edit the batch before the step: what the model will see."""
        return batch

    def after_step(self, batch, step: int, n_steps: int):
        """Edit the batch after the step: what the step produced."""
        return batch


class FreezeScaffold(Hook):
    """
    Hold the atoms marked in ``batch[mask_key]`` at ``batch[reference_key]``.

    The scaffold rows of ``batch[key]`` are overwritten with the reference
    before and after every step, on any dynamics: the model always sees the
    clean scaffold and the run ends on it. Give the reference in the frame
    the model expects. Overwriting rows breaks the centering of a centered
    prior draw, unless the prior takes the same mask
    (``GaussianPrior(fixed_key=properties.fixed_atoms)``) and centres over the
    free rows only.
    """

    def __init__(
        self,
        key: str = properties.R,
        mask_key: str = properties.fixed_atoms,
        reference_key: str = properties.R_reference,
    ):
        """
        Args:
            key: batch key of the frozen values, usually the key the dynamics
                moves
            mask_key: batch key of the boolean per-atom scaffold mask
            reference_key: batch key of the reference values, shaped like the
                frozen key; only the masked rows are read
        """
        self.key = key
        self.mask_key = mask_key
        self.reference_key = reference_key
        # the values after_step froze, and their version
        self._frozen = None

    def _freeze(self, batch):
        x = batch[self.key]
        mask = batch[self.mask_key]
        if mask.shape != x.shape[:1]:
            raise ValueError(
                f"{self.mask_key!r} must hold one flag per row: shape "
                f"{tuple(x.shape[:1])}, got {tuple(mask.shape)}"
            )
        reference = batch[self.reference_key].to(dtype=x.dtype, device=x.device)
        if reference.shape != x.shape:
            raise ValueError(
                f"{self.reference_key!r} must be shaped like {self.key!r} "
                f"{tuple(x.shape)}, got {tuple(reference.shape)}"
            )
        x = torch.where(mask.view(-1, *[1] * (x.dim() - 1)), reference, x)
        return {**batch, self.key: x}

    def start(self, dynamics, batch):
        self._frozen = None

    def before_step(self, batch, step, n_steps):
        # untouched since after_step froze it: keep the very tensor, so a
        # calculator cache keyed on it holds and the model is not called again
        x = batch[self.key]
        if self._frozen is not None:
            frozen, version = self._frozen
            if x is frozen and x._version == version:
                return batch
        return self._freeze(batch)

    def after_step(self, batch, step, n_steps):
        batch = self._freeze(batch)
        x = batch[self.key]
        self._frozen = (x, x._version)
        return batch


class WrapPositions(Hook):
    """
    Move the atoms back into their cell along its periodic directions, every
    ``every_n_steps`` steps, with fractional coordinates in [-eps, 1 - eps).
    The energy and forces do not change, so nothing is evaluated again.

    For a ring polymer (a driver with ``n_beads`` > 1, whose batch holds the
    beads as bead-major copies of the structures) the centroid of each atom is
    wrapped and all its beads move with it, so no polymer is torn across the
    cell.
    """

    def __init__(self, every_n_steps: int = 1, eps: float = 1e-6):
        """
        Args:
            every_n_steps: steps between wraps
            eps: small offset for numerical stability
        """
        self.every_n_steps = every_n_steps
        self.eps = eps
        self.n_beads = 1

    def start(self, dynamics, batch):
        self.n_beads = getattr(dynamics, "n_beads", 1)

    def after_step(self, batch, step, n_steps):
        if step % self.every_n_steps:
            return batch
        beads = batch[properties.R].view(self.n_beads, -1, 3)
        n_atoms = beads.shape[1]
        idx_m = batch[properties.idx_m][:n_atoms]
        cells = batch[properties.cell].view(-1, 3, 3)[idx_m]
        pbc = batch[properties.pbc].view(-1, 3)[idx_m]
        frac = to_frac(beads.mean(0), cells)
        shift = torch.where(pbc, torch.floor(frac + self.eps), 0.0)
        positions = beads - to_cart(shift, cells)
        return {**batch, properties.R: positions.view(-1, 3)}


class Checkpoint(Hook):
    """
    Save the batch with ``torch.save`` every ``every_n_steps`` steps and at
    the end of a run, with the state of the driver's generator, if it has one,
    under its ``rng_key``. :func:`load_checkpoint` reads it back; running on
    it continues the run.
    """

    def __init__(self, path: str, every_n_steps: int = 1000):
        """
        Args:
            path: file to write, replaced on every save; its folder is
                created
            every_n_steps: steps between saves
        """
        self.path = path
        self.every_n_steps = every_n_steps
        self.dynamics = None

    def start(self, dynamics, batch):
        self.dynamics = dynamics

    def after_step(self, batch, step, n_steps):
        if step % self.every_n_steps == 0:
            self.save(batch)
        return batch

    def end(self, dynamics, batch):
        self.save(batch)

    def save(self, batch) -> None:
        """Write ``batch`` and the generator state to :attr:`path`."""
        state = dict(batch)
        generator = getattr(self.dynamics, "generator", None)
        if generator is not None:
            state[self.dynamics.rng_key] = generator.get_state()
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(state, self.path)


#: what a checkpoint read with ``extended=False`` keeps
_SYSTEM_KEYS = (
    properties.n_atoms,
    properties.Z,
    properties.R,
    properties.cell,
    properties.pbc,
    properties.idx_m,
    properties.idx,
    properties.masses,
    properties.momenta,
    properties.fixed_atoms,
    properties.R_reference,
)


def load_checkpoint(path: str, extended: bool = True) -> dict:
    """
    A batch saved by :class:`Checkpoint`, on the cpu.

    Args:
        path: the checkpoint
        extended: keep everything, so a run continues where it stopped (step
            count, thermostat state, generator); with False only the
            structures, masses and momenta, to start a new run from them

    Returns:
        The batch.
    """
    batch = torch.load(path, map_location="cpu", weights_only=True)
    if extended:
        return batch
    return {key: value for key, value in batch.items() if key in _SYSTEM_KEYS}
