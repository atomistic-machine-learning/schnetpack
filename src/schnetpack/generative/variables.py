"""
Generated variables: positions, and later atom types and a cell, each with
its own noising, head, loss and time (one shared by all, or one each).

- :class:`Variable`: one generated quantity, shared by training and
  sampling: where it lives in the structure (its
  :class:`~schnetpack.generative.views.View`, which also moves what has to
  follow it), how it is noised, what its head predicts and how its loss is
  weighted.

:class:`~schnetpack.generative.transforms.Diffuse` noises a list of them in
the data pipeline; :class:`~schnetpack.dynamics.sample.sampler.Sampler` steps
them with one update each. Theory: :doc:`/generative/theory/variables`.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch

from schnetpack import properties
from schnetpack.generative.noising import ForwardNoising
from schnetpack.generative.parametrizations import Parametrization
from schnetpack.generative.views import KeyView, View

__all__ = ["Variable", "STRUCTURE_TIME_KEY"]

STRUCTURE_TIME_KEY = "t_structure"
"""Batch key of the time once per structure."""


@dataclass(eq=False)  # compared and hashed by identity
class Variable:
    """
    One generated quantity of a structure.

    The batch holds only the structure; the variable's state is what its
    :attr:`view` reads from it. Training writes its label under
    :attr:`label_key` and its loss weight under :attr:`weight_key`; sampling
    reads its fields from the model's outputs by the keys its update is
    given.
    """

    name: str
    """Names the label, the weight and the variable in error messages."""

    view: View | str
    """Reads the state from the structure and writes it back. A batch key,
    e.g. ``properties.R``, stands for its
    :class:`~schnetpack.generative.views.KeyView`."""

    per: Literal["atom", "structure"]
    """One row per atom or one row per structure."""

    noising: ForwardNoising
    """How the variable is noised; its schedule and prior."""

    parametrization: Parametrization
    """What the head predicts: the label and the conversions."""

    output_key: str
    """Model output holding the raw head."""

    weight: Callable[..., torch.Tensor] | None = None
    """``(schedule, t, x_t) -> weight per row``; None weighs every row 1."""

    def __post_init__(self):
        if isinstance(self.view, str):
            self.view = KeyView(self.view)
        if self.per not in ("atom", "structure"):
            raise ValueError(
                f"{self.name}: per must be 'atom' or 'structure', got {self.per!r}"
            )
        if self.name == "structure":
            raise ValueError(
                "a variable cannot be named 'structure': its time per atom would "
                f"have the key of the shared time per structure, {STRUCTURE_TIME_KEY!r}"
            )
        self.parametrization.validate(self.noising)
        prior = getattr(self.noising, "prior", None)
        per = getattr(prior, "per", self.per)
        if per != self.per:
            raise ValueError(
                f"{self.name}: the prior draws one row per {per}, the variable "
                f"has one per {self.per}; give the prior per={self.per!r}"
            )
        if self.per == "structure" and getattr(prior, "centered", False):
            raise ValueError(
                f"{self.name}: a centered prior subtracts the mean of a "
                "structure's rows, which leaves one row per structure without "
                "noise; give the prior centered=False"
            )

    @property
    def atom_time_key(self) -> str:
        """Batch key of this variable's time with one entry per atom: what a
        network reads, also for a variable with one row per structure."""
        return f"{properties.t}_{self.name}"

    @property
    def time_key(self) -> str:
        """Batch key of this variable's time with one entry per row of it."""
        if self.per == "atom":
            return self.atom_time_key
        return f"{STRUCTURE_TIME_KEY}_{self.name}"

    @property
    def label_key(self) -> str:
        return f"label_{self.name}"

    @property
    def weight_key(self) -> str:
        return f"weight_{self.name}"

    @property
    def clean_key(self) -> str:
        """Where :class:`~schnetpack.generative.transforms.Diffuse` keeps x0 if asked."""
        return f"clean_{self.name}"

    def read(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """The variable's state in ``batch``."""
        return self.view.read(batch)

    def write(self, batch: Mapping[str, Any], x: torch.Tensor) -> dict[str, Any]:
        """A copy of ``batch`` with ``x`` as the variable's state."""
        return self.view.write(batch, x)
