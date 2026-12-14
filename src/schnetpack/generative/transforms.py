"""
Noising as a preprocessing transform: the training half of a generative model
inside the SchNetPack data pipeline.

:class:`Diffuse` noises every :class:`~schnetpack.generative.variables.Variable`
of a structure at one time in the dataloader and writes each variable's x_t,
label and loss weight into the batch dict, so training is an ordinary
supervised loss per variable. Theory:
:doc:`/generative/theory/variables`.

:class:`DropCondition` removes the condition of some structures, for a
conditional model that is sampled with classifier-free guidance.
"""

from collections.abc import Callable, Sequence

import torch

from schnetpack import properties
from schnetpack.generative.variables import STRUCTURE_TIME_KEY, Variable
from schnetpack.generative.views import KeyView
from schnetpack.model_format import register
from schnetpack.transform.base import Transform

__all__ = ["Diffuse", "DropCondition"]


@register
class Diffuse(Transform):
    """
    Noise every variable of a structure, in order, at one shared time or at
    one time per variable.

    Runs per structure before collation, or on a collated batch (one with
    ``idx_m``, e.g. the padded batches of
    :class:`~schnetpack.lightning.AtomsDataModule` with ``cache``, where rows
    marked as padding get weight 0). The ``t_sampler`` draws per structure
    either one time, at which every variable is noised, or one time per
    variable (a column each, e.g. :class:`~schnetpack.generative.times.IndependentTimes`):
    a model trained that way can be sampled with a time grid per variable.
    Each variable is noised reading x0 through its view and writing x_t back;
    each sees the structure the ones before it left. Writes for every variable
    its x_t (into the structure), its label, its loss weight and its time
    (:attr:`~schnetpack.generative.variables.Variable.atom_time_key` per atom,
    and :attr:`~schnetpack.generative.variables.Variable.time_key` per row),
    and for a shared time once ``time_key`` per atom and ``structure_time_key``
    per structure. The molecule index and the
    atomic numbers are handed to the coupling of a per-atom variable as
    ``groups``, so a re-pairing stays within one element.

    It does not center the structure (compose
    :class:`~schnetpack.transform.SubtractCenterOfGeometry` before it) and
    does not decide how noise is drawn (that is each variable's prior). Put
    any neighbor list after this transform, so it is built on the noisy
    structure. With an :class:`~schnetpack.data.AtomsCache` it stands among the
    loader's ``batch_transforms``, followed by
    :class:`~schnetpack.transform.BatchCutoffNeighborList` if it moves the atoms;
    :class:`~schnetpack.transform.AllToAllNeighborList` does not depend on the
    positions and may stand among the dataset's transforms.
    """

    random = True  # an AtomsCache would freeze its draw

    def __init__(
        self,
        variables: Sequence[Variable],
        t_sampler: Callable[[int, torch.device], torch.Tensor] | None = None,
        time_key: str = properties.t,
        structure_time_key: str | None = STRUCTURE_TIME_KEY,
        keep_clean: bool = False,
        group_keys: Sequence[str] | None = (properties.idx_m, properties.Z),
        context_key: str | None = None,
    ):
        """
        Args:
            variables: the variables, in the order they are noised
            t_sampler: draws times, mapping (n, device) -> (n,), e.g. a
                :class:`~schnetpack.generative.times.LogNormalTimes`, or
                -> (n, n_variables) for one time per variable, in the order of
                ``variables`` (default: one time, uniform on the range every
                variable's schedule covers)
            time_key: key for a shared time per atom, for conditioning
            structure_time_key: key for a shared time per structure; None to
                skip
            keep_clean: also keep each variable's x0 under its
                :attr:`~schnetpack.generative.variables.Variable.clean_key`
            group_keys: batch entries labelling which rows a re-pairing
                coupling may exchange endpoints between. Keys absent from the
                batch, or not one label per row of the variable, are skipped;
                None or () leaves the assignment unrestricted.
            context_key: batch entry, a boolean per atom, marking context
                atoms that are held fixed (a pocket or a fragment): they keep
                their clean value and get loss weight 0, so only the rest is
                generated (DiffSBDD, DiffLinker). Applies to per-atom variables.
                Only the generated atoms are drawn for and paired; for a
                centered prior the structure is first shifted so that their
                centre is the origin, which keeps it there on any schedule. At
                sampling, hold the context with
                :class:`~schnetpack.dynamics.hooks.FreezeScaffold`, give the
                prior ``fixed_key=properties.fixed_atoms`` and place the
                context so that the origin is where the generated atoms'
                centre is to be.
        """
        super().__init__()
        self.variables = list(variables)
        if not self.variables:
            raise ValueError("Diffuse needs at least one variable")
        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError(f"variable names must be unique, got {names}")
        schedules = [v.noising.schedule for v in self.variables]
        self.t_min = max(s.t_min for s in schedules)
        self.t_max = min(s.t_max for s in schedules)
        if self.t_min >= self.t_max:
            raise ValueError(
                f"the variables' schedules share no time range: "
                f"[{self.t_min}, {self.t_max}]"
            )
        self.t_sampler = t_sampler
        self.time_key = time_key
        self.structure_time_key = structure_time_key
        self.keep_clean = keep_clean
        self.group_keys = tuple(group_keys or ())
        self.context_key = context_key
        # a neighbor list has to come after the noise, unless only atom types
        # (or other keys that are not geometry) are noised
        geometry = (properties.R, properties.cell)
        self.moves_atoms = any(
            not isinstance(v.view, KeyView) or v.view.key in geometry
            for v in self.variables
        )

    def sample_t(self, n: int, device: torch.device | None = None) -> torch.Tensor:
        """Times for n structures, (n,) or (n, n_variables): the ``t_sampler``,
        or one time, uniform on the shared range."""
        if self.t_sampler is not None:
            return self.t_sampler(n, device)
        return self.t_min + (self.t_max - self.t_min) * torch.rand(n, device=device)

    def _groups(self, inputs, n: int) -> torch.Tensor | None:
        """Stack the available group labels into one (n, k) tensor, or None."""
        columns = [
            inputs[key]
            for key in self.group_keys
            if key in inputs and inputs[key].ndim == 1 and inputs[key].shape[0] == n
        ]
        return torch.stack(columns, dim=-1) if columns else None

    def _noise_generated(self, v, x0, t_rows, inputs, generated, groups):
        """Noise and label only the generated rows of a per-atom variable; the
        context rows keep their clean value (label 0, weighted 0 later). With a
        centered prior the rows are first shifted so that the generated atoms'
        centre is the origin of each structure."""
        mask = inputs.get(properties.atom_mask)
        if mask is not None:
            generated = generated & mask.bool()  # padding rows are not generated
        prior = getattr(v.noising, "prior", None)
        segment_key = getattr(prior, "segment_key", properties.idx_m)
        segments = inputs.get(segment_key)
        if getattr(prior, "centered", False):
            seg = torch.zeros(len(x0), dtype=torch.long, device=x0.device)
            seg = seg if segments is None else segments
            shape = (-1, *(1,) * (x0.ndim - 1))
            n = int(seg.max()) + 1 if len(seg) else 0
            sums = x0.new_zeros(n, *x0.shape[1:]).index_add_(
                0, seg[generated], x0[generated]
            )
            counts = x0.new_zeros(n).index_add_(
                0, seg[generated], x0.new_ones(int(generated.sum()))
            )
            x0 = x0 - (sums / counts.clamp(min=1).reshape(shape))[seg]
        # the prior and the coupling see the generated rows only
        sub = {
            k: inputs[k][generated]
            for k in {segment_key, properties.idx_m}
            if k in inputs and inputs[k].shape[:1] == generated.shape
        }
        g_t, g0, g1, t_g = v.noising.perturb(
            x0[generated],
            t=t_rows[generated],
            batch=sub,
            groups=None if groups is None else groups[generated],
        )
        label_g = v.parametrization.target(v.noising.schedule, g0, g1, t_g, x_t=g_t)
        x_t, x0 = x0.clone(), x0.clone()
        x_t[generated], x0[generated] = g_t.to(x_t.dtype), g0.to(x0.dtype)
        label = label_g.new_zeros(len(x0), *label_g.shape[1:])
        label[generated] = label_g
        return x_t, x0, label

    def forward(self, inputs):
        # One structure (the data pipeline) or a collated batch (idx_m present),
        # e.g. the padded batches of data held on the GPU: times per structure,
        # spread to the rows through idx_m, and padding rows weighted 0.
        idx_m = inputs.get(properties.idx_m)
        first = self.variables[0].read(inputs)
        n_structures = 1 if idx_m is None else inputs[properties.n_atoms].shape[0]
        t = self.sample_t(n_structures, first.device)
        shared = t.dim() == 1
        if not shared and t.shape[1] != len(self.variables):
            raise ValueError(
                f"the time sampler drew {t.shape[1]} times per structure for "
                f"{len(self.variables)} variables"
            )
        times = [t if shared else t[:, k] for k in range(len(self.variables))]
        context = inputs.get(self.context_key) if self.context_key is not None else None
        floating = None
        for v, t_v in zip(self.variables, times):
            x0 = v.read(inputs)
            dtype = x0.dtype if x0.is_floating_point() else t.dtype
            if floating is None and x0.is_floating_point():
                floating = dtype
            if idx_m is None:
                t_rows = t_v.to(dtype).repeat(x0.shape[0])
            else:
                t_rows = (t_v[idx_m] if v.per == "atom" else t_v).to(dtype)
            # the batch goes to the prior, which may read the layout: running
            # per structure there is no idx_m, and the whole leading axis is
            # the one structure
            groups = self._groups(inputs, x0.shape[0]) if v.per == "atom" else None
            schedule = v.noising.schedule
            if context is not None and v.per == "atom":
                x_t, x0, label = self._noise_generated(
                    v, x0, t_rows, inputs, ~context.bool(), groups
                )
            else:
                x_t, x0, x1, t_rows = v.noising.perturb(
                    x0, t=t_rows, batch=inputs, groups=groups
                )
                label = v.parametrization.target(schedule, x0, x1, t_rows, x_t=x_t)
            inputs = v.write(inputs, x_t)
            inputs[v.label_key] = label
            weight = (
                v.weight(schedule, t_rows, x_t)
                if v.weight is not None
                else torch.ones_like(t_rows)
            )
            # rows that do not count get 0, also where the weight is inf
            if context is not None and v.per == "atom":
                weight = torch.where(context, 0.0, weight)  # context atoms
            mask = inputs.get(
                properties.atom_mask if v.per == "atom" else properties.structure_mask
            )
            if mask is not None:
                weight = torch.where(mask.bool(), weight, 0.0)
            inputs[v.weight_key] = weight
            if self.keep_clean:
                inputs[v.clean_key] = x0

        # the times: per atom for the network, per row for each variable
        if idx_m is not None:
            n_atoms = idx_m.shape[0]
        elif properties.Z in inputs:
            n_atoms = inputs[properties.Z].shape[0]
        else:
            atom_rows = [v for v in self.variables if v.per == "atom"]
            n_atoms = atom_rows[0].read(inputs).shape[0] if atom_rows else None

        def per_atom(t_v):
            return t_v[idx_m] if idx_m is not None else t_v.repeat(n_atoms)

        t = t.to(floating or t.dtype)
        for v, t_v in zip(self.variables, times):
            t_v = t_v.to(t.dtype)
            if n_atoms is not None:
                inputs[v.atom_time_key] = per_atom(t_v)
            if v.per == "structure":
                inputs[v.time_key] = t_v
        if shared:
            if n_atoms is not None:
                inputs[self.time_key] = per_atom(t)
            if self.structure_time_key is not None:
                inputs[self.structure_time_key] = t
        return inputs


@register
class DropCondition(Transform):
    """
    Remove the condition of a structure with probability ``p``.

    A model trained on the result learns the conditional field and, from the
    structures without a condition, the unconditional one; classifier-free
    guidance combines the two at sampling
    (:class:`~schnetpack.dynamics.FieldCalculator`). A removed condition is
    NaN, which :class:`~schnetpack.nn.ConditionEmbedding` reads as no
    condition.

    Runs per structure before collation or on a collated batch: the condition
    holds one value per structure, and each is drawn on its own.
    """

    random = True  # an AtomsCache would freeze its draw

    def __init__(self, key: str, p: float):
        """
        Args:
            key: key of the condition, a floating tensor with one value per
                structure
            p: probability that a structure loses its condition
        """
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be a probability, got {p}")
        self.key = key
        self.p = p

    def forward(self, inputs):
        value = inputs[self.key]
        drop = torch.rand(value.shape, device=value.device) < self.p
        inputs[self.key] = value.masked_fill(drop, float("nan"))
        return inputs
