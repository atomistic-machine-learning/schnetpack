import torch
import torch.nn as nn

from schnetpack import properties
from schnetpack.model_format import register

__all__ = ["CellDeformation"]


@register
class CellDeformation(nn.Module):
    """
    Deforms the cell with a predicted symmetric strain S per structure,

        cell_new = cell (1 - S)^T        (rows are lattice vectors),

    e.g. the clean cell of a noisy crystal in a diffusion model (the lattice
    readout of GEODE [#geode1]_, its Eq. 5). S is read from the outputs of a
    tensor head before this module,
    :class:`~schnetpack.model.AtomwiseTensor` or
    :class:`~schnetpack.model.PairwiseTensor`. Both start at zero, so an
    untrained model returns the cell it was given.

    The output is ``view.read`` of the deformed crystal: with a
    :class:`~schnetpack.generative.views.CellParameters` view, the
    standardized parameters of the predicted cell, an x0 head of the cell
    variable. S turns with the crystal like a stress, so the parameters of the
    deformed cell do not depend on its orientation.

    With a ``schedule``, S is first multiplied by b(t), the share of the prior
    draw in x_t = a x0 + b x1 at the structure's time (sigma(t) of a diffusion
    schedule with a unit prior, t of flow matching): the head then predicts the
    strain in units of the noise, and a small t asks for a small correction.
    Without it, the loss of a generative model's cell is decided at the smallest
    times, where the weight of an error is largest.

    References:

    .. [#geode1] Lou, Ganose:
       Symmetry-Preserving Cartesian Diffusion for Crystal Generation.
       arXiv 2610.01898. 2026.
    """

    def __init__(
        self,
        view,
        strain_key: str,
        output_key: str = "cell_x0",
        schedule=None,
        time_key: str = properties.t,
    ):
        """
        Args:
            view: reads the output from a batch with the deformed cell
                (``view.read(batch)``, from ``cell`` and ``n_atoms``)
            strain_key: the key of the predicted strain, shape (n_structures, 3, 3)
            output_key: the key under which the output is stored
            schedule: the schedule of the cell (its ``b(t)`` is read); None
                leaves the strain as predicted
            time_key: input key of the time per atom, the same for all atoms of
                a structure; only read with a schedule
        """
        super().__init__()
        self.view = view
        self.strain_key = strain_key
        self.output_key = output_key
        self.schedule = schedule
        self.time_key = time_key
        self.model_outputs = [output_key]

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cell = inputs[properties.cell].view(-1, 3, 3)
        strain = inputs[self.strain_key]
        if self.schedule is not None:
            t = inputs[self.time_key]  # one time per structure: any atom's
            t = t.new_zeros(cell.shape[0]).scatter(0, inputs[properties.idx_m], t)
            strain = strain * self.schedule.b(t)[:, None, None]
        eye = torch.eye(3, dtype=cell.dtype, device=cell.device)
        deformed = cell @ (eye - strain).transpose(-1, -2)
        inputs[self.output_key] = self.view.read(
            {properties.cell: deformed, properties.n_atoms: inputs[properties.n_atoms]}
        )
        return inputs
