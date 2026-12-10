from __future__ import annotations

import contextlib
from collections.abc import Generator

import torch.nn as nn

from schnetpack import properties
from schnetpack.model.atomistic import Forces, Response, Strain
from schnetpack.model.base import AtomisticModel

__all__ = ["train_mode", "activate_model_stress"]

#: class-name fragments of modules whose forward differs between train and eval
_TRAIN_MODE_SENSITIVE = ("Dropout", "BatchNorm", "InstanceNorm")


def train_mode_sensitive_modules(model: nn.Module) -> list[str]:
    """Class names of the submodules whose forward differs between train and
    eval mode."""
    names = {type(module).__name__ for module in model.modules()}
    return sorted(
        name
        for name in names
        if any(fragment in name for fragment in _TRAIN_MODE_SENSITIVE)
    )


def forces_need_train_mode(model: nn.Module) -> bool:
    """Whether ``model``'s forces keep their graph only in train mode.

    Forces taken as a position derivative (``Forces``, ``MaceModel``) do: the
    model then lists the positions among its ``required_derivatives``. Forces
    predicted directly are an ordinary output and keep their graph in eval mode
    too. A model that lists no ``required_derivatives`` at all is assumed to
    need train mode.
    """
    derivatives = getattr(model, "required_derivatives", None)
    return derivatives is None or properties.R in derivatives


@contextlib.contextmanager
def train_mode(model: nn.Module) -> Generator[nn.Module, None, None]:
    """Run ``model`` in train mode, then restore its mode.

    SchNetPack's ``Forces`` differentiates with ``create_graph=self.training``:
    in eval mode the forces come back without a graph, and no curvature can be
    taken through them. :func:`forces_need_train_mode` says
    whether a model needs it.
    """
    was_training = model.training
    model.train(True)
    try:
        yield model
    finally:
        model.train(was_training)


def activate_model_stress(model: AtomisticModel, stress_key: str) -> AtomisticModel:
    """Make ``model`` return the stress under ``stress_key``, in place.

    For a model trained without the stress, e.g. to run it at constant pressure
    or relax a cell: its ``Forces`` or ``Response`` modules also differentiate
    the energy by the strain, and a ``Strain`` input module is inserted. A model
    that returns the stress already (e.g. ``MaceModel(stress_key=...)``) is left
    as it is.

    Args:
        model: model with an energy and a ``Forces`` or ``Response`` module
        stress_key: output key of the stress

    Returns:
        ``model`` itself.

    Raises:
        ValueError: if ``model`` has no module the stress can be computed in.
    """
    if stress_key in model.model_outputs:
        return model

    stress = False
    for module in getattr(model, "output_modules", ()):
        if not isinstance(module, (Forces, Response)):
            continue
        module.calc_stress = True
        if isinstance(module, Response):
            module.basic_derivatives["dEds"] = properties.strain
            module.derivative_instructions["dEds"] = True
            module.map_properties[properties.stress] = stress_key
        else:
            module.stress_key = stress_key
        module.model_outputs.append(stress_key)
        module.required_derivatives.append(properties.strain)
        if stress_key not in model.model_outputs:
            model.model_outputs.append(stress_key)
            model.required_derivatives.append(properties.strain)
        stress = True

    if not stress:
        raise ValueError(
            f"{type(model).__name__} has no Forces or Response module to compute "
            "the stress in; build it with its stress output"
        )
    model.input_modules.insert(0, Strain())
    return model
