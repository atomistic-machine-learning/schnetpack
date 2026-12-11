from __future__ import annotations

import torch
import torch.nn as nn

import schnetpack as spk
from schnetpack.model_format import register
from schnetpack.transform import Transform

__all__ = ["AtomisticModel", "NeuralNetworkPotential"]


@register
class AtomisticModel(nn.Module):
    """
    Base class for all SchNetPack models.

    SchNetPack models should subclass `AtomisticModel` implement the forward method.
    To use the automatic collection of required derivatives, each submodule that
    requires gradients w.r.t to the input, should list them as strings in
    `submodule.required_derivatives = ["input_key"]`. The model needs to call
    `self.collect_derivatives()` at the end of its `__init__`.

    To make use of post-processing transform, the model should call
    `input = self.postprocess(input)` at the end of its `forward`. The post processors
    will only be applied if `do_postprocessing=True`.

    :class:`NeuralNetworkPotential` below is the reference subclass: it calls
    ``collect_derivatives()`` and ``collect_outputs()`` in ``__init__``, and
    ``initialize_derivatives``, ``postprocess`` and ``extract_outputs`` in
    ``forward``.
    """

    def __init__(
        self,
        postprocessors: list[Transform] | None = None,
        do_postprocessing: bool = True,
    ):
        """
        Args:
            postprocessors: Post-processing transforms that may be
                initialized with training statistics (via
                `initialize_transforms`), but are not applied during
                training.
            do_postprocessing: If true, post-processing is activated.
        """
        super().__init__()
        self.do_postprocessing = do_postprocessing
        self.postprocessors = nn.ModuleList(postprocessors)
        self.required_derivatives: list[str] | None = None
        self.model_outputs: list[str] | None = None
        self.spk_version = spk.__version__

    def collect_derivatives(self) -> None:
        self.required_derivatives = None
        required_derivatives = set()
        for m in self.modules():
            if (
                hasattr(m, "required_derivatives")
                and m.required_derivatives is not None
            ):
                required_derivatives.update(m.required_derivatives)
        required_derivatives: list[str] = list(required_derivatives)
        self.required_derivatives = required_derivatives

    def collect_outputs(self) -> None:
        self.model_outputs = None
        model_outputs = set()
        for m in self.modules():
            if hasattr(m, "model_outputs") and m.model_outputs is not None:
                model_outputs.update(m.model_outputs)
        model_outputs: list[str] = list(model_outputs)
        self.model_outputs = model_outputs

    def initialize_derivatives(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        for p in self.required_derivatives:
            if p in inputs.keys():
                inputs[p].requires_grad_()
        return inputs

    def initialize_transforms(self, datamodule):
        # The datamodule satisfies the stats-source protocol
        # (get_stats/get_atomrefs) and shares one cached provider with the
        # data-pipeline transforms, so late initialization here yields the
        # same raw-training-data statistics.
        for module in self.modules():
            if isinstance(module, Transform):
                module.initialize(datamodule)

    def postprocess(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.do_postprocessing:
            # apply postprocessing
            for pp in self.postprocessors:
                inputs = pp(inputs)
        return inputs

    def extract_outputs(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        results = {k: inputs[k] for k in self.model_outputs}
        return results


@register
class NeuralNetworkPotential(AtomisticModel):
    """
    A generic neural network potential class that sequentially applies a list of input
    modules, a representation module and a list of output modules.

    This can be flexibly configured for various, e.g. property prediction or potential
    energy sufaces with response properties.
    """

    def __init__(
        self,
        representation: nn.Module,
        input_modules: list[nn.Module] | None = None,
        output_modules: list[nn.Module] | None = None,
        postprocessors: list[Transform] | None = None,
        do_postprocessing: bool = True,
    ):
        """
        Args:
            representation: The module that builds representation from inputs.
            input_modules: Modules that are applied before representation, e.g. to
                modify input or add additional tensors for response properties.
            output_modules: Modules that predict output properties from the
                representation.
            postprocessors: Post-processing transforms that may be initialized with
                training statistics (via `initialize_transforms`), but are not
                applied during training.
            do_postprocessing: If true, post-processing is activated.
        """
        super().__init__(
            postprocessors=postprocessors,
            do_postprocessing=do_postprocessing,
        )
        self.representation = representation
        self.input_modules = nn.ModuleList(input_modules)
        self.output_modules = nn.ModuleList(output_modules)

        self.collect_derivatives()
        self.collect_outputs()

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # initialize derivatives for response properties
        inputs = self.initialize_derivatives(inputs)

        for m in self.input_modules:
            inputs = m(inputs)

        inputs = self.representation(inputs)

        for m in self.output_modules:
            inputs = m(inputs)

        # apply postprocessing (if enabled)
        inputs = self.postprocess(inputs)
        results = self.extract_outputs(inputs)

        return results
