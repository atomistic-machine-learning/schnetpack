"""Run a model as one traced and compiled graph, derivatives included.

``torch.compile`` alone cannot train on forces: its backward is not differentiable
again, and the force loss needs the gradient of the forces. Here the model's forward,
including the ``autograd.grad`` call of its response modules (forces, stress), is first
recorded into one graph with ``make_fx``, so the derivatives become ordinary ops. That
graph is compiled with dynamic shapes; training then needs only a single backward
through it, and inference runs it without autograd.
"""

import torch
from torch.func import functional_call

from schnetpack.model.base import AtomisticModel

__all__ = ["CompiledPotential", "compile_supported"]

# make_fx over autograd.grad drops the gradient through saved outputs (exp, tanh,
# sigmoid, sqrt) on torch 2.7.1; 2.14.1 traces them correctly
_MIN_TORCH = (2, 14)


def compile_supported() -> bool:
    """Whether this torch version traces the gradients of a force loss correctly."""
    return torch.torch_version.TorchVersion(torch.__version__) >= _MIN_TORCH


class CompiledPotential:
    """
    Calls ``model`` through traced and compiled graphs with the same dict interface.

    Not a module: it keeps no parameters of its own and passes the model's current
    parameters and buffers on every call, so optimizer steps, ``.to()``, checkpoints and
    ``torch.save`` keep working on ``model`` itself. One graph is traced and compiled per
    train/eval mode, postprocessing flag, set of input keys, dtypes and devices, and per
    input dimension of size 0 or 1 (e.g. a batch of a single molecule); batches of other
    sizes reuse it (dynamic shapes).

    In eval mode the graph runs without autograd: forces and stress are already part of
    it, and the outputs carry no gradient history.

    Pickling and copying keep the model but drop the compiled graphs, which are traced
    again on the next call.
    """

    def __init__(self, model: AtomisticModel, **compile_kwargs):
        """
        Args:
            model: the model to run, e.g. a ``NeuralNetworkPotential`` with ``Forces``
            compile_kwargs: passed on to ``torch.compile`` (``dynamic=True`` by default)

        Raises:
            TypeError: if ``model`` is not an ``AtomisticModel``
            RuntimeError: on torch < 2.14, which can trace wrong gradients of a force
                loss
        """
        if not isinstance(model, AtomisticModel):
            raise TypeError(
                f"CompiledPotential needs an AtomisticModel, not {type(model).__name__}"
            )
        if not compile_supported():
            raise RuntimeError(
                f"CompiledPotential needs torch >= {'.'.join(map(str, _MIN_TORCH))}; "
                f"torch {torch.__version__} can trace wrong gradients of a force loss. "
                "Install schnetpack[compile] for a recent enough torch."
            )
        self.model = model
        self.compile_kwargs = {"dynamic": True, **compile_kwargs}
        self._graphs = {}
        self._slots = None

    @property
    def do_postprocessing(self) -> bool:
        return self.model.do_postprocessing

    @do_postprocessing.setter
    def do_postprocessing(self, value: bool):
        self.model.do_postprocessing = value

    def __getstate__(self):
        return {**self.__dict__, "_graphs": {}, "_slots": None}

    def _tensors(self):
        """The model's parameters and buffers by name.

        ``named_parameters()`` and ``named_buffers()`` walk the module tree, ~0.12 ms per
        call for PaiNN, a fifth of a small call through CUDA graphs. So where each tensor
        lives (module and attribute) is looked up once; the traced graphs assume a fixed
        module structure anyway. The tensors are read from their modules on every call,
        so a parameter replaced by another tensor is still picked up.
        """
        if self._slots is None:
            self._slots = tuple(
                tuple(
                    (name, self.model.get_submodule(owner), attr)
                    for name, _ in named()
                    for owner, _, attr in [name.rpartition(".")]
                )
                for named in (self.model.named_parameters, self.model.named_buffers)
            )
        param_slots, buffer_slots = self._slots
        params = {name: m._parameters[attr] for name, m, attr in param_slots}
        buffers = {name: m._buffers[attr] for name, m, attr in buffer_slots}
        return params, buffers

    def __call__(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        inputs = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        params, buffers = self._tensors()
        key = (
            self.model.training,
            self.model.do_postprocessing,
            tuple(
                (k, v.dtype, v.device, tuple(min(n, 2) for n in v.shape))
                for k, v in sorted(inputs.items())
            ),
        )
        if key not in self._graphs:
            graph = self._trace(params, buffers, inputs)
            self._graphs[key] = torch.compile(graph, **self.compile_kwargs)
        if self.model.training:
            return self._graphs[key](params, buffers, inputs)
        with torch.no_grad():
            return self._graphs[key](params, buffers, inputs)

    def _trace(self, params, buffers, inputs):
        def forward(params, buffers, inputs):
            # tie_weights=False: a module used twice (shared interactions) has one
            # name per tensor here; untying would swap it twice and restore the
            # traced tensor instead of the parameter
            return functional_call(
                self.model, (params, buffers), (dict(inputs),), tie_weights=False
            )

        # sizes 0 and 1 are part of the graph key, as trace() specializes on them
        derivatives = self.model.required_derivatives or []
        return trace(forward, params, buffers, inputs, derivatives)


def trace(
    fn,
    params: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    inputs: dict[str, torch.Tensor],
    requires_grad=(),
) -> torch.fx.GraphModule:
    """
    Record ``fn(params, buffers, inputs)``, including the ``autograd.grad`` calls it
    makes, as one graph of ordinary ops, with a symbolic size per input dimension.

    ``make_fx`` does not guard the graph it returns, so a size it specializes on holds
    for every later call: callers key their graphs on sizes 0 and 1, or trace under
    ``backed_size_oblivious``. Sizes that happen to be equal (duck shapes) do not share
    a symbol. Parameter and buffer shapes stay fixed.

    Args:
        fn: called as ``fn(params, buffers, inputs)``
        params: parameters by name, traced with fixed shapes
        buffers: buffers by name, traced with fixed shapes
        inputs: inputs by name, traced with symbolic shapes
        requires_grad: names of the inputs ``fn`` differentiates with respect to

    Returns:
        the graph, called like ``fn``
    """
    # imported here: they load torch._dynamo, which `import schnetpack` should not
    from torch._dynamo.source import ConstantSource
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    fake_mode = FakeTensorMode(
        allow_non_fake_inputs=True, shape_env=ShapeEnv(duck_shape=False)
    )

    def fixed(tensors):
        return {
            k: fake_mode.from_tensor(v, static_shapes=True) for k, v in tensors.items()
        }

    example = {
        k: fake_mode.from_tensor(
            v.detach().requires_grad_() if k in requires_grad else v,
            source=ConstantSource(f"inputs[{k!r}]"),
        )
        for k, v in inputs.items()
    }
    # fn calls autograd.grad, also when the caller is in no_grad
    with torch.enable_grad():
        return make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
            fixed(params), fixed(buffers), example
        )
