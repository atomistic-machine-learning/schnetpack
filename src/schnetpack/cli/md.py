"""spk md: molecular dynamics with a trained model (``configs/md/md.yaml``)."""

import logging
import os
import random

import hydra
import torch
from ase.io import read
from hydra.core.hydra_config import HydraConfig
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf

from schnetpack import properties

log = logging.getLogger(__name__)


@hydra.main(config_path="../configs/md", config_name="md", version_base="1.2")
def main(config: DictConfig):
    """spk md: run :class:`~schnetpack.dynamics.MolecularDynamics` on the structures
    of ``system.molecule_file`` with the ``calculator``, ``dynamics.n_steps`` steps,
    and write the trajectory, checkpoint and logs of ``callbacks`` to ``out``. The
    config the run used, its seed included, goes to ``out/.hydra/config.yaml``.

    ``restart`` continues the run of a checkpoint (state, step count and generator),
    ``system.load_system_state`` starts a new run from its structures, masses and
    momenta, and ``load_config`` takes an earlier run's config under the keys given
    on the command line."""
    from schnetpack.dynamics import load_checkpoint, ring_polymer
    from schnetpack.interfaces.ase_interface import atoms_to_batch

    if config.load_config is not None:
        config = _load_config(config)
    stray = [key for key in config if "/" in key]
    if stray:
        raise ValueError(
            f"unknown keys {stray}: a group is set with its path, e.g. "
            "+dynamics/thermostat=langevin"
        )
    if config.seed is None:
        config.seed = random.randrange(2**32)
    run = HydraConfig.get()
    if run.output_subdir is not None:
        path = os.path.join(run.runtime.output_dir, run.output_subdir, "config.yaml")
        OmegaConf.save(config, path)
    torch.manual_seed(config.seed)

    dtype = {32: torch.float32, 64: torch.float64}[config.precision]
    device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calculator = _calculator(config.calculator, device, dtype)
    hooks = [
        hydra.utils.instantiate(hook)
        for hook in [*config.dynamics.simulation_hooks, *config.callbacks.values()]
    ]
    md = hydra.utils.instantiate(
        config.dynamics.integrator, _partial_=True, _convert_="all"
    )(
        calculator,
        outputs=list(config.dynamics.outputs),
        hooks=hooks,
        seed=config.seed,
        progress=config.dynamics.progress,
    )

    if config.restart is not None:
        batch = load_checkpoint(config.restart)
    elif config.system.load_system_state is not None:
        batch = load_checkpoint(config.system.load_system_state, extended=False)
    else:
        structures = read(config.system.molecule_file, index=":")
        batch = atoms_to_batch(structures, dtype=torch.float64)
        batch = ring_polymer(batch, config.system.n_replicas)
        if config.system.initializer is not None:
            batch = hydra.utils.instantiate(config.system.initializer)(batch)
    log.info(
        f"{len(batch[properties.n_atoms])} structures (beads included), "
        f"{config.dynamics.n_steps} steps of {md.time_step} fs on {device}"
    )
    md.run(batch, config.dynamics.n_steps)
    log.info(f"Run written to {os.path.abspath(config.out)}")


def _load_config(config: DictConfig) -> DictConfig:
    """The config at ``config.load_config``, with the keys and groups given on the
    command line taken from ``config``."""
    loaded = OmegaConf.load(config.load_config)
    task = HydraConfig.get().overrides.task
    for override in OverridesParser.create().parse_overrides(task):
        key = override.key_or_group.replace("/", ".")
        value = OmegaConf.select(config, key)
        OmegaConf.update(loaded, key, value, merge=False, force_add=True)
    return loaded


def _calculator(config: DictConfig, device: str, dtype: torch.dtype):
    """The calculator of ``config`` on ``device`` in ``dtype``, its neighbor list cut
    off at ``neighbor_list.cutoff``, or else at the model's cutoff."""
    from schnetpack.dynamics import BatchNeighborList

    settings = OmegaConf.to_container(config, resolve=True)
    neighbors = settings.pop("neighbor_list", None)
    calculator = hydra.utils.instantiate(settings, _partial_=True)(
        device=device, dtype=dtype
    )
    if neighbors is not None:
        cutoff = neighbors["cutoff"] or _model_cutoff(calculator.model)
        calculator.neighbor_list = BatchNeighborList(
            hydra.utils.get_class(neighbors["transform"])(cutoff=cutoff),
            cutoff_skin=neighbors["cutoff_skin"],
            transforms=hydra.utils.instantiate(
                neighbors["transforms"], _convert_="all"
            ),
        )
    return calculator


def _model_cutoff(model) -> float:
    """MACE's ``r_max``, or else the cutoff of the model's representation (of the
    first model of an ensemble)."""
    from schnetpack.model.compile import CompiledPotential

    if isinstance(model, CompiledPotential):
        model = model.model
    for module in model.modules():
        if hasattr(module, "r_max"):
            return float(module.r_max)
        cutoff = getattr(getattr(module, "representation", None), "cutoff", None)
        if cutoff is not None:
            return float(cutoff)
    raise ValueError(
        "the model has no representation.cutoff or r_max: give "
        "calculator.neighbor_list.cutoff=<cutoff>"
    )
