"""spk md: molecular dynamics with a trained model (``configs/md/md.yaml``)."""

import logging
import os
import random
import signal

import hydra
import torch
from ase.io import read
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from schnetpack import properties
from schnetpack.cli import _command_line_over, _model_cutoff
from schnetpack.dynamics.hooks import Hook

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
    on the command line.

    A SIGTERM (SLURM's time limit) ends the run before its next step, with the
    hooks' ``end``: the trajectory and the checkpoint then hold the same steps,
    and ``restart`` continues both."""
    from schnetpack.dynamics import load_checkpoint, ring_polymer
    from schnetpack.interfaces.ase_interface import atoms_to_batch

    if config.load_config is not None:
        config = _command_line_over(OmegaConf.load(config.load_config), config)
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
    stop = _StopOnSigterm()
    hooks = [
        stop,
        *[
            hydra.utils.instantiate(hook)
            for hook in [*config.dynamics.simulation_hooks, *config.callbacks.values()]
        ],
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
    previous = signal.signal(signal.SIGTERM, stop.handle)
    try:
        md.run(batch, config.dynamics.n_steps)
    finally:
        signal.signal(signal.SIGTERM, previous)
    log.info(f"Run written to {os.path.abspath(config.out)}")


class _StopOnSigterm(Hook):
    """A hook that ends the run before its next step once :meth:`handle` caught a
    signal, by raising SystemExit (exit code 128 + the signal): a step is never cut
    in half, so every hook has recorded the steps the checkpoint holds."""

    signum = None

    def handle(self, signum, frame):
        self.signum = signum

    def before_step(self, batch, step, n_steps):
        if self.signum is not None:
            log.warning(
                f"signal {self.signum}: the run stops after {step} of its steps"
            )
            raise SystemExit(128 + self.signum)
        return batch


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
        if cutoff is None:
            raise ValueError(
                "the model has no representation.cutoff or r_max: give "
                "calculator.neighbor_list.cutoff=<cutoff>"
            )
        calculator.neighbor_list = BatchNeighborList(
            hydra.utils.get_class(neighbors["transform"])(cutoff=cutoff),
            cutoff_skin=neighbors["cutoff_skin"],
            transforms=hydra.utils.instantiate(
                neighbors["transforms"], _convert_="all"
            ),
        )
    return calculator
