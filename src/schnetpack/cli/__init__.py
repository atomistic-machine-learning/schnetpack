"""
The ``spk`` command: ``spk <command> key=value ...``, one module per command, each
a Hydra app on its config in ``schnetpack/configs``:

- ``spk train`` (:mod:`.train`): train a model; writes a run folder.
- ``spk test`` (:mod:`.test`): test a run's best checkpoint again (``run_dir=``).
- ``spk predict`` (:mod:`.predict`), ``spk sample`` (:mod:`.sample`),
  ``spk deploy`` (:mod:`.deploy`): use a trained model (``model_dir=``, a model folder
  or a run folder).
- ``spk md`` (:mod:`.md`): molecular dynamics with a trained model; writes a run
  folder.
- ``spk evaluate`` (:mod:`.evaluate`), ``spk convert`` (:mod:`.convert`): tools for
  ASE dbs.

Every command but ``train`` and ``md`` writes only its own results, no Hydra output
folder (``configs/no_hydra_output.yaml``).
Importing the package registers the config resolvers ``uuid``, ``petname`` and
``tmpdir``; ``uuid`` gives every process of one multi-process launch the same id
(:func:`_shared_run_id`).
"""

import importlib
import importlib.util
import os
import sys
import tempfile
import uuid

import petname
from omegaconf import DictConfig, OmegaConf

from schnetpack.utils.script import _global_rank


def _shared_run_id() -> str | None:
    """The run id every process of one multi-process launch agrees on, None for a
    single process. Lightning's re-launched ranks take rank 0's (it exports
    SPK_RUN_ID); the ranks of torchrun derive it from torchrun's run id, the tasks of
    an srun step with more than one task from the job and step id."""
    if _global_rank() > 0 and "SPK_RUN_ID" in os.environ:
        return os.environ["SPK_RUN_ID"]
    launch = os.environ.get("TORCHELASTIC_RUN_ID", "none")  # "none": not given
    if launch == "none" and int(os.environ.get("SLURM_STEP_NUM_TASKS", 1)) > 1:
        launch = f"slurm-{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}"
    if launch == "none":
        return None
    return str(uuid.uuid5(uuid.NAMESPACE_OID, launch))


OmegaConf.register_new_resolver(
    "uuid", lambda x: _shared_run_id() or str(uuid.uuid1()), use_cache=True
)
OmegaConf.register_new_resolver("petname", lambda: petname.generate())
OmegaConf.register_new_resolver("tmpdir", tempfile.mkdtemp, use_cache=True)

COMMANDS = ("train", "test", "predict", "sample", "md", "evaluate", "convert", "deploy")


def main():
    """``spk <command> key=value ...``: runs the command's Hydra app."""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(
            "usage: spk <command> key=value ...\n\ncommands: "
            + ", ".join(COMMANDS)
            + "\n\n`spk <command> --help` prints the command's config."
        )
        sys.exit(0 if sys.argv[1:] in ([], ["-h"], ["--help"]) else 2)
    command = sys.argv.pop(1)
    sys.argv[0] = f"spk {command}"
    # Lightning starts the other DDP ranks as `python -m <__main__.__spec__.name>`
    # when __main__ has a spec, and as `python <sys.argv[0]>` otherwise
    sys.modules["__main__"].__spec__ = importlib.util.find_spec(
        f"schnetpack.cli.{command}"
    )
    importlib.import_module(f"schnetpack.cli.{command}").main()


def _run_config(run_dir: str, data_dir: str | None = None) -> DictConfig:
    """A run's config.yaml. run.path and run.id point at run_dir (and with them a
    split file in it); run.work_dir, Hydra's ${hydra:runtime.cwd}, is the current
    folder; run.data_dir is ``data_dir`` when given."""
    run_dir = os.path.abspath(run_dir)
    config = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    config.run.work_dir = os.getcwd()
    config.run.path, config.run.id = os.path.split(run_dir)
    if data_dir is not None:
        config.run.data_dir = os.path.abspath(data_dir)
    return config


def _command_line_over(
    loaded: DictConfig, config: DictConfig, prefix: str = ""
) -> DictConfig:
    """``loaded`` with every key or group the command line set under ``prefix``
    (dropped from the key) taken from ``config``, the config Hydra composed."""
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.override_parser.overrides_parser import OverridesParser

    task = HydraConfig.get().overrides.task
    for override in OverridesParser.create().parse_overrides(task):
        key = override.key_or_group.replace("/", ".")
        if key.startswith(prefix):
            key = key.removeprefix(prefix)
            value = OmegaConf.select(config, key)
            OmegaConf.update(loaded, key, value, merge=False, force_add=True)
    return loaded


def _model_cutoff(model) -> float | None:
    """MACE's ``r_max``, or else the cutoff of the model's representation (of the
    first model of an ensemble); None if the model has neither."""
    from schnetpack.model.compile import CompiledPotential

    if isinstance(model, CompiledPotential):
        model = model.model
    for module in model.modules():
        if hasattr(module, "r_max"):
            return float(module.r_max)
        cutoff = getattr(getattr(module, "representation", None), "cutoff", None)
        if cutoff is not None:
            return float(cutoff)
    return None
