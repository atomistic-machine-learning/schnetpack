"""spk sample: sample structures with a generative model (``configs/sample.yaml``)."""

import inspect
import logging
import os
import shutil
import tempfile
import time

import hydra
import numpy as np
import torch
from ase import Atoms
from ase.db import connect
from hydra.core.hydra_config import HydraConfig
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf

from schnetpack import properties
from schnetpack.cli import _run_config
from schnetpack.data import ASEAtomsData
from schnetpack.model_format import load_hyperparameters, load_model

log = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="sample", version_base="1.2")
def main(config: DictConfig):
    """spk sample: sample structures with the generative model ``model`` (a model
    folder or a spk train run folder) and write one ASE db per number of steps to
    ``out``, with each structure's cell and pbc. The compositions are those of
    ``db``, or else of the run's test split. The settings are the model's
    ``sample:`` block over the ``sample:`` block of configs/sample.yaml, under the
    command line's ``sample.*`` keys.

    ``sample.condition`` holds values written into every structure, by batch key: the
    condition of a conditional model, the target of a guidance term. A conditional
    model whose condition is not given runs without it (NaN). ``sample.cfg_scale``
    is the scale of the classifier-free guidance, and an update's ``guidance`` lists
    the terms added to the field it steps on."""
    run = None
    if os.path.exists(os.path.join(config.model_dir, "config.yaml")):
        run = _run_config(config.model_dir, config.data_dir)
    blocks = load_hyperparameters(config.model_dir)
    if "generative" not in blocks:
        raise ValueError(
            f"{config.model_dir} has no generative: block: not a generative model"
        )
    sample = _settings(config.sample, blocks.get("sample", {}))

    if config.db is not None:
        dataset = ASEAtomsData(config.db, load_properties=[], transforms=[])
    elif run is not None:
        test_idx = np.load(run.data.split_file)["test_idx"].tolist()
        dataset = hydra.utils.instantiate(
            run.data.dataset, load_properties=[], transforms=[]
        ).subset(test_idx)
    else:
        raise ValueError(
            f"{config.model_dir} is a model folder: give the compositions as db=<ASE db>"
        )
    if sample.seed is None and run is not None:
        sample.seed = run.get("seed")
    if sample.seed is None:
        raise ValueError("no seed: give sample.seed=<seed>")
    out = config.out
    if out is None:
        out = (
            os.path.join(config.model_dir, "samples") if run is not None else "samples"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.abspath(config.model_dir)
    model = load_model(model_path, device=device).eval()
    sampler = build_sampler(model, blocks["generative"], sample, dataset, device)
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    os.makedirs(out, exist_ok=True)

    for n_steps in sample.n_steps:
        torch.manual_seed(sample.seed)
        results, seconds = [], []
        start = time.perf_counter()
        for batch in sampler.sample_batches(
            sample.n_samples, n_steps, sample.batch_size
        ):
            n_atoms = batch[properties.n_atoms].cpu()  # waits for the run
            results.append(
                (
                    n_atoms,
                    batch[properties.Z].cpu(),
                    batch[properties.R],
                    batch[properties.cell].view(-1, 3, 3),
                    batch[properties.pbc].view(-1, 3),
                )
            )
            seconds.append(time.perf_counter() - start - sum(seconds))
        total = sum(seconds)
        log.info(
            f"{sample.n_samples} structures, {n_steps} steps: {total:.1f} s "
            f"(first batch {seconds[0]:.2f} s"
            f"{', with the compile' if sample.compile else ''}), {gpu}"
        )

        # written to a local file and moved: sqlite on a shared file system is slow
        name = f"steps{n_steps}_seed{sample.seed}.db"
        local = os.path.join(tempfile.mkdtemp(), name)
        with connect(local) as db:
            for n_atoms, zs, rs, cells, pbcs in results:
                for z, r, cell, pbc in zip(
                    zs.split(n_atoms.tolist()),
                    rs.cpu().double().split(n_atoms.tolist()),
                    cells.cpu().double(),
                    pbcs.cpu(),
                ):
                    db.write(
                        Atoms(
                            numbers=z.numpy(),
                            positions=r.numpy(),
                            cell=cell.numpy(),
                            pbc=pbc.numpy(),
                        )
                    )
            db.metadata = {
                "model": model_path,
                "n_samples": sample.n_samples,
                "n_steps": n_steps,
                "seed": sample.seed,
                "batch_size": sample.batch_size,
                "compile": sample.compile,
                "seconds": total,
                "seconds_first_batch": seconds[0],
                "gpu": gpu,
                "sample": OmegaConf.to_container(sample, resolve=True),
                "variables": {
                    name: blocks["generative"][name] for name in sample.updates
                },
            }
        path = os.path.join(out, name)
        shutil.move(local, path)
        log.info(f"Samples stored at {path}")


def build_sampler(model, generative: dict, sample, dataset, device):
    """spk sample's sampler: the variables of a ``generative:`` block, the updates,
    grid and structure transforms of the ``sample:`` settings, and the compositions
    of ``dataset``. ``sample.grids``, if given, holds one grid per variable in place
    of the shared ``sample.grid``. A conditional model runs with the settings'
    condition, and without one (NaN) for the conditions they leave out.

    Args:
        model: the trained model, on ``device``
        generative: the run's ``generative:`` block (as saved with the model)
        sample: the ``sample:`` settings, e.g. from :func:`sample_settings`
        dataset: the structures whose compositions are sampled
        device: where the model runs
    """
    from schnetpack.dynamics import DatasetStructures, FieldCalculator, Sampler
    from schnetpack.nn import ConditionEmbedding

    # each variable built once: the updates and the prior draws must hold the same
    # objects
    variables = hydra.utils.instantiate(generative, _convert_="all")
    updates = [
        hydra.utils.instantiate(update, _convert_="all")(variables[name])
        for name, update in sample.updates.items()
    ]
    for update in updates:
        for term in update.guidance:
            term.to(device)
    condition_keys = [
        module.property_key
        for module in model.modules()
        if isinstance(module, ConditionEmbedding)
    ]
    if sample.cfg_scale != 0.0 and not condition_keys:
        raise ValueError(
            f"sample.cfg_scale={sample.cfg_scale} needs a conditional model; "
            "this one has no ConditionEmbedding"
        )
    # a condition that is not given is NaN: the model's unconditional branch
    condition = {key: float("nan") for key in condition_keys}
    condition.update(sample.condition or {})

    # a grid that sets no t_start starts at the smallest t_max of its variables,
    # as the Sampler's own default grid: a schedule may not be defined at t = 1
    # (an unknown name is the Sampler's to report; a grid without t_start, such
    # as ListGrid, keeps its own times)
    def grid_of(config, names):
        if (
            config is None
            or "t_start" in config
            or not set(names) <= variables.keys()
            or "t_start"
            not in inspect.signature(hydra.utils.get_class(config._target_)).parameters
        ):
            return hydra.utils.instantiate(config)
        t_max = min(variables[name].noising.schedule.t_max for name in names)
        return hydra.utils.instantiate(config, t_start=t_max)

    grid = grid_of(sample.grid, list(sample.updates))
    if sample.get("grids") is not None:
        grid = {name: grid_of(config, [name]) for name, config in sample.grids.items()}

    def write_condition(batch):
        n_structures = batch[properties.n_atoms].shape[0]
        for key, value in condition.items():
            batch[key] = torch.full((n_structures,), float(value))
        return batch

    return Sampler(
        FieldCalculator(
            model,
            device=device,
            compile=sample.compile,
            cfg_scale=sample.cfg_scale,
            condition_keys=condition_keys,
        ),
        updates=updates,
        start=[variables[name] for name in sample.updates],
        grid=grid,
        structures=DatasetStructures(
            dataset,
            transforms=[
                *hydra.utils.instantiate(sample.structure_transforms),
                write_condition,
            ],
        ),
    )


def sample_settings(saved: dict) -> DictConfig:
    """spk sample's settings for a model: the ``sample:`` block of
    configs/sample.yaml, with the model's saved ``sample:`` block over it."""
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "sample.yaml")
    defaults = OmegaConf.load(path).sample
    return OmegaConf.merge(OmegaConf.to_container(defaults), saved)


def _settings(defaults: DictConfig, saved: dict) -> DictConfig:
    """The model's saved ``sample:`` block over ``defaults`` (the command's
    ``sample:`` block), and the ``sample.*`` keys given on the command line over
    both."""
    settings = OmegaConf.merge(OmegaConf.to_container(defaults), saved)
    task = HydraConfig.get().overrides.task
    for override in OverridesParser.create().parse_overrides(task):
        key = override.key_or_group.removeprefix("sample.")
        if key != override.key_or_group:
            value = OmegaConf.select(defaults, key)
            OmegaConf.update(settings, key, value, merge=False)
    return settings
