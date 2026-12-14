"""spk train: train a model from the Hydra configs (``configs/train.yaml``), then
test its best checkpoint and store the best model (a model folder, see
`schnetpack.save_model`)."""

import json
import logging
import os
import random
import socket
import zlib

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import (
    Callback,
    LightningDataModule,
    Trainer,
    seed_everything,
)
from pytorch_lightning.loggers.logger import Logger

from schnetpack.cli import _shared_run_id
from schnetpack.lightning import AtomisticTask
from schnetpack.lightning.utils import log_hyperparameters
from schnetpack.utils import str2class
from schnetpack.utils.script import _global_rank, print_config

log = logging.getLogger(__name__)

header = r"""
   _____      __    _   __     __  ____             __
  / ___/_____/ /_  / | / /__  / /_/ __ \____ ______/ /__
  \__ \/ ___/ __ \/  |/ / _ \/ __/ /_/ / __ `/ ___/ //_/
 ___/ / /__/ / / / /|  /  __/ /_/ ____/ /_/ / /__/ ,<
/____/\___/_/ /_/_/ |_/\___/\__/_/    \__,_/\___/_/|_|
"""


@hydra.main(config_path="../configs", config_name="train", version_base="1.2")
def main(config: DictConfig):
    """
    General training routine for all models defined by the provided hydra configs.

    """
    print(header)
    log.info("Running on host: " + str(socket.gethostname()))

    if "model" not in config:
        raise ValueError(
            "no model: give an experiment, e.g. spk train experiment=qm9_atomwise"
        )

    # spk train changes into the run folder; a relative path is meant from the
    # folder the command was started in. config.yaml records the data folder
    # absolute, so spk test and spk sample find it from any folder.
    config.run.path = os.path.join(config.run.work_dir, config.run.path)
    config.run.data_dir = os.path.join(config.run.work_dir, config.run.data_dir)
    for key in (
        "data.dataset.datapath",
        "data.split_file",
        "run.ckpt_path",
        "task.teacher.model_path",
    ):
        path = OmegaConf.select(config, key, default=None)
        if isinstance(path, str) and not os.path.isabs(path):
            OmegaConf.update(config, key, os.path.join(config.run.work_dir, path))

    # rank 0 decides between a fresh and a continued run and writes the config
    # files; the other ranks of a multi-process launch take the seed and checkpoint
    # of the config.yaml rank 0 found or just wrote
    leader = _global_rank() == 0
    resume = os.path.exists("config.yaml")
    if resume:
        old_config = OmegaConf.load("config.yaml")
        if leader:
            log.info(
                f"Config already exists in given directory {os.path.abspath('.')}."
                + " Attempting to continue training."
            )
            # save old config
            count = 1
            while os.path.exists(f"config.old.{count}.yaml"):
                count += 1
            with open(f"config.old.{count}.yaml", "w") as f:
                OmegaConf.save(old_config, f, resolve=False)

        # a resumed run keeps its seed, unless a new one is given
        if config.get("seed") is None:
            config.seed = old_config.get("seed")

        # resume from latest checkpoint
        if config.run.ckpt_path is None:
            if os.path.exists("checkpoints/last.ckpt"):
                config.run.ckpt_path = "checkpoints/last.ckpt"

        if config.run.ckpt_path is not None:
            log.info(
                f"Resuming from checkpoint {os.path.abspath(config.run.ckpt_path)}"
            )

    # seed of torch, numpy and python's random; drawn before config.yaml is saved,
    # the same for every process of one multi-process launch
    if config.get("seed") is None:
        shared = _shared_run_id()
        config.seed = (
            zlib.crc32(shared.encode()) if shared else random.randint(0, 2**32 - 1)
        )
        log.info(f"Seed randomly with <{config.seed}>")
    else:
        log.info(f"Seed with <{config.seed}>")

    if leader:
        # the config of this start; a continuation keeps the earlier one as
        # config.old.<n>. Replaced whole: the other ranks may read it at any moment
        OmegaConf.save(config, "config.yaml.tmp", resolve=False)
        os.replace("config.yaml.tmp", "config.yaml")
    # Lightning starts its other ranks with this environment, in this folder
    os.environ["SPK_RUN_ID"] = str(config.run.id)

    # Set matmul precision if specified
    if "matmul_precision" in config and config.matmul_precision is not None:
        log.info(f"Setting float32 matmul precision to <{config.matmul_precision}>")
        torch.set_float32_matmul_precision(config.matmul_precision)

    seed_everything(seed=config.seed, workers=True)

    if config.get("print_config"):
        print_config(config, resolve=False)

    os.makedirs(config.run.data_dir, exist_ok=True)

    datamodule = _datamodule(config)
    task = _task(config)

    # Init Lightning callbacks
    callbacks: list[Callback] = []
    if "callbacks" in config:
        for _, cb_conf in config["callbacks"].items():
            if "_target_" in cb_conf:
                log.info(f"Instantiating callback <{cb_conf._target_}>")
                callbacks.append(hydra.utils.instantiate(cb_conf))

    # Init Lightning loggers
    logger: list[Logger] = []

    if "logger" in config:
        for _, lg_conf in config["logger"].items():
            if "_target_" in lg_conf:
                log.info(f"Instantiating logger <{lg_conf._target_}>")
                l = hydra.utils.instantiate(lg_conf)

                logger.append(l)

    # Init Lightning trainer
    log.info(f"Instantiating trainer <{config.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(
        config.trainer,
        callbacks=callbacks,
        logger=logger,
        default_root_dir=os.path.join(config.run.id),
        _convert_="partial",
    )

    log.info("Logging hyperparameters.")
    log_hyperparameters(config=config, trainer=trainer)

    # Train the model; a checkpoint holds weights and training state only
    log.info("Starting training.")
    trainer.fit(
        model=task,
        datamodule=datamodule,
        ckpt_path=config.run.ckpt_path,
        weights_only=True,
    )

    # Lightning's EarlyStopping stops training silently on non-finite metrics
    # (check_finite=True), so fail explicitly instead of testing the model
    for early_stopping in trainer.early_stopping_callbacks:
        if not early_stopping.check_finite:
            continue
        value = trainer.callback_metrics.get(early_stopping.monitor)
        if value is not None and not torch.isfinite(value).all():
            raise RuntimeError(
                f"Training stopped at epoch {early_stopping.stopped_epoch} because the "
                f"monitored metric became non-finite "
                f"({early_stopping.monitor} = {value.item()}). "
                "Skipping testing and model export."
            )

    # test the best checkpoint in a task built again from the config; a run
    # shorter than every_n_epochs has none, only the last
    checkpoint = trainer.checkpoint_callback
    best_path = checkpoint.best_model_path or checkpoint.last_model_path
    if not best_path:
        raise RuntimeError(
            "no checkpoint was written: the run was shorter than "
            "model_checkpoint.every_n_epochs and save_last is off"
        )
    if not checkpoint.best_model_path:
        log.warning(
            "no best checkpoint (the run was shorter than "
            "model_checkpoint.every_n_epochs): testing and storing the last one"
        )
    log.info(f"Best checkpoint path:\n{best_path}")
    log.info("Starting testing.")
    best_task = test_checkpoint(trainer, datamodule, _task(config), best_path)

    # Store best model (save_model writes on global rank zero only)
    best_task.save_model(config.globals.model_path, do_postprocessing=True)
    if trainer.is_global_zero:
        log.info(f"Best model stored at {os.path.abspath(config.globals.model_path)}")


def _task(config: DictConfig) -> AtomisticTask:
    """The model and the task of a run's config, built from it."""
    log.info(f"Instantiating model <{config.model._target_}>")
    model = hydra.utils.instantiate(config.model)
    log.info(f"Instantiating task <{config.task._target_}>")
    scheduler_cls = (
        str2class(config.task.scheduler_cls) if config.task.scheduler_cls else None
    )
    task = hydra.utils.instantiate(
        config.task,
        model=model,
        optimizer_cls=str2class(config.task.optimizer_cls),
        scheduler_cls=scheduler_cls,
    )
    # a generative model's settings go into hyperparameters.json with the model
    task.model_blocks = {
        key: OmegaConf.to_container(config[key], resolve=True)
        for key in ("generative", "sample")
        if key in config
    }
    return task


def _datamodule(config: DictConfig) -> LightningDataModule:
    log.info(f"Instantiating datamodule <{config.data._target_}>")
    return hydra.utils.instantiate(
        config.data,
        train_sampler_cls=(
            str2class(config.data.train_sampler_cls)
            if config.data.train_sampler_cls
            else None
        ),
    )


def test_checkpoint(
    trainer: Trainer,
    datamodule: LightningDataModule,
    task: AtomisticTask,
    ckpt_path: str,
    path: str = "test_metrics.json",
) -> AtomisticTask:
    """Load a checkpoint's weights into ``task`` (built from the run's config), test
    it on the test split and write the metrics, each with the unit of its target
    property (none for the loss), to ``path``."""
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # assign: the statistics keep the dtype they were trained with (float64)
    task.load_state_dict(checkpoint["state_dict"], assign=True)
    (metrics,) = trainer.test(model=task, datamodule=datamodule)
    units = {
        f"test_{output.target_property}_{name}": datamodule.dataset.units.get(
            output.target_property
        )
        for output in task.outputs
        for name in output.metrics["test"]
    }
    result = {
        "checkpoint": os.path.relpath(ckpt_path),
        "epoch": checkpoint["epoch"],
        "n_test": len(datamodule.test_idx),
        "metrics": {k: {"value": v, "unit": units.get(k)} for k, v in metrics.items()},
    }
    # every rank tests its shard; one writes the metrics
    if trainer.is_global_zero:
        with open(path, "w") as f:
            json.dump(result, f, indent=2)
        log.info(f"Test metrics stored at {os.path.abspath(path)}")
    return task


if __name__ == "__main__":  # the other DDP ranks, see schnetpack.cli.main
    main()
