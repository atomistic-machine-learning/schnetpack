import copy
import json
import logging
import os
import time
from collections import defaultdict
from typing import Any

import pytorch_lightning as pl
import torch
from ase import Atoms
from pytorch_lightning.callbacks import BasePredictionWriter, Callback
from pytorch_lightning.callbacks import ModelCheckpoint as BaseModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger

from schnetpack import properties
from schnetpack.generative.times import AdaptiveTimes
from schnetpack.generative.transforms import Diffuse
from schnetpack.lightning.task import AtomisticTask
from schnetpack.train.ema import EMA

log = logging.getLogger(__name__)

__all__ = [
    "ModelCheckpoint",
    "PredictionWriter",
    "ExponentialMovingAverage",
    "LossPerTime",
    "AdaptTimes",
    "SampleValidity",
]


class PredictionWriter(BasePredictionWriter):
    """
    Callback to store prediction results using ``torch.save``.
    """

    def __init__(
        self,
        output_dir: str,
        write_interval: str,
        write_idx: bool = False,
    ):
        """
        Args:
            output_dir: output directory for prediction files
            write_interval: can be one of ["batch", "epoch", "batch_and_epoch"]
            write_idx: Write molecular ids for all atoms. This is needed for
                atomic properties like forces.
        """
        super().__init__(write_interval)
        self.output_dir = output_dir
        self.write_idx = write_idx
        os.makedirs(output_dir, exist_ok=True)

    def write_on_batch_end(
        self,
        trainer,
        pl_module: AtomisticTask,
        prediction: Any,
        batch_indices: list[int],
        batch: Any,
        batch_idx: int,
        dataloader_idx: int,
    ):
        bdir = os.path.join(self.output_dir, str(dataloader_idx))
        os.makedirs(bdir, exist_ok=True)
        torch.save(prediction, os.path.join(bdir, f"{batch_idx}.pt"))

    def write_on_epoch_end(
        self,
        trainer,
        pl_module: AtomisticTask,
        predictions: list[Any],
        batch_indices: list[Any],
    ):
        # Lightning passes a flat list of batch predictions for a single dataloader,
        # and one such list per dataloader otherwise (only the first one is written)
        if predictions and isinstance(predictions[0], list):
            predictions = predictions[0]

        # collect batches of predictions and restructure
        concatenated_predictions = defaultdict(list)
        for batch_prediction in predictions:
            for property_name, data in batch_prediction.items():
                if not self.write_idx and property_name == properties.idx_m:
                    continue
                concatenated_predictions[property_name].append(data)
        concatenated_predictions = {
            property_name: torch.concat(data)
            for property_name, data in concatenated_predictions.items()
        }

        # save concatenated predictions
        torch.save(
            concatenated_predictions,
            os.path.join(self.output_dir, "predictions.pt"),
        )


class ModelCheckpoint(BaseModelCheckpoint):
    """
    Like the PyTorch Lightning ModelCheckpoint callback, but also saves the best
    inference model to the model folder ``model_path`` (`schnetpack.save_model`),
    with post-processing on unless ``do_postprocessing=False``. The final export
    of ``spk train`` keeps post-processing on either way.
    """

    def __init__(self, model_path: str, do_postprocessing=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_path = model_path
        self.do_postprocessing = do_postprocessing
        self._last_saved_step = None

    def on_train_epoch_end(self, trainer, pl_module: AtomisticTask) -> None:
        skip = self._should_skip_saving_checkpoint(trainer)
        super().on_train_epoch_end(trainer, pl_module)
        if not skip and self._should_save_on_train_epoch_end(trainer):
            self._ensure_last_checkpoint(trainer)

    def on_validation_end(self, trainer, pl_module: AtomisticTask) -> None:
        self.trainer = trainer
        self.task = pl_module
        skip = self._should_skip_saving_checkpoint(trainer)
        super().on_validation_end(trainer, pl_module)
        if not skip and not self._should_save_on_train_epoch_end(trainer):
            self._ensure_last_checkpoint(trainer)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # A run folder that moved (a job chain on node-local scratch): Lightning
        # would drop the best score and the paths, so the next validation
        # overwrites best_model and last.ckpt becomes last-v1.ckpt. Move the
        # saved paths into the new folder instead.
        old = state_dict.get("dirpath")
        if old is not None and self.dirpath is not None and old != self.dirpath:

            def moved(path):
                return (
                    os.path.join(self.dirpath, os.path.relpath(path, old))
                    if path
                    else path
                )

            state_dict = {
                **state_dict,
                "dirpath": self.dirpath,
                "best_model_path": moved(state_dict["best_model_path"]),
                "kth_best_model_path": moved(state_dict.get("kth_best_model_path")),
                "last_model_path": moved(state_dict.get("last_model_path")),
                "best_k_models": {
                    moved(p): v for p, v in state_dict.get("best_k_models", {}).items()
                },
            }
        super().load_state_dict(state_dict)

    def _save_last_checkpoint(self, trainer, monitor_candidates: dict[str, Any]):
        super()._save_last_checkpoint(trainer, monitor_candidates)
        self._last_saved_step = trainer.global_step

    def _ensure_last_checkpoint(self, trainer):
        # Since PyTorch Lightning 2.6.0 the last checkpoint is only written in
        # steps that also save a top-k checkpoint
        # (Lightning-AI/pytorch-lightning#22043), so once the monitored metric
        # stops improving, resuming from it would repeat epochs. Write it here
        # whenever Lightning did not, as Lightning < 2.6 does.
        if self.save_last and self._last_saved_step != trainer.global_step:
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))

    def _update_best_and_save(
        self, current: torch.Tensor, trainer, monitor_candidates: dict[str, Any]
    ):
        # save model checkpoint
        super()._update_best_and_save(current, trainer, monitor_candidates)

        # save best inference model
        if isinstance(current, torch.Tensor) and torch.isnan(current):
            current = torch.tensor(float("inf" if self.mode == "min" else "-inf"))

        if current == self.best_model_score:
            if self.trainer.strategy.local_rank == 0:
                self.task.save_model(
                    self.model_path, do_postprocessing=self.do_postprocessing
                )


class ExponentialMovingAverage(Callback):
    """
    Keeps an exponential moving average (EMA) of the model weights.

    Validation, and thereby checkpoints and the best model, use the EMA average,
    while training continues on the raw weights.
    Outside a fit (trainer.validate, trainer.test) the callback does nothing:
    checkpoints written at validation hold the average in their state_dict.
    """

    def __init__(self, decay, *args, **kwargs):
        self.decay = decay
        self.ema = None
        self._to_load = None
        # True while the model holds the EMA average and self.ema stores the raw
        # training weights
        self._average_loaded = False

    def on_fit_start(self, trainer, pl_module: AtomisticTask):
        if self.ema is None:
            self.ema = EMA(pl_module.model.parameters(), decay=self.decay)
        if self._to_load is not None:
            self._load_ema_state(*self._to_load)
            self._to_load = None

        # load average parameters, to have same starting point as after validation
        if not self._average_loaded:
            self._load_average()

    def on_train_batch_start(self, trainer, pl_module: AtomisticTask, *args, **kwargs):
        # Validation loads the average; train on the raw weights again. Doing this
        # per batch, not per epoch, also covers validation within an epoch and
        # epochs without validation.
        if self._average_loaded:
            self.ema.restore()
            self._average_loaded = False

    def on_train_batch_end(self, trainer, pl_module: AtomisticTask, *args, **kwargs):
        # a task may skip a step (AtomisticTask with skip_loss_above: keep_step 0.0)
        self.ema.update(gate=getattr(pl_module, "keep_step", None))

    def on_validation_epoch_start(
        self, trainer: "pl.Trainer", pl_module: AtomisticTask, *args, **kwargs
    ):
        # trainer.validate without a fit: validate the weights as loaded;
        # checkpoints saved at validation already hold the average
        if self.ema is None:
            return
        # The average is already loaded during the sanity check and when no
        # training step ran since the last validation. Storing again would
        # overwrite the raw weights with the average.
        if not self._average_loaded:
            self._load_average()

    def _load_average(self):
        self.ema.store()
        self.ema.copy_to()
        self._average_loaded = True

    def _load_ema_state(self, ema_state, average_loaded):
        self.ema.load_state_dict(ema_state)
        if average_loaded is None:
            # checkpoints without the flag were saved with the average loaded
            # whenever raw weights had been stored
            average_loaded = self.ema.collected_params is not None
        self._average_loaded = average_loaded

    def load_state_dict(self, state_dict):
        if "ema" in state_dict:
            to_load = (state_dict["ema"], state_dict.get("average_loaded"))
            if self.ema is None:
                self._to_load = to_load
            else:
                self._load_ema_state(*to_load)

    def state_dict(self):
        return {"ema": self.ema.state_dict(), "average_loaded": self._average_loaded}


class LossPerTime(Callback):
    """
    The validation loss per noise level of a generative model, after every
    validation pass: each output's loss (the task's loss of every output that
    trains a variable of the datamodule's Diffuse) over the rows whose time falls
    in each of ``n_bins`` bins from ``t_min`` to ``t_max``. The bins are equal steps
    of the noise axis u = ln(b(t) / a(t)) of the first variable's schedule (ln t on
    VELinear; see :class:`~schnetpack.generative.AdaptiveTimes`).

    Validation draws its times from the Diffuse's sampler, with the same noise
    every epoch when the datamodule has a ``val_seed``, so the curves of two epochs
    differ only by the model; weighted by their rows, the bins of one validation
    batch give back val_loss (up to the rows outside the axis). With ``even_times``,
    validation and testing draw one time per structure in equal steps of the axis
    instead: every bin gets the same number of structures of a batch (within one),
    and val_loss no longer depends on the density training draws from.

    Beside the loss, every bin gets the loss of the best linear model of its rows,
    ``baseline``: label = (c0 + c1 d) (x_t - mean), with d the row's place inside
    the bin, so that the gain follows the noise level, and the mean of a
    structure's atoms (nothing is subtracted from a per-structure variable); the
    mean square of the label, ``power``; and that of x_t - mean, ``spread``. A
    network at the baseline has learned no more than the data's spread.

    Every pass goes to ``log_file`` (one JSON line: epoch, step, bin centres, and
    loss, baseline, power, spread and rows per output and bin) and, as a figure (the loss
    over t on a linear and a log axis), to every TensorBoard or Weights & Biases
    logger: TensorBoard shows it under Images, one per epoch on a step slider. A
    bin without a row is left out (NaN in the file).
    """

    def __init__(
        self,
        n_bins: int = 32,
        t_min: float | None = None,
        t_max: float | None = None,
        even_times: bool = False,
        log_file: str | None = "loss_per_time.jsonl",
        plot: bool = True,
    ):
        """
        Args:
            n_bins: bins of the axis
            t_min, t_max: the axis (default: the schedule's range; an end where the
                noise or the signal vanishes has to be given); rows outside it are
                left out
            even_times: validation and testing draw their times in equal steps of
                the axis instead of from the training sampler
            log_file: file the passes are appended to, relative to the working
                directory (spk train's run folder); None: none
            plot: log a figure per pass (needs matplotlib)
        """
        if plot:
            try:
                import matplotlib  # noqa: F401
            except ImportError as error:
                raise ImportError(
                    f"{type(self).__name__} draws its figure with matplotlib: "
                    "pip install matplotlib, or plot=False"
                ) from error
        self.n_bins, self.t_min, self.t_max = n_bins, t_min, t_max
        self.even_times, self.log_file, self.plot = even_times, log_file, plot
        self.axis: AdaptiveTimes | None = None
        self._bins: _ValidationLossBins | None = None

    def _axis(self, diffuse: Diffuse) -> AdaptiveTimes:
        return AdaptiveTimes(
            diffuse.variables[0].noising, self.n_bins, self.t_min, self.t_max
        )

    def setup(self, trainer, pl_module, stage):
        if self._bins is not None:
            return
        dm = trainer.datamodule
        found = [
            t for t in getattr(dm, "batch_transforms", []) if isinstance(t, Diffuse)
        ]
        if len(found) != 1:
            raise ValueError(
                f"{type(self).__name__} needs one Diffuse among the datamodule's "
                f"batch_transforms, found {len(found)}"
            )
        diffuse = found[0]
        self.axis = self._axis(diffuse)
        self._bins = _ValidationLossBins(
            type(self).__name__, diffuse, pl_module, self.axis
        )
        if not self.even_times:
            return
        even = copy.copy(diffuse)
        even.t_sampler = self.axis.even_times
        for split in ("val", "test"):
            loader = dm.loaders[split]
            for t in loader.batch_transforms or []:
                if isinstance(t, Diffuse) and t is not diffuse:
                    # the even times of another callback: on this axis?
                    theirs = getattr(t.t_sampler, "__self__", None)
                    ends = (self.axis.t_min, self.axis.t_max)
                    if (
                        getattr(theirs, "t_min", None) != ends[0]
                        or theirs.t_max != ends[1]
                    ):
                        raise ValueError(
                            f"{type(self).__name__}: another callback already "
                            "sets the validation times, on another axis; give "
                            "both the same t_min and t_max"
                        )
            loader.batch_transforms = [
                even if t is diffuse else t for t in loader.batch_transforms or []
            ]

    def _collecting(self, trainer) -> bool:
        return trainer.state.fn == "fit" and not trainer.sanity_checking

    def on_validation_epoch_start(self, trainer, pl_module):
        if self._collecting(trainer):
            self._bins.start(pl_module.device)

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        if self._collecting(trainer):
            self._bins.add(outputs["pred"], batch)

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._collecting(trainer) or not self._bins.started:
            return
        measured = self._bins.result(trainer)
        record = self.use(trainer, pl_module, measured)
        if not trainer.is_global_zero:
            return
        names = [v.name for v, _ in self._bins.variables]
        if self.log_file is not None:
            record = {
                "epoch": trainer.current_epoch,
                "step": trainer.global_step,
                "t": self.axis.centres().tolist(),
                "variables": names,
                **{k: v.tolist() for k, v in measured.items()},
                **record,
            }
            with open(self.log_file, "a") as f:
                f.write(json.dumps(record) + "\n")
        if self.plot:
            figure = self.figure(names, measured["losses"], trainer.current_epoch)
            _log_figure(trainer, "loss_per_time", figure)

    def use(self, trainer, pl_module, measured: dict[str, torch.Tensor]) -> dict:
        """What a subclass does with a pass's bins (each (n_outputs, n_bins)), on
        every process; returns more entries for the log file's line."""
        return {}

    def figure(self, names, losses, epoch):
        """The loss of each output over t, on a linear and on a log axis."""
        from matplotlib.figure import Figure

        figure = Figure(figsize=(9, 3.4), layout="constrained")
        axes = figure.subplots(1, 2)
        t = self.axis.centres().tolist()
        for ax, scale in zip(axes, ("linear", "log")):
            for name, loss in zip(names, losses.tolist()):
                ax.plot(t, loss, marker="o", markersize=3, linewidth=1.5, label=name)
            ax.set_xscale("log")
            ax.set_yscale(scale)
            ax.set_xlabel("t")
            ax.set_ylabel(f"validation loss ({scale} axis)")
            ax.grid(True, alpha=0.3)
        axes[0].set_ylim(bottom=0.0)
        axes[0].legend(frameon=False)
        figure.suptitle(f"validation loss per time, epoch {epoch}")
        return figure


class AdaptTimes(LossPerTime):
    """
    Sets the density of the training times from the validation loss: after every
    validation pass, the probability of each bin of the datamodule's
    :class:`~schnetpack.generative.AdaptiveTimes` (the ``t_sampler`` of its
    Diffuse), from the loss L, the linear baseline B and the label's power P of
    each bin (:class:`LossPerTime`). Validation and
    testing draw their times in equal steps of the axis (``even_times``), with the
    model validation runs (the averaged weights, if there are any); no extra model
    calls.

    The rules, for a noise (eps) label. w weighs an error of the noise by how far
    it moves the structure: the square root of the noise's share in the spread of
    x_t, sigma / sqrt(a^2 sigma_data^2 + sigma^2), with the spread of the data
    measured on the validation structures (:meth:`noise_share`):

    - ``"gap"`` (the default): w (B - L): where the network is ahead of the linear
      model;
    - ``"sym"``: w abs(B - L): where it is ahead of the linear model or behind it
      (behind: an error that can certainly be removed).

    Each is divided by P, cut at 0 and summed over the outputs. ``fit="normal"``
    replaces the rule's density by the normal density on the axis with its mean
    and spread (a log-normal in sigma on a variance-exploding schedule). ``floor``
    of the probability is spread evenly over the axis, so no noise level is left
    out. A rule's values are shares of the label's power; while their integral
    over the axis is small against :attr:`QUIET` (nothing learned yet, the first
    passes), the density stays close to even instead of following the noise of
    single bins. A pass with a loss that is not finite leaves the density as it is.

    The density is saved in the checkpoint, and every pass's density goes to the
    log file's line (``probs``).
    """

    QUIET = 0.005
    """The integral of a rule's values over the axis at which half of the
    probability (beside ``floor``) follows the rule."""

    def __init__(
        self,
        rule: str = "gap",
        floor: float = 0.1,
        fit: str | None = None,
        log_file: str | None = "time_sampler.jsonl",
        plot: bool = False,
    ):
        """
        Args:
            rule: "gap" or "sym"
            floor: share of the probability spread evenly over the axis
            fit: "normal": the normal density with the rule's mean and spread;
                None: the rule's density per bin
            log_file: file the passes are appended to, relative to the working
                directory (spk train's run folder); None: none
            plot: log the figure of :class:`LossPerTime` per pass
        """
        if rule not in ("gap", "sym"):
            raise ValueError(f"unknown rule {rule!r}")
        if fit not in (None, "normal"):
            raise ValueError(f"fit must be 'normal' or None, not {fit!r}")
        if not 0.0 <= floor <= 1.0:
            raise ValueError(f"floor must be a share, got {floor}")
        super().__init__(even_times=True, log_file=log_file, plot=plot)
        self.rule, self.floor, self.fit = rule, floor, fit
        self._to_load: dict | None = None

    def _axis(self, diffuse):
        if not isinstance(diffuse.t_sampler, AdaptiveTimes):
            raise ValueError("AdaptTimes needs a Diffuse that draws from AdaptiveTimes")
        return diffuse.t_sampler

    def on_fit_start(self, trainer, pl_module):
        if self._to_load is not None:  # Lightning restores callbacks before this
            self.axis.set_probs(self._to_load["probs"])
            self._to_load = None

    def noise_share(self, spread: torch.Tensor) -> torch.Tensor:
        """Per output and bin, the share of the noise in the spread of x_t,
        b^2 S / (a^2 V + b^2 S): the spread of the data V and of the prior S are
        fitted to the measured spread of all bins."""
        t = self.axis.centres()
        shares = []
        for (v, _), y in zip(self._bins.variables, spread):
            a2 = v.noising.schedule.a(t).double() ** 2
            b2 = v.noising.schedule.b(t).double() ** 2
            seen = torch.isfinite(y) & (y > 0)
            # every bin counts alike: a^2 V / y + b^2 S / y = 1
            lhs = torch.stack([a2 / y, b2 / y], dim=1)[seen]
            fit = torch.linalg.lstsq(lhs, torch.ones(len(lhs), 1, dtype=y.dtype))
            data, prior = fit.solution.flatten().clamp(min=1e-30)
            shares.append(b2 * prior / (a2 * data + b2 * prior))
        return torch.stack(shares)

    def use(self, trainer, pl_module, measured):
        seen = measured["rows"] > 0
        if not bool(torch.isfinite(measured["losses"][seen]).all()):
            return {"probs": self.axis.probs.tolist()}
        loss, baseline, power = (
            torch.nan_to_num(measured[k]) for k in ("losses", "baseline", "power")
        )
        power = power.clamp(min=1e-30)
        weight = self.noise_share(measured["spread"]).sqrt()
        if self.rule == "gap":
            density = weight * (baseline - loss)
        else:  # "sym": an error above the label's power counts as the power
            density = weight * (baseline - loss).abs().clamp(max=power)
        # over the outputs, in the bins that have rows
        density = ((density / power).clamp(min=0.0) * seen).sum(0)
        n, total = density.shape[0], float(density.sum())
        if total > 0.0:
            density = density / total
            if self.fit == "normal":  # in units of bins
                k = torch.arange(n, dtype=density.dtype) + 0.5
                mean = (density * k).sum()
                var = (density * (k - mean) ** 2).sum() + 1.0 / 12.0
                density = torch.exp(-0.5 * (k - mean) ** 2 / var)
                density = density / density.sum()
            # a rule that has found little yet stays close to even
            total = total * (self.axis.u_max - self.axis.u_min) / n
            share = (1.0 - self.floor) * total / (total + self.QUIET)
            probs = share * density + (1.0 - share) / n
        else:
            probs = torch.full_like(density, 1.0 / n)
        self.axis.set_probs(probs)
        return {"probs": probs.tolist(), "weight": weight.tolist()}

    def state_dict(self):
        if self.axis is None:
            return {}
        return {"probs": self.axis.probs}

    def load_state_dict(self, state_dict):
        self._to_load = state_dict if "probs" in state_dict else None


class SampleValidity(Callback):
    """
    Validity and uniqueness of molecules generated during training: every
    ``every_n_epochs`` epochs, after validation, samples ``n_samples`` molecules
    with the model as validation sees it (the averaged weights when an
    :class:`ExponentialMovingAverage` runs), at each number of steps, and logs
    ``validity_<n>steps`` and ``uniqueness_<n>steps`` as spk evaluate scores
    them (:func:`~schnetpack.generative.validation.molecule_smiles`, RDKit).

    The sampler is spk sample's (:func:`schnetpack.cli.sample.build_sampler`): the
    variables of the run's ``generative:`` block and the updates, grid and
    structure transforms of its ``sample:`` block, which spk train saves on the
    task (``model_blocks``); the compositions are those of the validation split.
    Every evaluation draws from ``seed`` (the same compositions and noise each
    time) and leaves the training's random state alone; only the global-zero
    process samples. For molecules: needs RDKit (pip install schnetpack[rdkit]).
    """

    def __init__(
        self,
        every_n_epochs: int = 100,
        n_samples: int = 1000,
        n_steps: list[int] | None = None,
        seed: int = 0,
        timeout: int = 5,
    ):
        """
        Args:
            every_n_epochs: evaluate after the validation of every this many
                epochs (epochs every_n_epochs - 1, 2 every_n_epochs - 1, ...)
            n_samples: molecules per evaluation and number of steps
            n_steps: the numbers of sampling steps; None: the run's
                ``sample.n_steps``
            seed: the seed of every evaluation
            timeout: seconds RDKit may take per molecule
        """
        try:
            import rdkit  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "SampleValidity scores molecules with RDKit: "
                "pip install schnetpack[rdkit]"
            ) from error
        self.every_n_epochs, self.n_samples = every_n_epochs, n_samples
        self.n_steps, self.seed, self.timeout = n_steps, seed, timeout

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.state.fn != "fit" or trainer.sanity_checking:
            return
        if (trainer.current_epoch + 1) % self.every_n_epochs:
            return
        scores = self.evaluate(trainer, pl_module) if trainer.is_global_zero else None
        scores = trainer.strategy.broadcast(scores, src=0)
        for name, value in scores.items():
            pl_module.log(name, value, on_epoch=True)

    def evaluate(self, trainer, pl_module) -> dict[str, float]:
        """Sample and score once; the scores by metric name."""
        from schnetpack.cli.sample import build_sampler, sample_settings
        from schnetpack.data import ASEAtomsData
        from schnetpack.generative.validation import molecule_smiles, uniqueness

        blocks = getattr(pl_module, "model_blocks", {})
        if "generative" not in blocks:
            raise ValueError(
                "SampleValidity needs the run's generative: block on the task "
                "(model_blocks, as spk train sets it)"
            )
        sample = sample_settings(blocks.get("sample", {}))
        sample.compile = False
        dm = trainer.datamodule
        dataset = ASEAtomsData(
            dm.dataset.datapath, load_properties=[], transforms=[]
        ).subset(dm.val_idx)
        device = pl_module.device
        model = pl_module.model
        was_training = model.training
        model.eval()
        scores = {}
        start = time.perf_counter()
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            for n_steps in self.n_steps or list(sample.n_steps):
                torch.manual_seed(self.seed)
                sampler = build_sampler(
                    model, blocks["generative"], sample, dataset, device
                )
                smiles = []
                for batch in sampler.sample_batches(
                    self.n_samples, n_steps, sample.batch_size
                ):
                    n_atoms = batch[properties.n_atoms].tolist()
                    zs = batch[properties.Z].cpu().split(n_atoms)
                    rs = batch[properties.R].detach().cpu().double().split(n_atoms)
                    smiles += [
                        molecule_smiles(
                            Atoms(numbers=z.numpy(), positions=r.numpy()),
                            self.timeout,
                        )
                        for z, r in zip(zs, rs)
                    ]
                valid = sum(s is not None for s in smiles)
                scores[f"validity_{n_steps}steps"] = valid / len(smiles)
                scores[f"uniqueness_{n_steps}steps"] = uniqueness(smiles)
        model.train(was_training)
        log.info(
            f"SampleValidity, epoch {trainer.current_epoch}: "
            + ", ".join(f"{k} {v:.3f}" for k, v in scores.items())
            + f" ({time.perf_counter() - start:.0f} s)"
        )
        return scores


def _log_figure(trainer, tag: str, figure) -> None:
    """A matplotlib figure to every TensorBoard and Weights & Biases logger of the
    trainer, at the current step."""
    for logger in trainer.loggers:
        if isinstance(logger, TensorBoardLogger):
            logger.experiment.add_figure(
                tag, figure, global_step=trainer.global_step, close=False
            )
        elif isinstance(logger, WandbLogger):
            logger.log_image(key=tag, images=[figure], step=trainer.global_step)


class _ValidationLossBins:
    """Each output's loss over a validation pass, summed per bin of an axis
    (:class:`~schnetpack.generative.AdaptiveTimes`): the task's loss of every
    output that trains a noised variable of a Diffuse, binned by the time of each
    row; and the sums of the best linear model of each bin,
    label = (c0 + c1 d) (x_t - mean), with d the row's place inside its bin."""

    def __init__(self, who: str, diffuse: Diffuse, pl_module, axis: AdaptiveTimes):
        by_key = {v.output_key: v for v in diffuse.variables}
        self.variables = []  # (variable, loss weight), in the order of the outputs
        for output in pl_module.outputs:
            v = by_key.get(output.name)
            if v is None:
                raise ValueError(
                    f"{who}: the output {output.name!r} trains no variable "
                    "of the Diffuse, so its loss has no time"
                )
            if getattr(v.parametrization, "loss", None) is not None:
                raise ValueError(
                    f"{who}: {v.name} has a loss of its own (masked types); "
                    "only squared-error heads are binned"
                )
            self.variables.append((v, output.loss_weight))
        self.axis = axis
        self.who = who
        self.shared_keys = (diffuse.time_key, diffuse.structure_time_key)
        # per output and bin: loss, rows, label^2, then label x and x^2 (weighted)
        # times 1, d and d^2 (label x d^2 is not needed), and x^2
        self._sums: torch.Tensor | None = None

    @property
    def started(self) -> bool:
        return self._sums is not None

    def start(self, device):
        shape = (9, len(self.variables), self.axis.n_bins)
        self._sums = torch.zeros(shape, dtype=torch.float64, device=device)

    def add(self, pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
        if not any(key in batch for key in self.shared_keys):
            raise ValueError(
                f"{self.who}: the Diffuse drew one time per variable; the loss is "
                "binned along one shared time"
            )
        for j, (v, _) in enumerate(self.variables):
            label = batch[v.label_key]
            n = label.shape[0]
            label = label.reshape(n, -1).to(torch.float64)
            err = (pred[v.output_key].reshape(n, -1).to(torch.float64) - label) ** 2
            mask = (
                properties.atom_mask if v.per == "atom" else properties.structure_mask
            )
            real = batch[mask].to(torch.float64) if mask in batch else err.new_ones(n)
            where = self.axis.position(batch[v.time_key])  # NaN outside the axis
            real = real * ~where.isnan()
            where = torch.nan_to_num(where)
            cell = where.floor().clamp(max=self.axis.n_bins - 1).long()
            d = where - cell - 0.5
            # the variable's weight is 0 on padding rows (Diffuse)
            weight = batch[v.weight_key].to(torch.float64) * (real > 0)
            x = v.read(batch).reshape(n, -1).to(torch.float64)
            if v.per == "atom":  # minus the mean of each structure's atoms
                idx_m = batch[properties.idx_m]
                n_structures = batch[properties.n_atoms].shape[0]
                total = x.new_zeros(n_structures, x.shape[1])
                total.index_add_(0, idx_m, x * real[:, None])
                count = x.new_zeros(n_structures).index_add_(0, idx_m, real)
                x = x - (total / count.clamp(min=1.0)[:, None])[idx_m]
            lx = weight * (label * x).sum(1)
            xx = weight * (x * x).sum(1)
            for i, rows in enumerate(
                (
                    weight * err.sum(1),
                    real * err.shape[1],
                    weight * (label * label).sum(1),
                    lx,
                    lx * d,
                    xx,
                    xx * d,
                    xx * d * d,
                    real * (x * x).sum(1),
                )
            ):
                self._sums[i, j].index_add_(0, cell, rows)

    def result(self, trainer) -> dict[str, torch.Tensor]:
        """Per output and bin, summed over processes, on the CPU: the weighted loss
        (``losses``), the loss of the bin's best linear model (``baseline``), the
        label's mean square (``power``) and that of x_t - mean (``spread``), all
        NaN in an empty bin, and the rows (values) behind them."""
        sums = trainer.strategy.reduce(self._sums, reduce_op="sum").cpu()
        self._sums = None
        weights = torch.tensor([w for _, w in self.variables], dtype=torch.float64)
        loss, rows, ll, lx, lxd, xx, xxd, xxdd, spread = sums
        # what the gain c0 + c1 d explains of the label; with the rows of a bin at
        # one time, c0 alone
        det = xx * xxdd - xxd**2
        both = (lx**2 * xxdd - 2.0 * lx * lxd * xxd + lxd**2 * xx) / det
        explained = torch.where(det > 1e-9 * xx * xxdd, both, lx**2 / xx)
        scale = weights[:, None] / rows
        return {
            "losses": scale * loss,
            "baseline": scale * (ll - explained),
            "power": scale * ll,
            "spread": spread / rows,
            "rows": rows,
        }
