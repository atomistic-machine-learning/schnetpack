"""
spk evaluate: metrics of generated structures
(:mod:`schnetpack.generative.validation`, ``configs/evaluate.yaml``). The results go
to ``eval.json`` next to each db, one entry per db (an entry of the same name is
replaced)::

    spk evaluate 'dbs=[<run>/samples/steps64_seed0.db,<run>/samples/steps32_seed0.db]'
    spk evaluate 'dbs=<run>/samples/*.db'

Patterns are expanded by the command; quote them so the shell leaves them alone.

Molecules (a db without a periodic cell): validity and uniqueness. Needs RDKit
(``pip install schnetpack[rdkit]``).

Crystals: structural and compositional validity, uniqueness, and the novelty against
the crystals of ``known``. With a ``calculator`` -- a
:class:`~schnetpack.dynamics.ForceCalculator` with a ``stress_key``, written as a
Hydra target, around any model that returns energy, forces and stress for a batch --
the structurally valid crystals are relaxed, cell and positions, ``batch_size`` at a
time (:class:`~schnetpack.dynamics.LBFGS` with ``relax_cell``); uniqueness and novelty
are then those of the relaxed crystals, which go to ``relaxed/<db name>.db`` with
their energies before and after. With a ``hull`` db of reference phases, whose
energies are from the calculator's level of theory, the energy above the convex hull,
the stable share and S.U.N. (stable, unique and novel) are added::

    spk evaluate dbs=samples.db known=mp20.db split=<run>/split.npz hull=reference.db \\
        'calculator={_target_: schnetpack.dynamics.ForceCalculator, model: <model folder>, stress_key: stress}'

(``configs/evaluate.yaml`` has the line with a neighbor list and a device.)

The relaxation also gives, per crystal, the energy released per atom (the energy gap)
and the mean force on an atom of the generated crystal; a crystal is near a minimum
when its relaxation moves it less than ``near_minimum_rmsd`` and changes its energy by
less than ``near_minimum_energy`` per atom. The mean force is over every crystal that
was relaxed, the RMSD and energy gap over those that stay valid, the near-minimum
share over all crystals.

Crystal structure prediction: with a ``truth`` db, every generated row names the true
crystal of its composition by ``source_idx``, its 0-based index in ``truth`` (ASE row
id minus 1, as :class:`~schnetpack.data.ASEAtomsData` counts). The match rate is the
share of the sampled compositions (``n_compositions``; a composition without a sample
does not count) whose sample matches its true crystal
(:func:`~schnetpack.generative.validation.match_rms`), the RMSE the mean distance of
the matches, as DiffCSP computes them: a pair is compared only if both crystals are
valid, or with several samples per composition only the sample, which then matches
if one of them does, at the smallest distance.

Every share is of all crystals of the db: one that is structurally invalid, before or
after its relaxation, counts as neither unique, novel nor stable. Needs pymatgen and
smact (``pip install schnetpack[crystals]``).
"""

import json
import os
import time
import warnings
from glob import glob
from importlib.metadata import version
from itertools import tee

import hydra
import numpy as np
import torch
from ase import Atoms
from ase.db import connect
from omegaconf import DictConfig

from schnetpack import properties
from schnetpack.generative.validation import (
    composition_valid,
    energy_above_hull,
    hull_reference,
    match_rms,
    molecule_smiles,
    novel_crystals,
    relaxation_rmsd,
    structure_valid,
    unique_crystals,
    uniqueness,
)


@hydra.main(config_path="../configs", config_name="evaluate", version_base="1.2")
def main(config: DictConfig):
    if config.hull is not None and config.calculator is None:
        raise ValueError("hull= needs calculator=: the crystals' energies come from it")
    calculator = hydra.utils.instantiate(config.calculator)
    known = None if config.known is None else _known(config.known, config.split)
    reference = None
    if config.hull is not None:
        reference = _reference(config.hull, config.hull_energy)

    patterns = [config.dbs] if isinstance(config.dbs, str) else config.dbs
    for pattern in patterns:
        paths = sorted(glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no db matches {pattern}")
        for path in paths:
            start = time.perf_counter()
            with connect(path) as db:
                structures = [row.toatoms() for row in db.select()]
            if not structures:
                raise ValueError(f"{path} holds no structures")
            if structures[0].pbc.any():
                result = _crystals(
                    path, structures, calculator, known, reference, config
                )
            else:
                result = _molecules(structures, config.timeout)
            result["seconds"] = time.perf_counter() - start

            out = os.path.join(os.path.dirname(os.path.abspath(path)), "eval.json")
            results = {}
            if os.path.exists(out):
                with open(out) as f:
                    results = json.load(f)
            results[os.path.splitext(os.path.basename(path))[0]] = result
            with open(out, "w") as f:
                json.dump(results, f, indent=2)
            shares = ", ".join(
                f"{key} {value:.4f}"
                for key, value in result.items()
                if isinstance(value, float) and key != "seconds"
            )
            print(f"{path}: {result['n']} structures, {shares}")


def _molecules(molecules: list[Atoms], timeout: int) -> dict:
    from rdkit import __version__ as rdkit_version

    smiles = [molecule_smiles(atoms, timeout) for atoms in molecules]
    valid = [s for s in smiles if s is not None]
    return {
        "n": len(smiles),
        "n_valid": len(valid),
        "n_unique": len(set(valid)),
        "validity": len(valid) / len(smiles),
        "uniqueness": uniqueness(smiles),
        "rdkit": rdkit_version,
    }


def _crystals(
    path: str,
    generated: list[Atoms],
    calculator,
    known: list[Atoms] | None,
    reference: dict[str, float] | None,
    config: DictConfig,
) -> dict:
    n = len(generated)
    structure = np.array([structure_valid(atoms) for atoms in generated])
    composition = np.array([composition_valid(atoms) for atoms in generated])
    result = {
        "n": n,
        "structure_validity": float(structure.mean()),
        "composition_validity": float(composition.mean()),
        "validity": float((structure & composition).mean()),
        "scored": "generated" if calculator is None else "relaxed",
    }
    if config.truth is not None:
        result.update(_csp(path, generated, structure & composition, config.truth))

    # the crystals the set metrics see; None for one left out
    scored = [atoms if valid else None for atoms, valid in zip(generated, structure)]
    energies = np.full(n, np.nan)
    if calculator is not None:
        before, rmsd = np.full(n, np.nan), np.full(n, np.nan)
        force, forces = np.full(n, np.nan), [None] * n
        converged = np.zeros(n, dtype=bool)
        valid = np.flatnonzero(structure)
        relaxed, e_generated, e_relaxed, done, f_generated = _relax(
            [generated[i] for i in valid],
            calculator,
            config.fmax,
            config.steps,
            config.batch_size,
        )
        for j, i in enumerate(valid):
            forces[i] = f_generated[j]
            force[i] = np.linalg.norm(f_generated[j], axis=1).mean()
            if not structure_valid(relaxed[j]):  # also one the model sent to NaN
                scored[i] = None
                continue
            scored[i] = relaxed[j]
            before[i], energies[i], converged[i] = e_generated[j], e_relaxed[j], done[j]
            rmsd[i] = relaxation_rmsd(generated[i], relaxed[j])
        _write_relaxed(path, scored, before, energies, converged, forces)
        n_atoms = np.array([len(atoms) for atoms in generated])
        relaxed = np.isfinite(energies)
        gap = (before - energies) / n_atoms  # eV per atom released
        near = (
            relaxed
            & (rmsd < config.near_minimum_rmsd)
            & (np.abs(gap) < config.near_minimum_energy)
        )
        result.update(
            n_relaxed=int(relaxed.sum()),
            n_converged=int(converged.sum()),
            rmsd=_mean(rmsd[relaxed]),
            energy_gap=_mean(gap[relaxed]),
            force_generated=_mean(force),
            near_minimum=float(near.mean()),
        )

    kept = [i for i, atoms in enumerate(scored) if atoms is not None]
    crystals = [scored[i] for i in kept]
    unique, novel = np.zeros(n, dtype=bool), None
    unique[kept] = unique_crystals(crystals)
    result["uniqueness"] = float(unique.mean())
    if known is not None:
        novel = np.zeros(n, dtype=bool)
        novel[kept] = novel_crystals(crystals, known)
        result["novelty"] = float(novel.mean())
        result["novel_unique"] = float((novel & unique).mean())
    if reference is not None:
        above = np.full(n, np.nan)
        above[kept] = energy_above_hull(crystals, energies[kept], reference)
        stable = above <= config.stable_below
        result.update(energy_above_hull=_mean(above), stability=float(stable.mean()))
        if novel is not None:
            result["sun"] = float((stable & unique & novel).mean())
    result.update(pymatgen=version("pymatgen"), smact=version("smact"))
    return result


def _mean(values: np.ndarray) -> float:
    """The mean of the finite values; nan if there is none."""
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def _csp(path: str, generated: list[Atoms], valid: np.ndarray, truth: str) -> dict:
    """The match rate and RMSE of the generated crystals against their true crystals
    in the db ``truth``, which every row of ``path`` names by ``source_idx`` (DiffCSP's
    ``RecEval`` with one sample per composition, ``RecEvalBatch`` with several)."""
    with connect(path) as db:
        sources = [row.get("source_idx") for row in db.select()]
    if None in sources:
        raise ValueError(f"{path}: truth= needs a source_idx in every row")
    samples: dict[int, list[int]] = {}
    for i, source in enumerate(sources):
        samples.setdefault(int(source), []).append(i)
    rms = np.full(len(samples), np.nan)
    with connect(truth) as db:
        for k, (source, rows) in enumerate(samples.items()):
            true = db.get(id=source + 1).toatoms()
            if len(rows) == 1 and not (
                structure_valid(true) and composition_valid(true)
            ):
                continue
            distances = [match_rms(generated[i], true) for i in rows if valid[i]]
            if np.isfinite(distances).any():
                rms[k] = np.nanmin(distances)
    matched = np.isfinite(rms)
    return {
        "n_compositions": len(samples),
        "match_rate": float(matched.mean()),
        "match_rmse": _mean(rms),
    }


def _relax(crystals: list[Atoms], calculator, fmax: float, steps: int, batch_size: int):
    """The crystals relaxed with ``calculator``, cell and positions, ``batch_size`` at
    a time; their energies before and after, in eV; which are converged, by the
    relaxer's own stop test (the largest force, cell rows included, below
    ``fmax``); and the forces on the atoms before, in eV/Å."""
    from schnetpack.dynamics import LBFGS
    from schnetpack.interfaces.ase_interface import atoms_to_batch, batch_to_atoms

    relaxer = LBFGS(calculator, fmax=fmax, relax_cell=True)
    calculator = relaxer.calculator
    relaxed, before, after, converged, forces = [], [], [], [], []
    for start in range(0, len(crystals), batch_size):
        batch = atoms_to_batch(
            crystals[start : start + batch_size], dtype=torch.float64
        )
        batch = calculator.prepare(batch)
        calculator.reset()  # the neighbor lists of the batch before
        before += calculator.energy(batch).flatten().tolist()
        split = batch[properties.n_atoms].tolist()
        forces += [
            f.numpy() for f in calculator.forces(batch).detach().cpu().split(split)
        ]
        batch = relaxer.run(batch, steps)
        after += calculator.energy(batch).flatten().tolist()
        converged += relaxer.converged.tolist()
        relaxed += batch_to_atoms(batch)
    return relaxed, before, after, converged, forces


def _write_relaxed(path: str, scored, before, energies, converged, forces):
    """The relaxed crystals to ``relaxed/<db name>.db`` beside ``path`` (a file of
    an earlier call is replaced): the energies before and after and the forces
    before in ``data``, the row of the generated crystal as ``generated_id``."""
    folder = os.path.join(os.path.dirname(os.path.abspath(path)), "relaxed")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, os.path.basename(path))
    if os.path.exists(out):
        os.remove(out)
    with connect(out) as db:
        for i, atoms in enumerate(scored):
            if atoms is not None:
                db.write(
                    atoms,
                    data={
                        "energy": np.array([energies[i]]),
                        "energy_generated": np.array([before[i]]),
                        "forces_generated": forces[i],
                    },
                    generated_id=i + 1,
                    converged=bool(converged[i]),
                )


def _known(path: str, split: str | None) -> list[Atoms]:
    """The crystals of the db: the train and val rows of a split file, or else of
    the split in the db's metadata (split 0, as MP20 writes it); without either,
    every row."""
    keep = None
    with connect(path) as db:
        splits = db.metadata.get("splits", {})
        if split is not None:
            indices = np.load(split)
            keep = set(indices["train_idx"].tolist()) | set(indices["val_idx"].tolist())
        elif "train" in splits and "val" in splits:
            keep = set(splits["train"][0]) | set(splits["val"][0])
        else:
            warnings.warn(
                f"{path} holds no split and split= is not given: every crystal of "
                "it counts as known, also those of a test split",
                stacklevel=2,
            )
        return [
            row.toatoms()
            for i, row in enumerate(db.select())
            if keep is None or i in keep
        ]


def _reference(path: str, energy: str) -> dict[str, float]:
    """The hull's phases from a db: the lowest energy per atom of each formula. The
    energy is read from the row's ``data`` (a SchNetPack db), else from the row."""
    with connect(path) as db:
        rows, again = tee(db.select())
        return hull_reference(
            (row.toatoms() for row in rows),
            (
                float(
                    np.ravel(row.data[energy] if energy in row.data else row[energy])[0]
                )
                for row in again
            ),
        )
