"""
Trajectories of any driver in one HDF5 file, and their loader.

:class:`TrajectoryWriter` is a hook: it writes the structures every
``every_n_steps`` steps, in the layout of SchNetPack 2's molecular dynamics,
so files of both versions load with :class:`HDF5Loader` and the spectra of
:mod:`schnetpack.dynamics.md.spectra` run on either.

The file holds two datasets of shape (entries, n_replicas, width), n_replicas
being the beads of a ring polymer and 1 otherwise:

- ``molecules``: per replica the energy of each structure, the positions, the
  velocities (if stored), and the cells and stresses (if the structures have
  cells). Its attributes describe the system (``n_molecules``, ``n_atoms``,
  ``atom_types``, ``masses``, ``pbc``, ...), the ``time_step`` between two
  entries in fs and the ``units``: Angstrom, eV and fs.
- ``properties``: the listed properties, each flattened, with their ``shapes``
  and ``positions`` in the row as JSON attributes. Energy, forces and stress
  are in eV and Angstrom, any other output in the model's units.

SchNetPack 2 files carry no ``units`` attribute; their molecules were written
in nm, kJ/mol and ps, which the loader converts.
"""

import json
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

import h5py
import numpy as np
import torch
from ase import Atoms, units

from schnetpack import properties
from schnetpack.dynamics.hooks import Hook
from schnetpack.units import convert_units

__all__ = ["TrajectoryWriter", "HDF5Loader"]

log = logging.getLogger(__name__)

#: the units of the files written here
UNITS = {"length": "Angstrom", "energy": "eV", "time": "fs"}
#: Angstrom, eV and fs per unit of SchNetPack 2's files: nm, kJ/mol, and the time unit
#: these make with amu, nm sqrt(amu mol/kJ), which is 1 ps to 1.3e-10
_V2_UNITS = {
    "length": 10.0,
    "energy": units.kJ / units.mol,
    "time": 10.0 / np.sqrt(units.kJ / units.mol) / units.fs,
}


class TrajectoryWriter(Hook):
    """
    Write the structures of a run to an HDF5 file every ``every_n_steps``
    steps, as :mod:`~schnetpack.dynamics.trajectory` describes.

    Energy, forces and stress are read from the batch where the driver wrote
    them (molecular dynamics), and otherwise from the driver's calculator;
    after an optimizer step that call is the one the next step makes anyway,
    served from the calculator's cache, if the writer is the last hook.
    Velocities are written for batches with momenta, in Angstrom/fs.

    A run of a batch that has already run (a step count above zero, as
    :class:`~schnetpack.dynamics.md.MolecularDynamics` keeps it) appends to an
    existing file that holds the entries of the steps before; any other run
    refuses to overwrite one. Each write of the buffer is flushed to disk.
    """

    def __init__(
        self,
        path: str,
        every_n_steps: int = 1,
        properties: Sequence[str] = (properties.energy,),
        velocities: bool = True,
        buffer_size: int = 100,
        precision: int = 32,
    ):
        """
        Args:
            path: the HDF5 file; its folder must exist
            every_n_steps: steps between entries; the writer records after a
                step, so the starting structures are not an entry
            properties: what the ``properties`` dataset holds: batch keys or
                model outputs. Energy, forces and stress are stored in eV and
                Angstrom, any other output in the model's units.
            velocities: store the velocities with the positions, in
                Angstrom/fs, if the batch has momenta
            buffer_size: entries held in memory between writes to the file
            precision: float precision of the file, 16, 32 or 64
        """
        self.path = path
        self.every_n_steps = every_n_steps
        self.properties = tuple(properties)
        self.velocities = velocities
        self.buffer_size = buffer_size
        self.dtype = getattr(np, f"float{precision}")
        self.dynamics = None
        self.file = None
        self.buffers = {}

    # --- the run -------------------------------------------------------------

    def start(self, dynamics, batch):
        self.dynamics = dynamics
        self.n_replicas = getattr(dynamics, "n_beads", 1)
        step_key = getattr(dynamics, "step_key", None)
        self.offset = 0
        if step_key is not None and step_key in batch:
            self.offset = int(batch[step_key][0])
        if os.path.exists(self.path) and self.offset == 0:
            raise FileExistsError(
                f"{self.path} exists and the run starts at step 0; remove it or "
                "continue the run that wrote it"
            )
        if os.path.exists(self.path):
            with h5py.File(self.path, "r", swmr=True, libver="latest") as file:
                entries = int(file["molecules"].attrs["entries"])
            if entries != self.offset // self.every_n_steps:
                raise ValueError(
                    f"{self.path} holds {entries} entries, but the run continues "
                    f"from step {self.offset}, after "
                    f"{self.offset // self.every_n_steps} entries of every "
                    f"{self.every_n_steps} steps; continue from the checkpoint of "
                    "the file's last step, or write to a new file"
                )
        self.file = None
        self.buffers = {"molecules": [], "properties": []}

    def after_step(self, batch, step, n_steps):
        if (self.offset + step) % self.every_n_steps == 0:
            self._add(batch)
            if len(self.buffers["molecules"]) >= self.buffer_size:
                self._flush()
        return batch

    def end(self, dynamics, batch):
        self._flush()
        if self.file is not None:
            self.file.close()
            self.file = None

    # --- one entry -----------------------------------------------------------

    def _value(self, batch: Mapping[str, Any], key: str) -> torch.Tensor:
        """``batch[key]``, or what the driver's calculator gives for it."""
        if key in batch:
            return batch[key]
        state = getattr(self.dynamics, "state_keys", ())
        batch = {k: v for k, v in batch.items() if k not in state}
        calculator = self.dynamics.calculator
        if key == properties.energy and getattr(calculator, "physical", False):
            return calculator.energy(batch)
        if key == properties.forces and hasattr(calculator, "forces"):
            return calculator.forces(batch)
        if key == properties.stress and getattr(calculator, "stress_key", None):
            return calculator.stress(batch)
        return calculator(batch)[key]

    def _rows(self, values: Sequence[torch.Tensor]) -> np.ndarray:
        """One row per replica of the flattened ``values``."""
        n = self.n_replicas
        rows = torch.cat([v.detach().reshape(n, -1) for v in values], dim=1)
        return rows.cpu().numpy().astype(self.dtype)

    def _add(self, batch: Mapping[str, Any]) -> None:
        if self.file is None:
            self._open(batch)
        elif batch[properties.Z] is not self.atom_types and not torch.equal(
            batch[properties.Z], self.atom_types
        ):
            raise ValueError(
                "the atom types changed during the run; a trajectory file holds one "
                "set of structures"
            )
        positions = batch[properties.R]
        n_structures = len(batch[properties.n_atoms])
        energy = self._value(batch, properties.energy) if self.has_energy else None
        if energy is None:
            energy = positions.new_zeros(n_structures)
        values = [energy, positions]
        if self.has_velocities:
            masses = batch[properties.masses]
            velocities = batch[properties.momenta] / masses[:, None] * units.fs
            values.append(velocities)
        if self.has_cells:
            values.append(batch[properties.cell])
            if getattr(self.dynamics.calculator, "stress_key", None):
                values.append(self._value(batch, properties.stress))
            else:
                values.append(positions.new_zeros(n_structures, 9))
        self.buffers["molecules"].append(self._rows(values))
        if self.properties:
            self.buffers["properties"].append(
                self._rows([self._value(batch, key) for key in self.properties])
            )

    # --- the file ------------------------------------------------------------

    def _open(self, batch: Mapping[str, Any]) -> None:
        """Open the file: create the datasets, or check the ones there."""
        n = self.n_replicas
        n_atoms = batch[properties.n_atoms]
        n_molecules = len(n_atoms) // n
        total_n_atoms = int(n_atoms[:n_molecules].sum())
        self.atom_types = batch[properties.Z]
        cells = batch[properties.cell].view(-1, 3, 3)
        self.has_cells = bool((torch.linalg.det(cells) != 0).all())
        self.has_velocities = self.velocities and properties.momenta in batch
        calculator = self.dynamics.calculator
        self.has_energy = properties.energy in batch or getattr(
            calculator, "physical", False
        )
        width = n_molecules + 3 * total_n_atoms * (2 if self.has_velocities else 1)
        if self.has_cells:
            width += 18 * n_molecules
        shapes, positions, start = {}, {}, 0
        for key in self.properties:
            value = self._value(batch, key).detach()
            shape = list(value.reshape(n, -1, *value.shape[1:]).shape[1:])
            shapes[key] = shape
            positions[key] = (start, start + int(np.prod(shape)))
            start = positions[key][1]

        if os.path.exists(self.path):
            self.file = h5py.File(self.path, "a", libver="latest")
            molecules = self.file["molecules"]
            if molecules.shape[1:] != (n, width) or (
                self.properties
                and json.loads(self.file["properties"].attrs["shapes"]) != shapes
            ):
                raise ValueError(
                    f"{self.path} holds another system or other properties; it "
                    "cannot be continued with this run"
                )
        else:
            # as Checkpoint does: a run folder named in the path may not exist yet
            directory = os.path.dirname(self.path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            self.file = h5py.File(self.path, "w", libver="latest")
            molecules = self._dataset("molecules", (n, width))
            pbc = batch[properties.pbc].view(-1, 3)[:n_molecules]
            molecules.attrs.update(
                {
                    "n_replicas": n,
                    "n_molecules": n_molecules,
                    "total_n_atoms": total_n_atoms,
                    "n_atoms": n_atoms[:n_molecules].cpu().numpy(),
                    "atom_types": self.atom_types[:total_n_atoms].cpu().numpy(),
                    "masses": batch[properties.masses][:total_n_atoms].cpu().numpy()
                    if properties.masses in batch
                    else np.zeros(total_n_atoms),
                    "pbc": pbc.cpu().numpy(),
                    "has_cells": self.has_cells,
                    "has_velocities": self.has_velocities,
                    "time_step": getattr(self.dynamics, "time_step", np.nan)
                    * self.every_n_steps,
                    "every_n_steps": self.every_n_steps,
                    "units": json.dumps(UNITS),
                }
            )
            if self.properties:
                group = self._dataset("properties", (n, start))
                group.attrs.update(
                    {
                        "shapes": json.dumps(shapes),
                        "positions": json.dumps(positions),
                        "n_replicas": n,
                        "n_molecules": n_molecules,
                        "n_atoms": n_atoms[:n_molecules].cpu().numpy(),
                    }
                )
        self.file.swmr_mode = True

    def _dataset(self, name: str, shape: tuple[int, int]) -> h5py.Dataset:
        dataset = self.file.create_dataset(
            name,
            shape=(0, *shape),
            maxshape=(None, *shape),
            chunks=(self.buffer_size, *shape),
            dtype=self.dtype,
        )
        dataset.attrs["entries"] = 0
        return dataset

    def _flush(self) -> None:
        """Append the buffered entries to the file."""
        for name, rows in self.buffers.items():
            if not rows:
                continue
            dataset = self.file[name]
            entries = int(dataset.attrs["entries"])
            dataset.resize(entries + len(rows), axis=0)
            dataset[entries:] = np.stack(rows)
            dataset.attrs.modify("entries", entries + len(rows))
            self.file.flush()
            rows.clear()


class HDF5Loader:
    """
    Load a trajectory written by :class:`TrajectoryWriter`, or by SchNetPack
    2's molecular dynamics, in Angstrom, eV and fs.

    Every quantity is an array over the entries; ``get_property`` and the
    getters built on it take one structure (``mol_idx``) and one replica, or
    the average over the replicas (the centroid of a ring polymer) with
    ``replica_idx=None``.
    """

    def __init__(
        self,
        path: str,
        skip_initial: int = 0,
        load_properties: bool = True,
        property_units: Mapping[str, str | float] | None = None,
    ):
        """
        Args:
            path: the HDF5 file
            skip_initial: entries to skip at the start, e.g. the equilibration
            load_properties: also read the ``properties`` dataset; a file
                written with ``properties=[]`` has none and needs False
            property_units: the unit each listed property is stored in, converted
                to ASE units on loading, e.g. ``{"energy": "kcal/mol"}`` for a
                SchNetPack 2 file of a model in kcal/mol
        """
        self.database = h5py.File(path, "r", swmr=True, libver="latest")
        self.skip_initial = skip_initial
        self.properties = {}
        if "molecules" not in self.database:
            raise ValueError(f"{path} holds no molecules dataset")
        self._load_molecules()
        if load_properties:
            if "properties" not in self.database:
                raise ValueError(f"{path} holds no properties dataset")
            self._load_properties(property_units or {})

    def _load_molecules(self) -> None:
        group = self.database["molecules"]
        attrs = group.attrs
        if "units" in attrs:
            length = energy = time = 1.0
        else:
            length, energy, time = (_V2_UNITS[k] for k in ("length", "energy", "time"))
        self.n_replicas = int(attrs["n_replicas"])
        self.n_molecules = int(attrs["n_molecules"])
        self.total_n_atoms = int(attrs["total_n_atoms"])
        self.n_atoms = np.asarray(attrs["n_atoms"])
        self.time_step = float(attrs["time_step"]) * time
        self.pbc = np.asarray(attrs["pbc"])
        self.molecule_range = np.pad(np.cumsum(self.n_atoms), (1, 0))
        self.total_entries = int(attrs["entries"])
        self.entries = self.total_entries - self.skip_initial
        self.properties[properties.Z] = np.asarray(attrs["atom_types"])
        self.properties[properties.masses] = np.asarray(attrs["masses"])

        rows = group[self.skip_initial : self.total_entries]
        shape = (self.entries, self.n_replicas)
        n, n_atoms = self.n_molecules, self.total_n_atoms
        start = 0

        def take(width, *tail, factor=1.0):
            nonlocal start
            block = rows[:, :, start : start + width].reshape(*shape, *tail)
            start += width
            return block * factor

        self.properties[f"{properties.energy}_system"] = take(n, n, factor=energy)
        self.properties[properties.R] = take(3 * n_atoms, n_atoms, 3, factor=length)
        if attrs["has_velocities"]:
            self.properties["velocities"] = take(
                3 * n_atoms, n_atoms, 3, factor=length / time
            )
        self.properties[properties.cell] = None
        if attrs["has_cells"]:
            self.properties[properties.cell] = take(9 * n, n, 3, 3, factor=length)
            self.properties[f"{properties.stress}_system"] = take(
                9 * n, n, 3, 3, factor=energy / length**3
            )

    def _load_properties(self, property_units: Mapping[str, str | float]) -> None:
        group = self.database["properties"]
        shapes = json.loads(group.attrs["shapes"])
        positions = json.loads(group.attrs["positions"])
        rows = group[self.skip_initial : self.total_entries]
        for key, (start, stop) in positions.items():
            value = rows[:, :, start:stop].reshape(
                self.entries, self.n_replicas, *shapes[key]
            )
            if key in property_units:
                value = value * convert_units(property_units[key], 1.0)
            self.properties[key] = value

    def get_property(
        self,
        property_name: str,
        atomistic: bool,
        mol_idx: int = 0,
        replica_idx: int | None = None,
    ) -> np.ndarray | None:
        """
        A property over the entries.

        Args:
            property_name: key of :attr:`properties`
            atomistic: whether the property has one row per atom (forces) or
                per structure (energy, dipole moment)
            mol_idx: the structure
            replica_idx: the replica; None averages over the replicas, which
                is the centroid of a ring polymer

        Returns:
            The property, or None for the cells of structures without one.
        """
        if property_name not in self.properties:
            raise KeyError(f"{property_name} is not in the file")
        value = self.properties[property_name]
        index = (
            slice(self.molecule_range[mol_idx], self.molecule_range[mol_idx + 1])
            if atomistic
            else mol_idx
        )
        if value is None:
            return None
        if property_name in (properties.Z, properties.masses):
            return value[index]
        value = value[:, :, index, ...]
        if replica_idx is None:
            return value.mean(axis=1)
        return value[:, replica_idx, ...]

    def get_velocities(self, mol_idx: int = 0, replica_idx: int | None = None):
        """Velocities, (entries, n_atoms, 3) in Angstrom/fs."""
        return self.get_property("velocities", True, mol_idx, replica_idx)

    def get_positions(self, mol_idx: int = 0, replica_idx: int | None = None):
        """Positions, (entries, n_atoms, 3) in Angstrom."""
        return self.get_property(properties.R, True, mol_idx, replica_idx)

    def get_kinetic_energy(self, mol_idx: int = 0, replica_idx: int | None = None):
        """Kinetic energy, (entries,) in eV."""
        velocities = self.get_velocities(mol_idx, replica_idx)
        masses = self.get_property(properties.masses, True, mol_idx)
        return (
            0.5
            * np.sum(masses[None, :, None] * velocities**2, axis=(1, 2))
            / (units.fs**2)
        )

    def get_potential_energy(self, mol_idx: int = 0, replica_idx: int | None = None):
        """Potential energy, (entries,) in eV."""
        key = f"{properties.energy}_system"
        return self.get_property(key, False, mol_idx, replica_idx)

    def get_temperature(self, mol_idx: int = 0, replica_idx: int | None = None):
        """Instantaneous temperature, (entries,) in K, with 3 degrees of freedom per atom."""
        kinetic = self.get_kinetic_energy(mol_idx, replica_idx)
        return 2.0 / (3.0 * units.kB * self.n_atoms[mol_idx]) * kinetic

    def get_volume(self, mol_idx: int = 0, replica_idx: int | None = None):
        """Cell volume, (entries,) in Angstrom^3."""
        cells = self.get_property(properties.cell, False, mol_idx, replica_idx)
        return np.abs(np.linalg.det(cells))

    def get_stress(self, mol_idx: int = 0, replica_idx: int | None = None):
        """Stress, (entries, 3, 3) in eV/Angstrom^3."""
        key = f"{properties.stress}_system"
        return self.get_property(key, False, mol_idx, replica_idx)

    def get_pressure(self, mol_idx: int = 0, replica_idx: int | None = None):
        """Pressure with its kinetic part, (entries,) in bar."""
        kinetic = self.get_kinetic_energy(mol_idx, replica_idx)
        volume = self.get_volume(mol_idx, replica_idx)
        stress = np.einsum("bii->b", self.get_stress(mol_idx, replica_idx)) / 3.0
        return (2.0 / 3.0 * kinetic / volume - stress) / units.bar

    def convert_to_atoms(
        self, mol_idx: int = 0, replica_idx: int | None = None
    ) -> list[Atoms]:
        """The structures of the entries as ase Atoms, wrapped into their cell."""
        positions = self.get_positions(mol_idx, replica_idx)
        numbers = self.get_property(properties.Z, True, mol_idx)
        cells = self.get_property(properties.cell, False, mol_idx, replica_idx)
        if cells is None:
            cells = [None] * self.entries
        structures = []
        for idx in range(self.entries):
            atoms = Atoms(
                numbers, positions[idx], cell=cells[idx], pbc=self.pbc[mol_idx]
            )
            atoms.wrap()
            structures.append(atoms)
        return structures
