"""
This module provides an ASE calculator class for SchNetPack models.

It also offers a general interface to all ASE [#ase1]_ calculation methods, such as
geometry optimisation, normal mode computation and molecular dynamics simulations.

References
----------
.. [#ase1] Larsen, Mortensen, Blomqvist, Castelli, Christensen, Dułak, Friis,
    Groves, Hammer, Hargus: The atomic simulation environment -- a Python
    library for working with atoms.
    Journal of Physics: Condensed Matter, 9, 27. 2017.
"""

import logging
import os
from collections.abc import Callable, Mapping
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md import Langevin, MDLogger, VelocityVerlet
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)
from ase.optimize import QuasiNewton
from ase.vibrations import Vibrations

from schnetpack import properties
from schnetpack.data.loader import _atoms_collate_fn
from schnetpack.model.compile import CompiledPotential
from schnetpack.model.ensemble import NNEnsemble
from schnetpack.model.utils import activate_model_stress
from schnetpack.model_format import load_model
from schnetpack.transform import CastTo32, CastTo64, Transform
from schnetpack.uncertainty import AbsoluteUncertainty, Uncertainty
from schnetpack.units import convert_units

log = logging.getLogger(__name__)

__all__ = [
    "SpkCalculator",
    "AseInterface",
    "AtomsConverter",
    "SpkEnsembleCalculator",
    "atoms_to_batch",
    "batch_to_atoms",
    "AseModel",
]


class AtomsConverterError(Exception):
    pass


class AtomsConverter:
    """
    Convert ASE atoms to SchNetPack input batch format for model prediction.

    """

    def __init__(
        self,
        neighbor_list: Transform | None,
        transforms: Transform | list[Transform] | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        additional_inputs: dict[str, torch.Tensor] | None = None,
    ):
        """
        Args:
            neighbor_list (Transform, None): neighbor list transform. Can be set to None incase
                that the neighbor list is contained in transforms.
            transforms: transforms for manipulating the neighbor lists. This can be either a single transform or a list
                of transforms that will be executed after the neighbor list is calculated. Such transforms may be
                useful, e.g., for filtering out certain neighbors. In case transforms are required before the neighbor
                list is calculated, neighbor_list argument can be set to None and a list of transforms including the
                neighbor list can be passed as transform argument. The transforms will be executed in the order of
                their appearance in the list.
            device (str, torch.device): device on which the model operates (default: cpu).
            dtype (torch.dtype): required data type for the model input (default: torch.float32).
            additional_inputs (dict): additional inputs required for some transforms.
                When setting up the AtomsConverter, those additional inputs will be
                stored to the input batch.
        """

        self.device = device
        self.dtype = dtype
        self.additional_inputs = additional_inputs or {}

        # convert transforms and neighbor_list to list
        transforms = transforms or []
        if type(transforms) is not list:
            transforms = [transforms]
        neighbor_list = [] if neighbor_list is None else [neighbor_list]

        # get transforms and initialize neighbor list
        self.transforms: list[Transform] = neighbor_list + transforms

        # Set numerical precision
        if dtype is torch.float32:
            self.transforms.append(CastTo32())
        elif dtype is torch.float64:
            self.transforms.append(CastTo64())
        else:
            raise AtomsConverterError(f"Unrecognized precision {dtype}")

    def __call__(self, atoms: list[Atoms] or Atoms):
        """

        Args:
            atoms (list or ase.Atoms): list of ASE atoms objects or single ASE atoms object.

        Returns:
            dict[str, torch.Tensor]: input batch for model.
        """

        # check input type and prepare for conversion
        if type(atoms) is list:
            pass
        elif type(atoms) is Atoms:
            atoms = [atoms]
        else:
            raise TypeError(
                f"atoms is type {type(atoms)}, but should be either list or ase.Atoms object"
            )

        inputs_batch = []
        for at_idx, at in enumerate(atoms):
            inputs = _atoms_to_inputs(at, at_idx)

            # add additional inputs (specified in AtomsConverter __init__)
            inputs.update(self.additional_inputs)

            for transform in self.transforms:
                inputs = transform(inputs)
            inputs_batch.append(inputs)

        inputs = _atoms_collate_fn(inputs_batch)

        # Move input batch to device
        inputs = {p: inputs[p].to(self.device) for p in inputs}

        return inputs


def _atoms_to_inputs(atoms: Atoms, idx: int = 0) -> dict[str, torch.Tensor]:
    """The tensors describing a single ase structure, before any transform has run."""
    return {
        properties.n_atoms: torch.tensor([atoms.get_global_number_of_atoms()]),
        properties.Z: torch.from_numpy(atoms.get_atomic_numbers()),
        properties.R: torch.from_numpy(atoms.get_positions()),
        properties.cell: torch.from_numpy(atoms.get_cell().array).view(-1, 3, 3),
        properties.pbc: torch.from_numpy(atoms.get_pbc()).view(-1, 3),
        properties.idx: torch.tensor([idx]),
    }


def atoms_to_batch(
    atoms: list[Atoms] | Atoms,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Turn ase structures into a schnetpack input batch, neighbor lists aside.

    The inverse of :func:`batch_to_atoms`, and what code working on batches of tensors
    needs at its entry: the batch-wise optimizer takes it from here, and its calculator's
    :class:`~schnetpack.dynamics.BatchNeighborList` fills in the neighborhoods on every
    step. Use :class:`AtomsConverter` instead when the batch has to be complete right
    away, e.g. to call a model on it directly.

    Besides the structures the batch holds the masses (``atoms.get_masses()``) and,
    when any of the structures carries momenta, the momenta (``atoms.get_momenta()``,
    zero for a structure without), as molecular dynamics starts from them.

    Args:
        atoms: a list of ase structures, or a single one.
        device: device the batch is placed on.
        dtype: float precision of the batch.

    Returns:
        dict[str, torch.Tensor]: input batch holding positions, atomic numbers, cells,
        pbc, the atom counts, masses and, if given, momenta.
    """
    if isinstance(atoms, Atoms):
        atoms = [atoms]

    cast = CastTo32() if dtype == torch.float32 else CastTo64()
    if dtype not in (torch.float32, torch.float64):
        raise AtomsConverterError(f"Unrecognized precision {dtype}")

    with_momenta = any(at.has("momenta") for at in atoms)
    structures = []
    for at_idx, at in enumerate(atoms):
        inputs = _atoms_to_inputs(at, at_idx)
        inputs[properties.masses] = torch.from_numpy(at.get_masses())
        if with_momenta:
            inputs[properties.momenta] = torch.from_numpy(at.get_momenta())
        structures.append(cast(inputs))
    inputs = _atoms_collate_fn(structures)
    return {key: value.to(device) for key, value in inputs.items()}


def batch_to_atoms(inputs: dict[str, torch.Tensor]) -> list[Atoms]:
    """Turn a schnetpack input batch back into ase structures.

    The inverse of :meth:`AtomsConverter.__call__`, and the one place in schnetpack
    that does this conversion -- code that works on batches of tensors (the batch-wise
    optimizer, for instance) can stay free of ase and call this at its boundary.

    Args:
        inputs: input batch. Only positions, atomic numbers, cells, pbc and the atom
            counts are read, so a batch straight out of an optimizer works; masses
            and momenta too when the batch holds them. Masses are set only where
            they differ from ase's defaults for the elements, so that a file
            written from the structures has no masses column for them.

    Returns:
        list(ase.Atoms): one structure per entry of the batch, in batch order.
    """
    n_atoms = inputs[properties.n_atoms].detach().cpu()
    positions = inputs[properties.R].detach().cpu().numpy()
    atomic_numbers = inputs[properties.Z].detach().cpu().numpy()
    cells = inputs[properties.cell].detach().cpu().numpy().reshape(-1, 3, 3)
    pbc = inputs[properties.pbc].detach().cpu().numpy().reshape(-1, 3)

    masses, momenta = (
        inputs[key].detach().cpu().numpy() if key in inputs else None
        for key in (properties.masses, properties.momenta)
    )

    # split rather than slice by a fixed width, so ragged batches work too
    offsets = np.pad(np.cumsum(n_atoms.numpy()), (1, 0))
    structures = []
    for idx in range(len(n_atoms)):
        atoms_slice = slice(offsets[idx], offsets[idx + 1])
        atoms = Atoms(
            positions=positions[atoms_slice],
            numbers=atomic_numbers[atoms_slice],
            cell=cells[idx],
            pbc=pbc[idx],
        )
        # float32 masses round the defaults by up to 6e-8
        if masses is not None and not np.allclose(
            masses[atoms_slice], atoms.get_masses(), rtol=1e-6, atol=0.0
        ):
            atoms.set_masses(masses[atoms_slice])
        if momenta is not None:
            atoms.set_momenta(momenta[atoms_slice])
        structures.append(atoms)
    return structures


class AseModel(nn.Module):
    """
    An ASE calculator as a model on SchNetPack batches: the energy, forces and, with
    ``stress=True``, the stress of every structure, in eV and Angstrom, from one
    calculation per structure on the structures of :func:`batch_to_atoms`. For a
    reference method such as ORCA as the model of a
    :class:`~schnetpack.dynamics.ForceCalculator` built with ``enable_grad=False``.
    """

    def __init__(self, calculator: Calculator, stress: bool = False):
        """
        Args:
            calculator: the ASE calculator, run on every structure
            stress: also return the stress, for a barostat or a cell relaxation
        """
        super().__init__()
        self.calculator = calculator
        self.stress = stress

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        energy, forces, stress = [], [], []
        for atoms in batch_to_atoms(inputs):
            atoms.calc = self.calculator
            energy.append(atoms.get_potential_energy())
            forces.append(atoms.get_forces())
            if self.stress:
                stress.append(atoms.get_stress(voigt=False))
        like = inputs[properties.R]
        outputs = {
            properties.energy: torch.tensor(energy),
            properties.forces: torch.from_numpy(np.concatenate(forces)),
        }
        if self.stress:
            outputs[properties.stress] = torch.from_numpy(np.stack(stress))
        return {key: value.to(like) for key, value in outputs.items()}


class SpkCalculatorError(Exception):
    pass


class SpkCalculator(Calculator):
    """
    ASE calculator for schnetpack machine learning models.

    """

    energy = "energy"
    forces = "forces"
    stress = "stress"
    implemented_properties = [energy, forces, stress]
    compiled_model = None

    def __init__(
        self,
        model: str | nn.Module,
        neighbor_list: Transform,
        energy_key: str = "energy",
        force_key: str = "forces",
        stress_key: str | None = None,
        energy_unit: str | float = "kcal/mol",
        position_unit: str | float = "Angstrom",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        converter: Callable = AtomsConverter,
        transforms: Transform | list[Transform] | None = None,
        additional_inputs: dict[str, torch.Tensor] | None = None,
        compile_model: bool = False,
        **kwargs,
    ):
        """
        Args:
            model: either path to trained model or model object
            neighbor_list: SchNetPack neighbor list
            energy_key: name of energies in model (default="energy")
            force_key: name of forces in model (default="forces")
            stress_key: name of stress tensor in model. Will not be computed if set to None (default=None)
            energy_unit: energy units used by model (default="kcal/mol")
            position_unit: position units used by model (default="Angstrom")
            device: device used for calculations (default="cpu")
            dtype: select model precision (default=float32)
            converter: converter used to set up input batches
            transforms: transforms for the converter. More information
                can be found in the AtomsConverter docstring.
            additional_inputs: additional inputs required for some transforms in the converter.
            compile_model: run the model as one compiled graph including its
                derivatives (see `schnetpack.model.CompiledPotential`).
        """
        Calculator.__init__(self, **kwargs)

        self.converter = converter(
            neighbor_list=neighbor_list,
            device=device,
            dtype=dtype,
            transforms=transforms,
            additional_inputs=additional_inputs,
        )

        self.energy_key = energy_key
        self.force_key = force_key
        self.stress_key = stress_key

        # Mapping between ASE names and model outputs
        self.property_map = {
            self.energy: energy_key,
            self.forces: force_key,
            self.stress: stress_key,
        }

        self.model = self._load_model(model, device, dtype)
        if compile_model:
            self.compiled_model = CompiledPotential(self.model)

        # set up basic conversion factors
        self.energy_conversion = convert_units(energy_unit, "eV")
        self.position_conversion = convert_units(position_unit, "Angstrom")

        # Unit conversion to default ASE units
        self.property_units = {
            self.energy: self.energy_conversion,
            self.forces: self.energy_conversion / self.position_conversion,
            self.stress: self.energy_conversion / self.position_conversion**3,
        }

        # Container for basic ml model ouputs
        self.model_results = None

    def _load_model(
        self,
        model: str | nn.Module,
        device: str | torch.device,
        dtype: torch.dtype,
    ) -> nn.Module:
        """
        Load an individual model, activate stress computation

        Args:
            model: Either path to model or model object

        Returns:
           AtomisticTask: loaded schnetpack model
        """

        if isinstance(model, str):
            log.info(f"Loading model from {model:s}...")
            model = load_model(model, device=torch.device(device)).to(dtype)

        else:
            log.info("Using instantiated model...")
            model = model.to(device).to(dtype)

        model = model.eval()

        if self.stress_key is not None:
            log.info("Activating stress computation...")
            model = activate_model_stress(model, self.stress_key)

        return model

    def calculate(
        self,
        atoms: Atoms | None = None,
        # properties is just a placeholder and will be ignored
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ):
        """
        Args:
            atoms: ASE atoms object.
            properties: Ignored. Instead, all specified property keys (energy_key, force_key, ...)
                are calculated and stored.
            system_changes: List of changes for ASE.
        """
        # First call original calculator to set atoms attribute
        # (see https://wiki.fysik.dtu.dk/ase/_modules/ase/calculators/calculator.html#Calculator)

        # make a list of all properties available in the model
        if properties is None:
            properties = ["energy"]
        properties = [
            p_key for p_key, p_value in self.property_map.items() if p_value is not None
        ]

        # check if calculation is needed
        if not self.calculation_required(atoms, properties):
            return

        # prepare calculation
        Calculator.calculate(self, atoms)
        model_inputs = self.converter(atoms)

        # calculate properties
        model_results = (self.compiled_model or self.model)(model_inputs)
        results = {}
        # TODO: use index information to slice everything properly

        # reshape to match ase format and do unit conversion
        for prop in properties:
            model_prop = self.property_map[prop]
            if model_prop in model_results:
                if prop == self.energy:
                    # ase calculator should return scalar energy
                    results[prop] = (
                        model_results[model_prop].cpu().data.numpy().item()
                        * self.property_units[prop]
                    )
                elif prop == self.stress:
                    # squeeze stress dimension [1, 3, 3] of spk to [3, 3] of ase
                    results[prop] = (
                        model_results[model_prop].cpu().data.numpy().squeeze()
                        * self.property_units[prop]
                    )
                else:
                    results[prop] = (
                        model_results[model_prop].cpu().data.numpy()
                        * self.property_units[prop]
                    )
            else:
                raise AtomsConverterError(
                    f"'{prop:s}' is not a property of your model. Please "
                    "check the model "
                    "properties!"
                )
        self.results = results


class SpkEnsembleCalculator(SpkCalculator):
    """
    ASE calculator for an ensemble of models.

    The models run as one :class:`~schnetpack.model.NNEnsemble`; energy,
    forces and stress are their mean, in eV and Angstrom. Every
    :class:`~schnetpack.uncertainty.Uncertainty` adds one float to
    ``results``: a single one under ``"uncertainty"``, a mapping
    ``{key: uncertainty}`` each under its key. The uncertainties are computed
    on the converted predictions, as
    :class:`~schnetpack.dynamics.EnsembleCalculator` computes them, so the two
    report the same numbers.
    """

    def __init__(
        self,
        models: list[str] | list[nn.Module],
        neighbor_list: Transform,
        energy_key: str = "energy",
        force_key: str = "forces",
        stress_key: str | None = None,
        energy_unit: str | float = "kcal/mol",
        position_unit: str | float = "Angstrom",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        converter: Callable = AtomsConverter,
        transforms: Transform | list[Transform] | None = None,
        uncertainty: Uncertainty | Mapping[str, Uncertainty] | None = None,
        additional_inputs: dict[str, torch.Tensor] | None = None,
        **kwargs,
    ):
        """
        Args:
            models: path to trained models or list of preloaded model
            neighbor_list: SchNetPack neighbor list
            energy_key: name of energies in model (default="energy")
            force_key: name of forces in model (default="forces")
            stress_key: name of stress tensor in model. Will not be computed if set to None (default=None)
            energy_unit: energy units used by model (default="kcal/mol")
            position_unit: position units used by model (default="Angstrom")
            device: device used for calculations (default="cpu")
            dtype: select model input precision (default=float32)
            converter: converter used to set up input batches
            transforms: transforms for the converter. More information
                can be found in the AtomsConverter docstring.
            uncertainty: one :class:`~schnetpack.uncertainty.Uncertainty`,
                reported under ``"uncertainty"``, or a mapping from results key
                to uncertainty (default:
                :class:`~schnetpack.uncertainty.AbsoluteUncertainty`)
            additional_inputs: Additional arguments for basic ase calculator class
        """
        # Initialize the parent class without loading a model
        Calculator.__init__(self, **kwargs)

        self.neighbor_list = deepcopy(neighbor_list)
        self.device = device
        self.dtype = dtype
        self.converter = converter(
            neighbor_list=neighbor_list,
            device=device,
            dtype=dtype,
            transforms=transforms,
            additional_inputs=additional_inputs,
        )

        self.energy_key = energy_key
        self.force_key = force_key
        self.stress_key = stress_key

        # Mapping between ASE names and model outputs; ASE's names are the
        # canonical ones an Uncertainty reads
        self.property_map = {
            self.energy: energy_key,
            self.forces: force_key,
            self.stress: stress_key,
        }

        # set up basic conversion factors
        self.energy_conversion = convert_units(energy_unit, "eV")
        self.position_conversion = convert_units(position_unit, "Angstrom")

        # Unit conversion to default ASE units
        self.property_units = {
            self.energy: self.energy_conversion,
            self.forces: self.energy_conversion / self.position_conversion,
            self.stress: self.energy_conversion / self.position_conversion**3,
        }

        loaded = nn.ModuleList(
            [
                (
                    model
                    if isinstance(model, nn.Module)
                    else self._load_model(model, device, dtype)
                )
                for model in models
            ]
        )
        self.model = NNEnsemble(
            loaded,
            [key for key in self.property_map.values() if key is not None],
        ).to(dtype=self.dtype, device=self.device)

        if uncertainty is None:
            uncertainty = AbsoluteUncertainty()
        if not isinstance(uncertainty, Mapping):
            uncertainty = {"uncertainty": uncertainty}
        for key, fn in uncertainty.items():
            if not isinstance(fn, Uncertainty):
                raise TypeError(f"{key!r}: {type(fn).__name__} is not an Uncertainty")
            if key in self.property_map:
                raise ValueError(f"uncertainty key {key!r} would overwrite {key!r}")
        self.uncertainty = dict(uncertainty)

    def calculate(
        self,
        atoms: Atoms | None = None,
        # properties is just a placeholder and will be ignored
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ):
        properties = [
            p_key for p_key, p_value in self.property_map.items() if p_value is not None
        ]

        # check if calculation is needed
        if not self.calculation_required(atoms, properties):
            return

        # prepare calculation
        Calculator.calculate(self, atoms)
        model_inputs = self.converter(atoms)

        try:
            stacked = self.model(model_inputs)
        except KeyError as error:
            raise AtomsConverterError(
                f"{error}. Please check the model properties!"
            ) from error

        # converted before the ensemble is reduced, so the mean and the
        # uncertainty both come out in ase units; energy and stress get back the
        # structure axis of one that the uncertainties reduce over
        predictions = {}
        for prop in properties:
            value = stacked[self.property_map[prop]].detach().cpu()
            value = value * self.property_units[prop]
            n_models = value.shape[0]
            if prop == self.energy:
                value = value.reshape(n_models, 1)
            elif prop == self.stress:
                value = value.reshape(n_models, 1, 3, 3)
            predictions[prop] = value

        # Compute average values, in the shapes ase expects of a calculator
        self.results = {}
        for prop, value in predictions.items():
            mean = value.mean(dim=0).numpy()
            if prop == self.energy:
                mean = mean.item()
            elif prop == self.stress:
                mean = mean.squeeze()
            self.results[prop] = mean

        for key, fn in self.uncertainty.items():
            self.results[key] = fn(predictions).item()

    def get_uncertainty(self, atoms, key: str = "uncertainty") -> float:
        """
        Ensure calculation is up to date and return one uncertainty.

        Args:
            atoms: structure to evaluate
            key: results key of the uncertainty
        """
        self.calculate(atoms)
        return self.results[key]


class AseInterface:
    """
    Interface for ASE calculations (optimization and molecular dynamics)
    """

    def __init__(
        self,
        molecule_path: str,
        working_dir: str,
        model_file: str,
        neighbor_list: Transform,
        energy_key: str = "energy",
        force_key: str = "forces",
        stress_key: str | None = None,
        energy_unit: str | float = "kcal/mol",
        position_unit: str | float = "Angstrom",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        converter: AtomsConverter = AtomsConverter,
        optimizer_class: type = QuasiNewton,
        fixed_atoms: list[int] | None = None,
        transforms: Transform | list[Transform] | None = None,
        additional_inputs: dict[str, torch.Tensor] | None = None,
    ):
        """
        Args:
            molecule_path: Path to initial geometry
            working_dir: Path to directory where files should be stored
            model_file: path to trained model
            neighbor_list: SchNetPack neighbor list
            energy_key: name of energies in model (default="energy")
            force_key: name of forces in model (default="forces")
            stress_key: name of stress tensor in model. Will not be computed if set to None (default=None)
            energy_unit: energy units used by model (default="kcal/mol")
            position_unit: position units used by model (default="Angstrom")
            device: device used for calculations (default="cpu")
            dtype: select model precision (default=float32)
            converter: converter used to set up input batches
            optimizer_class: ASE optimizer used for structure relaxation.
            fixed_atoms: list of indices corresponding to atoms with positions fixed in space.
            transforms: transforms for the converter. More information
                can be found in the AtomsConverter docstring.
            additional_inputs: additional inputs required for some transforms in the converter.
        """
        # Setup directory
        self.working_dir = working_dir
        if not os.path.exists(self.working_dir):
            os.makedirs(self.working_dir)

        # Load the molecule
        self.molecule = read(molecule_path)

        # Apply position constraints
        if fixed_atoms:
            c = FixAtoms(fixed_atoms)
            self.molecule.set_constraint(constraint=c)

        # Set up optimizer
        self.optimizer_class = optimizer_class

        # Set up calculator
        calculator = SpkCalculator(
            model=model_file,
            neighbor_list=neighbor_list,
            energy_key=energy_key,
            force_key=force_key,
            stress_key=stress_key,
            energy_unit=energy_unit,
            position_unit=position_unit,
            device=device,
            dtype=dtype,
            converter=converter,
            transforms=transforms,
            additional_inputs=additional_inputs,
        )

        self.molecule.set_calculator(calculator)

        self.dynamics = None

    def save_molecule(self, name: str, file_format: str = "xyz", append: bool = False):
        """
        Save the current molecular geometry.

        Args:
            name: Name of save-file.
            file_format: Format to store geometry (default xyz).
            append: If set to true, geometry is added to end of file (default False).
        """
        molecule_path = os.path.join(self.working_dir, f"{name:s}.{file_format:s}")
        write(molecule_path, self.molecule, format=file_format, append=append)

    def calculate_single_point(self):
        """
        Perform a single point computation of the energies and forces and
        store them to the working directory. The format used is the extended
        xyz format. This functionality is mainly intended to be used for
        interfaces.
        """
        energy = self.molecule.get_potential_energy()
        forces = self.molecule.get_forces()
        self.molecule.energy = energy
        self.molecule.forces = forces

        self.save_molecule("single_point", file_format="xyz")

    def init_md(
        self,
        name: str,
        time_step: float = 0.5,
        temp_init: float = 300,
        temp_bath: float | None = None,
        reset: bool = False,
        interval: int = 1,
    ):
        """
        Initialize an ase molecular dynamics trajectory. The logfile needs to
        be specifies, so that old trajectories are not overwritten. This
        functionality can be used to subsequently carry out equilibration and
        production.

        Args:
            name: Basic name of logfile and trajectory
            time_step: Time step in fs (default=0.5)
            temp_init: Initial temperature of the system in K (default is 300)
            temp_bath: Carry out Langevin NVT dynamics at the specified
                temperature. If set to None, NVE dynamics are performed
                instead (default=None)
            reset: Whether dynamics should be restarted with new initial
                conditions (default=False)
            interval: Data is stored every interval steps (default=1)
        """

        # If a previous dynamics run has been performed, don't reinitialize
        # velocities unless explicitly requested via restart=True
        if self.dynamics is None or reset:
            self._init_velocities(temp_init=temp_init)

        # Set up dynamics
        if temp_bath is None:
            self.dynamics = VelocityVerlet(self.molecule, time_step * units.fs)
        else:
            self.dynamics = Langevin(
                self.molecule,
                time_step * units.fs,
                temp_bath * units.kB,
                1.0 / (100.0 * units.fs),
            )

        # Create monitors for logfile and a trajectory file
        logfile = os.path.join(self.working_dir, f"{name:s}.log")
        trajfile = os.path.join(self.working_dir, f"{name:s}.traj")
        logger = MDLogger(
            self.dynamics,
            self.molecule,
            logfile,
            stress=False,
            peratom=False,
            header=True,
            mode="a",
        )
        trajectory = Trajectory(trajfile, "w", self.molecule)

        # Attach monitors to trajectory
        self.dynamics.attach(logger, interval=interval)
        self.dynamics.attach(trajectory.write, interval=interval)

    def _init_velocities(
        self,
        temp_init: float = 300,
        remove_translation: bool = True,
        remove_rotation: bool = True,
    ):
        """
        Initialize velocities for molecular dynamics

        Args:
            temp_init: Initial temperature in Kelvin (default 300)
            remove_translation: Remove translation components of velocity (default True)
            remove_rotation: Remove rotation components of velocity (default True)
        """
        MaxwellBoltzmannDistribution(self.molecule, temp_init * units.kB)
        if remove_translation:
            Stationary(self.molecule)
        if remove_rotation:
            ZeroRotation(self.molecule)

    def run_md(self, steps: int):
        """
        Perform a molecular dynamics simulation using the settings specified
        upon initializing the class.

        Args:
            steps: Number of simulation steps performed
        """
        if not self.dynamics:
            raise AttributeError(
                "Dynamics need to be initialized using the 'setup_md' function"
            )

        self.dynamics.run(steps)

    def optimize(self, fmax: float = 1.0e-2, steps: int = 1000):
        """
        Optimize a molecular geometry using the Quasi Newton optimizer in ase
        (BFGS + line search)

        Args:
            fmax: Maximum residual force change (default 1.e-2)
            steps: Maximum number of steps (default 1000)
        """
        name = "optimization"
        optimize_file = os.path.join(self.working_dir, name)
        optimizer = self.optimizer_class(
            self.molecule,
            trajectory=f"{optimize_file:s}.traj",
            restart=f"{optimize_file:s}.pkl",
        )
        optimizer.run(fmax, steps)

        # Save final geometry in xyz format
        self.save_molecule(name, file_format="extxyz")

    def compute_normal_modes(self, write_jmol: bool = True):
        """
        Use ase calculator to compute numerical frequencies for the molecule

        Args:
            write_jmol: Write frequencies to input file for visualization in jmol (default=True)
        """
        freq_file = os.path.join(self.working_dir, "normal_modes")

        # Compute frequencies
        frequencies = Vibrations(self.molecule, name=freq_file)
        frequencies.run()

        # Print a summary
        frequencies.summary()

        # Write jmol file if requested
        if write_jmol:
            frequencies.write_jmol()
