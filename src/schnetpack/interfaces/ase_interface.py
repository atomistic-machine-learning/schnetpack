"""
SchNetPack models as ASE [#ase1]_ calculators, and conversion between ASE atoms and
SchNetPack batches. With :class:`SpkCalculator` attached, every ASE method runs on a
model: geometry optimisation, normal modes, molecular dynamics.

References
----------
.. [#ase1] Larsen, Mortensen, Blomqvist, Castelli, Christensen, Dułak, Friis,
    Groves, Hammer, Hargus: The atomic simulation environment -- a Python
    library for working with atoms.
    Journal of Physics: Condensed Matter, 9, 27. 2017.
"""

import logging
from collections.abc import Callable, Mapping

import numpy as np
import torch
import torch.nn as nn
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from schnetpack import properties
from schnetpack.data.loader import _atoms_collate_fn
from schnetpack.model.compile import CompiledPotential
from schnetpack.model.ensemble import NNEnsemble
from schnetpack.model.utils import activate_model_stress
from schnetpack.model_format import load_model
from schnetpack.transform import CastTo32, CastTo64, Transform
from schnetpack.uncertainty import AbsoluteUncertainty, Uncertainty
from schnetpack.units import convert_units
from schnetpack.utils import as_dtype

log = logging.getLogger(__name__)

__all__ = [
    "SpkCalculator",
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
        dtype: torch.dtype | str = torch.float32,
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
            dtype (torch.dtype, str): required data type for the model input, or
                its name, e.g. "float64" (default: torch.float32).
            additional_inputs (dict): additional inputs required for some transforms.
                When setting up the AtomsConverter, those additional inputs will be
                stored to the input batch.
        """

        dtype = as_dtype(dtype)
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
    dtype: torch.dtype | str = torch.float32,
) -> dict[str, torch.Tensor]:
    """Turn ase structures into a schnetpack input batch, neighbor lists aside.

    The inverse of :func:`batch_to_atoms`, and what code working on batches of tensors
    needs at its entry: the batch-wise optimizer takes it from here, and its calculator's
    :class:`~schnetpack.dynamics.BatchNeighborList` fills in the neighborhoods on every
    step. Use :class:`AtomsConverter` instead when the batch has to be complete right
    away, e.g. to call a model on it directly.

    Besides the structures the batch holds the masses (``atoms.get_masses()``) and,
    when any of the structures carries momenta, the momenta (``atoms.get_momenta()``,
    zero for a structure without), as molecular dynamics starts from them. When any
    structure carries ase's ``FixAtoms`` constraint, it holds ``properties.fixed_atoms``,
    so molecular dynamics and the optimizers keep those atoms in place, e.g. the bottom
    layers of a slab. Other ase constraints are not read.

    Args:
        atoms: a list of ase structures, or a single one.
        device: device the batch is placed on.
        dtype: float precision of the batch, or its name, e.g. "float64".

    Returns:
        dict[str, torch.Tensor]: input batch holding positions, atomic numbers, cells,
        pbc, the atom counts, masses and, if given, momenta and fixed atoms.
    """
    if isinstance(atoms, Atoms):
        atoms = [atoms]

    dtype = as_dtype(dtype)
    cast = CastTo32() if dtype == torch.float32 else CastTo64()
    if dtype not in (torch.float32, torch.float64):
        raise AtomsConverterError(f"Unrecognized precision {dtype}")

    with_momenta = any(at.has("momenta") for at in atoms)
    with_fixed = any(isinstance(c, FixAtoms) for at in atoms for c in at.constraints)
    structures = []
    for at_idx, at in enumerate(atoms):
        inputs = _atoms_to_inputs(at, at_idx)
        inputs[properties.masses] = torch.from_numpy(at.get_masses())
        if with_momenta:
            inputs[properties.momenta] = torch.from_numpy(at.get_momenta())
        if with_fixed:
            fixed = np.zeros(len(at), dtype=bool)
            for c in at.constraints:
                if isinstance(c, FixAtoms):
                    fixed[c.get_indices()] = True
            inputs[properties.fixed_atoms] = torch.from_numpy(fixed)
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
            counts are read, so a batch straight out of an optimizer works; masses,
            momenta and fixed atoms (as ``FixAtoms``) too when the batch holds them. Masses are set only where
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

    masses, momenta, fixed = (
        inputs[key].detach().cpu().numpy() if key in inputs else None
        for key in (properties.masses, properties.momenta, properties.fixed_atoms)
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
        if fixed is not None and fixed[atoms_slice].any():
            atoms.set_constraint(FixAtoms(mask=fixed[atoms_slice]))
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
        dtype: torch.dtype | str = torch.float32,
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
            stress_key: name of stress tensor in model. Will not be computed if set to None (default=None).
                A model without this output is made to compute it.
            energy_unit: energy units used by model (default="kcal/mol"); set it,
                since the default is not eV
            position_unit: position units used by model (default="Angstrom"); the
                positions and the cell are converted to it before the neighbor
                list, whose cutoff is in this unit too
            device: device used for calculations (default="cpu")
            dtype: select model precision, or its name, e.g. "float64"
                (default=float32); geometry optimization and normal modes need
                torch.float64
            converter: converter used to set up input batches
            transforms: transforms for the converter. More information
                can be found in the AtomsConverter docstring.
            additional_inputs: additional inputs required for some transforms in the converter.
            compile_model: run the model as one compiled graph including its
                derivatives (see `schnetpack.model.CompiledPotential`).
        """
        Calculator.__init__(self, **kwargs)
        dtype = as_dtype(dtype)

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

    def _model_inputs(self, atoms: Atoms) -> dict[str, torch.Tensor]:
        """The converter's batch of ``atoms`` with the positions and the cell in
        the model's length unit, scaled before the converter's neighbor list runs."""
        if self.position_conversion != 1.0:
            atoms = atoms.copy()
            atoms.set_positions(atoms.get_positions() / self.position_conversion)
            atoms.set_cell(atoms.cell.array / self.position_conversion)
        return self.converter(atoms)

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
        properties = [
            p_key for p_key, p_value in self.property_map.items() if p_value is not None
        ]

        # check if calculation is needed
        if not self.calculation_required(atoms, properties):
            return

        # prepare calculation
        Calculator.calculate(self, atoms)
        model_inputs = self._model_inputs(atoms)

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
        dtype: torch.dtype | str = torch.float32,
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
            position_unit: position units used by model (default="Angstrom"); the
                positions and the cell are converted to it before the neighbor
                list, whose cutoff is in this unit too
            device: device used for calculations (default="cpu")
            dtype: select model input precision, or its name, e.g. "float64"
                (default=float32)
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

        self.device = device
        self.dtype = dtype = as_dtype(dtype)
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
        model_inputs = self._model_inputs(atoms)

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
