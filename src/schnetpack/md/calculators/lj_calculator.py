from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from schnetpack.md.neighborlist_md import NeighborListMD


from schnetpack.model.lennard_jones import LJModel

from .schnetpack_calculator import SchNetPackCalculator

__all__ = ["LJCalculator", "LJModel"]


class LJCalculator(SchNetPackCalculator):
    """
    Lennard Jones potential calculator. Primarily used for testing barostats and thermostats.

    Args:
        r_equilibrium (float): equilibrium distance in position units
        well_depth (float): depth of the Lennard-Jones potential in energy units.
        force_key (str): String indicating the entry corresponding to the molecular forces
        energy_unit (float, float): Conversion factor converting the energies returned by the used model back to
                                     internal MD units.
        position_unit (float, float): Conversion factor for converting the system positions to the units required by
                                       the model.
        neighbor_list (schnetpack.md.neighbor_list.MDNeighborList): Neighbor list object for determining which
                                                                    interatomic distances should be computed.
        energy_key (str, optional): If provided, label is used to store the energies returned by the model to the
                                      system.
        stress_key (str, optional): If provided, label is used to store the stress returned by the model to the
                                      system (required for constant pressure simulations).
        property_conversion (dict(float)): Optional dictionary of conversion factors for other properties predicted by
                                           the model. Only changes the units used for logging the various outputs.
        healing_length (float): Healing length used for the cutoff potential.
    """

    def __init__(
        self,
        r_equilibrium: float,
        well_depth: float,
        force_key: str,
        energy_unit: str | float,
        position_unit: str | float,
        neighbor_list: NeighborListMD,
        energy_key: str | None = None,
        stress_key: str | None = None,
        property_conversion: dict[str, str | float] | None = None,
        healing_length: float = 3.0,
    ):
        if property_conversion is None:
            property_conversion = {}
        model = LJModel(
            r_equilibrium=r_equilibrium,
            well_depth=well_depth,
            cutoff=neighbor_list.cutoff,
            healing_length=healing_length,
            calc_forces=True,
            calc_stress=(stress_key is not None),
            energy_key=energy_key,
            force_key=force_key,
            stress_key=stress_key,
        )

        super().__init__(
            model,
            force_key=force_key,
            energy_unit=energy_unit,
            position_unit=position_unit,
            neighbor_list=neighbor_list,
            energy_key=energy_key,
            stress_key=stress_key,
            property_conversion=property_conversion,
        )

    def _prepare_model(self, model_file: LJModel):
        """
        Dummy routine, since no model has to be loaded.

        Args:
            model_file (LJModel): Initialized Lennard-Jones model.

        Returns:
            LJModel: input model.
        """
        return model_file
