import re

from ase import units as aseunits

__all__ = ["convert_units"]


def _conversion_factor_ase(unit: str):
    """Get units by string and convert to ase unit system. 'a0' (QM9's Bohr
    radius) is Bohr."""
    if unit == "A":
        raise Warning(
            "The unit string 'A' specifies Ampere. For Angstrom, please use 'Ang' or 'Angstrom'."
        )
    unit = "Bohr" if unit == "a0" else unit
    if not isinstance(getattr(aseunits, unit, None), float):
        raise ValueError(f"unknown unit {unit!r}: ase.units has no such unit")
    return getattr(aseunits, unit)


def _parse_unit(unit, conversion_factor=_conversion_factor_ase):
    if type(unit) is str:
        # If a string is given, split into parts.
        parts = re.split(r"(\W)", unit)

        conversion = 1.0
        divide = False
        for part in parts:
            if part == "/":
                divide = True
            elif part == "" or part == " ":
                pass
            else:
                p = conversion_factor(part)
                if divide:
                    conversion /= p
                    divide = False
                else:
                    conversion *= p
        return conversion
    else:
        # If unit is given as number, return number
        return unit


def convert_units(src_unit: str | float, tgt_unit: str | float):
    """Return conversion factor for given units"""
    return _parse_unit(src_unit) / _parse_unit(tgt_unit)
