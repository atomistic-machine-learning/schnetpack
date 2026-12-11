import logging
import os
import shutil
import tarfile
import tempfile
from collections.abc import Iterator
from typing import Any

import numpy as np
from ase import Atoms
from tqdm import tqdm

from schnetpack.data.atoms import AtomsDataError, DownloadableASEAtomsData
from schnetpack.datasets.qm7x import download_and_check
from schnetpack.transform.base import Transform

__all__ = ["GEOMDrugs"]


def iter_msgpack_molecules(tar_path: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """
    Iterate over the (SMILES, molecule) pairs of a GEOM ``*_crude.msgpack.tar.gz``
    archive.

    The MessagePack file is a sequence of maps from SMILES to molecule. It is read
    from the compressed archive one molecule at a time, so neither the unpacked
    file (64 GB for the drug-like molecules) nor a whole map has to fit on disk
    or into memory.

    Args:
        tar_path: path to the archive, whose first member is the MessagePack file.
    """
    try:
        import msgpack
    except ImportError as e:
        raise ImportError("To build a GEOM dataset, install `msgpack`.") from e

    with tarfile.open(tar_path, "r|gz") as tar:
        # max_buffer_size=0: no limit below 2 GB; the default of 100 MB is close
        # to the size of the molecules with the most conformers
        unpacker = msgpack.Unpacker(tar.extractfile(tar.next()), max_buffer_size=0)
        while True:
            try:
                n_molecules = unpacker.read_map_header()
            except msgpack.OutOfData:
                return
            for _ in range(n_molecules):
                smiles = unpacker.unpack()
                yield smiles, unpacker.unpack()


class GEOMDrugs(DownloadableASEAtomsData):
    """
    Conformers of the drug-like molecules of the GEOM dataset: 304,466
    molecules with 44.4 atoms on average and 181 at most, each with the conformer
    ensemble that CREST found with GFN2-xTB (about 100 conformers per molecule).
    GEOM-Drugs [#geom_1]_ is a common benchmark of 3D molecule generation,
    usually with the 30 lowest-energy conformers of each molecule
    (`num_conformers=30`).

    The conformers of a molecule follow each other, sorted by energy. Stored
    properties:

    - `energy`: GFN2-xTB total energy in Hartree.
    - `relative_energy`: energy above the molecule's lowest conformer in kcal/mol.
    - `boltzmann_weight`: statistical weight of the conformer in its ensemble at
      298.15 K, over all conformers of the molecule (also the ones not kept).

    Each system carries the SMILES of its molecule (`smiles`) and the id of the
    conformer in GEOM (`geom_id`) as metadata. Conformers of one molecule are
    near-duplicates for most purposes, so split by molecule:
    `schnetpack.data.GroupSplit(splitting_key="molecule_idx")`.

    Building the database needs the package `msgpack`. The raw archive [#geom_2]_
    has 43 GB.

    References:

    .. [#geom_1] Axelrod, Gómez-Bombarelli. GEOM, energy-annotated molecular
       conformations for property prediction and molecular generation.
       Scientific Data 9, 185 (2022).
    .. [#geom_2] `GEOM on the Harvard Dataverse
       <https://doi.org/10.7910/DVN/JNGTDF>`_
    """

    # properties
    energy = "energy"
    relative_energy = "relative_energy"
    boltzmann_weight = "boltzmann_weight"

    # metadata
    Smiles = "smiles"
    GeomId = "geom_id"
    # key of the integer molecule index in metadata["groups_ids"], for GroupSplit
    MoleculeIdx = "molecule_idx"

    url = "https://dataverse.harvard.edu/api/access/datafile/4360331"
    tar_file = "drugs_crude.msgpack.tar.gz"
    tar_md5 = "7778e84c50b7cde755cca670d1f75091"

    def __init__(
        self,
        datapath: str,
        num_conformers: int | None = None,
        raw_data_path: str | None = None,
        load_properties: list[str] | None = None,
        transforms: list[Transform] | None = None,
        train_transforms: list[Transform] | None = None,
        val_transforms: list[Transform] | None = None,
        test_transforms: list[Transform] | None = None,
        subset_idx: list[int] | None = None,
        property_units: dict[str, str] | None = None,
        distance_unit: str | None = None,
        **kwargs,
    ):
        """
        Args:
            datapath: path to dataset
            num_conformers: keep only this many lowest-energy conformers of each
                molecule. If None, all conformers are kept.
            raw_data_path: directory for the downloaded archive (43 GB), which is
                kept there and reused if its checksum matches. If None, it is
                downloaded to a temporary directory next to `datapath` and
                deleted after parsing.
            load_properties: subset of properties to load
            transforms: transform applied to each system separately before batching
            train_transforms: overrides transform_fn for training
            val_transforms: overrides transform_fn for validation
            test_transforms: overrides transform_fn for testing
            subset_idx: indices of the subset to load
            property_units: dictionary from property to corresponding unit as a string (eV, kcal/mol, ...)
            distance_unit: unit of the atom positions and cell as a string (Ang, Bohr, ...)
        """
        self.num_conformers = num_conformers
        self.raw_data_path = raw_data_path

        self.distance_unit = "Ang"
        self.property_units = self._native_property_units()

        super().__init__(
            datapath=datapath,
            load_properties=load_properties,
            transforms=transforms,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_transforms=test_transforms,
            subset_idx=subset_idx,
            property_units=property_units,
            distance_unit=distance_unit,
            **kwargs,
        )

    @staticmethod
    def _native_property_units() -> dict[str, str]:
        return {
            GEOMDrugs.energy: "Ha",
            GEOMDrugs.relative_energy: "kcal/mol",
            GEOMDrugs.boltzmann_weight: "None",
        }

    def _check_db(self) -> None:
        """
        Ensure the database was built with the requested `num_conformers`.
        """
        super()._check_db()
        stored = self.metadata["num_conformers"]
        if stored != self.num_conformers:
            raise AtomsDataError(
                f"The dataset at {self.datapath} was built with "
                f"num_conformers={stored}, not {self.num_conformers}. Choose a "
                f"different location to rebuild it or set `num_conformers={stored}`."
            )

    def download(self) -> None:
        """
        Download the GEOM-Drugs archive and write its conformers to the ASE DB.
        """
        # The archive has 43 GB, too large for /tmp on many machines.
        raw_dir = self.raw_data_path or tempfile.mkdtemp(
            "geom_drugs", dir=os.path.dirname(os.path.abspath(self.datapath))
        )
        try:
            os.makedirs(raw_dir, exist_ok=True)
            tar_path = os.path.join(raw_dir, self.tar_file)
            download_and_check(self.url, tar_path, self.tar_md5)
            self._parse_data(tar_path)
        finally:
            if self.raw_data_path is None:
                shutil.rmtree(raw_dir, ignore_errors=True)

    def _parse_data(self, tar_path: str, write_every: int = 10000) -> None:
        """
        Parse the archive (SMILES -> molecule with its conformers) and add the
        conformers to the dataset.
        """
        atoms_list = []
        property_list = []
        atoms_metadata_list = []
        molecule_idx = []

        logging.info("Parsing GEOM-Drugs and writing it to the db ...")
        molecules = tqdm(
            iter_msgpack_molecules(tar_path), desc="GEOM-Drugs", unit=" molecules"
        )
        for idx, (smiles, molecule) in enumerate(molecules):
            # the file does not keep the conformers in the order of their energy
            conformers = sorted(molecule["conformers"], key=lambda c: c["totalenergy"])
            for conformer in conformers[: self.num_conformers]:
                # one row per atom: atomic number, x, y, z
                xyz = np.array(conformer["xyz"], dtype=np.float64)
                atoms_list.append(
                    Atoms(numbers=xyz[:, 0].astype(int), positions=xyz[:, 1:])
                )
                property_list.append(
                    {
                        GEOMDrugs.energy: np.array(
                            [conformer["totalenergy"]], dtype=np.float64
                        ),
                        GEOMDrugs.relative_energy: np.array(
                            [conformer["relativeenergy"]], dtype=np.float64
                        ),
                        GEOMDrugs.boltzmann_weight: np.array(
                            [conformer["boltzmannweight"]], dtype=np.float64
                        ),
                    }
                )
                atoms_metadata_list.append(
                    {GEOMDrugs.Smiles: smiles, GEOMDrugs.GeomId: conformer["geom_id"]}
                )
                molecule_idx.append(idx)

            if len(atoms_list) >= write_every:
                self.add_systems(property_list, atoms_list, atoms_metadata_list)
                atoms_list, property_list, atoms_metadata_list = [], [], []

        if atoms_list:
            self.add_systems(property_list, atoms_list, atoms_metadata_list)

        self.update_metadata(
            num_conformers=self.num_conformers,
            groups_ids={GEOMDrugs.MoleculeIdx: molecule_idx},
        )
        logging.info("Done.")
