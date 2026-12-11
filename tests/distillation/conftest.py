"""Fixtures shared by the knowledge-distillation tests: small batches of molecules."""

import numpy as np
import pytest
import torch
from ase.build import molecule

import schnetpack as spk
from schnetpack import properties
from schnetpack.data import ASEAtomsData
from schnetpack.dynamics import BatchNeighborList
from schnetpack.interfaces.ase_interface import atoms_to_batch
from schnetpack.lightning import AtomsDataModule
from schnetpack.transform import AddOffsets, CastTo32, CastTo64, MatScipyNeighborList

CUTOFF = 5.0
#: the molecules of make_datamodule, in turn
MOLECULES = ("CH4", "H2O", "C2H6", "NH3")


def with_neighbors(batch, cutoff=CUTOFF):
    """``batch`` with the neighbor list a data pipeline would have given it."""
    neighbor_list = BatchNeighborList(
        MatScipyNeighborList(cutoff=cutoff), cutoff_skin=0.0
    )
    return {**batch, **neighbor_list.neighbors(batch)}


def absolute_energy(teacher, batch, targets):
    """The teacher's absolute energy in float64: its energy target plus the
    offsets it is relative to, in the student's unit."""
    offsets = teacher.energy_offsets()[batch[properties.Z]]
    energy = targets[properties.teacher_energy].double()
    return energy.index_add(0, batch[properties.idx_m], offsets)


def molecules_batch(dtype=torch.float32):
    """Three rattled molecules of different sizes; the same batch on every call."""
    atoms = [molecule("CH4"), molecule("H2O"), molecule("C2H6")]
    for seed, structure in enumerate(atoms):
        structure.rattle(0.05, seed=seed)
    return with_neighbors(atoms_to_batch(atoms, dtype=dtype))


@pytest.fixture
def batch():
    return molecules_batch()


def make_datamodule(
    tmp_path,
    load_properties=(),
    energy=lambda atoms: 0.0,
    molecules=MOLECULES,
    transforms=None,
    forces=None,
    atomrefs=None,
    **kwargs,
):
    """Twelve rattled molecules, ``molecules`` in turn, each with an energy label
    ``energy(atoms)`` in eV, loaded only if asked; with ``forces``, also force
    labels ``forces(atoms)`` in eV/Å. ``atomrefs`` are stored with the dataset.

    The first eight are the training split, the next two validation, the last
    two test. The pipeline builds one neighbor list, 1 Å beyond the cutoff both
    models prune it to, unless ``transforms`` replaces it. ``kwargs`` go to the
    datamodule.
    """
    datapath = str(tmp_path / "structures.db")
    units = {"energy": "eV"} if forces is None else {"energy": "eV", "forces": "eV/Ang"}
    db = ASEAtomsData.create(
        datapath, distance_unit="Ang", property_unit_dict=units, atomrefs=atomrefs
    )
    atoms_list = []
    for seed in range(12):
        structure = molecule(molecules[seed % len(molecules)])
        structure.rattle(0.05, seed=seed)
        atoms_list.append(structure)
    labels = []
    for atoms in atoms_list:
        label = {"energy": np.array([energy(atoms)])}
        if forces is not None:
            label["forces"] = np.asarray(forces(atoms))
        labels.append(label)
    db.add_systems(labels, atoms_list)
    split_file = str(tmp_path / "split.npz")
    np.savez(
        split_file,
        train_idx=np.arange(8),
        val_idx=np.arange(8, 10),
        test_idx=np.arange(10, 12),
    )
    if transforms is None:
        transforms = [MatScipyNeighborList(cutoff=CUTOFF + 1.0), CastTo32()]
    dataset = ASEAtomsData(
        datapath, load_properties=list(load_properties), transforms=transforms
    )
    return AtomsDataModule(
        dataset,
        batch_size=4,
        num_train=8,
        num_val=2,
        num_test=2,
        split_file=split_file,
        num_workers=0,
        **kwargs,
    )


def make_nnp(
    seed=0,
    energy_mean=None,
    n_atom_basis=16,
    filter_cutoff=None,
    energy_key=properties.energy,
    force_key=properties.forces,
    atomrefs=False,
):
    """A small SchNet potential.

    ``energy_mean`` (per atom) makes its ``AddOffsets`` add that offset; without
    it the offsets are left for ``initialize_transforms`` to fill in. With
    ``atomrefs`` it adds atomrefs instead of the mean, to be estimated there. With
    ``filter_cutoff`` it prunes a longer neighbor list to that cutoff, as a
    student sharing its list with a teacher of larger cutoff does. The weights
    depend on ``seed`` alone, not on the output keys.
    """
    torch.manual_seed(seed)
    representation = spk.model.SchNet(
        n_atom_basis=n_atom_basis,
        n_interactions=2,
        radial_basis=spk.nn.GaussianRBF(n_rbf=10, cutoff=CUTOFF),
        cutoff_fn=spk.nn.CosineCutoff(CUTOFF),
    )
    property_mean = None if energy_mean is None else torch.tensor([energy_mean])
    postprocessors = [CastTo64()]
    postprocessors.append(
        AddOffsets(
            energy_key,
            # a mean after estimated atomrefs is refused
            add_mean=not atomrefs or energy_mean is not None,
            add_atomrefs=atomrefs,
            property_mean=property_mean,
            estimate_atomref=atomrefs,
        )
    )
    input_modules = [spk.model.PairwiseDistances()]
    if filter_cutoff is not None:
        input_modules.append(spk.model.FilterShortRange(filter_cutoff))
    return spk.model.NeuralNetworkPotential(
        representation=representation,
        input_modules=input_modules,
        output_modules=[
            spk.model.Atomwise(n_in=n_atom_basis, output_key=energy_key),
            spk.model.Forces(energy_key=energy_key, force_key=force_key),
        ],
        postprocessors=postprocessors,
    )


def make_direct_nnp(seed=0, n_atom_basis=16):
    """A small PaiNN potential that predicts its forces directly, not as
    -dE/dR: they need no ``Forces`` module and have no energy behind them."""
    torch.manual_seed(seed)
    representation = spk.model.PaiNN(
        n_atom_basis=n_atom_basis,
        n_interactions=2,
        radial_basis=spk.nn.GaussianRBF(n_rbf=10, cutoff=CUTOFF),
        cutoff_fn=spk.nn.CosineCutoff(CUTOFF),
    )
    return spk.model.NeuralNetworkPotential(
        representation=representation,
        input_modules=[spk.model.PairwiseDistances()],
        output_modules=[
            spk.model.Atomwise(n_in=n_atom_basis, output_key=properties.energy),
            spk.model.AtomwiseVector(n_in=n_atom_basis, output_key=properties.forces),
        ],
    )


def with_dropout(model, p=0.5):
    """``model`` with dropout behind its energy head, so that train mode
    changes its energies."""
    head = model.output_modules[0]
    head.outnet = torch.nn.Sequential(head.outnet, torch.nn.Dropout(p))
    return model


def force_jacobian(model, batch):
    """``dF/dR`` of ``model`` on ``batch``, shape ``(n_atoms * 3, n_atoms * 3)``,
    in float64."""
    model = model.double()
    batch = {
        key: value.double() if value.is_floating_point() else value
        for key, value in batch.items()
    }

    def forces(positions):
        return model({**batch, properties.R: positions})[properties.forces].flatten()

    jacobian = torch.autograd.functional.jacobian(forces, batch[properties.R])
    return jacobian.reshape(jacobian.shape[0], -1)


@pytest.fixture
def teacher_model():
    return make_nnp(seed=1, energy_mean=-3.0, atomrefs=True)


@pytest.fixture
def teacher_path(tmp_path, teacher_model):
    path = tmp_path / "teacher.pt"
    torch.save(teacher_model, path)
    return str(path)


@pytest.fixture(scope="session")
def fake_mace_path(tmp_path_factory):
    """MACE's stand-in, exported once: an export takes seconds."""
    from schnetpack.interfaces.mace_interface import export_mace

    from ..mace.fakes import FakeMace

    return export_mace(FakeMace(), str(tmp_path_factory.mktemp("mace") / "fake.pt2"))
