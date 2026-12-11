"""Classes of your own for the data pipeline, the model and the loss.

docs/design/data_models_training.md shows each class in the section of its base
class. The script ends with a short training that uses them together, on collated
and on padded batches. It runs on a CPU in a few seconds.
"""

import os
import tempfile

import numpy as np
import torch
from ase.build import molecule
from ase.calculators.emt import EMT
from torch import nn

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack import properties
from schnetpack.lightning import AtomsDataModule


class ScalePositions(trn.Transform):
    """Scale all positions by a constant factor."""

    moves_atoms = True  # a neighbor list has to come after it

    def __init__(self, factor: float):
        super().__init__()
        self.factor = factor

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        inputs[properties.R] = inputs[properties.R] * self.factor
        return inputs


class BlockSplit(spk.data.SplittingStrategy):
    """Consecutive blocks in the order of the database, e.g. for the frames of one
    trajectory: a random split would put neighboring frames into different parts."""

    def split(self, dataset, num_train, num_val, num_test=None):
        stop = num_train + num_val
        end = len(dataset) if num_test is None else stop + num_test
        idx = list(range(end))
        return idx[:num_train], idx[num_train:stop], idx[stop:]


class TensorStats:
    """A statistics source for properties held as tensors in memory."""

    def __init__(self, values: dict[str, torch.Tensor], n_atoms, Z):
        self.values, self.n_atoms, self.Z = values, n_atoms, Z
        # the structure of each atom
        self.idx_m = torch.repeat_interleave(torch.arange(len(n_atoms)), n_atoms)

    def get_stats(self, property, divide_by_atoms, remove_atomref):
        if remove_atomref:
            raise RuntimeError("TensorStats holds no atom references")
        return spk.data.structure_stats(
            self.values[property], self.n_atoms, self.idx_m, self.Z, divide_by_atoms
        )

    def get_atomrefs(self, property, is_extensive, estimate=True):
        if not estimate:
            raise RuntimeError("TensorStats holds no atom references")
        fitted = spk.data.fit_atomrefs(
            self.values[property], self.n_atoms, self.idx_m, self.Z, is_extensive
        )
        return {property: fitted}


@spk.register
class NeighborSum(nn.Module):
    """Atom features from one sum over the neighbors of each atom."""

    def __init__(
        self, n_atom_basis: int, radial_basis: nn.Module, cutoff_fn: nn.Module
    ):
        super().__init__()
        self.radial_basis, self.cutoff_fn = radial_basis, cutoff_fn
        self.cutoff = float(cutoff_fn.cutoff)  # spk predict and spk md read it
        self.embedding = nn.Embedding(100, n_atom_basis, padding_idx=0)
        self.filter = spk.nn.Dense(radial_basis.n_rbf, n_atom_basis)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        idx_i, idx_j = inputs[properties.idx_i], inputs[properties.idx_j]
        d_ij = inputs[properties.Rij].norm(dim=1)
        # the cutoff function is zero for the padding pairs of a padded batch
        weight = self.filter(self.radial_basis(d_ij)) * self.cutoff_fn(d_ij)[:, None]
        x = self.embedding(inputs[properties.Z])
        neighbors = spk.nn.scatter_add(weight * x[idx_j], idx_i, dim_size=len(x))
        inputs["scalar_representation"] = x + neighbors
        return inputs


@spk.register
class SumHead(nn.Module):
    """Predicts a property per structure as a sum of atomic contributions."""

    def __init__(self, n_in: int, output_key: str):
        super().__init__()
        self.output_key = output_key
        self.model_outputs = [output_key]
        self.net = spk.nn.build_mlp(n_in=n_in, n_out=1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        per_atom = self.net(inputs["scalar_representation"]).squeeze(-1)
        n_structures = inputs[properties.n_atoms].shape[0]
        inputs[self.output_key] = spk.nn.scatter_add(
            per_atom, inputs[properties.idx_m], dim_size=n_structures
        )
        return inputs


class LogCoshLoss(nn.Module):
    """log(cosh(error)): quadratic for small errors, linear for large ones."""

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        error = torch.log(torch.cosh(prediction - target))
        return error.mean() if self.reduction == "mean" else error


class MaxForceMask(spk.LossMask):
    """Keeps the atoms whose reference force is at most ``max_force`` long."""

    def __init__(self, max_force: float, key: str = properties.forces):
        super().__init__()
        self.max_force, self.key = max_force, key

    @property
    def required_keys(self) -> tuple[str, ...]:
        return (self.key,)

    def forward(self, targets: dict[str, torch.Tensor]) -> torch.Tensor:
        return targets[self.key].norm(dim=1) <= self.max_force


# -- the classes in use --
# A stand-in database in a new folder: 60 distorted molecules of three sizes with the
# energies and forces of ASE's EMT calculator.
os.chdir(tempfile.mkdtemp())
torch.manual_seed(0)
db = spk.data.ASEAtomsData.create(
    "data.db",
    distance_unit="Ang",
    property_unit_dict={"energy": "eV", "forces": "eV/Ang"},
)
for seed in range(60):
    atoms = molecule(["CH3CH2OH", "CH3OH", "CH4"][seed % 3])
    atoms.rattle(0.05, seed=seed)
    atoms.calc = EMT()
    db.add_system(
        atoms,
        energy=np.array([atoms.get_potential_energy()]),
        forces=atoms.get_forces(),
    )

cutoff = 5.0
dataset = spk.data.ASEAtomsData(
    "data.db", transforms=[trn.MatScipyNeighborList(cutoff=cutoff)]
)

scaled = ScalePositions(2.0)(dict(db[0]))
assert torch.equal(scaled[properties.R], 2.0 * db[0][properties.R])

n_atom_basis = 16
model = spk.model.NeuralNetworkPotential(
    input_modules=[spk.model.PairwiseDistances()],
    representation=NeighborSum(
        n_atom_basis,
        radial_basis=spk.nn.GaussianRBF(n_rbf=10, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
    ),
    output_modules=[SumHead(n_atom_basis, "energy"), spk.model.Forces()],
    postprocessors=[trn.CastTo64(), trn.AddOffsets("energy", add_mean=True)],
)
outputs = [
    spk.ModelOutput("energy", LogCoshLoss(), loss_weight=0.01),
    spk.ModelOutput(
        "forces", LogCoshLoss(), loss_weight=0.99, masks=[MaxForceMask(max_force=3.0)]
    ),
]
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


def fit(cache: bool) -> tuple[list[float], AtomsDataModule]:
    """One pass over the training split; the loss of every step."""
    datamodule = AtomsDataModule(
        dataset,
        batch_size=10,
        num_train=40,
        num_val=10,
        splitting=BlockSplit(),
        batch_transforms=[
            trn.RemoveOffsets("energy", remove_mean=True),
            trn.CastTo32(),
        ],
        cache=cache,
        split_file=None,
    )
    datamodule.setup()
    model.initialize_transforms(datamodule)
    losses = []
    for batch in datamodule.train_dataloader():
        targets = spk.objectives.extract_targets(outputs, batch)
        pred = spk.objectives.predict_without_postprocessing(model, batch)
        if cache:
            loss = spk.objectives.calculate_padded_loss(outputs, pred, targets, batch)
        else:
            loss = spk.objectives.calculate_loss(outputs, pred, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses, datamodule


losses, datamodule = fit(cache=False)
assert datamodule.train_idx == list(range(40))
assert datamodule.val_idx == list(range(40, 50))
assert datamodule.test_idx == list(range(50, 60))
padded_losses, cached = fit(cache=True)
assert np.isfinite(losses + padded_losses).all()

# TensorStats on the training split gives the mean of the data module
energy = torch.cat([db[i]["energy"] for i in range(40)])
n_atoms = torch.cat([db[i][properties.n_atoms] for i in range(40)])
Z = torch.cat([db[i][properties.Z] for i in range(40)])
stats = TensorStats({"energy": energy}, n_atoms, Z)
for source in (datamodule, cached):
    torch.testing.assert_close(
        stats.get_stats("energy", True, False), source.get_stats("energy", True, False)
    )
assert stats.get_atomrefs("energy", True)["energy"].shape == (100,)

# a model of registered classes is saved and loaded as a model folder
spk.save_model(model, "model")
loaded = spk.load_model("model")
batch = next(iter(datamodule.val_dataloader()))
reference = model(dict(batch))
result = loaded(dict(batch))
assert sorted(result) == ["energy", "forces"]
torch.testing.assert_close(result["energy"], reference["energy"])
print(
    f"loss of the last step: {losses[-1]:.4f} collated, {padded_losses[-1]:.4f} padded"
)
