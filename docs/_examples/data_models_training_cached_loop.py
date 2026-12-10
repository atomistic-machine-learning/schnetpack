"""A training loop on cached and padded batches, without Lightning.

docs/design/data_models_training.md shows it from the marker on. On a CPU the
training step is written out and the script runs in a few seconds; the test suite
runs it this way. On a GPU the step is one CUDA graph of the compiled model, and
compiling takes several minutes first.
"""

import os
import tempfile

import numpy as np
import torch
import torchmetrics
from ase.build import molecule
from ase.calculators.emt import EMT

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack.objectives import (
    calculate_padded_loss,
    extract_targets,
    padding_mask,
    predict_without_postprocessing,
)

# A stand-in database in a new folder: 120 distorted molecules of two sizes with
# the energies and forces of ASE's EMT calculator.
os.chdir(tempfile.mkdtemp())
torch.manual_seed(0)
db = spk.data.ASEAtomsData.create(
    "data.db",
    distance_unit="Ang",
    property_unit_dict={"energy": "eV", "forces": "eV/Ang"},
)
for seed in range(120):
    atoms = molecule(["CH3CH2OH", "CH3OH"][seed % 2])
    atoms.rattle(0.05, seed=seed)
    atoms.calc = EMT()
    db.add_system(
        atoms,
        energy=np.array([atoms.get_potential_energy()]),
        forces=atoms.get_forces(),
    )

# -- cached and padded loop --
device = "cuda" if torch.cuda.is_available() else "cpu"
cutoff = 5.0

# per structure: run once, when the cache is made
dataset = spk.data.ASEAtomsData(
    "data.db", transforms=[trn.MatScipyNeighborList(cutoff=cutoff)]
)
cache = spk.data.AtomsCache.from_dataset(dataset)  # cache.save(folder) keeps it
idx = np.random.default_rng(0).permutation(len(dataset))
train_idx, val_idx = idx[:100].tolist(), idx[100:].tolist()
stats = spk.data.ArrayStats(cache, train_idx)  # from memory, no pass over the db

# per batch, on the device
batch_transforms = [trn.RemoveOffsets("energy", remove_mean=True), trn.CastTo32()]
for t in batch_transforms:
    t.initialize(stats)
on_device = dict(cache=cache, batch_transforms=batch_transforms, device=device)
train = spk.data.AtomsLoader(
    dataset.subset(train_idx), batch_size=10, shuffle=True, **on_device
)
val = spk.data.AtomsLoader(dataset.subset(val_idx), batch_size=10, **on_device)

n_atom_basis = 32
model = spk.model.NeuralNetworkPotential(
    input_modules=[spk.model.PairwiseDistances()],
    representation=spk.model.PaiNN(
        n_atom_basis=n_atom_basis,
        n_interactions=3,
        radial_basis=spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
    ),
    output_modules=[
        spk.model.Atomwise(n_in=n_atom_basis, output_key="energy"),
        spk.model.Forces(energy_key="energy", force_key="forces"),
    ],
    postprocessors=[trn.CastTo64(), trn.AddOffsets("energy", add_mean=True)],
)
model.initialize_transforms(stats)
model.to(device)
outputs = [
    spk.ModelOutput("energy", torch.nn.MSELoss(), loss_weight=0.01),
    spk.ModelOutput("forces", torch.nn.MSELoss(), loss_weight=0.99),
]
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=device == "cuda")
ema = spk.train.EMA(model.parameters(), decay=0.995)

graph_step = None
if device == "cuda":  # the model, the loss and its gradients as one CUDA graph
    graph_step = spk.train.GraphStep(
        spk.model.CompiledPotential(model, dynamic=False),
        outputs,
        optimizer,
        skip_loss_above=1e3,
    )

force_mae = torchmetrics.MeanAbsoluteError().to(device)
for epoch in range(2):
    model.train()
    for batch in train:  # padded: the same shapes in every step
        if graph_step is not None:
            loss = graph_step(batch)  # copied into the graph's buffers, one replay
            ema.update(gate=graph_step.keep)  # not on a skipped step
        else:
            targets = extract_targets(outputs, batch)
            pred = predict_without_postprocessing(model, batch)
            loss = calculate_padded_loss(outputs, pred, targets, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema.update()

    model.eval()
    force_mae.reset()
    with ema.average_parameters():
        for batch in val:
            targets = extract_targets(outputs, batch)
            pred = predict_without_postprocessing(model, batch)
            # the metric counts only the atoms that are not padding
            real = padding_mask(pred["forces"], batch).bool()
            force_mae.update(pred["forces"][real], targets["forces"][real])
    print(f"epoch {epoch}: validation force MAE {force_mae.compute():.3f} eV/Ang")
# -- end --

# every training batch has the same shapes, and the masks mark the real rows
P = spk.properties
shapes = {tuple(batch[P.R].shape) for batch in train}
assert len(shapes) == 1
batch = next(iter(train))
real = batch[P.structure_mask].bool()
assert batch[P.atom_mask].sum() == batch[P.n_atoms][real].sum()
assert (batch[P.idx][batch[P.n_atoms] == 0] == -1).all()  # the free slots
