"""A force field trained in a plain PyTorch loop, without Lightning.

docs/design/data_models_training.md shows this script in three pieces: the data
pipeline, the model and the training loop. It runs on a CPU in a few seconds.
"""

import os
import tempfile

import numpy as np
import torch
from ase.build import molecule
from ase.calculators.emt import EMT

import schnetpack as spk
import schnetpack.transform as trn

# A stand-in database in a new folder: 120 distorted ethanol molecules with the
# energies and forces of ASE's EMT calculator.
os.chdir(tempfile.mkdtemp())
torch.manual_seed(0)
db = spk.data.ASEAtomsData.create(
    "data.db",
    distance_unit="Ang",
    property_unit_dict={"energy": "eV", "forces": "eV/Ang"},
)
for seed in range(120):
    atoms = molecule("CH3CH2OH")
    atoms.rattle(0.05, seed=seed)
    atoms.calc = EMT()
    db.add_system(
        atoms,
        energy=np.array([atoms.get_potential_energy()]),
        forces=atoms.get_forces(),
    )

# -- data pipeline --
cutoff = 5.0
# per structure, on every read
dataset = spk.data.ASEAtomsData(
    "data.db", transforms=[trn.MatScipyNeighborList(cutoff=cutoff)]
)
idx = np.random.default_rng(0).permutation(len(dataset))
train_idx, val_idx = idx[:100].tolist(), idx[100:].tolist()

# per batch; the statistics come from the training split
stats = spk.data.StatsAtomrefProvider(dataset, train_idx)
batch_transforms = [trn.RemoveOffsets("energy", remove_mean=True), trn.CastTo32()]
for t in batch_transforms:
    t.initialize(stats)

train = spk.data.AtomsLoader(
    dataset.subset(train_idx),
    batch_size=10,
    shuffle=True,
    batch_transforms=batch_transforms,
)
val = spk.data.AtomsLoader(
    dataset.subset(val_idx), batch_size=10, batch_transforms=batch_transforms
)
# -- model --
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
model.initialize_transforms(stats)  # AddOffsets reads the same mean
# -- training loop --
outputs = [
    spk.ModelOutput("energy", torch.nn.MSELoss(), loss_weight=0.01),
    spk.ModelOutput("forces", torch.nn.MSELoss(), loss_weight=0.99),
]
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = spk.train.ReduceLROnPlateau(optimizer, factor=0.5, patience=75)
ema = spk.train.EMA(model.parameters(), decay=0.995)

best = float("inf")
for epoch in range(3):
    model.train()
    for batch in train:
        targets = spk.objectives.extract_targets(outputs, batch)
        pred = spk.objectives.predict_without_postprocessing(model, batch)
        loss = spk.objectives.calculate_loss(outputs, pred, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema.update()

    model.eval()
    val_loss, n = 0.0, 0
    with ema.average_parameters():
        for batch in val:  # forces are a gradient: no torch.no_grad() here
            targets = spk.objectives.extract_targets(outputs, batch)
            pred = spk.objectives.predict_without_postprocessing(model, batch)
            loss = spk.objectives.calculate_loss(outputs, pred, targets)
            n_structures = len(batch["energy"])
            val_loss += loss.item() * n_structures
            n += n_structures
        val_loss /= n
        if val_loss < best:
            best = val_loss
            spk.save_model(model, "best_model")
    scheduler.step(val_loss)
    print(f"epoch {epoch}: validation loss {val_loss:.4f}")
# -- end --

# the saved model predicts energies with the mean added back, in float64
batch = next(iter(val))
reference = batch["energy"] + stats.get_stats("energy", True, False)[0] * 9
prediction = spk.load_model("best_model")(batch)["energy"]
assert prediction.dtype == torch.float64
assert (prediction - reference).abs().max() < 1.0
