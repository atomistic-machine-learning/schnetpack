"""
Models: everything that maps a batch of atoms to predictions.

Three layers, and the split between them is what the sub-packages name:

- :mod:`~schnetpack.model.representation` — the backbones (SchNet, PaiNN,
  SO3net, FieldSchNet). Each turns a geometry into per-atom features and knows
  nothing about what is predicted from them.
- :mod:`~schnetpack.model.atomistic` — the input and output modules that read
  those features: heads (``Atomwise``, ``DipoleMoment``, ``Forces``, ...),
  geometry preprocessing (``PairwiseDistances``) and physics terms
  (``EnergyEwald``, ``ZBLRepulsionEnergy``, ...).
- :mod:`~schnetpack.model.base` — the container that runs them in order
  (``NeuralNetworkPotential``), plus the postprocessing and dtype handling every
  model shares (``AtomisticModel``).
- :mod:`~schnetpack.model.utils` — ``train_mode``, which runs a model in train
  mode for a block, as curvature in distillation needs, and
  ``activate_model_stress``, which makes a model trained without the stress
  compute it
- :mod:`~schnetpack.model.mace` — ``MaceModel``, which runs a compiled MACE
  model on SchNetPack batches, and ``load_mace`` for its archives.
- :mod:`~schnetpack.model.ensemble` — ``NNEnsemble``, several models run on one
  batch, with every prediction stacked along a leading model axis.
- :mod:`~schnetpack.model.lennard_jones` — ``LJModel``, a Lennard-Jones potential
  with a smooth cutoff, for testing dynamics.

Every public name is re-exported here, so ``spk.model.PaiNN`` and
``spk.model.Atomwise`` both work and the sub-package path is only needed when it
aids the reader. The sub-modules stay importable under their own names for that::

    from schnetpack.model import PaiNN, Atomwise, NeuralNetworkPotential
    from schnetpack.model.representation import PaiNN      # equivalent
"""

from schnetpack.model import atomistic, representation
from schnetpack.model.atomistic import *
from schnetpack.model.base import *
from schnetpack.model.compile import *
from schnetpack.model.ensemble import *
from schnetpack.model.lennard_jones import *
from schnetpack.model.mace import *
from schnetpack.model.representation import *
from schnetpack.model.utils import *
