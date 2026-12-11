# Glossary

The terms these docs use, in alphabetical order within three groups. Each entry is
one sentence and one link to the section that explains the term: a Design section
for a class, a Reference section for a file or a setting, a theory section for a
concept of the theory. The keys of a batch and the units are on
[Batch keys and units](batch_keys.md).

## Models and data

Atom reference
: One value per element for a property, for the energy usually the energy of the
  isolated atom, which training subtracts per atom
  ([Statistics and atom references](training.md#statistics-and-atom-references)).

Atomwise output
: A property predicted as a sum or mean of one contribution per atom, by
  {class}`~schnetpack.model.Atomwise`
  ([Output module](../design/data_models_training.md#output-module)).

Batch
: A dictionary of tensors that holds one or more structures with their atoms
  concatenated ([The batch dictionary](../design/architecture.md#the-batch-dictionary)).

Batch transform
: A transform that acts on a collated batch after the loader, on the device of the
  training ([Transform](../design/data_models_training.md#transform)).

Cache
: A dataset read once into host memory, from which padded batches are sliced
  ([Speed](training.md#speed)).

Config group
: A folder of config files of which `spk train` uses one, chosen with
  `<group>=<option>` ([Config groups](training.md#config-groups)).

Cutoff
: The distance beyond which two atoms are not neighbors; it bounds the neighbor
  list and the radial basis of the representation, and `globals.cutoff` sets it
  ([model](training.md#model)).

Ensemble
: Several models trained on the same task, whose mean is the prediction and whose
  disagreement estimates the uncertainty
  ([Calculator](../design/dynamics.py#calculator)).

Experiment
: A config file of `spk train` that sets the data pipeline, the model and the loss
  for one kind of training, chosen with `experiment=<name>`
  ([Shipped experiments](training.md#shipped-experiments)).

Head
: An output module of a model, which reads the features of the representation or
  the outputs of the modules before it
  ([Output module](../design/data_models_training.md#output-module)).

Model folder
: A trained model on disk
  ([Files of a run folder and of a model folder](training.md#files-of-a-run-folder-and-of-a-model-folder)).

Neighbor list
: All pairs of atoms closer than the cutoff, as the index tensors `_idx_i` and
  `_idx_j` ([Transforms and neighbor lists](training.md#transforms-and-neighbor-lists)).

Postprocessor
: A transform that the model applies to its outputs, for example to add back the
  energy offset that training removed
  ([Transform](../design/data_models_training.md#transform)).

Representation
: The network that turns atomic numbers and positions into a feature vector per
  atom ([Representation](../design/data_models_training.md#representation)).

Response property
: A derivative of the model's energy, such as forces or a dipole moment
  ([Outputs of Response](training.md#outputs-of-response)).

Run folder
: The folder that `spk train` writes for one run
  ([Files of a run folder and of a model folder](training.md#files-of-a-run-folder-and-of-a-model-folder)).

Split
: The division of a dataset into training, validation and test structures, kept in
  the split file of a run
  ([Split sizes and the split file](training.md#split-sizes-and-the-split-file)).

Teacher
: A frozen model whose energies, forces and curvatures are the training targets of
  a second model, the student
  ([TeacherWrapper](../design/data_models_training.md#teacherwrapper)).

Transform
: A module that changes one structure, a batch or the outputs of a model, for
  example by adding the neighbor list
  ([Transform](../design/data_models_training.md#transform)).

## Generative models

Coupling
: The rule that pairs a data sample $x_0$ with a prior sample $x_1$ during training
  ([Coupling](../design/generative.md#coupling)).

Interpolant
: A noising of the form $x_t = a(t)\,x_0 + b(t)\,x_1$ between a data sample and a
  prior sample ([Noising, section 2](../generative/theory/noising.md#2-interpolant)).

Noising
: The process that turns a structure of the data into a noisy one for training
  ([ForwardNoising](../design/generative.md#forwardnoising)).

Parametrization
: The choice of the field that the network predicts (pseudo force, velocity, noise,
  score or clean structure), with the conversion into the others
  ([Parametrization](../design/generative.md#parametrization)).

Prior
: The distribution of the noise end $x_1$ of the path, from which sampling starts
  ([Prior](../design/generative.md#prior)).

Pseudo force
: Twice the displacement from a noisy structure to the clean one, $2\,(x_0 - x)$, a
  field that a network can learn without a time input
  ([Parametrizations, section 3](../generative/theory/parametrizations.md#3-pseudo-force)).

Schedule
: The functions $a(t)$ and $b(t)$ of an interpolant, which set how much noise a
  structure has at time $t$ ([Schedule](../design/generative.md#schedule)).

Time grid
: The times that a sampler steps through on its way from noise to data
  ([TimeGrid](../design/generative.md#timegrid)).

Time sampler
: The distribution from which the times of the training batches are drawn
  ([TimeSampler](../design/generative.md#timesampler)).

Update
: The rule by which a sampler moves one variable from one time of the grid to the
  next ([Update](../design/generative.md#update)).

Variable
: One generated quantity of a structure, such as the positions, the atom types or
  the cell, with its view, noising and parametrization
  ([One variable, defined once](../design/generative.md#one-variable-defined-once)).

View
: The place of a variable in the batch: how its value is read from a structure and
  written back ([View](../design/generative.md#view)).

## Dynamics

Calculator
: The object through which a driver calls a model: it rebuilds the neighbor list,
  runs the model and returns forces in eV and Å, or the fields of a generative model
  ([Calculator](../design/dynamics.py#calculator)).

Driver
: A loop that moves structures step by step with a model: molecular dynamics, an
  optimizer or a sampler ([How it is built](../design/dynamics.py#how-it-is-built)).

Guidance
: A term added to the force or field that a driver follows, such as a restraint
  ([Guidance](../design/dynamics.py#guidance)).

Hook
: An object that a driver calls before and after every step, to change the batch or
  to record it ([Hook](../design/dynamics.py#hook)).

Ring polymer
: Several copies of a structure, the beads, coupled by springs; molecular dynamics
  of the beads includes quantum effects of the nuclei
  ([Ring polymers](dynamics.md#ring-polymers)).

Structure provider
: The source of the starting structures of a driver, for example a dataset
  ([StructureProvider](../design/dynamics.py#structureprovider)).

Thermostat and barostat
: The parts of a molecular dynamics run that hold the temperature and the pressure
  ([Thermostat and Barostat](../design/dynamics.py#thermostat-and-barostat)).
