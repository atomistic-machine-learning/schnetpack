# Examples

The tutorials and guides moved to the documentation: they are jupytext notebooks
(`.py`) in the folders of [`docs/`](../docs), such as
[`docs/examples/`](../docs/examples), rendered with their outputs at
[schnetpack.readthedocs.io](https://schnetpack.readthedocs.io).
[Contributing](../docs/project/contributing.md) explains how to run one as a notebook.

This folder keeps what the notebooks use:

| Folder | Content |
| --- | --- |
| `trained_models/rmd17_ethanol/` | five small PaiNN force fields of ethanol (rMD17; energies in eV, forces in eV/Å, cutoff 5 Å), `painn_1` to `painn_5`, the same training run with seeds 1 to 5. Each holds the model folder `best_model/` and its `test_metrics.json`. Used by [Molecular dynamics and relaxation](../docs/examples/molecular_dynamics.py), [Ensembles and uncertainty](../docs/examples/ensembles.py) and [Dynamics](../docs/design/dynamics.py) |
