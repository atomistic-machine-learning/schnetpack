# Citing SchNetPack

If you use SchNetPack in your research, please cite the papers below. A paper on
SchNetPack 3 is forthcoming; until it appears, cite the SchNetPack 2.0 paper for the
toolbox.

K.T. Schütt, S.S.P. Hessmann, N.W.A. Gebauer, J. Lederer, M. Gastegger.
SchNetPack 2.0: A neural network toolbox for atomistic machine learning.
J. Chem. Phys. 2023, 158 (14): 144801.
[10.1063/5.0138367](https://doi.org/10.1063/5.0138367).

K.T. Schütt, P. Kessel, M. Gastegger, K. Nicoli, A. Tkatchenko, K.-R. Müller.
SchNetPack: A Deep Learning Toolbox For Atomistic Systems.
J. Chem. Theory Comput. 2019, 15 (1): 448-455.
[10.1021/acs.jctc.8b00908](https://doi.org/10.1021/acs.jctc.8b00908).

```bibtex
@article{schutt2023schnetpack,
    author = {Sch{\"u}tt, Kristof T. and Hessmann, Stefaan S. P. and Gebauer, Niklas W. A. and Lederer, Jonas and Gastegger, Michael},
    title = "{SchNetPack 2.0: A neural network toolbox for atomistic machine learning}",
    journal = {The Journal of Chemical Physics},
    volume = {158},
    number = {14},
    pages = {144801},
    year = {2023},
    month = {04},
    issn = {0021-9606},
    doi = {10.1063/5.0138367},
    url = {https://doi.org/10.1063/5.0138367},
    eprint = {https://pubs.aip.org/aip/jcp/article-pdf/doi/10.1063/5.0138367/16825487/144801\_1\_5.0138367.pdf},
}
@article{schutt2019schnetpack,
    author = {Sch{\"u}tt, Kristof T. and Kessel, Pan and Gastegger, Michael and Nicoli, Kim A. and Tkatchenko, Alexandre and Müller, Klaus-Robert},
    title = "{SchNetPack: A Deep Learning Toolbox For Atomistic Systems}",
    journal = {Journal of Chemical Theory and Computation},
    volume = {15},
    number = {1},
    pages = {448-455},
    year = {2019},
    doi = {10.1021/acs.jctc.8b00908},
    URL = {https://doi.org/10.1021/acs.jctc.8b00908},
    eprint = {https://doi.org/10.1021/acs.jctc.8b00908},
}
```

## Methods

If you use one of the following models or methods, please also cite its paper.

SchNet
: K.T. Schütt, P.-J. Kindermans, H.E. Sauceda, S. Chmiela, A. Tkatchenko, K.-R. Müller.
  SchNet: A continuous-filter convolutional neural network for modeling quantum
  interactions. Advances in Neural Information Processing Systems 30 (2017).
  [Paper](https://proceedings.neurips.cc/paper_files/paper/2017/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html).

  K.T. Schütt, H.E. Sauceda, P.-J. Kindermans, A. Tkatchenko, K.-R. Müller.
  SchNet – A deep learning architecture for molecules and materials.
  J. Chem. Phys. 148 (24), 241722 (2018).
  [10.1063/1.5019779](https://doi.org/10.1063/1.5019779).

PaiNN
: K.T. Schütt, O.T. Unke, M. Gastegger. Equivariant message passing for the prediction
  of tensorial properties and molecular spectra. Proceedings of the 38th International
  Conference on Machine Learning, PMLR 139, 9377-9388 (2021).
  [Paper](https://proceedings.mlr.press/v139/schutt21a.html).

FieldSchNet and response properties
: M. Gastegger, K.T. Schütt, K.-R. Müller. Machine learning of solvent effects on
  molecular spectra and reactions. Chem. Sci. 12 (34), 11473-11483 (2021).
  [10.1039/D1SC02742E](https://doi.org/10.1039/D1SC02742E).

Molecular relaxation with time-step prediction (MoreRed)
: K. Kahouli, S.S.P. Hessmann, K.-R. Müller, S. Nakajima, S. Gugler, N.W.A. Gebauer.
  Molecular Relaxation by Reverse Diffusion with Time Step Prediction. Machine Learning:
  Science and Technology 5, 035038 (2024).
  [10.1088/2632-2153/ad652c](https://doi.org/10.1088/2632-2153/ad652c).

Generative pseudo-force fields
: S.S.P. Hessmann, K. Kahouli, S. Gugler, M. Plainer, F. Noé, K.-R. Müller,
  N.W.A. Gebauer. Generative Pseudo-Force Fields for Molecular Generation (2026).
  arXiv:2605.19050.

cG-SchNet
: N.W.A. Gebauer, M. Gastegger, S.S.P. Hessmann, K.-R. Müller, K.T. Schütt. Inverse
  design of 3d molecular structures with conditional generative neural networks.
  Nat. Commun. 13, 973 (2022).
  [10.1038/s41467-022-28526-y](https://doi.org/10.1038/s41467-022-28526-y).

## Extensions

SchNetPack can be the base for implementations of advanced atomistic neural networks
and training tasks. For example, the extension package
[schnetpack-gschnet](https://github.com/atomistic-machine-learning/schnetpack-gschnet)
implements cG-SchNet, a conditional generative model for molecules. It shows how a
complex training task fits into a few custom classes while using the hierarchical
configuration and automated training of SchNetPack.
