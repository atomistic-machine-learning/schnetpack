# Contributing

Contributions are welcome as pull requests on
[GitHub](https://github.com/atomistic-machine-learning/schnetpack). Please open an
issue first for larger changes.

## Development setup

```bash
git clone https://github.com/atomistic-machine-learning/schnetpack.git
cd schnetpack
pip install -e ".[dev,test,doc]"
pre-commit install
```

The extra `dev` installs pre-commit, `test` pytest with its plugins, and `doc` Sphinx,
MyST-NB and jupytext for the documentation. pre-commit runs ruff (lint and format) and
a few file checks on every commit; CI runs the same hooks on every pull request.

## Tests

```bash
python -m pytest tests -q
```

The default selection skips tests marked `slow`, which includes every test that
compiles a model, `download` (needs the network) and `benchmark_sweep`. Run them with
`-m slow`, `-m download` or `-m benchmark_sweep`.

## Docstrings

Docstrings follow the Google style (`Args:`, `Returns:`) and are written in
reStructuredText: link to other objects with roles such as
``:class:`~schnetpack.nn.Dense` `` and write equations with `:math:` or
`.. math::`. Type hints go in the signature; the API pages list them with the
parameters. The docstring is the one place that describes a class argument by
argument: a documentation page links the class instead of listing its arguments.

## Documentation

The documentation lives in `docs/`. Its sidebar has five parts, and each passage goes
into the one that matches what it does:

| Part | Folder | What goes there |
| --- | --- | --- |
| Examples: the basic path | `getting_started/`, `examples/` | one job done with what ships, from installation to a trained model, MD and generated molecules |
| More examples | `examples/` | one job done with what ships |
| Design and theory | `design/`, `generative/` | how a subsystem is built, how to replace one of its classes, derivations |
| Reference | `reference/`, `api/` | every table of settings, keys and defaults |
| From 2.x and project | `migrating/`, `project/` | migration from 2.x, changelog, citing, contributing |

Every fact has one home; another page that needs it gives one line with a link.

### The three page shapes

- **Example page.** It tells one job once, top to bottom: the `spk` command first,
  then the same objects in Python. Its opening sentence says what the reader has
  afterwards and what the docs build runs. It holds no option table, no key list, no
  survey of alternatives and no "how it works" section, and ends with at most five
  "Next" links, one of them to the reference page of its subsystem. A choice among
  shipped classes is a section of the reference page; how something is built is a
  section of the design page.
- **Design page.** One sentence names its reader. It shows how the subsystem is built,
  its objects and its loop as pseudocode, then gives one section per replaceable class,
  headed by the class name: what ships, who calls it, the contract, a short example and
  the theory section it implements.
- **Reference page.** Tables and keys, with the settings and the `spk` keys of its
  commands together, and snippets of at most ten lines. It tells no workflow.

Write plain, concrete sentences, define a term where it is first used, and use
sentence-case headings. Every command, key, class and number on a page is checked
against the source or by running it. Public pages carry no paths of a cluster or a
home folder.

### Formats and build

| Kind | Format |
| --- | --- |
| API reference (`docs/api/`) | reStructuredText (`.rst`) |
| Pages with code that runs | jupytext notebooks (`.py`) |
| Every other page | MyST Markdown (`.md`) |
| Files shown with `literalinclude` (`docs/_examples/`) | Python scripts and experiment `.yaml` files |

Link other pages by their relative path with extension, e.g.
`[Reference: Dynamics](../reference/dynamics.md)`, and classes with roles such as
``{class}`~schnetpack.dynamics.LBFGS` ``. A new page goes into the toctree of its part
in `docs/index.md`. A new public class or function goes on the API page of its package
in `docs/api/`; it appears in the reference only once its name is listed there.

A class or loop that a page shows without executing it and that is longer than a
reference snippet, such as a class of your own on a design page, lives in
`docs/_examples/` and is shown with `literalinclude`. The migration pages are the
exception: their 2.x and 3.0 code stands inline.
`tests/test_docs_examples.py` runs every `docs/_examples/*.py` as a script and composes
every `docs/_examples/experiment/*.yaml` with the config of `spk train`, so the code on
the page is code that ran; `docs/_examples/README.md` gives the rules for these files.

Build the documentation locally with:

```bash
make -C docs html                           # notebooks without outputs
NB_EXECUTION_MODE=force make -C docs html   # notebooks executed, as on Read the Docs
```

The HTML ends up in `docs/_build/html`. CI builds the docs on every pull request
with warnings as errors. It executes a notebook again when its code cells, the library
source or the test data changed, and every notebook in its weekly run on Mondays.

### Notebooks

Notebooks are stored as [jupytext](https://jupytext.readthedocs.io) `py:percent`
files, so they diff and merge like normal code and never carry outputs. Read the
Docs executes them on every build, which is where the outputs on the pages come
from.

To work on one interactively, open the `.py` in JupyterLab (with jupytext installed:
*right-click → Open With → Notebook*), or create a paired notebook:

```bash
jupytext --to notebook docs/examples/train.py
```

Jupyter then writes your edits back to the `.py`. The paired `.ipynb` holds the
outputs; it is gitignored, and a pre-commit hook rejects any `.ipynb`, so outputs
never reach the repository. If you edit the `.ipynb` in an editor that does not know
about jupytext, such as VS Code, the `jupytext-sync` pre-commit hook writes it back to
the `.py` before a commit; when it changed a `.py`, the commit stops, and you `git add`
the `.py` and commit again.

An executed page runs on a CPU with one thread in at most three minutes of cell time,
downloads included; measure it cell by cell. Check it by executing it as a notebook,
which also runs its shell cells (running the `.py` as a script does not):

```bash
jupytext --to ipynb docs/examples/train.py
jupyter nbconvert --to notebook --execute docs/examples/train.ipynb
```

An executed page follows the conventions of
[Train a model on your data](../examples/train.py):

- A first cell tagged `remove-cell` sets the build environment and is not shown: it
  puts the bin folder of the running Python on `PATH`, so that shell cells find
  `spk`, hides the GPU (`CUDA_VISIBLE_DEVICES=""`), sets `OMP_NUM_THREADS=1` and
  removes the colour variables (`FORCE_COLOR`, `CLICOLOR`, `CLICOLOR_FORCE`).
- The first visible code cell changes into a new folder from `tempfile.mkdtemp()`, so
  that everything the page writes goes there.
- Stand-in data is written in a visible cell, so the reader sees where it comes from.
- `spk` commands are `%%bash` or `!` cells; long output goes to a log file, and the
  next cell shows the lines the text talks about.
- Where the text says that two results agree, a hidden cell asserts it.
