# Example files of the documentation

A documentation page shows the files of this folder with `literalinclude`, and
`tests/test_docs_examples.py` runs them, so the code on the page is code that ran.
The docs build does not turn them into pages (`exclude_patterns` in `docs/conf.py`)
and does not execute them.

| File | What the test does |
|---|---|
| `<page>_<name>.py` | Runs it as `python <file>` in an empty working folder on a CPU. |
| `experiment/<name>.yaml` | Composes `spk train experiment=<name>` with this folder as search path, resolves every interpolation and imports every `schnetpack.*` class that a `_target_` names. |

`<page>` is the file name of the page that shows the file, for example
`generative_training_side.py` for `design/generative.md`.

Rules:

- A script defines everything it uses, writes only into its working folder or a
  temporary folder and finishes in a few seconds on a CPU. The two tests run in
  the default pytest selection, so a script that compiles a model does not
  belong here.
- An experiment file leaves a value that the reader gives on the command line as
  `???`. Such a value cannot be the target of an interpolation, because the test
  resolves the whole config.
- No cluster or home paths.

Show a part of a script on a page:

````md
```{literalinclude} ../_examples/generative_training_side.py
:pyobject: PolynomialSNR
```
````

Run the tests of one file:

```bash
pytest tests/test_docs_examples.py -k generative_training_side
```
