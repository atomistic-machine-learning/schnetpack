"""The tables of docs/reference/training.md against the shipped configs: the default
columns, the options of every config group and the required keys of every experiment.
A table is checked when the comment
``<!-- checked by tests/test_docs_reference.py: <what> -->`` stands before it."""

import os
import re
from functools import reduce
from glob import glob

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import schnetpack

CONFIG_DIR = os.path.join(os.path.dirname(schnetpack.__file__), "configs")
PAGE = os.path.join(os.path.dirname(__file__), "..", "docs", "reference", "training.md")
# shipped, but without a row on the page
MACE = {"model/mace", "experiment/mace_finetune", "experiment/mace_scratch"}

with open(PAGE) as f:
    #: what -> the rows of each table checked against it; a row maps column to cell
    TABLES: dict[str, list[dict[str, str]]] = {}
    for what, table in re.findall(
        r"<!-- checked by tests/test_docs_reference.py: (.+?) -->\n\n((?:\|.*\n)+)",
        f.read(),
    ):
        head, _, *rows = (
            [cell.strip() for cell in line.strip("|\n").split("|")]
            for line in table.splitlines()
        )
        TABLES.setdefault(what, []).extend(dict(zip(head, row)) for row in rows)


def code(cell: str) -> list[str]:
    """The `code spans` of a table cell."""
    return re.findall(r"`([^`]+)`", cell)


def value(text: str):
    """A value as the config files spell it, e.g. ``null``, ``5.`` or ``???``."""
    return OmegaConf.to_container(OmegaConf.create(f"v: {text}"), resolve=False)["v"]


def composed(what: str) -> dict:
    """The config of ``<config name> <overrides>`` as a dict with Hydra's own keys:
    nothing resolved, a key without a default is ``???``."""
    name, *overrides = what.split()
    with initialize_config_dir(CONFIG_DIR, version_base="1.2"):
        config = compose(name, overrides=overrides, return_hydra_config=True)
    return OmegaConf.to_container(config, resolve=False)


def options(group: str) -> set[str]:
    files = glob(os.path.join(CONFIG_DIR, group, "*.yaml"))
    names = {os.path.splitext(os.path.basename(file))[0] for file in files}
    return {name for name in names if f"{group}/{name}" not in MACE}


def required(node, prefix="") -> set[str]:
    """The dotted keys without a default."""
    if not isinstance(node, (dict, list)):
        return {prefix[:-1]} if node == "???" else set()
    items = node.items() if isinstance(node, dict) else enumerate(node)
    return set().union(*(required(v, f"{prefix}{k}.") for k, v in items))


KEY_TABLES = [what for what, rows in TABLES.items() if "Key" in rows[0]]


@pytest.mark.parametrize("what", KEY_TABLES)
def test_default_columns_are_the_composed_defaults(what):
    config = composed(what)
    for row in TABLES[what]:
        keys, defaults = code(row["Key"]), code(row["Default"])
        if not defaults:  # "not set"
            continue
        if len(defaults) == 1:
            defaults *= len(keys)
        for key, default in zip(keys, defaults, strict=True):
            node = reduce(lambda node, part: node[part], key.split("."), config)
            assert node == value(default), key


def test_representation_table_lists_the_defaults_of_each_option():
    for row in TABLES["model/representation"]:
        (option, *_), listed = code(row["spk option"]), {}
        for entry in code(row["Defaults"]):
            key, _, text = entry.partition(": ")
            listed[key] = value(text)
        config = composed(f"train model=nnp model/representation={option}")
        config = config["model"]["representation"]
        for key in ("_target_", "radial_basis", "cutoff_fn"):  # in the model table
            config.pop(key)
        assert listed == config, option


def test_groups_table_lists_the_shipped_options_and_defaults():
    # the defaults lists of train.yaml and of the group files that have one
    defaults = {}
    for file, prefix in [
        ("train.yaml", ""),
        ("model/nnp.yaml", "model/"),
        ("model/representation/painn.yaml", "model/representation/"),
        ("task/default_task.yaml", "task/"),
    ]:
        for entry in OmegaConf.load(os.path.join(CONFIG_DIR, file)).defaults:
            if entry != "_self_":
                ((group, option),) = entry.items()
                option = [option] if isinstance(option, str) else list(option or [])
                defaults[prefix + group] = set(option)

    for row in TABLES["groups"]:
        (group,) = code(row["Group"])
        assert set(code(row["Shipped options"])) == options(group), group
        assert set(code(row["Default"])) == defaults.get(group, set()), group


def test_experiments_table_lists_every_experiment_with_its_required_keys():
    rows = {code(row["Option"])[0]: row for row in TABLES["experiments"]}
    assert set(rows) == options("experiment")
    for option, row in rows.items():
        config = composed(f"train experiment={option}")
        config.pop("hydra")
        assert set(code(row["Required keys"])) == required(config), option
