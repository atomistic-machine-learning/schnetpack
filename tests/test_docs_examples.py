"""The example files that the documentation shows with ``literalinclude``
(``docs/_examples``, see its README): every script runs, every experiment file
composes with the config of ``spk train``."""

import re
import runpy
from pathlib import Path

import hydra
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import schnetpack as spk
import schnetpack.cli  # registers the resolvers of the configs  # noqa: F401

EXAMPLES = Path(__file__).parents[1] / "docs" / "_examples"
CONFIG_DIR = str(Path(spk.__file__).parent / "configs")


@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.glob("*.py")))
def test_example_script_runs(name, tmp_path, monkeypatch):
    """Run as ``python <file>`` on a CPU, in an empty working folder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")


@pytest.mark.parametrize(
    "name", sorted(p.stem for p in EXAMPLES.glob("experiment/*.yaml"))
)
def test_example_experiment_composes(name):
    """``spk train experiment=<name>`` started in ``docs/_examples``: the file is
    found, every interpolation resolves and every SchNetPack class exists."""
    with initialize_config_dir(CONFIG_DIR, version_base="1.2"):
        config = compose(
            "train",
            overrides=[
                f"experiment={name}",
                f"hydra.searchpath=[file://{EXAMPLES}]",
                "run.work_dir=x",
            ],
        )
    assert config.model is not None and config.data is not None
    resolved = OmegaConf.to_yaml(config, resolve=True)
    for target in re.findall(r"_target_: (schnetpack\.\S+)", resolved):
        hydra.utils.get_object(target)
