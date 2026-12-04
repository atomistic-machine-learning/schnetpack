"""A few steps of `spkmd` in its own process, on the ethanol test model."""

import os
import subprocess
import sys

import h5py
import torch

TESTDATA = os.path.join(os.path.dirname(__file__), "..", "testdata")


def test_spkmd_runs_a_few_steps_and_writes_its_files(tmp_path):
    # importing spk's CLI first registers its config resolvers before spkmd's module
    # is imported, as in a process that uses both
    command = (
        "import schnetpack.cli; from schnetpack.md.cli import simulate; simulate()"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            command,
            f"simulation_dir={tmp_path / 'sim'}",
            "device=cpu",
            "precision=64",
            "seed=7",
            "dynamics.n_steps=5",
            "dynamics.progress=false",
            "+dynamics/thermostat=langevin",
            f"system.molecule_file={os.path.join(TESTDATA, 'md_ethanol.xyz')}",
            f"calculator.model_file={os.path.join(TESTDATA, 'md_ethanol.model')}",
            "calculator.neighbor_list.cutoff=5.0",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr[-3000:]
    assert "version_base" not in result.stderr
    with h5py.File(tmp_path / "sim" / "simulation.hdf5") as f:
        assert f["molecules"].shape[0] == 5
    checkpoint = torch.load(tmp_path / "sim" / "checkpoint.chk", weights_only=False)
    assert checkpoint["step"] == 5
