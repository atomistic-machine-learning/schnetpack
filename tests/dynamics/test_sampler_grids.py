"""
One time grid per variable: the times each update steps on, the time keys
the model reads, and the grid ListGrid.
"""

import hydra
import pytest
import torch
from omegaconf import OmegaConf

from schnetpack import properties
from schnetpack.dynamics import (
    AncestralUpdate,
    FieldCalculator,
    KarrasGrid,
    ListGrid,
    Sampler,
    SDEUpdate,
    TimeGrid,
    UniformGrid,
    Update,
)
from schnetpack.generative import (
    VP,
    EpsParametrization,
    FlowMatching,
    GaussianInterpolant,
    GaussianPrior,
    LogitsParametrization,
    MaskNoising,
    Variable,
)

N_ATOMS = (3, 4)
SHARED_KEYS = (properties.t, "t_structure")


def structures(seed=1):
    """Two structures with positions and a per-structure y."""
    generator = torch.Generator().manual_seed(seed)
    n_atoms = torch.tensor(N_ATOMS)
    return {
        properties.n_atoms: n_atoms,
        properties.idx_m: torch.repeat_interleave(torch.arange(len(N_ATOMS)), n_atoms),
        properties.Z: torch.ones(sum(N_ATOMS), dtype=torch.long),
        properties.R: torch.randn(
            sum(N_ATOMS), 3, generator=generator, dtype=torch.float64
        ),
        "y": torch.randn(len(N_ATOMS), 2, generator=generator, dtype=torch.float64),
    }


def variables():
    """Positions per atom and y per structure, both on VP with an eps head."""
    pos = Variable(
        name="positions",
        view=properties.R,
        per="atom",
        noising=GaussianInterpolant(VP(), prior=GaussianPrior(centered=False)),
        parametrization=EpsParametrization(),
        output_key="eps_R",
    )
    y = Variable(
        name="y",
        view="y",
        per="structure",
        noising=GaussianInterpolant(
            VP(), prior=GaussianPrior(centered=False, key="y", per="structure", dim=2)
        ),
        parametrization=EpsParametrization(),
        output_key="eps_y",
    )
    return pos, y


def network(batch):
    """A toy network that reads the time of each variable under its own key."""
    r, y = batch[properties.R], batch["y"]
    return {
        "eps_R": 0.3 * torch.tanh(r) * (1.0 + batch["t_positions"][:, None]),
        "eps_y": 0.2 * torch.sin(y) + batch["t_structure_y"][:, None],
    }


def shared_time_network(batch):
    """The same network trained on one time: it reads the shared keys."""
    r, y = batch[properties.R], batch["y"]
    return {
        "eps_R": 0.3 * torch.tanh(r) * (1.0 + batch[properties.t][:, None]),
        "eps_y": 0.2 * torch.sin(y) + batch["t_structure"][:, None],
    }


def sample(grid, model=network, seed=3, n_steps=5):
    pos, y = variables()
    sampler = Sampler(
        FieldCalculator(model), [SDEUpdate(pos), AncestralUpdate(y)], [pos, y], grid
    )
    torch.manual_seed(seed)
    return sampler.run(structures(), n_steps)


class Noted(Update):
    """Two stages, at t and half way; notes its times and leaves the variable."""

    n_stages = 2
    nodes = (0.0, 0.5)

    def __init__(self, variable):
        super().__init__(variable)
        self.times = []

    def stage(self, stage, batch, outputs, t_stage, start, t, t_next, data):
        self.times.append((float(t_stage), float(t), float(t_next)))
        return dict(batch), self.variable.read(batch)


def close(times, expected):
    """Whether the noted times of an update are the expected ones."""
    return torch.allclose(torch.tensor(times), torch.tensor(expected))


def noted_sampler(grid, calls):
    pos, y = variables()

    def model(batch):
        calls.append(batch)
        return {}

    updates = [Noted(pos), Noted(y)]
    return Sampler(FieldCalculator(model), updates, [pos, y], grid), updates


# --- one grid for all variables ---------------------------------------------- #


@pytest.mark.parametrize("model", [network, shared_time_network])
def test_the_same_grid_for_every_variable_samples_as_the_shared_grid(model):
    grid = KarrasGrid(t_min=1e-3)
    shared = sample(grid, model)
    for grids in (
        {"positions": grid, "y": grid},
        # two grids with the same times: still one time for all variables
        {"positions": grid, "y": KarrasGrid(t_min=1e-3)},
    ):
        out = sample(grids, model)
        assert out.keys() == shared.keys()
        for key in (properties.R, "y", *SHARED_KEYS, "t_positions", "t_y"):
            assert torch.equal(out[key], shared[key])


def test_a_shared_grid_writes_the_shared_keys_and_those_of_every_variable():
    calls = []
    sampler, _ = noted_sampler(UniformGrid(1.0, 0.0), calls)
    out = sampler.run(structures(), 2)
    n_atoms, n_structures = sum(N_ATOMS), len(N_ATOMS)
    # two stages per step; the second step runs from 0.5 to 0
    for batch, t in zip([*calls, out], [1.0, 0.75, 0.5, 0.25, 0.0]):
        expected = torch.full((n_atoms,), t, dtype=torch.float64)
        for key in (properties.t, "t_positions", "t_y"):
            assert torch.equal(batch[key], expected)
        for key in ("t_structure", "t_structure_y"):
            assert torch.equal(batch[key], expected[:n_structures])
        assert "t_structure_positions" not in batch


# --- one grid per variable --------------------------------------------------- #


def test_each_update_steps_on_the_times_of_its_own_grid():
    calls = []
    grids = {"positions": UniformGrid(1.0, 0.0), "y": ListGrid([0.8, 0.2, 0.1])}
    sampler, (pos_update, y_update) = noted_sampler(grids, calls)
    out = sampler.run(structures(), 2)

    # (t_stage, t, t_next) of the two stages of the two steps
    assert close(
        pos_update.times,
        [(1.0, 1.0, 0.5), (0.75, 1.0, 0.5), (0.5, 0.5, 0.0), (0.25, 0.5, 0.0)],
    )
    assert close(
        y_update.times,
        [(0.8, 0.8, 0.2), (0.5, 0.8, 0.2), (0.2, 0.2, 0.1), (0.15, 0.2, 0.1)],
    )

    n_atoms, n_structures = sum(N_ATOMS), len(N_ATOMS)
    assert len(calls) == 4
    for batch, (t_pos, _, _), (t_y, _, _) in zip(
        calls, pos_update.times, y_update.times
    ):
        # the time of every variable per atom, as the network reads it
        assert batch["t_positions"].shape == batch["t_y"].shape == (n_atoms,)
        assert batch["t_positions"].tolist() == pytest.approx([t_pos] * n_atoms)
        assert batch["t_y"].tolist() == pytest.approx([t_y] * n_atoms)
        # and per structure for the variable with one row per structure
        assert batch["t_structure_y"].tolist() == pytest.approx([t_y] * n_structures)
        assert "t_structure_positions" not in batch
        # no time is shared
        assert not any(key in batch for key in SHARED_KEYS)

    # the final batch is at the end of each grid
    assert out["t_positions"].tolist() == [0.0] * n_atoms
    assert out["t_structure_y"].tolist() == pytest.approx([0.1] * n_structures)
    assert not any(key in out for key in SHARED_KEYS)


def test_hooks_see_the_times_of_every_variable():
    from schnetpack.dynamics.hooks import Hook

    class Times(Hook):
        def __init__(self):
            self.seen = []

        def after_step(self, batch, step, n_steps):
            self.seen.append((float(batch["t_positions"][0]), float(batch["t_y"][0])))
            assert not any(key in batch for key in SHARED_KEYS)
            return batch

    hook = Times()
    pos, y = variables()
    sampler = Sampler(
        FieldCalculator(network),
        [SDEUpdate(pos), AncestralUpdate(y)],
        [pos, y],
        grid={"positions": UniformGrid(1.0, 0.0), "y": UniformGrid(0.5, 0.0)},
        hooks=[hook],
    )
    sampler.run(structures(), 2)
    assert hook.seen == [(0.5, 0.25), (0.0, 0.0)]


def test_grids_that_differ_change_the_sample_and_a_shared_time_network_fails():
    grid = UniformGrid(1.0, 1e-3)
    grids = {"positions": grid, "y": UniformGrid(0.5, 1e-3)}
    shared, own = sample(grid), sample(grids)
    assert torch.isfinite(own[properties.R]).all() and torch.isfinite(own["y"]).all()
    assert not torch.allclose(own["y"], shared["y"])
    # no stale shared time: a network that reads it fails
    with pytest.raises(KeyError):
        sample(grids, shared_time_network)


def test_step_takes_one_time_or_one_per_variable():
    pos, y = variables()
    updates = [Noted(pos), Noted(y)]
    seen = []
    sampler = Sampler(
        FieldCalculator(lambda batch: seen.append(batch) or {}), updates, [pos, y]
    )
    t, t_next = torch.tensor(0.6), torch.tensor(0.2)
    sampler.step(structures(), t, t_next)
    assert all(key in seen[0] for key in SHARED_KEYS)
    assert updates[0].times == updates[1].times
    assert close(updates[0].times, [(0.6, 0.6, 0.2), (0.4, 0.6, 0.2)])

    # the time at the start shared, the one at the end per variable
    stale = sampler.calculator.with_time(structures(), t)
    sampler.step(stale, t, {"positions": t_next, "y": torch.tensor(0.4)})
    assert not any(key in seen[2] for key in SHARED_KEYS)
    assert close(updates[0].times[2:], [(0.6, 0.6, 0.2), (0.4, 0.6, 0.2)])
    assert close(updates[1].times[2:], [(0.6, 0.6, 0.4), (0.5, 0.6, 0.4)])


# --- checks ------------------------------------------------------------------ #


def test_a_mapping_of_grids_needs_exactly_one_grid_per_variable():
    pos, y = variables()
    calculator, grid = FieldCalculator(network), UniformGrid()
    updates = [SDEUpdate(pos), AncestralUpdate(y)]
    with pytest.raises(ValueError, match=r"without one: \['y'\]"):
        Sampler(calculator, updates, [pos, y], grid={"positions": grid})
    with pytest.raises(ValueError, match=r"not among the variables: \['cell'\]"):
        Sampler(
            calculator,
            updates,
            [pos, y],
            grid={"positions": grid, "y": grid, "cell": grid},
        )
    sampler = Sampler(
        calculator, updates, [pos, y], grid={"y": grid, "positions": grid}
    )
    assert list(sampler.grids) == ["positions", "y"]


def test_grids_need_the_same_number_of_times():
    class Longer(TimeGrid):
        def __call__(self, n_steps, dtype=None, device=None):
            return torch.linspace(self.t_start, self.t_end, n_steps + 2, dtype=dtype)

    with pytest.raises(ValueError, match="number of times"):
        sample({"positions": UniformGrid(), "y": Longer()})


def test_a_masked_variable_is_checked_against_its_own_grid():
    pos, _ = variables()
    z = Variable(
        name="types",
        view=properties.Z,
        per="atom",
        noising=MaskNoising(FlowMatching(t_min=1e-2, t_max=1.0)),
        parametrization=LogitsParametrization(10),
        output_key="type_logits",
    )
    calculator = FieldCalculator(network)
    updates = [SDEUpdate(pos), AncestralUpdate(z)]
    high, low = UniformGrid(1.0, 0.1), UniformGrid(1.0, 1e-2)
    Sampler(calculator, updates, [z, pos], grid={"types": low, "positions": high})
    with pytest.raises(ValueError, match="t_min 0.01 of 'types'"):
        Sampler(calculator, updates, [z, pos], grid={"types": high, "positions": low})


# --- grids ------------------------------------------------------------------- #


def test_list_grid_interpolates_its_table_over_the_steps():
    grid = ListGrid([1.0, 0.5, 0.1, 0.0])
    assert (grid.t_start, grid.t_end) == (1.0, 0.0)
    # as many steps as intervals: the table
    assert grid(3).tolist() == [1.0, 0.5, 0.1, 0.0]
    assert grid(6).tolist() == pytest.approx([1.0, 0.75, 0.5, 0.3, 0.1, 0.05, 0.0])
    assert grid(2).tolist() == pytest.approx([1.0, 0.3, 0.0])
    # the ends of the table are hit exactly, in any dtype
    for n_steps in (1, 4, 7):
        t = ListGrid([0.9, 0.3, 0.3, 1e-3])(n_steps, dtype=torch.float32)
        assert t.dtype == torch.float32 and t.shape == (n_steps + 1,)
        assert t[0] == torch.tensor(0.9) and t[-1] == torch.tensor(1e-3)
        assert (t[1:] <= t[:-1]).all()
    assert ListGrid([0.0, 0.2, 1.0])(4).tolist() == pytest.approx(
        [0.0, 0.1, 0.2, 0.6, 1.0]
    )


@pytest.mark.parametrize("times", [[], [1.0], [1.0, 0.2, 0.5], [0.0, 0.5, 0.4]])
def test_list_grid_needs_a_monotone_table_of_two_times(times):
    with pytest.raises(ValueError):
        ListGrid(times)


def test_a_grid_per_variable_instantiates_from_a_config():
    config = OmegaConf.create(
        """
        positions:
          _target_: schnetpack.dynamics.KarrasGrid
          t_min: 1e-3
        types:
          _target_: schnetpack.dynamics.UniformGrid
          t_start: 0.5
          t_end: 0.0
        cell:
          _target_: schnetpack.dynamics.ListGrid
          times: [1.0, 0.5, 0.0]
        """
    )
    grids = hydra.utils.instantiate(config, _convert_="all")
    assert isinstance(grids, dict)
    assert isinstance(grids["positions"], KarrasGrid)
    assert grids["types"].t_start == 0.5
    assert grids["cell"](2).tolist() == [1.0, 0.5, 0.0]
