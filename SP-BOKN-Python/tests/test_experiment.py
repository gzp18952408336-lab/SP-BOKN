import csv
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

from spbokn.config import Settings
from spbokn.data import CONDITION_COLUMNS
from spbokn.experiment import Experiment, load
from spbokn.predict import load_solution
from spbokn.prepare import make_plan, prepare
from spbokn.spectral import distances, medoids, nearest_order, signature
from spbokn.training import acceptable, select_observations
from spbokn.model import FrozenMixture, LocalOperator


def small_case(tmp_path):
    data = tmp_path / "data"
    run = tmp_path / "run"
    data.mkdir()
    cfg = Settings(expected=6, initial=4, groups=2, k_task=2, k_op=2,
                   grid=(10, 7, 6), modes=(2, 1, 1), desc_count=32, op_width=8,
                   op_depth=2, res_width=8, res_depth=2, graph_width=8, heads=2,
                   op_steps=3, adapt_steps=1, cons_steps=1, graph_epochs=1,
                   refresh_epochs=1, gate_grid=(.5,), batch=12, interior_batch=6,
                   boundary_batch=8, eval_batch=128, interval=2, new_min=2,
                   tau_distance=0., tau_error=0., tau_group=2., tau_mean=10., tau_max=10.)
    table = tmp_path / "conditions.csv"
    with table.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["task_id", *CONDITION_COLUMNS])
        for i in range(1, 7):
            writer.writerow([i, .002, .0004, .0003, .0004, .0003, .00061, 42, .05 + i * .01])
            grid = np.indices((12, 8, 6)).reshape(3, -1).T / [11, 7, 5]
            x, y, z = grid.T
            u = .4 * z * (1 - z) * (1 + .02 * np.cos(i * y))
            values = np.column_stack([grid * [.02, .003, .0006], u, y * .002, z * .002,
                                      (1 - x) * (30 + i), 611 + i * z, u])
            with (data / f"Results_{i}.csv").open("w") as stream:
                stream.write(f"% Nodes,{len(x)}\n% Length unit,m\n")
                stream.write("% x,y,z,u3 (m/s),v3 (m/s),w3 (m/s),p3 (Pa),c2 (mol/m^3),spf3.U (m/s)\n")
                np.savetxt(stream, values, delimiter=",")
    prepare(data, run, cfg)
    make_plan(data, run, cfg, table)
    return data, run, cfg, table


def test_signature_and_order():
    f = np.random.default_rng(2).normal(size=(8, 7, 6, 4))
    z = signature(f, (2, 1, 1))
    np.testing.assert_allclose(z, signature(np.roll(f, 3, axis=0), (2, 1, 1)), atol=1e-12)
    assert np.isclose(z @ z, 3.)
    d = distances(np.array([[1, 0], [0, 1], [1, .1], [.1, 1.]]))
    assert nearest_order(d) == [0, 2, 3, 1]
    groups = medoids(d, list(range(4)), 2)
    assert sorted(sorted(g) for _, g in groups) == [[0, 2], [1, 3]]
    assert all(anchor in members for anchor, members in groups)


def test_budget_and_split_guard(tmp_path):
    data, run, cfg, table = small_case(tmp_path)
    with pytest.raises(ValueError, match="split"):
        make_plan(data, run, replace(cfg, seed=43), table)
    ex = Experiment(data, run, "cpu")
    target = ex.domain(0)
    torch.testing.assert_close(target.shift[-1], torch.tensor(cfg.c_in))
    torch.testing.assert_close(target.scale[-1], torch.tensor(cfg.c_m - cfg.c_in))
    assert target.physics.q_scale == tuple(cfg.q_scale)
    mix = FrozenMixture([LocalOperator(8, 2), LocalOperator(8, 2)], [.5, .5])
    idx, stats = select_observations(target, mix, np.array([.1, .2]), replace(cfg, adaptive=True), 9)
    assert len(idx) == len(set(idx))
    assert set(target.task.desc) <= set(idx) <= set(target.task.pool)
    assert cfg.eta_min <= stats["nominal"] <= cfg.eta_max
    assert stats["realized"] == len(idx) / len(target.task.pool)


def test_acceptance_needs_all_three_checks():
    cfg = Settings()
    before = dict(direct=.4, adapted=.2, history=.3)
    after = dict(direct=.39, adapted=.2, history=.3)
    assert acceptable(before, after, cfg)
    for key in before:
        assert not acceptable(before, {**after, key: before[key] + .01}, cfg)


def test_replay_restart_and_solution(tmp_path):
    data, run, cfg, _ = small_case(tmp_path)
    ex = Experiment(data, run, "cpu")
    ex.initialize()
    start = load(run / "latest.pt")["payload"]
    assert start["step"] == 4
    for b in start["banks"]:
        assert set(b["replay"]).isdisjoint(b["holdout"])
    original = ex.assess
    calls = []

    def stop_after_one(*args):
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError
        return original(*args)

    with patch.object(ex, "assess", side_effect=stop_after_one), pytest.raises(InterruptedError):
        ex.sequential(count=1)
    assert len(load(run / "in_progress.pt")["decisions"]) == 1
    ex = Experiment(data, run, "cpu")
    with patch("spbokn.experiment.adapt", side_effect=AssertionError):
        ex.sequential(count=1)
    assert load(run / "latest.pt")["payload"]["step"] == 5
    i = ex.order[4]
    out = run / "tasks" / str(ex.ids[i])
    solution = load_solution(out / "solution.pt")
    task = ex.domain(i).task
    pred = solution(task.x[task.test]).numpy()
    y = task.q[task.test]
    error = np.linalg.norm((pred - y) / cfg.q_scale) / np.linalg.norm(y / cfg.q_scale)
    metrics = json.loads((out / "metrics.json").read_text())
    assert np.isclose(error, metrics["test"]["relative_l2"])
    snapshot = load(out / "solution.pt")["weights"]
    for j, source in enumerate(metrics["operators"]):
        for key, value in start["operators"][source].items():
            assert torch.equal(snapshot[f"mixture.operators.{j}.{key}"], value)
    ex.sequential()
    latest = load(run / "latest.pt")["payload"]
    assert latest["step"] == 6 and len(latest["banks"]) == 3
    assert load_solution(run / "tasks" / "1" / "solution.pt")(task.x[:3]).shape == (3, 5)
    assert load(run / "in_progress.pt") == {}
