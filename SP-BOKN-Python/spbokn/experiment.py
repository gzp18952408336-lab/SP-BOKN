"""Operator training, leave-one-task-out supervision and online updates."""

import hashlib
import json
import os
from functools import lru_cache

import numpy as np
import torch

from .config import Settings
from .graph import GraphSelector
from .model import AdaptedModel, FrozenMixture, LocalOperator, ResidualNet
from .prepare import check_descriptors, complete_conditions, load_record, manifest
from .routing import fit_graph, make_input, predict, reference_alpha
from .spectral import distances, medoids
from .training import (Domain, acceptable, adapt, candidate, interpolate, retained, select_observations,
                       train_operator, validate_candidate)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    else:
        torch.save(value, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def state(net):
    return {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}


def bank(anchor, members, cfg):
    holdout = max(1, min(cfg.history_size, len(members) // 3))
    return dict(anchor=anchor, members=list(members), records=[], version=0,
                holdout=members[:holdout], replay=members[holdout:][-cfg.replay_size:])


def associate(b, task, cfg):
    if task in b["members"]:
        return
    b["members"].append(task)
    if len(b["holdout"]) < cfg.history_size and b["replay"] and len(b["members"]) % 3 == 0:
        b["holdout"].append(task)
    else:
        b["replay"] = (b["replay"] + [task])[-cfg.replay_size:]


class Experiment:
    def __init__(self, data, run, device, boundary_dir=None):
        self.run = run
        self.device = torch.device(device)
        self.boundary_dir = boundary_dir
        self.cfg = cfg = Settings.read(run / "settings.json")
        records = manifest(data, cfg)
        check_descriptors(run, records, cfg)
        with np.load(run / "plan.npz") as plan:
            self.ids, self.order = plan["ids"].tolist(), plan["order"].tolist()
            self.z, self.raw, self.proxies = plan["z"], plan["conditions"], plan["proxies"]
            if (int(plan["initial"]), int(plan["groups"])) != (cfg.initial, cfg.groups):
                raise ValueError("Initial partition changed. Prepare a new directory.")
        keep = set(self.ids)
        self.records = [r for r in records if r.task_id in keep]
        if [r.task_id for r in self.records] != self.ids:
            raise ValueError("The task IDs differ from the prepared data")
        digest = hashlib.sha256()
        digest.update(b"swro-physics-v2")
        for name in ("plan.npz", "settings.json"):
            digest.update((run / name).read_bytes())
        if boundary_dir is not None:
            for task_id in self.ids:
                path = boundary_dir / f"{task_id}.npz"
                digest.update(str((path.resolve(), path.stat().st_size, path.stat().st_mtime_ns)).encode())
        self.key = digest.hexdigest()
        self.d = distances(self.z)
        self.initial = self.order[:cfg.initial]
        self.groups = medoids(self.d, self.initial, cfg.groups)
        self.domain = lru_cache(maxsize=cfg.lru_tasks)(self._domain)
        self.configure(self.initial)

    def configure(self, history):
        self.domain.cache_clear()
        conditions = complete_conditions(self.raw, self.proxies, history)
        self.conditions = dict(zip(self.ids, conditions))
        known = conditions[history]
        std = known.std(0)
        std[std < 1e-12] = 1
        self.c = (conditions - known.mean(0)) / std

    def _domain(self, i):
        task = load_record(self.records[i], self.run / "mesh", self.cfg, self.conditions)
        return Domain.create(task, self.c[i], self.cfg, self.boundary_dir, self.device)

    def operator(self, weights):
        net = LocalOperator(self.cfg.op_width, self.cfg.op_depth)
        net.load_state_dict(weights)
        return net.to(self.device).eval().requires_grad_(False)

    def graph(self):
        torch.manual_seed(self.cfg.seed)
        return GraphSelector(self.z.shape[1], width=self.cfg.graph_width, heads=self.cfg.heads,
                             temperature=self.cfg.temperature).to(self.device)

    def cached(self, path, create):
        if not path.exists():
            save(path, {"key": self.key, "payload": create()})
        obj = load(path)
        if obj["key"] != self.key:
            raise ValueError(f"Incompatible run inputs at {path}. Choose a separate directory.")
        return obj["payload"]

    def initial_operator(self, j):
        anchor, members = self.groups[j]
        def train():
            net = train_operator(self.domain, members, self.cfg, self.device, self.cfg.seed + j)
            for i in members:
                self.export(i, net, {"operator": j, "anchor": self.ids[anchor]})
            return state(net)
        path = self.run / "initial"
        weights = self.cached(path / f"op-{j}.pt", train)
        self.probes(path, j, self.operator(weights), self.initial, anchor, members)
        return weights

    def probes(self, path, j, net, history, anchor, members):
        # Measure transfer outside the source cluster, using only visible history.
        cfg = self.cfg
        other = sorted(set(history) - set(members), key=lambda i: (self.d[i, anchor], i))
        def measure():
            records = []
            for i in other[:cfg.historical_probes]:
                domain = self.domain(i)
                seed = cfg.seed + self.ids[i]
                rows = retained(domain.task, cfg.retention, np.random.default_rng(seed))
                direct = domain.metrics(net, "val_op", cfg.eval_batch)["relative_l2"]
                adapted, cost = adapt(domain, FrozenMixture([net], [1.]), rows, cfg, seed)
                error = domain.metrics(adapted, "val_op", cfg.eval_batch)["relative_l2"]
                records.append(dict(task=i, gain=direct - error, cost=cost, error=error))
            return records
        return self.cached(path / f"history-{j}.pt", measure)

    def route(self, history, banks, i):
        dist = self.d[i, [b["anchor"] for b in banks]]
        selected = np.argsort(dist, kind="stable")[:self.cfg.k_op].tolist()
        inputs = make_input(self.z, self.c, self.d, history, banks, i, selected)
        return selected, inputs

    def supervision(self, nets, target, inputs, selected):
        idx = target.task.val_op
        scale = torch.as_tensor(target.physics.q_scale, dtype=torch.float64)
        y = torch.as_tensor(target.task.q[idx], dtype=torch.float64) / scale
        predictions = torch.stack([target.prediction(net, idx, self.cfg.eval_batch) / scale
                                   for net in nets])
        costs = inputs["operator_features"][selected, -2]
        return reference_alpha(predictions, y, costs, self.cfg.cost_weight)

    def assess(self, net, b, target, idx, gates, seed):
        cfg = self.cfg
        proposal = candidate(net, target, b["replay"], self.domain, cfg, seed)
        def evaluate(model):
            return validate_candidate(model, target, idx, b["holdout"], self.domain, cfg, seed)
        before = evaluate(net)
        accepted, best = net, 0.
        results = []
        best_score = before["direct"]
        for gate in gates:
            trial = interpolate(net, proposal, gate)
            after = evaluate(trial)
            ok = acceptable(before, after, cfg)
            results.append(dict(gate=float(gate), passed=ok, **after))
            if ok and after["direct"] < best_score:
                best_score = after["direct"]
                accepted, best = trial, float(gate)
        return accepted, best, dict(before=before, trials=results)

    def replay(self, index):
        cfg = self.cfg
        i = self.initial[index]
        fold = self.run / "replay" / str(self.ids[i])
        history = [k for k in self.initial if k != i]
        def run_fold():
            self.configure(history)
            groups = medoids(self.d, history, cfg.groups)
            banks = [bank(m, members, cfg) for m, members in groups]
            sources = []
            for j, (anchor, members) in enumerate(groups):
                def train():
                    net = train_operator(self.domain, members, cfg, self.device,
                                         cfg.seed + 1000 * (1 + index) + j)
                    return state(net)
                net = self.operator(self.cached(fold / f"op-{j}.pt", train))
                sources.append(net)
                banks[j]["records"] = self.probes(fold, j, net, history, anchor, members)
            selected, inputs = self.route(history, banks, i)
            nets = [sources[j] for j in selected]
            target = self.domain(i)
            alpha = self.supervision(nets, target, inputs, selected)
            mixture = FrozenMixture(nets, alpha)
            seed = cfg.seed + self.ids[i]
            idx, _ = select_observations(target, mixture, self.d[i, history], cfg, seed)
            gates = []
            for j, net in zip(selected, nets):
                def evaluate():
                    _, gate, outcome = self.assess(net, banks[j], target, idx, cfg.gate_grid, seed)
                    return gate, outcome
                gate, _ = self.cached(fold / f"gate-{j}.pt", evaluate)
                gates.append(gate)
            return inputs, alpha, torch.tensor(gates)
        try:
            return self.cached(fold / "sample.pt", run_fold)
        finally:
            self.configure(self.initial)

    def export(self, i, net, info, prior=None, indices=None):
        cfg = self.cfg
        domain = self.domain(i)
        task = domain.task
        out = self.run / "tasks" / str(task.task_id)
        meta = dict(task_id=task.task_id, estimated=bool(np.isnan(self.raw[i]).any()),
                    boundary="mesh" if self.boundary_dir else "inferred", **info)
        meta["test"] = domain.metrics(net, "test", cfg.eval_batch)
        if prior is not None:
            meta["prior_test"] = domain.metrics(prior, "test", cfg.eval_batch)
        prediction = dict(op_width=cfg.op_width, op_depth=cfg.op_depth, res_width=cfg.res_width,
                          res_depth=cfg.res_depth, condition=domain.condition.cpu(), lo=domain.lo.cpu(),
                          span=domain.span.cpu(), shift=domain.shift.cpu(), scale=domain.scale.cpu(),
                          adapted=prior is not None, weights=state(net))
        save(out / "solution.pt", prediction)
        if indices is not None:
            np.savez_compressed(out / "observations.npz", rows=task.row_ids[indices],
                                descriptor_rows=task.row_ids[task.desc])
        save(out / "metrics.json", meta)

    def expand(self, pool, banks, operators, step):
        cfg = self.cfg
        additions = []
        if len(pool) < cfg.new_min:
            return pool, additions
        fresh = []
        for anchor, members in medoids(self.d, pool, max(1, len(pool) // cfg.new_min)):
            spread = self.d[anchor, members].mean()
            if len(members) < cfg.new_min or spread > cfg.tau_group:
                continue
            net = train_operator(self.domain, members, cfg, self.device,
                                 cfg.seed + 100000 + step + anchor, new=True)
            errors = [self.domain(k).metrics(net, "val_new", cfg.eval_batch)["relative_l2"]
                      for k in members]
            ok = float(np.mean(errors)) <= cfg.tau_mean and max(errors) <= cfg.tau_max
            additions.append(dict(anchor=self.ids[anchor], members=[self.ids[k] for k in members],
                                  spread=float(spread), mean=float(np.mean(errors)),
                                  maximum=max(errors), passed=ok))
            if ok:
                b = bank(anchor, members, cfg)
                b["records"] = [dict(task=k, error=err) for k, err in zip(members, errors)]
                banks.append(b)
                operators.append(net)
                fresh.extend(members)
        used = set(fresh)
        return [k for k in pool if k not in used], additions

    def initialize(self):
        cfg = self.cfg
        def start():
            operators = [self.initial_operator(j) for j in range(cfg.groups)]
            samples = [self.replay(i) for i in range(cfg.initial)]
            graph = self.graph()
            loss = fit_graph(graph, samples, cfg, cfg.graph_epochs)
            print(f"Graph initialized, loss={loss:.6g}", flush=True)
            banks = [bank(m, members, cfg) for m, members in self.groups]
            for j, b in enumerate(banks):
                b["records"] = load(self.run / "initial" / f"history-{j}.pt")["payload"]
            return dict(graph=state(graph), operators=operators, step=cfg.initial, pool=[], banks=banks)
        return self.cached(self.run / "latest.pt", start)

    def sequential(self, count=None):
        cfg = self.cfg
        current = self.initialize()
        graph = self.graph()
        graph.load_state_dict(current["graph"])
        graph.eval().requires_grad_(False)
        banks = current["banks"]
        pool = current["pool"]
        operators = [self.operator(w) for w in current["operators"]]
        start = current["step"]
        end = len(self.order) if count is None else min(len(self.order), start + count)
        for pos in range(start, end):
            i, history = self.order[pos], self.order[:pos]
            task_id, step = self.ids[i], pos + 1
            seed = cfg.seed + task_id
            print(f"Task {step}/{len(self.order)}  id={task_id}  operators={len(banks)}", flush=True)
            target = self.domain(i)
            selected, inputs = self.route(history, banks, i)
            resume = self.run / "in_progress.pt"
            pending = load(resume) if resume.exists() else {}
            if pending.get("step") != step or pending.get("key") != self.key:
                pending = {}
            if pending:
                if pending["selected"] != selected:
                    raise ValueError("Inconsistent candidate order at restart")
                alpha, beta = pending["alpha"].to(self.device), pending["beta"].to(self.device)
            else:
                alpha, beta = predict(graph, inputs, cfg)
            nets = [operators[j] for j in selected]
            mixture = FrozenMixture(nets, alpha)
            if pending:
                idx, budget = pending["indices"].numpy(), pending["budget"]
                residual = ResidualNet(cfg.res_width, cfg.res_depth).to(self.device)
                residual.load_state_dict(pending["residual"])
                model = AdaptedModel(mixture, residual).eval().requires_grad_(False)
                seconds = pending["seconds"]
            else:
                idx, budget = select_observations(target, mixture, self.d[i, history], cfg, seed)
                model, seconds = adapt(target, mixture, idx, cfg, seed)
                pending = dict(key=self.key, step=step, selected=selected, alpha=alpha.cpu(),
                               beta=beta.cpu(), indices=torch.from_numpy(idx), budget=budget,
                               residual=state(model.residual), seconds=seconds, decisions={})
                save(resume, pending)
            error = target.metrics(model, "val_task", cfg.eval_batch)["relative_l2"]
            distance = float(self.d[i, banks[selected[0]]["anchor"]])
            uncovered = distance > cfg.tau_distance and (error > cfg.tau_error or seconds > cfg.tau_seconds)
            if uncovered:
                pool.append(i)
            alpha_ref = self.supervision(nets, target, inputs, selected)
            trials, gates = [], []
            for j, net, gate in zip(selected, nets, beta.tolist()):
                b = banks[j]
                before_version = b["version"]
                if j in pending["decisions"]:
                    weights, committed, outcome = pending["decisions"][j]
                    update = self.operator(weights) if committed else net
                else:
                    update, committed, outcome = self.assess(net, b, target, idx, [gate], seed)
                    pending["decisions"][j] = (state(update) if committed else None, committed, outcome)
                    save(resume, pending)
                old = outcome["before"]
                b["records"].append(dict(task=i, gain=old["direct"] - old["adapted"],
                                         cost=old["seconds"], error=old["adapted"]))
                if committed:
                    operators[j] = update
                    b["version"] += 1
                    associate(b, i, cfg)
                gates.append(committed)
                trials.append(dict(operator=j, anchor=self.ids[b["anchor"]], pre=before_version,
                                   post=b["version"], **outcome))
            # Save the graph as seen at arrival, before this task had an outcome.
            sample = (inputs, alpha_ref, torch.tensor(gates))
            save(self.run / "online" / f"{step}.pt", sample)
            additions = []
            if (step - cfg.initial) % cfg.interval == 0 or step == len(self.order):
                pool, additions = self.expand(pool, banks, operators, step)
                first = step - ((step - cfg.initial - 1) % cfg.interval)
                replay = [load(self.run / "online" / f"{k}.pt") for k in range(first, step + 1)]
                fit_graph(graph, replay, cfg, cfg.refresh_epochs)
            info = dict(step=step, operators=selected, alpha=alpha.tolist(), beta=beta.tolist(),
                        budget=budget, val_task=error, adaptation_seconds=seconds, distance=distance,
                        uncovered=uncovered, consolidation=trials, expansion=additions,
                        operator_count=len(banks))
            self.export(i, model, info, mixture, idx)
            current = dict(graph=state(graph), operators=[state(net) for net in operators],
                           step=step, banks=banks, pool=pool)
            save(self.run / "latest.pt", {"key": self.key, "payload": current})
            save(resume, {})
