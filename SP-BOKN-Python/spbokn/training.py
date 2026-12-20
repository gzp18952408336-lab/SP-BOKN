"""Physics-constrained optimization and task-level validation."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .model import AdaptedModel, FrozenMixture, LocalOperator, ResidualNet
from .physics import (Physics, boundary_loss, data_loss, pde_residual,
                      prepare_boundary, sampling_indicators)


def tensor(a, device):
    return torch.as_tensor(a, dtype=torch.float32, device=device)


@dataclass
class Domain:
    task: object
    bc: object
    physics: Physics
    lo: torch.Tensor
    span: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor
    condition: torch.Tensor

    @classmethod
    def create(cls, task, condition, cfg, boundary_dir, device):
        path = None if boundary_dir is None else boundary_dir / f"{task.task_id}.npz"
        bc = prepare_boundary(task, path, c_in=cfg.c_in, c_m=cfg.c_m)
        length = task.hi[2] - task.lo[2]
        phys = Physics(cfg.rho, cfg.mu, cfg.diffusivity, length, cfg.q_scale)
        c_min, c_max = sorted((bc.c_in, bc.c_m))
        c_scale = c_max - c_min or cfg.q_scale[-1]
        output_scale = (*cfg.q_scale[:4], c_scale)
        return cls(task, bc, phys, tensor(task.lo, device), tensor(task.hi - task.lo, device),
                   tensor(output_scale, device), tensor([0, 0, 0, 0, c_min], device),
                   tensor(condition, device))

    @property
    def device(self):
        return self.lo.device

    def coords(self, xyz):
        return 2 * (xyz - self.lo) / self.span - 1

    def field(self, net):
        return lambda x: net(self.coords(x), self.condition) * self.scale + self.shift

    def loss(self, net, selected, rng, cfg, weights):
        idx = selected[rng.integers(len(selected), size=cfg.batch)]
        xyz = tensor(self.task.x[idx], self.device)
        target = tensor(self.task.q[idx], self.device)
        field = self.field(net)
        if isinstance(net, AdaptedModel):
            pred, delta = net.parts(self.coords(xyz), self.condition)
            pred = pred * self.scale + self.shift
            delta = delta * self.scale / delta.new_tensor(self.physics.q_scale)
            penalty = weights[3] * delta.square().sum(1).mean()
        else:
            pred, penalty = field(xyz), 0.
        interior = self.bc.interior
        points = tensor(interior[rng.integers(len(interior), size=cfg.interior_batch)], self.device)
        bc = self.bc.sample(cfg.boundary_batch, rng, self.device)
        pde = pde_residual(field, points, self.physics).square().sum(1).mean()
        return (weights[0] * data_loss(pred, target, self.physics)
                + weights[1] * pde + weights[2] * boundary_loss(field, bc, self.physics)
                + penalty)

    @torch.no_grad()
    def prediction(self, net, indices, batch):
        field = self.field(net)
        return torch.cat([field(tensor(self.task.x[indices[k:k+batch]], self.device)).cpu()
                          for k in range(0, len(indices), batch)])

    def metrics(self, net, split, batch):
        idx = getattr(self.task, split)
        y = self.task.q[idx]
        pred = self.prediction(net, idx, batch).numpy()
        diff = pred - y
        scale = np.array(self.physics.q_scale)
        denom = np.square(y / scale).sum()
        if denom <= 0:
            raise ValueError("Empty reference norm")
        relative = np.sqrt(np.square(diff / scale).sum() / denom)
        if not np.isfinite(relative):
            raise FloatingPointError("Non-finite evaluation error")
        scores = {}
        for name, truth, estimate in [
            ("u", y[:, 0], pred[:, 0]), ("v", y[:, 1], pred[:, 1]),
            ("w", y[:, 2], pred[:, 2]), ("p", y[:, 3], pred[:, 3]),
            ("c", y[:, 4], pred[:, 4]),
            ("speed", np.linalg.norm(y[:, :3], axis=1), np.linalg.norm(pred[:, :3], axis=1)),
        ]:
            ss = np.square(truth - truth.mean()).sum()
            scores[name] = float(1 - np.square(estimate - truth).sum() / ss) if ss else None
        return {"relative_l2": float(relative), "r2": scores}


def retained(task, ratio, rng, priority=None):
    count = round(len(task.pool) * ratio)
    if count < len(task.desc) or count > len(task.pool):
        raise ValueError(f"Task {task.task_id}: descriptor count exceeds budget or invalid ratio")
    mask = ~np.isin(task.pool, task.desc)
    choices = task.pool[mask]
    if count == len(task.pool):
        return task.pool.copy()
    probabilities = None
    if priority is not None:
        w = np.asarray(priority[mask], dtype=np.float64)
        probabilities = w / w.sum()
    chosen = rng.choice(choices, size=count - len(task.desc), replace=False, p=probabilities)
    return np.concatenate((task.desc, chosen))


def select_observations(domain, mixture, distances, cfg, seed):
    task = domain.task
    rng = np.random.default_rng(seed)
    ratio = cfg.retention
    stats = {}
    if cfg.adaptive:
        interior = domain.bc.interior
        idx = rng.choice(len(interior), min(len(interior), cfg.interior_batch), replace=False)
        f = pde_residual(domain.field(mixture), tensor(interior[idx], domain.device), domain.physics)
        complexity = float(f.detach().square().sum(1).mean().sqrt())
        rho = np.exp(-np.sort(distances)[:cfg.k_task] / cfg.density_scale).mean()
        weight = cfg.complexity_weight
        ratio = cfg.eta_min + (cfg.eta_max - cfg.eta_min) * (
            weight * complexity / (1 + complexity) + (1 - weight) * (1 - rho))
        stats = {"complexity": complexity, "density": float(rho)}
    if ratio < 1:
        fields = [domain.field(net) for net in mixture.operators]
        signals = []
        for start in range(0, len(task.pool), cfg.eval_batch):
            rows = task.pool[start:start + cfg.eval_batch]
            xyz = tensor(task.x[rows], domain.device)
            a, v = sampling_indicators(fields, mixture.alpha, xyz, domain.physics)
            signals.append(torch.stack([a, v]).detach().cpu().numpy())
        av = np.concatenate(signals, axis=1)
        a, v = av / (av.max(1, keepdims=True) + 1e-12)
        ws, k = cfg.variation_weight, cfg.concentration
        priority = 1 - k + k * (ws * a + (1 - ws) * v)
    else:
        priority = None
    idx = retained(task, ratio, rng, priority)
    stats.update(nominal=float(ratio), realized=len(idx) / len(task.pool), count=len(idx))
    return idx, stats


def update(optimizer, loss, step, cfg, label):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 10., error_if_nonfinite=True)
    optimizer.step()
    if step % cfg.log_every == 0:
        print(f"{label} step={step} loss={loss.detach().item():.6g}", flush=True)


def train_operator(get_domain, members, cfg, device, seed, new=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = LocalOperator(cfg.op_width, cfg.op_depth).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.op_lr)
    weights = cfg.new_weights if new else cfg.initial_weights
    samples = {}
    for step in range(cfg.op_steps):
        if step % len(members) == 0:
            order = rng.permutation(members)
        i = int(order[step % len(order)])
        domain = get_domain(i)
        if i not in samples:
            task = domain.task
            samples[i] = task.cons if new else retained(
                task, cfg.retention, np.random.default_rng(cfg.seed + task.task_id))
        loss = domain.loss(net, samples[i], rng, cfg, weights)
        update(optimizer, loss, step + 1, cfg, "new" if new else "initial")
    return net.eval().requires_grad_(False)


def adapt(domain, mixture, selected, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    residual = ResidualNet(cfg.res_width, cfg.res_depth).to(domain.device)
    model = AdaptedModel(mixture, residual)
    optimizer = torch.optim.Adam(residual.parameters(), lr=cfg.res_lr)
    if domain.device.type == "cuda":
        torch.cuda.synchronize(domain.device)
    start = perf_counter()
    for step in range(cfg.adapt_steps):
        loss = domain.loss(model, selected, rng, cfg, cfg.adapt_weights)
        update(optimizer, loss, step + 1, cfg, "adapt")
    if domain.device.type == "cuda":
        torch.cuda.synchronize(domain.device)
    return model.eval().requires_grad_(False), perf_counter() - start


def candidate(source, target, replay, get_domain, cfg, seed):
    rng = np.random.default_rng(seed)
    net = deepcopy(source).train().requires_grad_(True)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.cons_lr)
    for step in range(cfg.cons_steps):
        loss = target.loss(net, target.task.cons, rng, cfg, cfg.cons_weights)
        if replay:
            old = get_domain(int(rng.choice(replay)))
            loss = loss + cfg.replay_weight * old.loss(net, old.task.cons, rng, cfg, cfg.cons_weights)
        drift = sum((a - b).square().sum() for a, b in zip(net.parameters(), source.parameters()))
        update(optimizer, loss + cfg.drift_weight * drift, step + 1, cfg, "consolidate")
    return net.eval().requires_grad_(False)


@torch.no_grad()
def interpolate(source, proposal, gate):
    gated = deepcopy(source)
    for p, q in zip(gated.parameters(), proposal.parameters()):
        p.lerp_(q, float(gate))
    return gated


def acceptable(before, after, cfg):
    return (after["direct"] <= before["direct"] - cfg.delta_op
            and after["adapted"] <= before["adapted"] + cfg.eps_task
            and after["history"] <= before["history"] + cfg.eps_history)


def validate_candidate(net, target, selected, holdout, get_domain, cfg, seed):
    def direct(domain, model):
        return domain.metrics(model, "val_op", cfg.eval_batch)["relative_l2"]

    model, cost = adapt(target, FrozenMixture([net], [1.]), selected, cfg, seed)
    return {"direct": direct(target, net), "adapted": direct(target, model),
            "history": float(np.mean([direct(get_domain(i), net) for i in holdout])),
            "seconds": cost}
