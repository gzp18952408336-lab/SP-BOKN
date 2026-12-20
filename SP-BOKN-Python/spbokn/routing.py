import math

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor
from torch.nn import functional as F

from .config import Settings
from .graph import GraphSelector


def _mean(records, key):
    values = [r[key] for r in records if r.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def make_input(z, c, d, history, banks, target, candidates):
    """Build the graph immediately before processing the target."""
    local = {i: row for row, i in enumerate(history)}
    if target in local or len(local) != len(history):
        raise ValueError("History must contain distinct tasks and exclude the target")
    if len(candidates) == 0 or len(set(candidates)) != len(candidates):
        raise ValueError("Expected distinct candidate operators")
    if min(candidates) < 0 or max(candidates) >= len(banks):
        raise IndexError("Unknown candidate operator")

    # Exclude held-out and future records before estimating feature scales.
    visible = []
    gain_scale = cost_scale = 0.0
    for bank in banks:
        if bank["anchor"] not in local:
            raise ValueError("An anchor must come from the historical tasks")
        records = {r["task"]: r for r in bank["records"] if r["task"] in local}
        for rec in records.values():
            for key in ("cost", "gain", "error"):
                if rec.get(key) is not None and not math.isfinite(rec[key]):
                    raise ValueError(f"Non-finite historical {key}")
            cost = rec.get("cost") or 0.0
            if cost < 0:
                raise ValueError("Adaptation time cannot be negative")
            gain_scale = max(gain_scale, abs(rec.get("gain") or 0.0))
            cost_scale = max(cost_scale, cost)
        visible.append(records)
    gain_scale = gain_scale or 1.0
    cost_scale = cost_scale or 1.0

    rows = [*history, target]
    tasks = np.column_stack((z[rows], c[rows])).astype(np.float32)
    operators, links, attrs = [], [], []
    for j, (bank, records) in enumerate(zip(banks, visible)):
        anchor = bank["anchor"]
        members = set(bank["members"]).intersection(local)
        coverage = len(members) / len(history)
        distance = d[sorted(members), anchor].mean() if members else 0.0
        stats = [coverage, distance, _mean(records.values(), "error"),
                 _mean(records.values(), "cost") / cost_scale,
                 _mean(records.values(), "gain") / gain_scale]
        operators.append(np.concatenate((z[anchor], stats)))
        for i in sorted(members.union(records), key=local.get):
            rec = records.get(i, {})
            gain, cost = rec.get("gain"), rec.get("cost")
            links.append((local[i], j))
            attrs.append((1.0 - d[i, anchor], (gain or 0.0) / gain_scale,
                          (cost or 0.0) / cost_scale, gain is not None, cost is not None))

    # There is no transfer record for the incoming task.
    for j in candidates:
        links.append((len(history), j))
        attrs.append((1.0 - d[target, banks[j]["anchor"]], 0., 0., 0., 0.))
    return {
        "task_features": torch.from_numpy(tasks),
        "operator_features": torch.from_numpy(np.asarray(operators, dtype=np.float32)),
        "links": torch.tensor(links, dtype=torch.long).T.contiguous(),
        "edge_attr": torch.tensor(attrs, dtype=torch.float32),
        "n_candidates": len(candidates),
    }


def _forward(graph, inputs, cfg):
    ref = next(graph.parameters())
    return graph(
        inputs["task_features"].to(ref), inputs["operator_features"].to(ref),
        inputs["links"].to(ref.device), inputs["edge_attr"].to(ref),
        k_task=cfg.k_task, n_candidates=inputs["n_candidates"],
    )


@torch.no_grad()
def predict(graph: GraphSelector, inputs: dict, cfg: Settings) -> tuple[Tensor, Tensor]:
    graph.eval().requires_grad_(False)
    return _forward(graph, inputs, cfg)


@torch.no_grad()
def reference_alpha(pred: Tensor, truth: Tensor, costs, cost_weight: float) -> Tensor:
    """Minimize relative field error plus expected cost on the simplex."""
    if pred.ndim != 3 or pred.shape[1:] != truth.shape or not len(pred):
        raise ValueError("Expected predictions [K, N, C] and observations [N, C]")
    k = len(pred)
    cost = torch.as_tensor(costs, dtype=torch.float64).detach().cpu().numpy()
    if cost.shape != (k,) or not np.isfinite(cost).all() or not 0 <= cost_weight < math.inf:
        raise ValueError("Invalid candidate costs or cost weight")
    truth = truth.to(device=pred.device, dtype=torch.float64)
    norm = truth.norm()
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("A finite, nonzero reference norm is required")

    # The simplex constraint reduces the field objective to a K x K Gram matrix.
    residuals = (pred.double() - truth).flatten(1) / norm
    gram = (residuals @ residuals.T).cpu().numpy()
    if not np.isfinite(gram).all():
        raise ValueError("Non-finite operator prediction")
    if k == 1:
        return torch.ones(1)
    eigenvalues, vectors = np.linalg.eigh(gram)
    factor = np.sqrt(np.maximum(eigenvalues, 0))[:, None] * vectors.T
    penalty = cost_weight * cost
    scale = max(np.abs(factor).max(), np.abs(penalty).max(), 1e-14)
    factor /= scale
    penalty /= scale

    def objective(alpha):
        residual = factor @ alpha
        error = np.linalg.norm(residual)
        gradient = factor.T @ residual / max(error, 1e-14)
        return error + penalty @ alpha, gradient + penalty

    constraint = {"type": "eq", "fun": lambda a: a.sum() - 1,
                  "jac": lambda a: np.ones_like(a)}
    result = minimize(objective, np.full(k, 1.0 / k), method="SLSQP", jac=True,
                      bounds=[(0., 1.)] * k, constraints=constraint,
                      options={"maxiter": 300, "ftol": 1e-11})
    if not result.success:
        raise RuntimeError(f"Mixture optimization failed: {result.message}")
    alpha = np.clip(result.x, 0, 1)
    return torch.tensor(alpha / alpha.sum(), dtype=torch.float32)


def fit_graph(graph: GraphSelector, samples: list, cfg: Settings, epochs: int) -> float:
    """Accumulate the replay objective one graph at a time."""
    if not samples or epochs <= 0:
        graph.eval().requires_grad_(False)
        return 0.0
    graph.train().requires_grad_(True)
    optimizer = torch.optim.Adam(graph.parameters(), lr=cfg.graph_lr)
    w_alpha, w_beta, w_l2 = cfg.graph_weights
    try:
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            penalty = w_l2 * sum(p.square().sum() for p in graph.parameters())
            penalty.backward()
            total = penalty.detach()
            for inputs, a_ref, b_ref in samples:
                alpha, beta = _forward(graph, inputs, cfg)
                if a_ref.shape != alpha.shape or b_ref.shape != beta.shape:
                    raise ValueError("Graph targets must match the candidate list")
                log_alpha = alpha.clamp_min(torch.finfo(alpha.dtype).tiny).log()
                kl = F.kl_div(log_alpha, a_ref.to(alpha), reduction="sum")
                gate = F.mse_loss(beta, b_ref.to(beta), reduction="sum")
                loss = w_alpha * kl + w_beta * gate
                loss.backward()
                total = total + loss.detach()
            if not torch.isfinite(total):
                raise FloatingPointError("Non-finite graph loss")
            optimizer.step()
        return total.item()
    finally:
        graph.zero_grad(set_to_none=True)
        graph.eval().requires_grad_(False)
